// edgeai_resmgr - the compressed model, served as a QNX resource manager.
//
// Cross-compiling a benchmark proves the model runs. It does not say anything
// about how an inference engine should be built on this operating system. On
// QNX a service that others call is a resource manager: it owns a path, it
// answers the same open/read/devctl messages a device driver answers, and
// clients reach it with the ordinary file calls rather than through a library
// they have to link.
//
// That is a structural choice with one property worth measuring. A devctl is a
// MsgSend, and QNX runs the receiving thread at the sending thread's priority
// for the duration of the message. So an inference service written this way
// needs to know nothing about priorities: a client that matters runs the model
// at its own priority, and a background client runs the same model at its own,
// through one server and one loaded copy of the weights.
//
//   edgeai_resmgr model.onnx [--inputs FILE] [--threads N] [--path /dev/edgeai]
//
// read()   a one-line status, so `cat /dev/edgeai` says what is loaded
// devctl() DCMD_EDGEAI_INFER, one inference, the whole output tensor returned
//
// Diagnostics go to stderr; the process stays in the foreground so a caller
// can background it and read the console.

#include <onnxruntime_cxx_api.h>

// Include order matters here, and so does this macro. <sys/iofunc.h> has to be
// seen before <sys/resmgr.h> - which <sys/dispatch.h> pulls in - or the open
// control block type defaults to void and every handler loses its ocb. The
// macro does the same job for the thread pool: without it the pool's callback
// types are declared over void and the dispatch functions will not assign to
// them in C++.
#define THREAD_POOL_PARAM_T union _dispatch_context
#include <sys/iofunc.h>
#include <sys/dispatch.h>

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/neutrino.h>
#include <sys/procmgr.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "edgeai.h"

namespace {

constexpr int64_t kC = 3, kH = 224, kW = 224, kClasses = 10;
constexpr size_t kInputElems = static_cast<size_t>(kC) * kH * kW;

double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

void fill_deterministic(std::vector<float>& v) {
  uint32_t s = 0x9E3779B9u;
  for (size_t i = 0; i < v.size(); ++i) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    v[i] = static_cast<float>(s % 2048u) / 2048.0f;
  }
}

bool read_f32(const std::string& path, std::vector<float>& out) {
  std::ifstream f(path.c_str(), std::ios::binary | std::ios::ate);
  if (!f) return false;
  std::streamsize n = f.tellg();
  if (n <= 0 || n % 4 != 0) return false;
  f.seekg(0);
  out.resize(static_cast<size_t>(n) / 4);
  return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), n));
}

// ---- the loaded model, shared by every thread in the pool ----------------
//
// ONNX Runtime allows concurrent Run calls on one session, which is what makes
// the single-server shape worth having: the weights are resident once however
// many clients are attached.

struct Service {
  std::string model_path;
  std::vector<float> pool;
  size_t n_tiles = 1;
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "edgeai"};
  Ort::SessionOptions so;
  std::unique_ptr<Ort::Session> session;
  std::string in_name, out_name;
  double load_ms = 0.0;
  std::atomic<uint32_t> served{0};

  void open_model(const std::string& path, int threads) {
    model_path = path;
    // Same knobs as ort_bench, so a latency measured here is comparable with
    // one measured there rather than being a different configuration.
    so.SetIntraOpNumThreads(threads);
    so.SetInterOpNumThreads(1);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.AddConfigEntry("session.intra_op.allow_spinning", "0");
    double t0 = now_ms();
    session = std::make_unique<Ort::Session>(env, path.c_str(), so);
    load_ms = now_ms() - t0;
    Ort::AllocatorWithDefaultOptions alloc;
    in_name = session->GetInputNameAllocated(0, alloc).get();
    out_name = session->GetOutputNameAllocated(0, alloc).get();
  }

  // Returns the latency in ms and fills logits.
  double run(size_t tile, float* logits) {
    const char* in_names[] = {in_name.c_str()};
    const char* out_names[] = {out_name.c_str()};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 4> shape{1, kC, kH, kW};
    Ort::Value in = Ort::Value::CreateTensor<float>(
        mem, pool.data() + (tile % n_tiles) * kInputElems, kInputElems,
        shape.data(), shape.size());
    double t0 = now_ms();
    auto outs = session->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    double dt = now_ms() - t0;
    const float* p = outs[0].GetTensorData<float>();
    std::copy(p, p + kClasses, logits);
    served.fetch_add(1, std::memory_order_relaxed);
    return dt;
  }
};

Service* g_svc = nullptr;
iofunc_attr_t g_attr;

// The priority this thread is running at right now. Under message-pass
// inheritance this is the client's priority, not the one the pool thread was
// created with.
int my_priority() {
  struct sched_param p;
  int policy = 0;
  if (pthread_getschedparam(pthread_self(), &policy, &p) != 0) return -1;
  return p.sched_priority;
}

int io_devctl(resmgr_context_t* ctp, io_devctl_t* msg, RESMGR_OCB_T* ocb) {
  int status = iofunc_devctl_default(ctp, msg, ocb);
  if (status != _RESMGR_DEFAULT) return status;
  if (msg->i.dcmd != DCMD_EDGEAI_INFER) return ENOTTY;
  if (msg->i.nbytes < static_cast<int>(sizeof(struct edgeai_infer))) return EINVAL;

  struct edgeai_infer* d =
      reinterpret_cast<struct edgeai_infer*>(_DEVCTL_DATA(msg->i));
  if (d->flags != 0) return EINVAL;

  uint32_t tile = d->tile;
  struct edgeai_infer out;
  memset(&out, 0, sizeof(out));
  out.tile = tile;
  // ctp->info is the message info the kernel filled in for this receive. Its
  // priority field is the sender's; the number my_priority() returns is this
  // thread's while it serves the message. They agree, and that agreement is
  // the whole point of putting the model behind a resource manager.
  out.client_priority = ctp->info.priority;
  out.server_priority = my_priority();
  out.served_by = static_cast<int32_t>(pthread_self());
  out.latency_ms = g_svc->run(tile, out.logits);
  out.argmax = static_cast<int32_t>(
      std::max_element(out.logits, out.logits + kClasses) - out.logits);
  out.served_total = g_svc->served.load(std::memory_order_relaxed);

  memcpy(d, &out, sizeof(out));
  memset(&msg->o, 0, sizeof(msg->o));
  msg->o.ret_val = EOK;
  msg->o.nbytes = sizeof(out);
  return _RESMGR_PTR(ctp, &msg->o, sizeof(msg->o) + sizeof(out));
}

// A status line, so the service can be inspected with cat.
int io_read(resmgr_context_t* ctp, io_read_t* msg, RESMGR_OCB_T* ocb) {
  int status = iofunc_read_verify(ctp, msg, ocb, nullptr);
  if (status != EOK) return status;
  if ((msg->i.xtype & _IO_XTYPE_MASK) != _IO_XTYPE_NONE) return ENOSYS;

  char line[320];
  int n = snprintf(line, sizeof(line),
                   "model %s\nort %s\ntiles %zu\nload_ms %.3f\nserved %u\n",
                   g_svc->model_path.c_str(), OrtGetApiBase()->GetVersionString(),
                   g_svc->n_tiles, g_svc->load_ms,
                   g_svc->served.load(std::memory_order_relaxed));
  if (n < 0) return EIO;
  size_t len = static_cast<size_t>(n);
  if (static_cast<size_t>(ocb->offset) >= len) {
    _IO_SET_READ_NBYTES(ctp, 0);
    return _RESMGR_NPARTS(0);
  }
  size_t avail = len - static_cast<size_t>(ocb->offset);
  size_t want = std::min(avail, static_cast<size_t>(msg->i.nbytes));
  _IO_SET_READ_NBYTES(ctp, static_cast<int>(want));
  SETIOV(ctp->iov, line + ocb->offset, want);
  ocb->offset += want;
  return _RESMGR_NPARTS(1);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr,
            "usage: %s model.onnx [--inputs FILE] [--threads N] [--path PATH]\n",
            argv[0]);
    return 2;
  }
  std::string model = argv[1], inputs, path = EDGEAI_PATH;
  int threads = 1;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
    if (a == "--inputs") inputs = next();
    else if (a == "--threads") threads = atoi(next().c_str());
    else if (a == "--path") path = next();
    else { fprintf(stderr, "unknown option: %s\n", a.c_str()); return 2; }
  }

  Service svc;
  g_svc = &svc;
  if (!inputs.empty()) {
    if (!read_f32(inputs, svc.pool)) {
      fprintf(stderr, "cannot read inputs: %s\n", inputs.c_str());
      return 1;
    }
    if (svc.pool.size() % kInputElems != 0) {
      fprintf(stderr, "inputs file is not a whole number of 3x224x224 tiles\n");
      return 1;
    }
    svc.n_tiles = svc.pool.size() / kInputElems;
  } else {
    svc.pool.resize(kInputElems);
    fill_deterministic(svc.pool);
  }
  svc.open_model(model, threads);
  fprintf(stderr, "loaded %s in %.3f ms, %zu tiles, ort %s\n", model.c_str(),
          svc.load_ms, svc.n_tiles, OrtGetApiBase()->GetVersionString());

  dispatch_t* dpp = dispatch_create();
  if (dpp == nullptr) { perror("dispatch_create"); return 1; }

  resmgr_attr_t rattr;
  memset(&rattr, 0, sizeof(rattr));
  rattr.nparts_max = 1;
  rattr.msg_max_size = 2048;

  resmgr_connect_funcs_t cfuncs;
  resmgr_io_funcs_t ifuncs;
  iofunc_func_init(_RESMGR_CONNECT_NFUNCS, &cfuncs, _RESMGR_IO_NFUNCS, &ifuncs);
  ifuncs.devctl = io_devctl;
  ifuncs.read = io_read;

  iofunc_attr_init(&g_attr, S_IFCHR | 0666, nullptr, nullptr);

  int id = resmgr_attach(dpp, &rattr, path.c_str(), _FTYPE_ANY, 0, &cfuncs,
                         &ifuncs, &g_attr);
  if (id == -1) { perror("resmgr_attach"); return 1; }

  // A pool rather than a single receive loop: concurrent clients each get
  // their own thread, so each one's priority reaches its own inference instead
  // of queueing behind whatever the previous caller was.
  thread_pool_attr_t pattr;
  memset(&pattr, 0, sizeof(pattr));
  pattr.handle = dpp;
  pattr.context_alloc = dispatch_context_alloc;
  pattr.block_func = dispatch_block;
  pattr.unblock_func = dispatch_unblock;
  pattr.handler_func = dispatch_handler;
  pattr.context_free = dispatch_context_free;
  pattr.lo_water = 2;
  pattr.hi_water = 4;
  pattr.increment = 1;
  pattr.maximum = 8;

  void* tpp = thread_pool_create(&pattr, POOL_FLAG_EXIT_SELF);
  if (tpp == nullptr) { perror("thread_pool_create"); return 1; }

  fprintf(stderr, "serving %s\n", path.c_str());
  fflush(stderr);
  thread_pool_start(tpp);
  return 0;
}
