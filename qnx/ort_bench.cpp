// ort_bench - measure one ONNX model on QNX with ONNX Runtime, batch = 1.
//
// Procedure mirrors core/measure.py so QNX numbers sit in the same table as the
// x86 and QCS6490 ones: fixed warmup, a fixed number of timed runs, median
// reported, every knob echoed into the output so a row always traces to a run.
//
// Output is one JSON object on stdout; diagnostics go to stderr.
//
//   ort_bench model.onnx [--warmup N] [--runs N] [--threads N]
//             [--spin] [--no-prepack] [--label NAME] [--inputs FILE] [--ref FILE]
//
// --inputs FILE  raw little-endian float32, N * 3*224*224 values
// --ref    FILE  raw little-endian float32, N * 10 values, outputs from another
//                platform; the program reports max |diff| and argmax agreement.

#include <onnxruntime_cxx_api.h>

#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr int64_t kC = 3, kH = 224, kW = 224, kClasses = 10;
constexpr size_t kInputElems = static_cast<size_t>(kC) * kH * kW;

double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// Deterministic input when no file is supplied: same bytes on every platform,
// so a latency number never depends on which random tile it happened to get.
void fill_deterministic(std::vector<float>& v) {
  uint32_t s = 0x9E3779B9u;
  for (size_t i = 0; i < v.size(); ++i) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    v[i] = static_cast<float>(s % 2048u) / 2048.0f;  // [0,1)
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

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = p * (v.size() - 1);
  size_t lo = static_cast<size_t>(idx);
  size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

long peak_rss_kb() {
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
  return ru.ru_maxrss;  // KiB on QNX and Linux alike
}

void json_str(const char* k, const std::string& v, bool comma = true) {
  printf("\"%s\":\"%s\"%s", k, v.c_str(), comma ? "," : "");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr,
            "usage: %s model.onnx [--warmup N] [--runs N] [--threads N] [--spin]\n"
            "                     [--no-prepack] [--label NAME] [--inputs FILE] [--ref FILE]\n",
            argv[0]);
    return 2;
  }

  std::string model = argv[1];
  int warmup = 10, runs = 100, threads = 1;
  double min_time_s = 2.0;
  bool spin = false;
  bool no_prepack = false;
  std::string label, inputs_path, ref_path;
  bool print_outputs = false;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
    if (a == "--warmup") warmup = atoi(next().c_str());
    else if (a == "--runs") runs = atoi(next().c_str());
    else if (a == "--threads") threads = atoi(next().c_str());
    else if (a == "--min-time-s") min_time_s = atof(next().c_str());
    else if (a == "--spin") spin = true;
    else if (a == "--no-prepack") no_prepack = true;
    else if (a == "--label") label = next();
    else if (a == "--inputs") inputs_path = next();
    else if (a == "--ref") ref_path = next();
    else if (a == "--print-outputs") print_outputs = true;
    else { fprintf(stderr, "unknown option: %s\n", a.c_str()); return 2; }
  }
  if (label.empty()) label = model;

  // ---- inputs -------------------------------------------------------------
  std::vector<float> pool;
  size_t n_samples = 1;
  if (!inputs_path.empty()) {
    if (!read_f32(inputs_path, pool)) {
      fprintf(stderr, "cannot read inputs: %s\n", inputs_path.c_str());
      return 1;
    }
    if (pool.size() % kInputElems != 0) {
      fprintf(stderr, "inputs file is not a whole number of 3x224x224 tiles\n");
      return 1;
    }
    n_samples = pool.size() / kInputElems;
  } else {
    pool.resize(kInputElems);
    fill_deterministic(pool);
  }

  std::vector<float> ref;
  bool verify = false;
  if (!ref_path.empty()) {
    if (!read_f32(ref_path, ref)) {
      fprintf(stderr, "cannot read ref: %s\n", ref_path.c_str());
      return 1;
    }
    if (ref.size() != n_samples * kClasses) {
      fprintf(stderr, "ref has %zu floats, expected %zu\n", ref.size(),
              n_samples * kClasses);
      return 1;
    }
    verify = true;
  }

  // ---- session ------------------------------------------------------------
  double t_load0 = now_ms();
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ort_bench");
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(threads);
  so.SetInterOpNumThreads(1);
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  so.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
  // Pre-packing rewrites an initializer weight into the blocked layout the GEMM
  // kernel wants. It is not a graph optimization, so the optimization level does
  // not reach it; this does.
  if (no_prepack) so.AddConfigEntry("session.disable_prepacking", "1");

  Ort::Session session(env, model.c_str(), so);
  double load_ms = now_ms() - t_load0;

  Ort::AllocatorWithDefaultOptions alloc;
  auto in_name = session.GetInputNameAllocated(0, alloc);
  auto out_name = session.GetOutputNameAllocated(0, alloc);
  const char* in_names[] = {in_name.get()};
  const char* out_names[] = {out_name.get()};

  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t, 4> shape{1, kC, kH, kW};

  auto run_one = [&](size_t idx, std::vector<float>* capture) {
    Ort::Value in = Ort::Value::CreateTensor<float>(
        mem, pool.data() + idx * kInputElems, kInputElems, shape.data(), shape.size());
    auto outs = session.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    if (capture) {
      const float* p = outs[0].GetTensorData<float>();
      capture->assign(p, p + kClasses);
    }
  };

  // ---- verification pass (before timing, so it never perturbs the medians) -
  double max_abs_diff = -1.0;
  size_t argmax_match = 0, elems_differing = 0;
  if (verify || print_outputs) {
    std::vector<float> got;
    for (size_t s = 0; s < n_samples; ++s) {
      run_one(s, &got);
      if (print_outputs) {
        // One line per tile, so the whole output tensor can be compared
        // element by element off-target instead of through a single maximum.
        printf("OUT,%zu", s);
        for (int c = 0; c < kClasses; ++c) printf(",%.9g", got[c]);
        printf("\n");
      }
      if (!verify) continue;
      const float* exp = ref.data() + s * kClasses;
      for (int c = 0; c < kClasses; ++c) {
        double d = std::fabs(static_cast<double>(got[c]) - exp[c]);
        if (d > 0.0) ++elems_differing;
        max_abs_diff = std::max(max_abs_diff, d);
      }
      int ag = static_cast<int>(std::max_element(got.begin(), got.end()) - got.begin());
      int ae = static_cast<int>(std::max_element(exp, exp + kClasses) - exp);
      if (ag == ae) ++argmax_match;
    }
  }

  // ---- warmup + timed runs ------------------------------------------------
  // Timing uses one fixed tile throughout, the same shape as core/_probe.py on
  // the host: cycling inputs would measure a different thing (a cold cache on
  // every call) and the QNX figures would stop being comparable with the x86
  // and QCS6490 rows they sit beside.
  for (int i = 0; i < warmup; ++i) run_one(0, nullptr);

  std::vector<double> lat;
  lat.reserve(runs);
  double t_window0 = now_ms();
  for (int i = 0; i < runs; ++i) {
    double t0 = now_ms();
    run_one(0, nullptr);
    lat.push_back(now_ms() - t0);
  }
  // Keep the process working until the window is long enough, without timing
  // those inferences. A hundred inferences of a small INT8 model is a tenth of
  // a second: too short for a sampler watching the process from outside to see
  // anything, and too short for coarse OS counters. Same reason _probe.py does
  // it, same default.
  int extra = 0;
  while ((now_ms() - t_window0) < min_time_s * 1e3) {
    run_one(0, nullptr);
    ++extra;
  }
  double window_s = (now_ms() - t_window0) / 1e3;

  double sum = 0.0;
  for (double v : lat) sum += v;
  double mean = lat.empty() ? 0.0 : sum / lat.size();

  // ---- report -------------------------------------------------------------
  printf("{");
  json_str("label", label);
  json_str("model", model);
  json_str("platform", "qnx");
  printf("\"threads\":%d,\"spin\":%s,\"prepack\":\"%s\",\"warmup\":%d,\"runs\":%d,", threads,
         spin ? "true" : "false", no_prepack ? "off" : "on", warmup, runs);
  printf("\"untimed_tail_runs\":%d,\"window_s\":%.3f,\"min_time_s\":%.3f,",
         extra, window_s, min_time_s);
  // Named for what they are: the verification pass uses every tile, the timed
  // loop uses one. A field called "samples" beside a latency would read as if
  // the latency covered all of them.
  printf("\"fixture_tiles\":%zu,\"timed_on_tile\":0,", n_samples);
  printf("\"load_ms\":%.3f,", load_ms);
  printf("\"latency_ms_p50\":%.4f,", percentile(lat, 0.50));
  printf("\"latency_ms_p90\":%.4f,", percentile(lat, 0.90));
  printf("\"latency_ms_min\":%.4f,", percentile(lat, 0.0));
  printf("\"latency_ms_max\":%.4f,", percentile(lat, 1.0));
  printf("\"latency_ms_mean\":%.4f,", mean);
  printf("\"peak_rss_kb\":%ld,", peak_rss_kb());
  printf("\"ort_version\":\"%s\"", OrtGetApiBase()->GetVersionString());
  if (verify) {
    printf(",\"verify_max_abs_diff\":%.8g", max_abs_diff);
    printf(",\"verify_argmax_match\":%zu", argmax_match);
    printf(",\"verify_elems_differing\":%zu", elems_differing);
    printf(",\"verify_elems_total\":%zu", n_samples * kClasses);
  }
  printf("}\n");
  return 0;
}
