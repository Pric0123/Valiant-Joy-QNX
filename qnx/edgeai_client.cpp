// edgeai_client - call the /dev/edgeai resource manager, and report what
// priority the server ran at.
//
// Two modes:
//
//   edgeai_client [--prio N] [--runs N] [--warmup N] [--label NAME]
//       Opens /dev/edgeai, sets its own priority, issues one devctl per run,
//       and prints one JSON object: the latency distribution, plus the two
//       priorities the server reported.
//
//   edgeai_client --hog SECONDS [--prio N]
//       Occupies every core at the given priority for SECONDS, then exits.
//       This is the load the measurement runs against.
//
// The claim being measured is not that this program is fast. It is that the
// latency a client sees depends on the client's own priority, through a server
// that was never told about priorities at all - which is what QNX message-pass
// priority inheritance gives a resource manager for free.

#include <devctl.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/neutrino.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

#include "edgeai.h"

namespace {

double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = p * (v.size() - 1);
  size_t lo = static_cast<size_t>(idx);
  size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

int set_my_priority(int prio) {
  struct sched_param p;
  memset(&p, 0, sizeof(p));
  p.sched_priority = prio;
  return pthread_setschedparam(pthread_self(), SCHED_RR, &p);
}

int my_priority() {
  struct sched_param p;
  int policy = 0;
  if (pthread_getschedparam(pthread_self(), &policy, &p) != 0) return -1;
  return p.sched_priority;
}

int ncpu() {
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? static_cast<int>(n) : 1;
}

volatile double g_sink = 0.0;

void* hog_thread(void* arg) {
  double until = *static_cast<double*>(arg);
  // A tight loop the compiler cannot discard. Nothing here calls into the
  // kernel, so the only thing that takes this thread off its core is the
  // scheduler deciding something else should have it.
  double acc = 1.0;
  while (now_ms() < until) {
    for (int i = 0; i < 20000; ++i) acc = acc * 1.0000001 + 1e-9;
  }
  g_sink = acc;
  return nullptr;
}

int run_hog(double seconds, int prio) {
  if (prio > 0 && set_my_priority(prio) != 0) {
    fprintf(stderr, "cannot set priority %d: %s\n", prio, strerror(errno));
    return 1;
  }
  int n = ncpu();
  double until = now_ms() + seconds * 1e3;
  fprintf(stderr, "hog: %d threads at priority %d for %.1fs\n", n,
          my_priority(), seconds);
  std::vector<pthread_t> th(n);
  for (int i = 0; i < n; ++i) pthread_create(&th[i], nullptr, hog_thread, &until);
  for (int i = 0; i < n; ++i) pthread_join(th[i], nullptr);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int prio = 0, runs = 100, warmup = 10, tile = -1;
  double hog_seconds = 0.0;
  std::string label, path = EDGEAI_PATH;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
    if (a == "--prio") prio = atoi(next().c_str());
    else if (a == "--runs") runs = atoi(next().c_str());
    else if (a == "--warmup") warmup = atoi(next().c_str());
    else if (a == "--tile") tile = atoi(next().c_str());
    else if (a == "--hog") hog_seconds = atof(next().c_str());
    else if (a == "--label") label = next();
    else if (a == "--path") path = next();
    else { fprintf(stderr, "unknown option: %s\n", a.c_str()); return 2; }
  }

  if (hog_seconds > 0.0) return run_hog(hog_seconds, prio);

  if (prio > 0 && set_my_priority(prio) != 0) {
    fprintf(stderr, "cannot set priority %d: %s\n", prio, strerror(errno));
    return 1;
  }
  int effective_prio = my_priority();
  if (label.empty()) label = "prio" + std::to_string(effective_prio);

  int fd = open(path.c_str(), O_RDWR);
  if (fd < 0) {
    fprintf(stderr, "cannot open %s: %s\n", path.c_str(), strerror(errno));
    return 1;
  }

  struct edgeai_infer d;
  int server_prio = -1, reported_client_prio = -1, argmax = -1;
  uint32_t served_total = 0;

  auto one = [&](int t) -> int {
    memset(&d, 0, sizeof(d));
    d.tile = static_cast<uint32_t>(t < 0 ? 0 : t);
    int rc = devctl(fd, DCMD_EDGEAI_INFER, &d, sizeof(d), nullptr);
    if (rc != EOK) {
      fprintf(stderr, "devctl: %s\n", strerror(rc));
      return rc;
    }
    return EOK;
  };

  for (int i = 0; i < warmup; ++i) {
    if (one(tile < 0 ? i : tile) != EOK) { close(fd); return 1; }
  }

  // The client clocks the whole round trip - the message out, the inference,
  // the reply - because that is what a caller actually waits for. The server
  // also reports its own time around Session::Run, so the two can be compared.
  std::vector<double> round_trip, server_side;
  round_trip.reserve(runs);
  server_side.reserve(runs);
  for (int i = 0; i < runs; ++i) {
    double t0 = now_ms();
    if (one(tile < 0 ? i : tile) != EOK) { close(fd); return 1; }
    round_trip.push_back(now_ms() - t0);
    server_side.push_back(d.latency_ms);
    server_prio = d.server_priority;
    reported_client_prio = d.client_priority;
    argmax = d.argmax;
    served_total = d.served_total;
  }
  close(fd);

  double sum = 0.0;
  for (double v : round_trip) sum += v;

  printf("{");
  printf("\"label\":\"%s\",", label.c_str());
  printf("\"platform\":\"qnx\",\"transport\":\"resmgr\",");
  printf("\"path\":\"%s\",", path.c_str());
  printf("\"warmup\":%d,\"runs\":%d,", warmup, runs);
  printf("\"client_priority\":%d,", effective_prio);
  printf("\"client_priority_seen_by_server\":%d,", reported_client_prio);
  printf("\"server_priority\":%d,", server_prio);
  printf("\"priority_inherited\":%s,",
         (server_prio == effective_prio && reported_client_prio == effective_prio)
             ? "true" : "false");
  printf("\"rt_ms_p50\":%.4f,", percentile(round_trip, 0.50));
  printf("\"rt_ms_p90\":%.4f,", percentile(round_trip, 0.90));
  printf("\"rt_ms_p99\":%.4f,", percentile(round_trip, 0.99));
  printf("\"rt_ms_min\":%.4f,", percentile(round_trip, 0.0));
  printf("\"rt_ms_max\":%.4f,", percentile(round_trip, 1.0));
  printf("\"rt_ms_mean\":%.4f,", sum / round_trip.size());
  printf("\"srv_ms_p50\":%.4f,", percentile(server_side, 0.50));
  printf("\"srv_ms_max\":%.4f,", percentile(server_side, 1.0));
  printf("\"argmax\":%d,", argmax);
  printf("\"served_total\":%u", served_total);
  printf("}\n");
  return 0;
}
