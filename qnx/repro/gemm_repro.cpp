// gemm_repro - a self-contained check of one Gemm/MatMul on the machine it
// runs on. Companion to make_gemm_models.py.
//
// Every tensor is a dyadic rational generated from a formula, so the program
// can compute the same product itself and compare in-process: no reference
// file, no second machine, no question of how the data was transported.
//
//     A[m][k] = (((m*K + k) % 23) - 11) / 32
//     W[n][k] = (((n*K + k) % 17) -  8) / 16
//     bias[n] = n / 128
//
//   gemm_repro model.onnx [--threads N] [--opt LEVEL] [--no-prepack]
//
// Prints the runtime's output, the value computed here, and a count of how many
// output columns are bit-exact and how many came back as bias alone.

#include <onnxruntime_cxx_api.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

double a_val(long m, long k, long K) { return static_cast<double>(((m * K + k) % 23) - 11) / 32.0; }
double w_val(long n, long k, long K) { return static_cast<double>(((n * K + k) % 17) - 8) / 16.0; }
double b_val(long n) { return static_cast<double>(n) / 128.0; }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s model.onnx [--threads N] [--opt LEVEL]\n", argv[0]);
    return 2;
  }
  std::string model = argv[1];
  int threads = 1;
  std::string opt = "all";
  bool no_prepack = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
    if (a == "--threads") threads = atoi(next().c_str());
    else if (a == "--opt") opt = next();
    else if (a == "--no-prepack") no_prepack = true;
    else { fprintf(stderr, "unknown option: %s\n", a.c_str()); return 2; }
  }

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "gemm_repro");
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(threads);
  so.SetInterOpNumThreads(1);
  if (opt == "none") so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
  else if (opt == "basic") so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
  else if (opt == "extended") so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
  else so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  // Pre-packing rewrites an initializer weight into the blocked layout the
  // GEMM kernel wants. It is not a graph optimization, so --opt none does not
  // reach it; this does.
  if (no_prepack) so.AddConfigEntry("session.disable_prepacking", "1");

  Ort::Session session(env, model.c_str(), so);
  Ort::AllocatorWithDefaultOptions alloc;

  size_t n_in = session.GetInputCount();
  std::vector<Ort::AllocatedStringPtr> in_held;
  std::vector<const char*> in_names;
  for (size_t i = 0; i < n_in; ++i) {
    in_held.push_back(session.GetInputNameAllocated(i, alloc));
    in_names.push_back(in_held.back().get());
  }
  auto out_held = session.GetOutputNameAllocated(0, alloc);
  const char* out_names[] = {out_held.get()};

  // A is always input 0, shaped M x K. When the model takes the weight at run
  // time instead of as an initializer it is input 1, shaped N x K.
  auto ashape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  long M = ashape.size() > 1 ? static_cast<long>(ashape[0]) : 1;
  long K = static_cast<long>(ashape[ashape.size() - 1]);
  if (M <= 0) M = 1;

  std::vector<float> a(static_cast<size_t>(M) * K);
  for (long m = 0; m < M; ++m)
    for (long k = 0; k < K; ++k)
      a[static_cast<size_t>(m) * K + k] = static_cast<float>(a_val(m, k, K));

  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<int64_t> adims{M, K};
  std::vector<Ort::Value> ins;
  ins.push_back(Ort::Value::CreateTensor<float>(mem, a.data(), a.size(),
                                                adims.data(), adims.size()));

  std::vector<float> wbuf;
  std::vector<int64_t> wdims;
  long N_from_w = -1;
  if (n_in > 1) {
    wdims = session.GetInputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
    N_from_w = static_cast<long>(wdims[0]);
    wbuf.resize(static_cast<size_t>(N_from_w) * K);
    for (long n = 0; n < N_from_w; ++n)
      for (long k = 0; k < K; ++k)
        wbuf[static_cast<size_t>(n) * K + k] = static_cast<float>(w_val(n, k, K));
    ins.push_back(Ort::Value::CreateTensor<float>(mem, wbuf.data(), wbuf.size(),
                                                  wdims.data(), wdims.size()));
  }

  auto outs = session.Run(Ort::RunOptions{nullptr}, in_names.data(), ins.data(),
                          ins.size(), out_names, 1);
  auto oinfo = outs[0].GetTensorTypeAndShapeInfo();
  size_t total = oinfo.GetElementCount();
  long N = static_cast<long>(total) / M;
  const float* p = outs[0].GetTensorData<float>();

  printf("MODEL,%s,threads=%d,opt=%s,prepack=%s,m=%ld,k=%ld,n=%ld\n", model.c_str(), threads,
         opt.c_str(), no_prepack ? "off" : "on", M, K, N);

  long exact = 0, bias_only = 0;
  for (long m = 0; m < M; ++m) {
    printf("GOT,%ld", m);
    for (long n = 0; n < N; ++n) printf(",%.9g", p[static_cast<size_t>(m) * N + n]);
    printf("\nREF,%ld", m);
    for (long n = 0; n < N; ++n) {
      double acc = 0.0;
      for (long k = 0; k < K; ++k) acc += a_val(m, k, K) * w_val(n, k, K);
      double want = acc + b_val(n);
      printf(",%.9g", want);
      double got = p[static_cast<size_t>(m) * N + n];
      if (got == static_cast<float>(want)) ++exact;
      else if (got == static_cast<float>(b_val(n))) ++bias_only;
    }
    printf("\n");
  }
  printf("SUMMARY,%s,threads=%d,opt=%s,prepack=%s,m=%ld,k=%ld,n=%ld,elems=%ld,bit_exact=%ld,bias_only=%ld\n",
         model.c_str(), threads, opt.c_str(), no_prepack ? "off" : "on", M, K, N,
         M * N, exact, bias_only);
  return 0;
}
