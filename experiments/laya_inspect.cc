// Static inventory of a Laya graph through the LiteRT C API (decision-model chapter, ROADMAP appendix 5).
//
// Walks the main subgraph of a .tflite file and prints one JSON object: operator counts by op code, constant bytes
// by element type, and multiply-accumulate counts of FULLY_CONNECTED and BATCH_MATMUL computed from the static
// shapes (FULLY_CONNECTED: rows of the input x output features x input features; BATCH_MATMUL: batch x M x K x N).
// Build like laya_run.cc; usage: laya_inspect <model.tflite>
#include <cstdio>
#include <cstdint>
#include <map>
#include <string>

#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_op_code.h"

namespace {

void Check(LiteRtStatus s, const char* what) {
  if (s != kLiteRtStatusOk) {
    std::fprintf(stderr, "FAILED %s: %d\n", what, static_cast<int>(s));
    std::exit(2);
  }
}

bool Dims(LiteRtTensor t, int* rank, int32_t* dims) {
  LiteRtTensorTypeId id;
  if (LiteRtGetTensorTypeId(t, &id) != kLiteRtStatusOk || id != kLiteRtRankedTensorType) return false;
  LiteRtRankedTensorType type;
  if (LiteRtGetRankedTensorType(t, &type) != kLiteRtStatusOk) return false;
  *rank = type.layout.rank;
  for (int i = 0; i < *rank; ++i) dims[i] = type.layout.dimensions[i];
  return true;
}

int64_t Elements(int rank, const int32_t* dims) {
  int64_t n = 1;
  for (int i = 0; i < rank; ++i) n *= dims[i];
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  LiteRtEnvironment env;
  Check(LiteRtCreateEnvironment(0, nullptr, &env), "env");
  LiteRtModel model;
  Check(LiteRtCreateModelFromFile(env, argv[1], &model), "model");
  LiteRtParamIndex main_index = 0;
  Check(LiteRtGetMainModelSubgraphIndex(model, &main_index), "main subgraph");
  LiteRtSubgraph sg;
  Check(LiteRtGetModelSubgraph(model, main_index, &sg), "subgraph");
  LiteRtParamIndex n_ops = 0;
  Check(LiteRtGetNumSubgraphOps(sg, &n_ops), "ops");
  std::map<int, int> op_counts;
  std::map<int, int64_t> const_bytes;
  std::map<void*, bool> seen;
  int64_t fc_macs = 0, bmm_macs = 0;
  int fc_count = 0, bmm_count = 0;
  for (LiteRtParamIndex i = 0; i < n_ops; ++i) {
    LiteRtOp op;
    Check(LiteRtGetSubgraphOp(sg, i, &op), "op");
    LiteRtOpCode code;
    Check(LiteRtGetOpCode(op, &code), "code");
    op_counts[code]++;
    LiteRtParamIndex n_in = 0;
    LiteRtGetNumOpInputs(op, &n_in);
    for (LiteRtParamIndex j = 0; j < n_in; ++j) {
      LiteRtTensor t;
      if (LiteRtGetOpInput(op, j, &t) != kLiteRtStatusOk || t == nullptr || seen[t]) continue;
      seen[t] = true;
      LiteRtWeights w;
      const void* addr = nullptr;
      size_t size = 0;
      if (LiteRtGetTensorWeights(t, &w) == kLiteRtStatusOk && LiteRtGetWeightsBytes(w, &addr, &size) == kLiteRtStatusOk &&
          size > 0) {
        LiteRtUnrankedTensorType ut;
        LiteRtGetUnrankedTensorType(t, &ut);
        LiteRtRankedTensorType rt;
        int et = (LiteRtGetRankedTensorType(t, &rt) == kLiteRtStatusOk) ? rt.element_type : ut.element_type;
        const_bytes[et] += static_cast<int64_t>(size);
      }
    }
    int ra = 0, rb = 0;
    int32_t a[8], b[8];
    if (code == kLiteRtOpCodeTflFullyConnected && n_in >= 2) {
      LiteRtTensor x, wt;
      LiteRtGetOpInput(op, 0, &x);
      LiteRtGetOpInput(op, 1, &wt);
      if (Dims(x, &ra, a) && Dims(wt, &rb, b) && rb == 2) {
        const int64_t rows = Elements(ra, a) / b[1];
        fc_macs += rows * b[0] * b[1];
        fc_count++;
      }
    }
    if (code == kLiteRtOpCodeTflBatchMatmul && n_in >= 2) {
      LiteRtTensor x, y;
      LiteRtGetOpInput(op, 0, &x);
      LiteRtGetOpInput(op, 1, &y);
      if (Dims(x, &ra, a) && Dims(y, &rb, b) && ra >= 2 && rb >= 2) {
        // Assumes no adjoint flags: x [..., M, K], y [..., K, N].
        const int64_t batch = Elements(ra - 2, a);
        bmm_macs += batch * a[ra - 2] * a[ra - 1] * b[rb - 1];
        bmm_count++;
      }
    }
  }
  std::printf("{\"file\": \"%s\", \"ops\": %u, \"fully_connected\": %d, \"fc_macs\": %lld, \"batch_matmul\": %d, "
              "\"bmm_macs\": %lld, \"op_counts\": {",
              argv[1], static_cast<unsigned>(n_ops), fc_count, static_cast<long long>(fc_macs), bmm_count,
              static_cast<long long>(bmm_macs));
  bool first = true;
  for (auto [k, v] : op_counts) {
    std::printf("%s\"%d\": %d", first ? "" : ", ", k, v);
    first = false;
  }
  std::printf("}, \"const_bytes_by_element_type\": {");
  first = true;
  for (auto [k, v] : const_bytes) {
    std::printf("%s\"%d\": %lld", first ? "" : ", ", k, static_cast<long long>(v));
    first = false;
  }
  std::printf("}}\n");
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env);
  return 0;
}
