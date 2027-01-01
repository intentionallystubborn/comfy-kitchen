/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <stdlib.h>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "utils.cuh"
#include "../dtype_dispatch.cuh"
#include "../cublaslt_runtime.h"

// Helper macro for cuBLAS error checking using dynamically loaded functions
#define CUBLAS_CHECK(call) \
  do { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
      throw std::runtime_error(std::string("cuBLAS error: ") + std::to_string(status)); \
    } \
  } while (0)

namespace comfy {

namespace {

// Thread-local per-device handle cache to avoid creating/destroying handles repeatedly.
// This eliminates implicit device synchronization from cublasLtDestroy.
thread_local std::unordered_map<int, cublasLtHandle_t> cached_handles;

cublasLtHandle_t get_cublas_lt_handle(int device_id) {
  auto& runtime = CublasLtRuntime::instance();
  if (!runtime.is_available()) {
    throw std::runtime_error("cuBLASLt not available: " + runtime.error_message());
  }

  auto found = cached_handles.find(device_id);
  if (found != cached_handles.end()) {
    return found->second;
  }

  cublasLtHandle_t handle = nullptr;
  cublasStatus_t status = runtime.cublasLtCreate(&handle);
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS handle creation error: ") + std::to_string(status));
  }
  cached_handles.emplace(device_id, handle);
  return handle;
}

struct Fp4GemmKey {
  int device_id;
  int m;
  int n;
  int k;
  int out_dtype_code;
  bool has_bias;
  int64_t workspace_size;

  bool operator==(const Fp4GemmKey& other) const {
    return device_id == other.device_id
        && m == other.m
        && n == other.n
        && k == other.k
        && out_dtype_code == other.out_dtype_code
        && has_bias == other.has_bias
        && workspace_size == other.workspace_size;
  }
};

struct Fp4GemmKeyHash {
  std::size_t operator()(const Fp4GemmKey& key) const {
    auto mix = [](std::size_t& h, std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    std::size_t h = static_cast<std::size_t>(key.device_id);
    mix(h, static_cast<std::size_t>(key.m));
    mix(h, static_cast<std::size_t>(key.n));
    mix(h, static_cast<std::size_t>(key.k));
    mix(h, static_cast<std::size_t>(key.out_dtype_code));
    mix(h, static_cast<std::size_t>(key.has_bias));
    mix(h, static_cast<std::size_t>(key.workspace_size));
    return h;
  }
};

struct CachedFp4GemmPlan {
  cublasLtMatmulDesc_t operationDesc = nullptr;
  cublasLtMatrixLayout_t Adesc = nullptr;
  cublasLtMatrixLayout_t Bdesc = nullptr;
  cublasLtMatrixLayout_t Cdesc = nullptr;
  cublasLtMatrixLayout_t Ddesc = nullptr;
  cublasLtMatmulAlgo_t algo = {};
  size_t workspace_size = 0;
};

void destroy_fp4_gemm_plan(CublasLtRuntime& runtime, CachedFp4GemmPlan& plan) {
  if (plan.Ddesc) runtime.cublasLtMatrixLayoutDestroy(plan.Ddesc);
  if (plan.Cdesc) runtime.cublasLtMatrixLayoutDestroy(plan.Cdesc);
  if (plan.Bdesc) runtime.cublasLtMatrixLayoutDestroy(plan.Bdesc);
  if (plan.Adesc) runtime.cublasLtMatrixLayoutDestroy(plan.Adesc);
  if (plan.operationDesc) runtime.cublasLtMatmulDescDestroy(plan.operationDesc);
  plan.Ddesc = nullptr;
  plan.Cdesc = nullptr;
  plan.Bdesc = nullptr;
  plan.Adesc = nullptr;
  plan.operationDesc = nullptr;
}

thread_local std::unordered_map<Fp4GemmKey, CachedFp4GemmPlan, Fp4GemmKeyHash> cached_fp4_plans;

CachedFp4GemmPlan& get_fp4_gemm_plan(
    cublasLtHandle_t ltHandle,
    int device_id,
    int m,
    int n,
    int k,
    int D_dtype_code,
    bool has_bias,
    int64_t workspace_size,
    const void* A_decode_scale_ptr,
    const void* B_decode_scale_ptr,
    const void* bias_ptr) {

  auto& runtime = CublasLtRuntime::instance();
  const int64_t ws_bytes = workspace_size > 0 ? workspace_size : 0;
  const Fp4GemmKey key{device_id, m, n, k, D_dtype_code, has_bias, ws_bytes};
  auto found = cached_fp4_plans.find(key);
  if (found != cached_fp4_plans.end()) {
    return found->second;
  }

#if CUDA_VERSION < 12090
  (void)ltHandle;
  (void)A_decode_scale_ptr;
  (void)B_decode_scale_ptr;
  (void)bias_ptr;
  throw std::runtime_error("NVFP4 cuBLAS GEMM requires CUDA 12.9 or later.");
#else
  CachedFp4GemmPlan plan;
  plan.workspace_size = static_cast<size_t>(ws_bytes);
  cublasLtMatmulPreference_t preference = nullptr;

  try {
    CUBLAS_CHECK(runtime.cublasLtMatmulDescCreate(&plan.operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // Setup scaling for A and B (note: in cuBLAS terms, tensor name A and B are swapped).
    cublasLtMatmulMatrixScale_t A_scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulMatrixScale_t B_scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &A_scale_mode, sizeof(A_scale_mode)));
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &B_scale_mode, sizeof(B_scale_mode)));

    // TN layout: transa = true, transb = false.
    const cublasOperation_t transa_type = CUBLAS_OP_T;
    const cublasOperation_t transb_type = CUBLAS_OP_N;
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa_type, sizeof(transa_type)));
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb_type, sizeof(transb_type)));

    // Set initial scale pointers before heuristic selection so alignment can be validated.
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
        &A_decode_scale_ptr,
        sizeof(A_decode_scale_ptr)));
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
        &B_decode_scale_ptr,
        sizeof(B_decode_scale_ptr)));

    // Keep alpha/beta computation dtype as FP32.
    cublasDataType_t scale_type = CUDA_R_32F;
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scale_type, sizeof(scale_type)));

    // Pointer mode: alpha and beta are device pointers.
    cublasLtPointerMode_t pointer_mode = CUBLASLT_POINTER_MODE_DEVICE;
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode, sizeof(pointer_mode)));

    // Setup epilogue attributes.
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    if (has_bias) {
      epilogue = CUBLASLT_EPILOGUE_BIAS;
      CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
          plan.operationDesc,
          CUBLASLT_MATMUL_DESC_BIAS_POINTER,
          &bias_ptr,
          sizeof(bias_ptr)));
    }
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));

    // E2M1 FP4 format
    const cudaDataType_t Atype = CUDA_R_4F_E2M1;
    const cudaDataType_t Btype = CUDA_R_4F_E2M1;
    const cudaDataType_t Dtype = comfy::dtype_code_to_cuda_type(D_dtype_code);

    const int lda = k, ldb = k, ldc = m, ldd = m;
    CUBLAS_CHECK(runtime.cublasLtMatrixLayoutCreate(&plan.Adesc, Atype, k, m, lda));
    CUBLAS_CHECK(runtime.cublasLtMatrixLayoutCreate(&plan.Bdesc, Btype, k, n, ldb));
    CUBLAS_CHECK(runtime.cublasLtMatrixLayoutCreate(&plan.Cdesc, Dtype, m, n, ldc));
    CUBLAS_CHECK(runtime.cublasLtMatrixLayoutCreate(&plan.Ddesc, Dtype, m, n, ldd));

    CUBLAS_CHECK(runtime.cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(runtime.cublasLtMatmulPreferenceSetAttribute(
        preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &plan.workspace_size,
        sizeof(plan.workspace_size)));

    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    const auto status = runtime.cublasLtMatmulAlgoGetHeuristic(
        ltHandle,
        plan.operationDesc,
        plan.Adesc,
        plan.Bdesc,
        plan.Cdesc,
        plan.Ddesc,
        preference,
        1,
        &heuristicResult,
        &returnedResults);

    CUBLAS_CHECK(runtime.cublasLtMatmulPreferenceDestroy(preference));
    preference = nullptr;

    if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
      throw std::runtime_error("Unable to find suitable cuBLAS GEMM algorithm");
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error(std::string("cuBLAS error: ") + std::to_string(status));
    }
    if (returnedResults == 0) {
      throw std::runtime_error("Unable to find any suitable algorithms");
    }

    plan.algo = heuristicResult.algo;
    auto inserted = cached_fp4_plans.emplace(key, plan);
    return inserted.first->second;
  } catch (...) {
    if (preference) runtime.cublasLtMatmulPreferenceDestroy(preference);
    destroy_fp4_gemm_plan(runtime, plan);
    throw;
  }
#endif
}

void cublas_gemm_blockwise_fp4_impl(
    const void* A_ptr,
    const void* A_decode_scale_ptr,
    const void* B_ptr,
    const void* B_decode_scale_ptr,
    void* D_ptr,
    const void* bias_ptr,
    int64_t A_rows,
    int64_t A_cols,
    int64_t B_rows,
    int64_t B_cols,
    int64_t D_rows,
    int64_t D_cols,
    int64_t bias_size,
    int D_dtype_code,
    bool transa,
    bool transb,
    bool grad,
    void* workspace_ptr,
    int64_t workspace_size,
    bool accumulate,
    int math_sm_count,
    const float* alpha_ptr,  // Host or device pointer depending on pointer mode
    cudaStream_t stream) {
  (void)grad;
  (void)math_sm_count;

  // Get the runtime instance for all cuBLAS calls
  auto& runtime = CublasLtRuntime::instance();
  if (!runtime.is_available()) {
    throw std::runtime_error("cuBLASLt not available: " + runtime.error_message());
  }

  // Sanity checks
  // only TN layout is supported
  if (!(transa == true && transb == false)) {
    throw std::runtime_error("Only transa == true, transb == false is supported");
  }
  
  if (A_rows == 0 || A_cols == 0 || B_rows == 0 || B_cols == 0) {
    throw std::runtime_error("Tensor dimensions must be non-zero");
  }

  // m, k, n here are for cuBLAS column major layout
  // this is different with the M N K notation in torch, which is row major layout
  const int m = static_cast<int>(transa ? A_rows : A_cols);
  // Two fp4 values are packed into one fp8 value, so k is doubled
  const int k = static_cast<int>((transa ? A_cols : A_rows) * 2);
  const int n = static_cast<int>(transb ? B_cols : B_rows);

  // Handle case where inputs are empty.
  if (m == 0 || n == 0 || k == 0) {
    // For wgrad [n, m] @ [m, k] = [n, k] with m = 0, we need to set D to 0.
    if (D_rows * D_cols != 0 && !accumulate) {
      cudaMemsetAsync(D_ptr, 0, D_rows * D_cols * sizeof(float), stream);
    }
    return;
  }
  
  // Verify dimensions match
  if (D_rows != B_rows || D_cols != A_rows) {
    throw std::runtime_error("D shape mismatch");
  }

  const bool has_bias = (bias_ptr != nullptr && bias_size != 0);
  if (has_bias && bias_size != m) {
    throw std::runtime_error("bias must have size matching m dimension");
  }

  int device_id = 0;
  if (cudaGetDevice(&device_id) != cudaSuccess) {
    throw std::runtime_error("Failed to query current CUDA device");
  }

  cublasLtHandle_t ltHandle = get_cublas_lt_handle(device_id);
  CachedFp4GemmPlan& plan = get_fp4_gemm_plan(
      ltHandle,
      device_id,
      m,
      n,
      k,
      D_dtype_code,
      has_bias,
      workspace_size,
      A_decode_scale_ptr,
      B_decode_scale_ptr,
      bias_ptr);

  // Update per-call device pointers on the cached operation descriptor.
  CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
      plan.operationDesc,
      CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
      &A_decode_scale_ptr,
      sizeof(A_decode_scale_ptr)));
  CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
      plan.operationDesc,
      CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
      &B_decode_scale_ptr,
      sizeof(B_decode_scale_ptr)));
  if (has_bias) {
    CUBLAS_CHECK(runtime.cublasLtMatmulDescSetAttribute(
        plan.operationDesc,
        CUBLASLT_MATMUL_DESC_BIAS_POINTER,
        &bias_ptr,
        sizeof(bias_ptr)));
  }

  float* beta_ptr = accumulate ? GetScalarOne() : GetScalarZero();

  CUBLAS_CHECK(runtime.cublasLtMatmul(
      ltHandle,
      plan.operationDesc,
      alpha_ptr,
      A_ptr,
      plan.Adesc,
      B_ptr,
      plan.Bdesc,
      beta_ptr,
      D_ptr,
      plan.Cdesc,
      D_ptr,
      plan.Ddesc,
      &plan.algo,
      workspace_ptr,
      plan.workspace_size,
      stream));

  // ltHandle and plan are cached and reused, so no destruction is needed here.
}

} // anonymous namespace

} // namespace comfy

// C interface for DLPack bindings
extern "C" {

void launch_cublas_gemm_blockwise_fp4_kernel(
    const void* B_ptr,
    const void* B_decode_scale_ptr,
    const void* A_ptr,
    const void* A_decode_scale_ptr,
    void* D_ptr,
    const void* bias_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    const float* alpha_device_ptr,
    int out_dtype_code,  // 0=float32, 1=float16, 2=bfloat16
    void* workspace_ptr,
    bool accumulate,
    cudaStream_t stream) {
  
  // Note: cuBLAS uses column-major layout, but PyTorch uses row-major
  // So we swap A and B to match cuBLAS conventions
  // M, N, K are in row-major notation: (M, K) @ (K, N) = (M, N)
  // In cuBLAS column-major: B^T @ A^T = D^T
  
  comfy::cublas_gemm_blockwise_fp4_impl(
      B_ptr,                // weight data (was A_ptr=activation)
      B_decode_scale_ptr,   // weight scale
      A_ptr,                // activation data (was B_ptr=weight)
      A_decode_scale_ptr,   // activation scale
      D_ptr,
      bias_ptr,
      N,  // A_rows (weight rows in column-major)
      K / 2,  // A_cols (K is doubled for FP4 packing)
      M,  // B_rows (input rows in column-major)
      K / 2,  // B_cols
      M,  // D_rows (output rows)
      N,  // D_cols (output cols)
      bias_ptr ? N : 0,  // bias_size
      out_dtype_code,
      true,   // transa (transpose A)
      false,  // transb (don't transpose B)
      false,  // grad
      workspace_ptr,
      workspace_ptr ? 32 * 1024 * 1024 : 0,  // workspace_size (32MB default)
      accumulate,
      0,  // math_sm_count
      alpha_device_ptr,
      stream);
}

} // extern "C"
