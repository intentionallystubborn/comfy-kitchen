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
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include "utils.cuh"
#include <cfloat>
#include <stdexcept>

namespace comfy {
namespace {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000)
__device__ __forceinline__ float e2m1_to_float_fast(uint32_t nib) {
  const uint32_t sign = (nib & 8u) << 28;
  const uint32_t mag = nib & 7u;
  const uint32_t exp_mant =
      (mag == 0u) ? 0u : ((mag == 1u) ? 0x3f000000u : (0x3f000000u + (mag << 22)));
  return __uint_as_float(sign | exp_mant);
}

__device__ __forceinline__ uint32_t float_to_e2m1_rn(float x) {
  const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
  const float ax = fabsf(x);
  const uint32_t mag = (ax > 0.25f) + (ax >= 0.75f) + (ax > 1.25f) +
                       (ax >= 1.75f) + (ax > 2.5f) + (ax >= 3.5f) + (ax > 5.0f);
  return sign | mag;
}
#endif

template <bool HiFirst>
__device__ __forceinline__ __nv_fp4x2_storage_t float2_to_fp4x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  return __nv_cvt_float2_to_fp4x2(HiFirst ? make_float2(b, a) : make_float2(a, b),
                                  __NV_E2M1, cudaRoundNearest);
#else
  const uint32_t qa = float_to_e2m1_rn(a);
  const uint32_t qb = float_to_e2m1_rn(b);
  return static_cast<__nv_fp4x2_storage_t>(HiFirst ? ((qa << 4) | qb) : ((qb << 4) | qa));
#endif
}

// Identical group ownership and arithmetic on every GPU.
template <typename Input, int V, bool Masked, bool HiFirst>
__global__ void
quantize_nvfp4_kernel(const Input* __restrict__ input,
                      const float* __restrict__ global_scale,
                      uint8_t* __restrict__ output,
                      __nv_fp8_e4m3* __restrict__ scales,
                      uint64_t reciprocal,
                      uint64_t runtime_columns, uint64_t original_rows,
                      uint64_t original_columns) {
  constexpr int threads_per_group = 16 / V;
  const uint64_t columns = runtime_columns;
  const uint64_t chunk = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  {
    const uint64_t group = chunk / threads_per_group;
    const uint64_t indexed_row =
        Masked ? quantization::row_index(chunk * V, columns, reciprocal) : 0;
    const uint64_t indexed_col = Masked ? chunk * V - indexed_row * columns : 0;
    const auto values = quantization::load_group<Input, V, Masked>(
        input, chunk, columns, original_rows, original_columns, indexed_row,
        indexed_col);
    float maximum = quantization::group_absmax(values);
    if constexpr (threads_per_group > 1) {
#pragma unroll
      for (int offset = threads_per_group / 2; offset; offset /= 2)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset,
                                                  threads_per_group));
      maximum = __shfl_sync(0xffffffff, maximum, 0, threads_per_group);
    }
    const float tensor_scale = __ldg(global_scale);
    const __nv_fp8_e4m3 scale(
        fminf(__fdividef(maximum * (1.0f / 6.0f), tensor_scale), 448.0f));
    const float encode =
        fminf(__fdividef(1.0f, float(scale) * tensor_scale), FLT_MAX);
    if (threadIdx.x % threads_per_group == 0) {
      uint64_t row, col;
      if constexpr (Masked) {
        row = indexed_row;
        col = indexed_col / 16;
      } else {
        row = quantization::row_index(group, columns / 16, reciprocal, &col);
      }
      scales[scale_factor_swizzled_offset(row, col, columns / 16)] = scale;
    }
    union {
      uint64_t word;
      uint16_t short_word;
      __nv_fp4x2_storage_t pairs[V / 2];
    } packed;
#pragma unroll
    for (int i = 0; i < V / 2; ++i) {
      const float a = float(values.values[2 * i]) * encode;
      const float b = float(values.values[2 * i + 1]) * encode;
      packed.pairs[i] = float2_to_fp4x2<HiFirst>(a, b);
    }
    if constexpr (V == 16)
      reinterpret_cast<uint64_t *>(output)[chunk] = packed.word;
    else
      reinterpret_cast<uint16_t *>(output)[chunk] = packed.short_word;
  }
}

// One thread decodes one full 16-element NVFP4 block (one scale read, 8-byte load, 16-byte stores).
constexpr unsigned int kValsPerThread = 16;
template <
    typename IType = __nv_fp4x2_e2m1,
    typename OType,
    typename ScaleType = __nv_fp8_e4m3,
    bool HiFirst = true,
    bool AlignedInput = true,
    bool AlignedOutput = true>
__global__ void dequantize_nvfp4_kernel(
    const IType* __restrict__ const input,
    const float* __restrict__ global_scale,
    const ScaleType* __restrict__ const block_scales,
    OType* __restrict__ const output,
    const uint64_t reciprocal,
    const size_t num_cols,
    const size_t num_rows) {

    const uint64_t block_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t num_blocks_per_row = num_cols / 16;
    uint64_t col_idx = 0;
    const uint64_t row_idx =
        quantization::row_index(block_idx, num_blocks_per_row, reciprocal, &col_idx);

    const size_t scale_offset = scale_factor_swizzled_offset(
        row_idx, col_idx, static_cast<uint32_t>(num_blocks_per_row));
    const float decode_scale = static_cast<float>(block_scales[scale_offset]) * __ldg(global_scale);

    union {
        uint64_t u64;
        __nv_fp4x2_storage_t fp4x2[8];
    } packed;
    const auto* in_bytes = reinterpret_cast<const __nv_fp4x2_storage_t*>(input) + block_idx * 8;
    if constexpr (AlignedInput) {
        packed.u64 = *reinterpret_cast<const uint64_t*>(in_bytes);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            packed.fp4x2[i] = in_bytes[i];
        }
    }

    union {
        float4 vec[sizeof(OType) == 2 ? 2 : 4];
        OType vals[16];
    } out_buf;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(packed.fp4x2[i], __NV_E2M1);
        float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&raw));
        if constexpr (HiFirst) {
            out_buf.vals[2 * i] = static_cast<OType>(f2.y * decode_scale);
            out_buf.vals[2 * i + 1] = static_cast<OType>(f2.x * decode_scale);
        } else {
            out_buf.vals[2 * i] = static_cast<OType>(f2.x * decode_scale);
            out_buf.vals[2 * i + 1] = static_cast<OType>(f2.y * decode_scale);
        }
#else
        const uint32_t byte = static_cast<uint8_t>(packed.fp4x2[i]);
        const float lo = e2m1_to_float_fast(byte & 0x0Fu);
        const float hi = e2m1_to_float_fast(byte >> 4);
        if constexpr (HiFirst) {
            out_buf.vals[2 * i] = static_cast<OType>(hi * decode_scale);
            out_buf.vals[2 * i + 1] = static_cast<OType>(lo * decode_scale);
        } else {
            out_buf.vals[2 * i] = static_cast<OType>(lo * decode_scale);
            out_buf.vals[2 * i + 1] = static_cast<OType>(hi * decode_scale);
        }
#endif
    }

    OType* out_ptr = output + block_idx * 16;
    if constexpr (AlignedOutput) {
        constexpr int n_vec = sizeof(OType) == 2 ? 2 : 4;
#pragma unroll
        for (int i = 0; i < n_vec; ++i) {
            reinterpret_cast<float4*>(out_ptr)[i] = out_buf.vec[i];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_ptr[i] = out_buf.vals[i];
        }
    }
}

template <typename Input, int V>
void launch_nvfp4_quantization(const void *input, const void *global_scale,
                               void *output, void *scales, int64_t rows,
                               int64_t columns, int64_t original_rows,
                               int64_t original_columns, bool hi_first,
                               int threads, cudaStream_t stream) {
  const int64_t groups = rows * columns / 16;
  const int64_t chunks = groups * (16 / V);
  threads = quantization::block_size(chunks, threads);
  const int blocks = static_cast<int>(chunks / threads);
  const bool masked = rows != original_rows || columns != original_columns ||
                      !optimized::aligned_to(input, 16);
  const uint64_t reciprocal =
      masked ? (~uint64_t(0) / columns) : (~uint64_t(0) / (columns / 16));
#define LAUNCH(MASKED, HI_FIRST)                                               \
  quantize_nvfp4_kernel<Input, V, MASKED, HI_FIRST>                         \
      <<<blocks, threads, 0, stream>>>(                                        \
          static_cast<const Input *>(input),                                   \
          static_cast<const float *>(global_scale),                            \
          static_cast<uint8_t *>(output),                                      \
          static_cast<__nv_fp8_e4m3 *>(scales), reciprocal, columns,            \
          original_rows, original_columns)
  if (masked) {
    if (hi_first) {
      LAUNCH(true, true);
    } else {
      LAUNCH(true, false);
    }
  } else {
    if (hi_first) {
      LAUNCH(false, true);
    } else {
      LAUNCH(false, false);
    }
  }
#undef LAUNCH
}

template <typename Input>
void dispatch_nvfp4_quantization(const void *input, const void *global_scale,
                                 void *output, void *scales, int64_t rows,
                                 int64_t columns, int64_t original_rows,
                                 int64_t original_columns, bool hi_first,
                                 int threads, cudaStream_t stream) {
#define RUN(V)                                                                 \
  launch_nvfp4_quantization<Input, V>(                                  \
      input, global_scale, output, scales, rows, columns, original_rows,       \
      original_columns, hi_first, threads, stream)
  if (rows * columns < 4194304) {
    RUN(4);
  } else {
    RUN(16);
  }
#undef RUN
}

template <typename Output>
void dispatch_nvfp4_dequantization(const void *input, const void *global_scale,
                                   const void *scales, void *output,
                                   int64_t rows, int64_t columns, bool hi_first,
                                   int threads, cudaStream_t stream) {
  const int64_t chunks = rows * columns / kValsPerThread;
  threads = quantization::block_size(chunks, threads);
  const int blocks = static_cast<int>(chunks / threads);
  const uint64_t reciprocal = ~uint64_t(0) / (columns / 16);
  const bool aligned_in = optimized::aligned_to(input, alignof(uint64_t));
  const bool aligned_out = optimized::aligned_to(output, alignof(float4));
#define LAUNCH(HI_FIRST, ALIGNED_IN, ALIGNED_OUT)                              \
  dequantize_nvfp4_kernel<__nv_fp4x2_e2m1, Output, __nv_fp8_e4m3, HI_FIRST,    \
                          ALIGNED_IN, ALIGNED_OUT><<<blocks, threads, 0, stream>>>( \
      static_cast<const __nv_fp4x2_e2m1 *>(input),                             \
      static_cast<const float *>(global_scale),                                \
      static_cast<const __nv_fp8_e4m3 *>(scales),                              \
      static_cast<Output *>(output), reciprocal, columns, rows)
  if (aligned_in && aligned_out) {
    if (hi_first) {
      LAUNCH(true, true, true);
    } else {
      LAUNCH(false, true, true);
    }
  } else if (aligned_in) {
    if (hi_first) {
      LAUNCH(true, true, false);
    } else {
      LAUNCH(false, true, false);
    }
  } else if (aligned_out) {
    if (hi_first) {
      LAUNCH(true, false, true);
    } else {
      LAUNCH(false, false, true);
    }
  } else {
    if (hi_first) {
      LAUNCH(true, false, false);
    } else {
      LAUNCH(false, false, false);
    }
  }
#undef LAUNCH
}
} // namespace
} // namespace comfy

extern "C" {
void launch_quantize_nvfp4_kernel(const void *input, const void *global_scale,
                                  void *output, void *scales, int64_t rows,
                                  int64_t columns, int64_t original_rows,
                                  int64_t original_columns, float epsilon,
                                  int dtype, bool hi_first,
                                  cudaStream_t stream) {
  if (!rows || !columns)
    return;
  if (rows % 16 || columns % 16)
    throw std::runtime_error("num_rows and num_cols must be divisible by 16 "
                             "for FP4 block quantization");
  // Tensor-size tuning is identical on every GPU.
  const int threads = 128;
  DISPATCH_HALF_DTYPE(dtype, Input, [&] {
    comfy::dispatch_nvfp4_quantization<Input>(
        input, global_scale, output, scales, rows, columns, original_rows,
        original_columns, hi_first, threads, stream);
  });
  CUDA_CHECK(cudaGetLastError());
}

void launch_dequantize_nvfp4_kernel(const void *input, const void *global_scale,
                                    const void *scales, void *output,
                                    int64_t rows, int64_t columns, int dtype,
                                    bool hi_first, cudaStream_t stream) {
  if (!rows || !columns)
    return;
  if (rows % 16 || columns % 16)
    throw std::runtime_error("num_rows and num_cols must be divisible by 16 "
                             "for FP4 block dequantization");
  DISPATCH_FP_DTYPE(dtype, Output, [&] {
    comfy::dispatch_nvfp4_dequantization<Output>(input, global_scale, scales,
                                                 output, rows, columns,
                                                 hi_first, 128, stream);
  });
  CUDA_CHECK(cudaGetLastError());
}
} // extern "C"
