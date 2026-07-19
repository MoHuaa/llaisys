#include "linear_cpu.hpp"

#include "../../../utils.hpp"

#include <type_traits>

namespace {

template <typename T>
float to_float(T value) {
    if constexpr (std::is_same_v<T, llaisys::bf16_t> || std::is_same_v<T, llaisys::fp16_t>) {
        return llaisys::utils::cast<float>(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
T from_float(float value) {
    if constexpr (std::is_same_v<T, llaisys::bf16_t> || std::is_same_v<T, llaisys::fp16_t>) {
        return llaisys::utils::cast<T>(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
void linear_(
    T *out,
    const T *input,
    const T *weight,
    const T *bias,
    size_t M,
    size_t N,
    size_t K) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = bias == nullptr ? 0.0f : to_float(bias[j]);
            for (size_t k = 0; k < K; ++k) {
                sum += to_float(input[i * K + k]) * to_float(weight[j * K + k]);
            }
            out[i * N + j] = from_float<T>(sum);
        }
    }
}

} // namespace

namespace llaisys::ops::cpu {

void linear(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t type,
    size_t M,
    size_t N,
    size_t K) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return linear_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(input),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            M,
            N,
            K);
    case LLAISYS_DTYPE_F16:
        return linear_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(input),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias),
            M,
            N,
            K);
    case LLAISYS_DTYPE_BF16:
        return linear_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(input),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias),
            M,
            N,
            K);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
