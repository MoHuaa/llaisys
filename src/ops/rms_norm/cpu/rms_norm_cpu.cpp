#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rms_norm_(
    T *out,
    const T *input,
    const T *weight,
    size_t M,
    size_t D,
    float eps) {

    for (size_t i = 0; i < M; ++i) {
        float sum_square = 0.0f;

        for (size_t j = 0; j < D; ++j) {
            const float value = llaisys::utils::cast<float>(input[i * D + j]);
            sum_square += value * value;
        }

        const float inv_rms = 1.0f / std::sqrt(sum_square / static_cast<float>(D) + eps);

        for (size_t j = 0; j < D; ++j) {
            const float value = llaisys::utils::cast<float>(input[i * D + j]);
            const float scale = llaisys::utils::cast<float>(weight[j]);
            out[i * D + j] = llaisys::utils::cast<T>(value * inv_rms * scale);
        }
    }
}

namespace llaisys::ops::cpu {

void rms_norm(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    llaisysDataType_t type,
    size_t M,
    size_t D,
    float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(input),
            reinterpret_cast<const float *>(weight),
            M,
            D,
            eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(input),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            M,
            D,
            eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(input),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            M,
            D,
            eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
