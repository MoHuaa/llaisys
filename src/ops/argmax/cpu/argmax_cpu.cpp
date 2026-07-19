#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void argmax_(
    int64_t *max_idx,
    T *max_val,
    const T *vals,
    size_t numel) {

    size_t best_idx = 0;

    for (size_t i = 1; i < numel; ++i) {
        bool is_greater;

        if constexpr (
            std::is_same_v<T, llaisys::bf16_t>
            || std::is_same_v<T, llaisys::fp16_t>) {

            const float current = llaisys::utils::cast<float>(vals[i]);

            const float best = llaisys::utils::cast<float>(vals[best_idx]);

            is_greater = current > best;
        } else {
            is_greater = vals[i] > vals[best_idx];
        }

        if (is_greater) {
            best_idx = i;
        }
    }

    max_idx[0] = static_cast<int64_t>(best_idx);
    max_val[0] = vals[best_idx];
}

namespace llaisys::ops::cpu {

void argmax(
    int64_t *max_idx,
    std::byte *max_val,
    const std::byte *vals,
    llaisysDataType_t type,
    size_t numel) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return argmax_(
            max_idx,
            reinterpret_cast<float *>(max_val),
            reinterpret_cast<const float *>(vals),
            numel);

    case LLAISYS_DTYPE_F16:
        return argmax_(
            max_idx,
            reinterpret_cast<llaisys::fp16_t *>(max_val),
            reinterpret_cast<const llaisys::fp16_t *>(vals),
            numel);

    case LLAISYS_DTYPE_BF16:
        return argmax_(
            max_idx,
            reinterpret_cast<llaisys::bf16_t *>(max_val),
            reinterpret_cast<const llaisys::bf16_t *>(vals),
            numel);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu