#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_ARGUMENT(out != nullptr && in != nullptr && pos_ids != nullptr, "RoPE: tensors must not be null");
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());

    CHECK_ARGUMENT(out->ndim() == 3, "RoPE: out must be 3D");
    CHECK_ARGUMENT(in->ndim() == 3, "RoPE: input must be 3D");
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_ARGUMENT(pos_ids->ndim() == 1, "RoPE: position IDs must be 1D");
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "RoPE: position IDs must have I64 dtype");

    const size_t seq_len = in->shape()[0];
    const size_t n_heads = in->shape()[1];
    const size_t head_dim = in->shape()[2];

    CHECK_ARGUMENT(pos_ids->shape()[0] == seq_len, "RoPE: position ID count must match sequence length");
    CHECK_ARGUMENT(head_dim > 0 && head_dim % 2 == 0, "RoPE: head dimension must be positive and even");
    CHECK_ARGUMENT(theta > 0.0f, "RoPE: theta must be positive");

    ASSERT(
        out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
        "RoPE: all tensors must be contiguous");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(
            out->data(),
            in->data(),
            reinterpret_cast<const int64_t *>(pos_ids->data()),
            out->dtype(),
            seq_len,
            n_heads,
            head_dim,
            theta);
    }

    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
