#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rms_norm_cpu.hpp"

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_ARGUMENT(out != nullptr && in != nullptr && weight != nullptr, "RMSNorm: tensors must not be null");
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    CHECK_ARGUMENT(out->ndim() == 2, "RMSNorm: out must be 2D");
    CHECK_ARGUMENT(in->ndim() == 2, "RMSNorm: input must be 2D");
    CHECK_ARGUMENT(weight->ndim() == 1, "RMSNorm: weight must be 1D");
    CHECK_SAME_SHAPE(out->shape(), in->shape());

    const size_t M = in->shape()[0];
    const size_t D = in->shape()[1];
    CHECK_ARGUMENT(D > 0, "RMSNorm: normalized dimension must not be empty");
    CHECK_ARGUMENT(weight->shape()[0] == D, "RMSNorm: weight length must match input width");
    CHECK_ARGUMENT(eps >= 0.0f, "RMSNorm: eps must not be negative");

    ASSERT(
        out->isContiguous() && in->isContiguous() && weight->isContiguous(),
        "RMSNorm: all tensors must be contiguous");

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rms_norm(
            out->data(),
            in->data(),
            weight->data(),
            out->dtype(),
            M,
            D,
            eps);
    }

    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
