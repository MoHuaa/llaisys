#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_ARGUMENT(out != nullptr && in != nullptr && weight != nullptr, "Linear: required tensors must not be null");
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());

    CHECK_ARGUMENT(out->ndim() == 2, "Linear: out must be 2D");
    CHECK_ARGUMENT(in->ndim() == 2, "Linear: input must be 2D");
    CHECK_ARGUMENT(weight->ndim() == 2, "Linear: weight must be 2D");

    const size_t M = in->shape()[0];
    const size_t K = in->shape()[1];
    const size_t N = weight->shape()[0];

    CHECK_ARGUMENT(weight->shape()[1] == K, "Linear: input width must match weight width");
    CHECK_ARGUMENT(out->shape()[0] == M && out->shape()[1] == N, "Linear: output shape must be [M, N]");

    ASSERT(
        out->isContiguous() && in->isContiguous() && weight->isContiguous(),
        "Linear: out, input, and weight must be contiguous");

    if (bias != nullptr) {
        CHECK_SAME_DEVICE(out, bias);
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
        CHECK_ARGUMENT(bias->ndim() == 1, "Linear: bias must be 1D");
        CHECK_ARGUMENT(bias->shape()[0] == N, "Linear: bias length must match output width");
        ASSERT(bias->isContiguous(), "Linear: bias must be contiguous");
    }

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(
            out->data(),
            in->data(),
            weight->data(),
            bias == nullptr ? nullptr : bias->data(),
            out->dtype(),
            M,
            N,
            K);
    }

    EXCEPTION_UNSUPPORTED_DEVICE;
}
} // namespace llaisys::ops
