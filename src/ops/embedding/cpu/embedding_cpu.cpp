#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void embedding_(
    T *out,
    const int64_t *index,
    const T *weight,
    size_t index_size,
    size_t num_embeddings,
    size_t hidden_size) {

    for (size_t i = 0; i < index_size; ++i) {
        const int64_t row = index[i];

        CHECK_ARGUMENT(
            row >= 0
                && static_cast<size_t>(row) < num_embeddings,
            "Embedding: index is out of range");

        for (size_t j = 0; j < hidden_size; ++j) {
            out[i * hidden_size + j]
                = weight[static_cast<size_t>(row) * hidden_size + j];
        }
    }
}

namespace llaisys::ops::cpu {

void embedding(
    std::byte *out,
    const int64_t *index,
    const std::byte *weight,
    llaisysDataType_t type,
    size_t index_size,
    size_t num_embeddings,
    size_t hidden_size) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return embedding_(
            reinterpret_cast<float *>(out),
            index,
            reinterpret_cast<const float *>(weight),
            index_size,
            num_embeddings,
            hidden_size);

    case LLAISYS_DTYPE_F16:
        return embedding_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            index,
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            index_size,
            num_embeddings,
            hidden_size);

    case LLAISYS_DTYPE_BF16:
        return embedding_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            index,
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            index_size,
            num_embeddings,
            hidden_size);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu