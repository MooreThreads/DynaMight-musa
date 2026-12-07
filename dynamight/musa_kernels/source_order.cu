#include <musa_runtime.h>
#include <stdint.h>

// Offsets and the stable argsort order describe each bin in original source order.
__global__ void source_offsets(const int64_t* keys, int64_t* offsets,
                               int64_t bins, int64_t count) {
    const int64_t bin = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bin > bins) return;
    int64_t low = 0, high = count;
    while (low < high) {
        const int64_t mid = low + (high - low) / 2;
        if (keys[mid] < bin) low = mid + 1;
        else high = mid;
    }
    offsets[bin] = low;
}

__global__ void scatter_bins(const float* base, const float* source,
                            const int64_t* order, const int64_t* offsets,
                            float* output, int64_t elements) {
    const int64_t bin = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bin >= elements) return;
    float value = base[bin];
    for (int64_t j = offsets[bin]; j < offsets[bin + 1]; ++j)
        value += source[order[j]];
    output[bin] = value;
}

__global__ void gather_bins(const float* gradient, const int64_t* order,
                           const int64_t* offsets, float* output,
                           int64_t batch, int64_t points, int64_t channels,
                           int64_t edges) {
    const int64_t element = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (element >= batch * points * channels) return;
    const int64_t channel = element % channels;
    const int64_t point = (element / channels) % points;
    const int64_t row = element / (channels * points);
    float value = 0.0f;
    for (int64_t j = offsets[point]; j < offsets[point + 1]; ++j)
        value += gradient[(row * edges + order[j]) * channels + channel];
    output[element] = value;
}

extern "C" int g170_abi_version() { return 1; }

extern "C" int g170_offsets(const int64_t* keys, int64_t* offsets,
                            int64_t bins, int64_t count, void* stream) {
    source_offsets<<<(bins + 1 + 255) / 256, 256, 0, (musaStream_t)stream>>>(
        keys, offsets, bins, count);
    return (int)musaGetLastError();
}

extern "C" int g170_scatter(const float* base, const float* source,
                           const int64_t* order, const int64_t* offsets,
                           float* output, int64_t elements, void* stream) {
    if (elements)
        scatter_bins<<<(elements + 255) / 256, 256, 0, (musaStream_t)stream>>>(
            base, source, order, offsets, output, elements);
    return (int)musaGetLastError();
}

extern "C" int g170_gather_backward(const float* gradient, const int64_t* order,
                                   const int64_t* offsets, float* output,
                                   int64_t batch, int64_t points,
                                   int64_t channels, int64_t edges, void* stream) {
    const int64_t elements = batch * points * channels;
    if (elements)
        gather_bins<<<(elements + 255) / 256, 256, 0, (musaStream_t)stream>>>(
            gradient, order, offsets, output, batch, points, channels, edges);
    return (int)musaGetLastError();
}
