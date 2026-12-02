// Banded, length-normalised DTW with a valid-coordinate frame cost (research variant of the pilot kernel).
// Same banded, length-normalised recurrence. The only change is the frame cost:
// each block is averaged over the coordinates valid on BOTH sides and rescaled
// to the block's full size, so a missing joint costs what the present joints
// cost. A block with nothing jointly valid costs a fixed neutral value.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void dtw_valid(
    const float* query, const std::uint8_t* query_mask, int query_length,
    const float* templates, const std::uint8_t* template_masks,
    const std::int64_t* offsets, int template_count, int dimensions,
    const std::int32_t* block_ends, int block_count, const double* block_neutral,
    double band_fraction, double* output) {
    const double infinity = std::numeric_limits<double>::infinity();
    for (int candidate = 0; candidate < template_count; ++candidate) {
        const int length = static_cast<int>(offsets[candidate + 1] - offsets[candidate]);
        const std::int64_t base = offsets[candidate] * dimensions;
        const int band = std::max({2, static_cast<int>(band_fraction * std::max(query_length, length)),
                                   static_cast<int>(std::ceil(static_cast<double>(length) / query_length))});
        std::vector<double> previous(length + 1, infinity);
        std::vector<double> current(length + 1, infinity);
        previous[0] = 0.0;
        for (int i = 1; i <= query_length; ++i) {
            std::fill(current.begin(), current.end(), infinity);
            const double center = static_cast<double>(i) * length / query_length;
            const int lower = std::max(0, static_cast<int>(center - band) - 1);
            const int upper = std::min(length, static_cast<int>(center + band) + 1);
            const std::int64_t query_base = static_cast<std::int64_t>(i - 1) * dimensions;
            for (int j = lower; j < upper; ++j) {
                double cost = 0.0;
                const std::int64_t template_base = base + static_cast<std::int64_t>(j) * dimensions;
                int start = 0;
                for (int block = 0; block < block_count; ++block) {
                    double sum = 0.0;
                    int valid = 0;
                    for (int coordinate = start; coordinate < block_ends[block]; ++coordinate) {
                        if (query_mask[query_base + coordinate] && template_masks[template_base + coordinate]) {
                            const double delta = static_cast<double>(query[query_base + coordinate])
                                - static_cast<double>(templates[template_base + coordinate]);
                            sum += delta * delta;
                            ++valid;
                        }
                    }
                    cost += valid ? sum * (block_ends[block] - start) / valid : block_neutral[block];
                    start = block_ends[block];
                }
                current[j + 1] = cost + std::min({previous[j], previous[j + 1], current[j]});
            }
            previous.swap(current);
        }
        output[candidate] = previous[length] / (query_length + length);
    }
}
