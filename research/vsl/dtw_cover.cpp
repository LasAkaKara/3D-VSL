// dtw_valid (method_1_2) plus a coverage guard (EXTERNAL_QUERY_EXPERIMENT_LOG.md, appendix A19).
// A comparison (i, j) is "poor" when query frame i has a well-observed hand
// (query_good[i]) and template frame j does not (template_poor[j]). The number of
// consecutive poor comparisons that reuse the same template frame (vertical moves)
// is capped at hold_cap; a well-observed comparison or a new template frame resets
// the count. Exact finite-state DP: state = (template frame, current poor run length).
// hold_cap = 0 disables the guard (identical to dtw_valid).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void dtw_cover(
    const float* query, const std::uint8_t* query_mask, int query_length,
    const float* templates, const std::uint8_t* template_masks,
    const std::int64_t* offsets, int template_count, int dimensions,
    const std::int32_t* block_ends, int block_count, const double* block_neutral,
    double band_fraction, const std::uint8_t* query_good, const std::uint8_t* template_poor,
    int hold_cap, double* output) {
    const double inf = std::numeric_limits<double>::infinity();
    const int H = std::max(hold_cap, 0);
    const int S = H + 1;  // run lengths 0..H
    for (int candidate = 0; candidate < template_count; ++candidate) {
        const int length = static_cast<int>(offsets[candidate + 1] - offsets[candidate]);
        const std::int64_t base = offsets[candidate] * dimensions;
        const std::uint8_t* tpoor = template_poor + offsets[candidate];
        const int band = std::max({2, static_cast<int>(band_fraction * std::max(query_length, length)),
                                   static_cast<int>(std::ceil(static_cast<double>(length) / query_length))});
        // prev[s * (length+1) + j]
        std::vector<double> prev(static_cast<size_t>(S) * (length + 1), inf), cur(prev.size(), inf);
        prev[0] = 0.0;  // state 0, j = 0 (virtual origin)
        for (int i = 1; i <= query_length; ++i) {
            std::fill(cur.begin(), cur.end(), inf);
            const double center = static_cast<double>(i) * length / query_length;
            const int lower = std::max(0, static_cast<int>(center - band) - 1);
            const int upper = std::min(length, static_cast<int>(center + band) + 1);
            const std::int64_t qb = static_cast<std::int64_t>(i - 1) * dimensions;
            for (int j = lower; j < upper; ++j) {
                double cost = 0.0;
                const std::int64_t tb = base + static_cast<std::int64_t>(j) * dimensions;
                int start = 0;
                for (int block = 0; block < block_count; ++block) {
                    double sum = 0.0;
                    int valid = 0;
                    for (int c = start; c < block_ends[block]; ++c) {
                        if (query_mask[qb + c] && template_masks[tb + c]) {
                            const double d = static_cast<double>(query[qb + c]) - static_cast<double>(templates[tb + c]);
                            sum += d * d;
                            ++valid;
                        }
                    }
                    cost += valid ? sum * (block_ends[block] - start) / valid : block_neutral[block];
                    start = block_ends[block];
                }
                const bool poor = H > 0 && query_good[i - 1] && tpoor[j];
                // best arrival from a new template frame: diagonal (prev, j) or horizontal (cur, j)
                double fresh = inf;
                for (int s = 0; s < S; ++s) {
                    fresh = std::min(fresh, prev[s * (length + 1) + j]);
                    fresh = std::min(fresh, cur[s * (length + 1) + j]);
                }
                const int k = j + 1;
                if (!poor) {
                    double best = fresh;
                    for (int s = 0; s < S; ++s) best = std::min(best, prev[s * (length + 1) + k]);  // vertical
                    cur[k] = cost + best;  // state 0
                } else {
                    cur[1 * (length + 1) + k] = cost + std::min(fresh, prev[k]);  // run starts (from state 0 vertical too)
                    for (int s = 2; s <= H; ++s)
                        cur[s * (length + 1) + k] = cost + prev[(s - 1) * (length + 1) + k];
                }
            }
            prev.swap(cur);
        }
        double best = inf;
        for (int s = 0; s < S; ++s) best = std::min(best, prev[s * (length + 1) + length]);
        output[candidate] = best / (query_length + length);
    }
}
