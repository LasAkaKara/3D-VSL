// Alignment path for one pair under the dtw_valid.cpp frame cost and band.
// Used only to collect aligned frame pairs for learning a frame cost.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int dtw_path(
    const float* a, const std::uint8_t* a_mask, int n,
    const float* b, const std::uint8_t* b_mask, int m, int dimensions,
    const std::int32_t* block_ends, int block_count, const double* block_neutral,
    double band_fraction, std::int32_t* path_a, std::int32_t* path_b) {
    const double infinity = std::numeric_limits<double>::infinity();
    const int band = std::max({2, static_cast<int>(band_fraction * std::max(n, m)),
                               static_cast<int>(std::ceil(static_cast<double>(m) / n))});
    std::vector<double> acc(static_cast<std::size_t>(n + 1) * (m + 1), infinity);
    auto at = [&](int i, int j) -> double& { return acc[static_cast<std::size_t>(i) * (m + 1) + j]; };
    at(0, 0) = 0.0;
    for (int i = 1; i <= n; ++i) {
        const double center = static_cast<double>(i) * m / n;
        const int lower = std::max(0, static_cast<int>(center - band) - 1);
        const int upper = std::min(m, static_cast<int>(center + band) + 1);
        for (int j = lower; j < upper; ++j) {
            double cost = 0.0;
            int start = 0;
            for (int block = 0; block < block_count; ++block) {
                double sum = 0.0;
                int valid = 0;
                for (int c = start; c < block_ends[block]; ++c) {
                    const std::int64_t p = static_cast<std::int64_t>(i - 1) * dimensions + c;
                    const std::int64_t q = static_cast<std::int64_t>(j) * dimensions + c;
                    if (a_mask[p] && b_mask[q]) {
                        const double d = static_cast<double>(a[p]) - static_cast<double>(b[q]);
                        sum += d * d;
                        ++valid;
                    }
                }
                cost += valid ? sum * (block_ends[block] - start) / valid : block_neutral[block];
                start = block_ends[block];
            }
            at(i, j + 1) = cost + std::min({at(i - 1, j), at(i - 1, j + 1), at(i, j)});
        }
    }
    if (!std::isfinite(at(n, m))) return 0;
    int i = n, j = m, k = 0;
    while (i > 0 && j > 0) {
        path_a[k] = i - 1;
        path_b[k] = j - 1;
        ++k;
        const double diag = at(i - 1, j - 1), up = at(i - 1, j), left = at(i, j - 1);
        if (diag <= up && diag <= left) { --i; --j; }
        else if (up <= left) { --i; }
        else { --j; }
    }
    std::reverse(path_a, path_a + k);
    std::reverse(path_b, path_b + k);
    return k;
}
