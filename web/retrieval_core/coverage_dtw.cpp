// Opt-in learned DTW with query-visible hand coverage costs and exact
// stateful limits on reusing poorly observed template frames.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

static constexpr int D = 76;

static double cell_cost(const float* q, const uint8_t* qm,
    const float* g, const uint8_t* gm, const double* qp, const double* gp,
    const double* matrix, const double* importance, double prior, double minimum,
    double hand_missing_cost, double query_threshold, double common_threshold,
    bool& poor) {
    double delta[D], reliability = 0.;
    int observed = 0, missing_known_hand = 0;
    poor = false;
    for (int c = 0; c < D; ++c) {
        const bool common = qm[c] && gm[c];
        delta[c] = common ? static_cast<double>(q[c]) - g[c] : 0.;
        if (common) { reliability += importance[c]; ++observed; }
    }
    for (int hand = 0; hand < 2; ++hand) {
        int known = 0, common = 0;
        for (int c = 32 + hand * 20; c < 52 + hand * 20; ++c) {
            known += qm[c] != 0;
            common += qm[c] && gm[c];
            missing_known_hand += qm[c] && !gm[c];
        }
        if (known >= 20 * query_threshold && known > 0
            && static_cast<double>(common) / known < common_threshold) poor = true;
    }
    reliability = std::max(0., std::min(1., reliability));
    double energy = 0.;
    if (observed == D) {
        #pragma omp simd reduction(+:energy)
        for (int c = 0; c < D; ++c) {
            const double difference = qp[c] - gp[c];
            energy += difference * difference;
        }
    } else {
        for (int i = 0; i < D; ++i) if (delta[i] != 0.) {
            const double* row = matrix + i * D;
            double partial = 0.;
            #pragma omp simd reduction(+:partial)
            for (int j = 0; j < i; ++j) partial += row[j] * delta[j];
            energy += delta[i] * (2 * partial + row[i] * delta[i]);
        }
    }
    const double base = reliability < minimum
        ? std::max(0., energy) / minimum + prior * (2. - reliability / minimum)
        : std::max(0., energy) / reliability + prior * (1. - reliability);
    return base + hand_missing_cost * missing_known_hand / 40.;
}

extern "C" void coverage_many(const float* q, const uint8_t* qm, const double* qp,
    int n, const float* g, const uint8_t* gm, const double* gp,
    const int64_t* offsets, int candidates, const double* matrix,
    const double* importance, double prior, double minimum, double fraction,
    double hand_missing_cost, double query_threshold, double common_threshold,
    int maximum_hold, int threads, double* output) {
    const double infinity = std::numeric_limits<double>::infinity();
    #pragma omp parallel for num_threads(threads) schedule(dynamic,16)
    for (int candidate = 0; candidate < candidates; ++candidate) {
        const int m = offsets[candidate + 1] - offsets[candidate];
        const int64_t base = offsets[candidate] * D;
        const int band = std::max({2, static_cast<int>(fraction * std::max(n, m)),
            static_cast<int>(std::ceil(static_cast<double>(m) / n))});
        const int states = maximum_hold ? maximum_hold + 1 : 1;
        std::vector<double> previous((m + 1) * states, infinity);
        std::vector<double> current((m + 1) * states, infinity);
        previous[0] = 0.;
        auto best = [states](const std::vector<double>& row, int column) {
            double value = row[column * states];
            for (int s = 1; s < states; ++s) value = std::min(value, row[column * states + s]);
            return value;
        };
        for (int i = 1; i <= n; ++i) {
            std::fill(current.begin(), current.end(), infinity);
            const double center = static_cast<double>(i) * m / n;
            const int lo = std::max(0, static_cast<int>(center - band) - 1);
            const int hi = std::min(m, static_cast<int>(center + band) + 1);
            for (int j = lo; j < hi; ++j) {
                bool poor;
                const double cost = cell_cost(q + (i - 1) * D, qm + (i - 1) * D,
                    g + base + j * D, gm + base + j * D, qp + (i - 1) * D,
                    gp + base + j * D, matrix, importance, prior, minimum,
                    hand_missing_cost, query_threshold, common_threshold, poor);
                const double diagonal = best(previous, j), left = best(current, j);
                if (!maximum_hold || !poor) {
                    current[(j + 1) * states] = cost
                        + std::min({diagonal, best(previous, j + 1), left});
                } else {
                    // State zero means the preceding cell was well observed.
                    // A diagonal/horizontal step enters a new template frame.
                    // A vertical step holds that frame and extends its poor run.
                    current[(j + 1) * states + 1] = cost
                        + std::min({diagonal, previous[(j + 1) * states], left});
                    for (int run = 2; run <= maximum_hold; ++run)
                        current[(j + 1) * states + run] = cost
                            + previous[(j + 1) * states + run - 1];
                }
            }
            previous.swap(current);
        }
        output[candidate] = best(previous, m) / (n + m);
    }
}
