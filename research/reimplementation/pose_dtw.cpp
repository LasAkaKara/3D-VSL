// Plain multivariate DTW and Soft-DTW, squared Euclidean local cost.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void pose_dtw(const float* q, int nq, const float* gallery,
                         const int64_t* offsets, int ng, int dim, double gamma,
                         bool hard, bool soft, double* dtw, double* sdtw) {
    const double inf = std::numeric_limits<double>::infinity();
    for (int g = 0; g < ng; ++g) {
        const int n = static_cast<int>(offsets[g + 1] - offsets[g]);
        const float* x = gallery + offsets[g] * dim;
        std::vector<double> hp(n + 1, inf), hc(n + 1, inf);
        std::vector<double> sp(n + 1, inf), sc(n + 1, inf);
        hp[0] = sp[0] = 0.0;
        for (int i = 0; i < nq; ++i) {
            hc[0] = sc[0] = inf;
            for (int j = 1; j <= n; ++j) {
                double cost = 0.0;
                #pragma omp simd reduction(+:cost)
                for (int d = 0; d < dim; ++d) {
                    const double delta = double(q[i * dim + d]) - x[(j - 1) * dim + d];
                    cost += delta * delta;
                }
                if (hard)
                    hc[j] = cost + std::min({hp[j], hc[j - 1], hp[j - 1]});
                if (soft) {
                    const double a = sp[j], b = sc[j - 1], c = sp[j - 1];
                    const double m = std::min({a, b, c});
                    sc[j] = cost + m;
                    if (gamma > 0.0)
                        sc[j] -= gamma * std::log(std::exp((m - a) / gamma)
                                                + std::exp((m - b) / gamma)
                                                + std::exp((m - c) / gamma));
                }
            }
            hp.swap(hc);
            sp.swap(sc);
        }
        if (hard) dtw[g] = std::sqrt(hp[n]);
        if (soft) sdtw[g] = sp[n];
    }
}
