#include "Benchmark.h"
#include <omp.h>

#ifndef _OPENMP
#error OpenMP must be enabled for this backend
#endif

namespace {
matrix::Execution invert(matrix::Matrix& work, matrix::Matrix& inverse, int n, int requested) {
    const int width = 2 * n;
    bool invertible = true;
    int actual = 0, active = 0;
    const double start = omp_get_wtime();
    // One team per inversion; shared pivot row, disjoint elimination rows.
    #pragma omp parallel num_threads(requested) reduction(+:active)
    {
        bool updated = false;
        for (int k = 0; k < n; ++k) {
            double* pivot = work.data() + matrix::offset(k, width);
            #pragma omp single
            {
                if (k == 0) actual = omp_get_num_threads();
                double* best = work.data() + matrix::offset(matrix::selectPivot(work.data(), n, k), width);
                invertible = matrix::usablePivot(std::abs(best[k]));
                if (invertible) {
                    if (best != pivot) std::swap_ranges(pivot, pivot + width, best);
                    matrix::normalize(pivot, width, k);
                }
            } // Publish pivot before elimination.
            if (!invertible) break;
            #pragma omp for schedule(static)
            for (int row = 0; row < n; ++row) {
                if (row != k) {
                    matrix::eliminate(work.data() + matrix::offset(row, width), pivot, width, k);
                    updated = true;
                }
            } // Finish elimination before the next pivot search.
        }
        active += updated;
    }
    if (actual != requested) throw std::runtime_error("OpenMP team size was " + std::to_string(actual) +
                                                       ", requested " + std::to_string(requested));
    if (invertible) matrix::extractInverse(work, inverse, n);
    return {invertible, omp_get_wtime() - start, actual, active};
}
} // namespace

int main(int argc, char** argv) try {
    const auto options = matrix::parseOptions(argc, argv, "--threads");
    if (options.help) { matrix::printUsage("--threads"); return 0; }
    omp_set_dynamic(0);
    if (options.probe) {
        int actual = 0;
        #pragma omp parallel num_threads(options.workers)
        {
            #pragma omp single
            actual = omp_get_num_threads();
        }
        matrix::printProbe(actual);
        return actual == options.workers ? 0 : matrix::unsupported;
    }
    return matrix::run(options, [&](auto& work, auto& inverse, int n) {
        return invert(work, inverse, n, options.workers);
    });
} catch (const std::exception& error) {
    std::cerr << "OpenMP: " << error.what() << '\n';
    return 2;
}
