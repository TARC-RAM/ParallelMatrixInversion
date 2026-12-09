#include "Benchmark.h"
#include <omp.h>

namespace {
matrix::Execution invert(matrix::Matrix& work, matrix::Matrix& inverse, int n) {
    const int width = 2 * n;
    const double start = omp_get_wtime();
    for (int k = 0; k < n; ++k) {
        const int best = matrix::selectPivot(work.data(), n, k);
        double* pivotRow = work.data() + matrix::offset(k, width);
        double* bestRow = work.data() + matrix::offset(best, width);
        if (!matrix::usablePivot(std::abs(bestRow[k]))) return {false, omp_get_wtime() - start};
        if (best != k) std::swap_ranges(pivotRow, pivotRow + width, bestRow);
        matrix::normalize(pivotRow, width, k);
        for (int row = 0; row < n; ++row) {
            if (row != k) matrix::eliminate(work.data() + matrix::offset(row, width), pivotRow, width, k);
        }
    }
    matrix::extractInverse(work, inverse, n);
    return {true, omp_get_wtime() - start};
}
} // namespace

int main(int argc, char** argv) try {
    const auto options = matrix::parseOptions(argc, argv);
    if (options.help) { matrix::printUsage(); return 0; }
    if (options.probe) { matrix::printProbe(1); return 0; }
    return matrix::run(options, invert);
} catch (const std::exception& error) {
    std::cerr << "Sequential: " << error.what() << '\n';
    return 2;
}
