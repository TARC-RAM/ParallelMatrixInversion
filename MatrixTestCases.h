#pragma once

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace matrix {
using Matrix = std::vector<double>;
inline constexpr int maxDimension = 4096;

inline std::size_t offset(int row, int width) {
    return static_cast<std::size_t>(row) * width;
}

inline Matrix testMatrix(int n) {
    std::mt19937 rng(2103);
    Matrix result(offset(n, n));
    for (int row = 0; row < n; ++row) {
        double rowSum = 0.0;
        for (int col = 0; col < n; ++col) {
            if (col == row) continue;
            // Use the engine output directly: distribution mappings can vary by STL.
            const double value = static_cast<int>(rng() % 11) - 5;
            result[offset(row, n) + col] = value;
            rowSum += std::abs(value);
        }
        result[offset(row, n) + row] = rowSum + 1.0;
    }
    return result;
}

struct TestCase {
    const char* name;
    int size;
    Matrix input;
    bool invertible;
};

// Explicitly requested development checks only, never benchmarked.
inline std::vector<TestCase> selfTests() {
    return {
        {"1x1 (zero-row MPI ranks)", 1, {4}, true},
        {"mandatory row swap", 3, {0, 2, 1, 3, 1, 0, 1, 0, 4}, true},
        {"tied pivot magnitudes", 3, {0, 2, 1, 3, 1, 0, -3, 0, 4}, true},
        {"dependent rows", 3, {1, 2, 3, 2, 4, 6, 4, 5, 6}, false},
        {"all zero", 2, {0, 0, 0, 0}, false},
        {"sub-tolerance pivot", 2, {1, 0, 0, 1e-14}, false},
        {"generated (uneven partitions)", 17, testMatrix(17), true},
        {"generated (multiple CUDA column blocks)", 129, testMatrix(129), true}
    };
}
} // namespace matrix
