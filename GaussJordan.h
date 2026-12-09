#pragma once

#include "MatrixTestCases.h"
#include <algorithm>
#include <limits>

namespace matrix {
inline constexpr double pivotTolerance = 1e-12;
inline constexpr double verificationTolerance = 1e-10;

inline Matrix augment(const Matrix& original, int n) {
    Matrix work(offset(n, 2 * n), 0.0);
    for (int row = 0; row < n; ++row) {
        double* target = work.data() + offset(row, 2 * n);
        std::copy_n(original.data() + offset(row, n), n, target);
        target[n + row] = 1.0;
    }
    return work;
}

inline void extractInverse(const Matrix& work, Matrix& inverse, int n) {
    for (int row = 0; row < n; ++row)
        std::copy_n(work.data() + offset(row, 2 * n) + n, n,
                    inverse.data() + offset(row, n));
}

// Equal magnitudes retain the lowest row index, matching MPI_MAXLOC.
inline int selectPivot(const double* work, int n, int k) {
    int best = k;
    for (int row = k + 1; row < n; ++row) {
        if (std::abs(work[offset(row, 2 * n) + k]) >
            std::abs(work[offset(best, 2 * n) + k])) best = row;
    }
    return best;
}

inline bool usablePivot(double magnitude) {
    return std::isfinite(magnitude) && magnitude > pivotTolerance;
}

inline void normalize(double* pivotRow, int width, int k) {
    const double pivot = pivotRow[k];
    for (int col = k + 1; col < width; ++col) pivotRow[col] /= pivot;
    pivotRow[k] = 1.0;
}

inline void eliminate(double* row, const double* pivotRow, int width, int k) {
    const double factor = row[k];
    for (int col = k + 1; col < width; ++col)
        row[col] -= factor * pivotRow[col];
    row[k] = 0.0;
}

// Compute one row of A*inverse at a time; the inner loop reads contiguous memory.
inline double verificationError(const Matrix& original, const Matrix& inverse, int n) {
    Matrix productRow(n);
    double maxError = 0.0;
    for (int row = 0; row < n; ++row) {
        std::fill(productRow.begin(), productRow.end(), 0.0);
        for (int k = 0; k < n; ++k) {
            const double a = original[offset(row, n) + k];
            const double* b = inverse.data() + offset(k, n);
            for (int col = 0; col < n; ++col) productRow[col] += a * b[col];
        }
        for (int col = 0; col < n; ++col) {
            const double error = std::abs(productRow[col] - (row == col ? 1.0 : 0.0));
            if (!std::isfinite(error)) return std::numeric_limits<double>::infinity();
            maxError = std::max(maxError, error);
        }
    }
    return maxError;
}
// Check every row against 16 deterministic pseudorandom sign projections.
// O(n^2) for a fixed probe count; this is not the full product residual.
inline constexpr int fullVerificationLimit = 256;
inline double projectedError(const Matrix& original, const Matrix& inverse, int n) {
    if (!std::all_of(inverse.begin(), inverse.end(), [](double x) { return std::isfinite(x); }))
        return std::numeric_limits<double>::infinity();
    std::mt19937 rng(0x2103);
    Matrix signs(n), intermediate(n);
    double maxError = 0.0;
    for (int trial = 0; trial < 16; ++trial) {
        for (double& value : signs) value = (rng() & 1U) ? 1.0 : -1.0;
        for (int row = 0; row < n; ++row) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += inverse[offset(row, n) + k] * signs[k];
            intermediate[row] = sum;
        }
        for (int row = 0; row < n; ++row) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += original[offset(row, n) + k] * intermediate[k];
            const double error = std::abs(sum - signs[row]);
            if (!std::isfinite(error)) return std::numeric_limits<double>::infinity();
            maxError = std::max(maxError, error);
        }
    }
    return maxError;
}
} // namespace matrix
