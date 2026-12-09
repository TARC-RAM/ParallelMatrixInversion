#include "Benchmark.h"
#include <mpi.h>

namespace {
constexpr int rootRank = 0;
constexpr int swapTag = 0;

// Rows stay assigned to fixed global positions, even when their contents swap.
class RowPartition {
public:
    RowPartition(int n, int processes, int width)
        : counts(processes), displacements(processes), owners(n), firstRows(processes) {
        int first = 0;
        for (int rank = 0; rank < processes; ++rank) {
            const int rows = n / processes + (rank < n % processes ? 1 : 0);
            firstRows[rank] = first;
            counts[rank] = rows * width;
            displacements[rank] = first * width;
            std::fill_n(owners.begin() + first, rows, rank);
            first += rows;
        }
    }
    std::vector<int> counts, displacements, owners, firstRows;
};

struct Candidate {
    double magnitude;
    int row;
};

matrix::Execution invert(matrix::Matrix& work, matrix::Matrix& inverse, int n,
                         int rank, int processes) {
    const int width = 2 * n;
    const RowPartition partition(n, processes, width);
    const int first = partition.firstRows[rank];
    const int localRows = partition.counts[rank] / width;
    // A valid pointer is convenient even for ranks assigned zero rows.
    matrix::Matrix local(std::max(1, partition.counts[rank]));
    matrix::Matrix pivotRow(width);
    const auto rowData = [&](int row) { return local.data() + matrix::offset(row - first, width); };

    // Align ranks after host preparation, outside the measured interval.
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    MPI_Scatterv(work.data(), partition.counts.data(), partition.displacements.data(), MPI_DOUBLE,
                 local.data(), partition.counts[rank], MPI_DOUBLE, rootRank, MPI_COMM_WORLD);
    bool invertible = true;
    for (int k = 0; k < n; ++k) {
        Candidate localBest{-1.0, n};
        for (int row = std::max(k, first); row < first + localRows; ++row) {
            const double magnitude = std::abs(rowData(row)[k]);
            if (magnitude > localBest.magnitude) localBest = {magnitude, row};
        }
        Candidate best{};
        // Also ensures that each rank has completed the previous elimination.
        MPI_Allreduce(&localBest, &best, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        if (!matrix::usablePivot(best.magnitude)) {
            invertible = false;
            break; // Every rank sees the same decision; no collective is skipped by one rank alone.
        }

        const int pivotOwner = partition.owners[k];
        const int bestOwner = partition.owners[best.row];
        if (best.row != k) {
            if (pivotOwner == bestOwner && rank == pivotOwner) {
                double* a = rowData(k);
                std::swap_ranges(a, a + width, rowData(best.row));
            } else if (pivotOwner != bestOwner && (rank == pivotOwner || rank == bestOwner)) {
                const bool ownsPivot = rank == pivotOwner;
                MPI_Sendrecv_replace(rowData(ownsPivot ? k : best.row), width, MPI_DOUBLE,
                                     ownsPivot ? bestOwner : pivotOwner, swapTag,
                                     ownsPivot ? bestOwner : pivotOwner, swapTag,
                                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }
        if (rank == pivotOwner) {
            matrix::normalize(rowData(k), width, k);
            std::copy_n(rowData(k) + k + 1, width - k - 1, pivotRow.data() + k + 1);
        }
        // Elimination reads only the suffix beyond column k.
        MPI_Bcast(pivotRow.data() + k + 1, width - k - 1, MPI_DOUBLE, pivotOwner, MPI_COMM_WORLD);
        for (int row = first; row < first + localRows; ++row) {
            if (row != k) matrix::eliminate(rowData(row), pivotRow.data(), width, k);
        }
    }
    if (invertible) {
        MPI_Gatherv(local.data(), partition.counts[rank], MPI_DOUBLE, work.data(),
                    partition.counts.data(), partition.displacements.data(), MPI_DOUBLE,
                    rootRank, MPI_COMM_WORLD);
        if (rank == rootRank) matrix::extractInverse(work, inverse, n);
    }
    const double elapsed = MPI_Wtime() - start;
    double maxElapsed = 0.0;
    // This reduction reports timing only; it is not part of producing the inverse.
    MPI_Reduce(&elapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, rootRank, MPI_COMM_WORLD);
    return {invertible, maxElapsed, processes, invertible && n > 1 ? std::min(n, processes) : 0};
}
} // namespace

int main(int argc, char** argv) {
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 2;
    int rank = 0, processes = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    const bool root = rank == rootRank;
    int status = 0;
    try {
        const auto options = matrix::parseOptions(argc, argv, "--processes", processes);
        if (options.help) {
            if (root) matrix::printUsage("--processes");
        } else if (options.workers != processes) {
            if (root) std::cerr << "--processes must match mpiexec -n\n";
            status = matrix::unsupported;
        } else if (options.probe) {
            if (root) {
                char version[MPI_MAX_LIBRARY_VERSION_STRING]{};
                int length = 0;
                MPI_Get_library_version(version, &length);
                matrix::printProbe(processes);
                std::cout << "MPI library: " << std::string(version, length) << '\n';
            }
        } else {
            status = matrix::run(options, root, [rank, processes](auto& work, auto& inverse, int n) {
                return invert(work, inverse, n, rank, processes);
            }, [](int& n) { MPI_Bcast(&n, 1, MPI_INT, rootRank, MPI_COMM_WORLD); });
        }
    } catch (const std::exception& error) {
        // Abort on local errors rather than leave other ranks waiting in a collective.
        std::cerr << "MPI rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    MPI_Bcast(&status, 1, MPI_INT, rootRank, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
