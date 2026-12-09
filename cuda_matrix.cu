#include "Benchmark.h"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr int tileWidth = 16;

class Unavailable : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

int blocksFor(int elements, int threads) {
    return (elements + threads - 1) / threads;
}

// Report the operation and status without using any extra CUDA runtime calls.
void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": CUDA error " +
                                 std::to_string(static_cast<int>(status)));
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { if (data_) cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void reserve(std::size_t count) {
        if (count <= capacity_) return;
        if (data_) checkCuda(cudaFree(data_), "cudaFree while resizing buffer");
        data_ = nullptr;
        capacity_ = 0;
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
                  "cudaMalloc for device buffer");
        capacity_ = count;
    }
    T* get() const { return data_; }
private:
    T* data_ = nullptr;
    std::size_t capacity_ = 0;
};

#ifdef _OPENMP
constexpr const char* timerName = "omp_get_wtime";
double wallTime() { return omp_get_wtime(); }
#else
constexpr const char* timerName = "steady_clock";
double wallTime() {
    static const auto origin = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - origin).count();
}
#endif

// Copy one value per row into a contiguous device array for the host pivot search.
__global__ void extractPivotColumn(const double* work, double* column, int n, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) column[row] = work[row * (2 * n) + k];
}

// A thread swaps one column across the two rows, including the inverse half.
__global__ void swapRows(double* work, int width, int k, int bestRow) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int first = k * width + col;
    const int second = bestRow * width + col;
    const double saved = work[first];
    work[first] = work[second];
    work[second] = saved;
}

// Pass the original pivot by value: no thread reads a pivot entry being changed.
__global__ void normalisePivotRow(double* work, int width, int k, double pivot) {
    const int col = k + blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int index = k * width + col;
    work[index] = col == k ? 1.0 : work[index] / pivot;
}

// Snapshot the factors after any row swap and before eliminating column k.
__global__ void extractEliminationFactors(const double* work, double* factors, int n, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) factors[row] = work[row * (2 * n) + k];
}

// Each thread owns one element of [A | I]. The pivot row and factors are
// read-only here, including when another thread is zeroing column k.
__global__ void eliminateRows(double* work, const double* factors, int n, int k) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = k + blockIdx.x * blockDim.x + threadIdx.x;
    const int width = 2 * n;
    if (row >= n || row == k || col >= width) return;
    const int index = row * width + col;
    if (col == k) work[index] = 0.0;
    else work[index] -= factors[row] * work[k * width + col];
}

class CudaInversion {
public:
    explicit CudaInversion(int threads) : lineThreads(threads), tileHeight(threads / tileWidth) {
        if (threads != 32 && threads != 64 && threads != 128 && threads != 256)
            throw Unavailable("Use --block-size 32, 64, 128 or 256");
        int device = 0;
        checkCuda(cudaGetDevice(&device), "get active device");
        checkCuda(cudaGetDeviceProperties(&properties, device), "query CUDA device");
        if (threads > properties.maxThreadsPerBlock || threads > properties.maxThreadsDim[0] ||
            tileHeight > properties.maxThreadsDim[1])
            throw Unavailable("Block geometry exceeds device limits");
        const auto checkKernel = [threads](auto kernel) {
            cudaFuncAttributes attributes{};
            checkCuda(cudaFuncGetAttributes(&attributes, kernel), "query kernel (check GPU architecture)");
            if (attributes.maxThreadsPerBlock < threads)
                throw Unavailable("Block size exceeds kernel limit");
        };
        checkKernel(extractPivotColumn);
        checkKernel(swapRows);
        checkKernel(normalisePivotRow);
        checkKernel(extractEliminationFactors);
        checkKernel(eliminateRows);
    }

    void probe() const {
        int runtime = 0, driver = 0;
        checkCuda(cudaRuntimeGetVersion(&runtime), "query CUDA runtime version");
        checkCuda(cudaDriverGetVersion(&driver), "query CUDA driver API version");
        matrix::printProbe(lineThreads);
        std::cout << "GPU: " << properties.name << "; compute capability " << properties.major << '.'
                  << properties.minor << "; VRAM bytes " << properties.totalGlobalMem
                  << "\nCUDA runtime: " << runtime << "; driver API: " << driver
                  << "\nnvcc: " << __CUDACC_VER_MAJOR__ << '.' << __CUDACC_VER_MINOR__ << '.'
                  << __CUDACC_VER_BUILD__ << "; timer: " << timerName << '\n';
    }

    matrix::Execution operator()(matrix::Matrix& work, matrix::Matrix& inverse, int n) {
        const int width = 2 * n;
        const std::size_t matrixBytes = work.size() * sizeof(double);
        const std::size_t columnBytes = static_cast<std::size_t>(n) * sizeof(double);
        if (blocksFor(width, tileWidth) > properties.maxGridSize[0] ||
            blocksFor(n, tileHeight) > properties.maxGridSize[1])
            throw Unavailable("Dataset exceeds CUDA grid limits");
        std::size_t freeBytes = 0, totalBytes = 0;
        checkCuda(cudaMemGetInfo(&freeBytes, &totalBytes), "query available device memory");
        if (matrixBytes + 2 * columnBytes > freeBytes)
            throw Unavailable("Not enough free GPU memory for this dataset");
        // Explicitly allocate or reuse host and device scratch space before timing.
        hostColumn.resize(n);
        deviceWork.reserve(work.size());
        deviceColumn.reserve(n);
        deviceFactors.reserve(n);
        const int rowBlocks = blocksFor(n, lineThreads);
        const dim3 threadsPerBlock(tileWidth, tileHeight);

        const double start = wallTime();
        checkCuda(cudaMemcpy(deviceWork.get(), work.data(), matrixBytes, cudaMemcpyHostToDevice),
                  "copy augmented matrix to GPU");
        for (int k = 0; k < n; ++k) {
            extractPivotColumn<<<rowBlocks, lineThreads>>>(deviceWork.get(), deviceColumn.get(), n, k);
            checkCuda(cudaGetLastError(), "launch extractPivotColumn");
            // This blocking copy waits for preceding kernels in the default stream.
            checkCuda(cudaMemcpy(hostColumn.data(), deviceColumn.get(), columnBytes, cudaMemcpyDeviceToHost),
                      "copy pivot column to CPU");
            int bestRow = k;
            for (int row = k + 1; row < n; ++row) {
                if (std::abs(hostColumn[row]) > std::abs(hostColumn[bestRow])) bestRow = row;
            }
            const double pivot = hostColumn[bestRow];
            if (!matrix::usablePivot(std::abs(pivot))) {
                checkCuda(cudaDeviceSynchronize(), "finish singular pivot");
                return {false, wallTime() - start, lineThreads, 0};
            }

            if (bestRow != k) {
                swapRows<<<blocksFor(width, lineThreads), lineThreads>>>(deviceWork.get(), width, k, bestRow);
                checkCuda(cudaGetLastError(), "launch swapRows");
            }
            normalisePivotRow<<<blocksFor(width - k, lineThreads), lineThreads>>>(deviceWork.get(), width, k, pivot);
            checkCuda(cudaGetLastError(), "launch normalisePivotRow");
            extractEliminationFactors<<<rowBlocks, lineThreads>>>(deviceWork.get(), deviceFactors.get(), n, k);
            checkCuda(cudaGetLastError(), "launch extractEliminationFactors");
            const dim3 blocks(blocksFor(width - k, tileWidth), blocksFor(n, tileHeight));
            // Ordered default-stream kernels; the next pivot download (or final
            // matrix download) waits for elimination and checks execution errors.
            eliminateRows<<<blocks, threadsPerBlock>>>(deviceWork.get(), deviceFactors.get(), n, k);
            checkCuda(cudaGetLastError(), "launch eliminateRows");
        }
        checkCuda(cudaMemcpy(work.data(), deviceWork.get(), matrixBytes, cudaMemcpyDeviceToHost),
                  "copy reduced augmented matrix to CPU");
        matrix::extractInverse(work, inverse, n);
        return {true, wallTime() - start, static_cast<int>(threadsPerBlock.x * threadsPerBlock.y), 0};
    }
private:
    int lineThreads, tileHeight;
    cudaDeviceProp properties{};
    matrix::Matrix hostColumn;
    DeviceBuffer<double> deviceWork;
    DeviceBuffer<double> deviceColumn;
    DeviceBuffer<double> deviceFactors;
};
} // namespace

int main(int argc, char** argv) try {
    const auto options = matrix::parseOptions(argc, argv, "--block-size", 256);
    if (options.help) { matrix::printUsage("--block-size"); return 0; }
    CudaInversion inversion(options.workers);
    if (options.probe) { inversion.probe(); return 0; }
    return matrix::run(options,
        [&inversion](auto& work, auto& inverse, int n) { return inversion(work, inverse, n); });
} catch (const Unavailable& error) {
    std::cerr << "CUDA: " << error.what() << '\n';
    return matrix::unsupported;
} catch (const std::exception& error) {
    std::cerr << "CUDA: " << error.what() << '\n';
    return 2;
}
