#pragma once

#include "GaussJordan.h"
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <string>

namespace matrix {
inline constexpr int verificationFailed = 3;
inline constexpr int unsupported = 4;
inline constexpr const char* releaseMode =
#ifdef NDEBUG
    "Release";
#else
    "Debug";
#endif

struct Options {
    std::string dataset;
    int workers;
    bool selfTest = false;
    bool probe = false;
    bool help = false;
};

inline Options parseOptions(int argc, char** argv, const std::string& workerFlag = "",
                            int defaults = 1) {
    Options options{"", defaults};
    for (int arg = 1; arg < argc; ++arg) {
        const std::string flag = argv[arg];
        const auto value = [&]() -> std::string {
            if (++arg == argc) throw std::invalid_argument("Missing value for " + flag);
            return argv[arg];
        };
        if (flag == "--help") options.help = true;
        else if (flag == "--probe") options.probe = true;
        else if (flag == "--self-test") options.selfTest = true;
        else if (flag == "--dataset") options.dataset = value();
        else if (!workerFlag.empty() && flag == workerFlag) {
            const auto number = value();
            if (number.empty() || number.find_first_not_of("0123456789") != std::string::npos ||
                (options.workers = std::stoi(number)) < 1)
                throw std::invalid_argument("Expected a positive integer for " + flag);
        } else throw std::invalid_argument("Unknown option: " + flag);
    }
    if (!options.help && static_cast<int>(options.probe) + options.selfTest + !options.dataset.empty() != 1)
        throw std::invalid_argument("Choose one of --dataset FILE, --self-test or --probe");
    return options;
}

inline void printUsage(const std::string& workerFlag = "") {
    std::cout << "Usage: (--dataset FILE | --self-test | --probe)";
    if (!workerFlag.empty()) std::cout << " [" << workerFlag << " N]";
    std::cout << '\n';
}

struct Execution {
    bool invertible;
    double seconds;
    int workers = 1;
    int eliminationWorkers = 1; // CPU workers that can/did update rows; 0 for CUDA (not applicable).
};

struct Dataset {
    int n = 0;
    std::uint32_t seed = 0;
    Matrix original;
};

inline Dataset loadDataset(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open dataset: " + path);
    const auto bytes = file.tellg();
    file.seekg(0);
    std::array<unsigned char, 16> header{};
    file.read(reinterpret_cast<char*>(header.data()), header.size());
    const auto u32 = [&](int at) {
        return std::uint32_t(header[at]) | (std::uint32_t(header[at + 1]) << 8) |
               (std::uint32_t(header[at + 2]) << 16) | (std::uint32_t(header[at + 3]) << 24);
    };
    const auto n = u32(8);
    if (!file || std::string(header.begin(), header.begin() + 8) != "PMINV001" || n < 1 || n > maxDimension ||
        bytes != static_cast<std::streamoff>(16 + 8ULL * n * n))
        throw std::runtime_error("Invalid dataset header or length: " + path);
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "Dataset format requires IEEE 754 binary64");
    const std::uint16_t endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1)
        throw std::runtime_error("Dataset reader requires a little-endian host");
    Dataset data{static_cast<int>(n), u32(12), Matrix(static_cast<std::size_t>(n) * n)};
    file.read(reinterpret_cast<char*>(data.original.data()),
              static_cast<std::streamsize>(data.original.size() * sizeof(double)));
    if (!file || !std::all_of(data.original.begin(), data.original.end(),
                             [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("Incomplete or nonfinite dataset: " + path);
    return data;
}

inline std::string compilerVersion() {
#ifdef _MSC_FULL_VER
    return "MSVC " + std::to_string(_MSC_FULL_VER);
#elif defined(__VERSION__)
    return __VERSION__;
#else
    return "unknown";
#endif
}

inline void printProbe(int workers) {
    std::cout << "PMI_PROBE " << releaseMode << ' ' << workers << '\n'
              << "Host compiler: " << compilerVersion() << '\n';
}

// Only root loads and verifies. MPI publishes the dimension before entering inversion collectives.
template <typename Invert, typename ShareDimension>
int run(const Options& options, bool root, Invert invert, ShareDimension shareDimension) {
    if (options.selfTest) {
        bool allPassed = true;
        for (const auto& test : selfTests()) {
            Matrix work = root ? augment(test.input, test.size) : Matrix{};
            Matrix inverse(root ? test.input.size() : 0);
            const auto result = invert(work, inverse, test.size);
            if (!root) continue;
            const bool passed = result.invertible == test.invertible &&
                (!result.invertible || verificationError(test.input, inverse, test.size) <= verificationTolerance);
            std::cout << test.name << ": " << (passed ? "PASSED" : "FAILED") << '\n';
            allPassed = allPassed && passed;
        }
        return allPassed ? 0 : 1;
    }

    Dataset data = root ? loadDataset(options.dataset) : Dataset{};
    shareDimension(data.n);
    Matrix work = root ? augment(data.original, data.n) : Matrix{};
    Matrix inverse(data.original.size());
    const auto result = invert(work, inverse, data.n);
    if (!root) return 0;
    const bool full = data.n <= fullVerificationLimit;
    const double error = !result.invertible ? std::numeric_limits<double>::infinity() : full ?
        verificationError(data.original, inverse, data.n) : projectedError(data.original, inverse, data.n);
    const bool passed = error <= verificationTolerance;
    std::cout.imbue(std::locale::classic());
    std::cout << "PMI_RESULT " << releaseMode << ' ' << result.workers << ' ' << data.n << ' ' << data.seed << ' '
              << std::setprecision(std::numeric_limits<double>::max_digits10) << result.seconds << ' '
              << error << ' ' << (passed ? "passed" : "failed") << ' '
              << (result.invertible ? (full ? "full" : "projected16") : "singular") << ' '
              << result.eliminationWorkers << std::endl;
    if (!std::cout) throw std::runtime_error("Could not write result record");
    return passed ? 0 : verificationFailed;
}

template <typename Invert>
int run(const Options& options, Invert invert) {
    return run(options, true, invert, [](int&) {});
}
} // namespace matrix
