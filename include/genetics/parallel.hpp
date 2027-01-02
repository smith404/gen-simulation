// =============================================================================
// parallel.hpp — Work shared among threads, with results that do not depend on
//                how many there are.
//
// The work is cut into blocks of a fixed size.  Threads take the blocks in any
// order, but what a block does depends only on its number: it gets its own
// random numbers from block_seed().  More threads, fewer threads or one give
// the same results.
// =============================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <system_error>
#include <thread>
#include <vector>

namespace gensim {

/// The number of threads the computer can run at once; at least 1.
[[nodiscard]] inline std::size_t hardware_threads() noexcept {
    return std::max(1u, std::thread::hardware_concurrency());
}

namespace detail {

/// Call work(block, begin, end) for every block of `block_size` items of
/// [0, count), on up to `threads` threads including this one.  The blocks must
/// not write to the same memory.  The first exception thrown is passed on, once
/// all threads have stopped.
template <typename Work>
void for_each_block(std::size_t count, std::size_t block_size, std::size_t threads, Work work) {
    const std::size_t blocks = (count + block_size - 1) / block_size;
    threads = std::min(std::max<std::size_t>(threads, 1), blocks);
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::exception_ptr> errors(std::max<std::size_t>(threads, 1));
    auto run = [&](std::size_t t) {
        try {
            for (std::size_t b; !failed && (b = next++) < blocks;)
                work(b, b * block_size, std::min(count, (b + 1) * block_size));
        } catch (...) {
            errors[t] = std::current_exception();
            failed = true;
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads);
    try {
        for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(run, t);
    } catch (const std::system_error&) {}      // do with fewer threads
    run(0);
    for (std::thread& t : pool) t.join();
    for (const std::exception_ptr& e : errors) if (e) std::rethrow_exception(e);
}

/// A seed for the random numbers of block `block`, from one seed for all of
/// them (SplitMix64).
[[nodiscard]] inline std::uint64_t block_seed(std::uint64_t seed, std::size_t block) noexcept {
    std::uint64_t z = seed + 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(block) + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

}  // namespace detail
}  // namespace gensim
