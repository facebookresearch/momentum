/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#if !defined(MOMENTUM_SINGLE_THREADED)
#include <dispenso/parallel_for.h>
#include <dispenso/thread_pool.h>
#endif

/// @file
/// Parallel loops used inside Momentum.
///
/// By default the loops run on the dispenso global thread pool. When Momentum is built with
/// `MOMENTUM_SINGLE_THREADED`, every loop runs serially on the calling thread and dispenso is not
/// needed. The scheduling options below only affect the multithreaded build.

namespace momentum {

/// How a parallel loop divides its range among threads.
enum class ParallelChunking {
  /// Split the range into roughly equal contiguous pieces, one per thread.
  Static,
  /// Let threads steal work from each other; better for loops with uneven iteration costs.
  Adaptive,
};

/// Scheduling options for the parallel loops in this header. A single-threaded build ignores them
/// and passes each range-based loop the whole range as one subrange.
struct ParallelForOptions {
  /// Maximum number of threads to use, including the calling thread. Zero or one runs the loop on
  /// the calling thread.
  uint32_t maxThreads = std::numeric_limits<int32_t>::max();

  /// Minimum number of iterations a thread processes at a time.
  uint32_t minItemsPerChunk = 1;

  /// How the range is divided among threads. Ignored when `chunkSize` is nonzero.
  ParallelChunking chunking = ParallelChunking::Static;

  /// For the range-based loops only: when nonzero, divide the range into chunks of exactly this
  /// many iterations (the last chunk may be shorter). The per-index loops ignore it.
  size_t chunkSize = 0;
};

#if !defined(MOMENTUM_SINGLE_THREADED)
namespace detail {

[[nodiscard]] inline dispenso::ParForOptions toDispensoOptions(const ParallelForOptions& options) {
  dispenso::ParForOptions result;
  result.maxThreads = options.maxThreads;
  result.minItemsPerChunk = options.minItemsPerChunk;
  result.defaultChunking = options.chunking == ParallelChunking::Adaptive
      ? dispenso::ParForChunking::kAdaptive
      : dispenso::ParForChunking::kStatic;
  return result;
}

template <typename IntegerA, typename IntegerB>
[[nodiscard]] auto
makeDispensoRange(IntegerA begin, IntegerB end, const ParallelForOptions& options) {
  if (options.chunkSize != 0) {
    return dispenso::makeChunkedRange(begin, end, options.chunkSize);
  }
  return dispenso::makeChunkedRange(begin, end, toDispensoOptions(options).defaultChunking);
}

} // namespace detail
#endif

/// Calls `f(i)` for every `i` in `[begin, end)`, possibly in parallel.
///
/// @param begin First index.
/// @param end One past the last index.
/// @param f Callable invoked once per index; calls may run concurrently.
/// @param options Scheduling options.
template <typename IntegerA, typename IntegerB, typename F>
void parallelFor(IntegerA begin, IntegerB end, F&& f, const ParallelForOptions& options = {}) {
#if defined(MOMENTUM_SINGLE_THREADED)
  (void)options;
  using IndexT = std::common_type_t<IntegerA, IntegerB>;
  for (IndexT i = begin; i < static_cast<IndexT>(end); ++i) {
    f(i);
  }
#else
  dispenso::parallel_for(begin, end, std::forward<F>(f), detail::toDispensoOptions(options));
#endif
}

/// Calls `f(rangeBegin, rangeEnd)` on disjoint subranges that together cover `[begin, end)`,
/// possibly in parallel.
///
/// @param begin First index.
/// @param end One past the last index.
/// @param f Callable invoked once per subrange; calls may run concurrently.
/// @param options Scheduling options.
template <typename IntegerA, typename IntegerB, typename F>
void parallelForRange(IntegerA begin, IntegerB end, F&& f, const ParallelForOptions& options = {}) {
#if defined(MOMENTUM_SINGLE_THREADED)
  (void)options;
  using IndexT = std::common_type_t<IntegerA, IntegerB>;
  if (static_cast<IndexT>(begin) < static_cast<IndexT>(end)) {
    f(static_cast<IndexT>(begin), static_cast<IndexT>(end));
  }
#else
  dispenso::parallel_for(
      detail::makeDispensoRange(begin, end, options),
      std::forward<F>(f),
      detail::toDispensoOptions(options));
#endif
}

/// Calls `f(state, i)` for every `i` in `[begin, end)`, possibly in parallel, giving each thread
/// its own state.
///
/// `states` is cleared and refilled with one `makeState()` result per thread that takes part, so
/// the caller can combine them after the loop. An empty range leaves `states` unchanged.
///
/// @param states Container that receives the per-thread states; must support `clear()`,
///   `emplace_back()` and forward iteration (for example `std::vector` or `std::deque`).
/// @param makeState Callable returning a freshly initialized state.
/// @param begin First index.
/// @param end One past the last index.
/// @param f Callable invoked once per index with the current thread's state.
/// @param options Scheduling options.
template <
    typename StateContainer,
    typename StateGen,
    typename IntegerA,
    typename IntegerB,
    typename F>
void parallelForWithState(
    StateContainer& states,
    const StateGen& makeState,
    IntegerA begin,
    IntegerB end,
    F&& f,
    const ParallelForOptions& options = {}) {
#if defined(MOMENTUM_SINGLE_THREADED)
  (void)options;
  using IndexT = std::common_type_t<IntegerA, IntegerB>;
  if (!(static_cast<IndexT>(begin) < static_cast<IndexT>(end))) {
    return;
  }
  states.clear();
  states.emplace_back(makeState());
  auto& state = *states.begin();
  for (IndexT i = begin; i < static_cast<IndexT>(end); ++i) {
    f(state, i);
  }
#else
  dispenso::parallel_for(
      states, makeState, begin, end, std::forward<F>(f), detail::toDispensoOptions(options));
#endif
}

/// Calls `f(state, rangeBegin, rangeEnd)` on disjoint subranges that together cover
/// `[begin, end)`, possibly in parallel, giving each thread its own state.
///
/// `states` is filled as described for parallelForWithState().
///
/// @param states Container that receives the per-thread states.
/// @param makeState Callable returning a freshly initialized state.
/// @param begin First index.
/// @param end One past the last index.
/// @param f Callable invoked once per subrange with the current thread's state.
/// @param options Scheduling options.
template <
    typename StateContainer,
    typename StateGen,
    typename IntegerA,
    typename IntegerB,
    typename F>
void parallelForRangeWithState(
    StateContainer& states,
    const StateGen& makeState,
    IntegerA begin,
    IntegerB end,
    F&& f,
    const ParallelForOptions& options = {}) {
#if defined(MOMENTUM_SINGLE_THREADED)
  (void)options;
  using IndexT = std::common_type_t<IntegerA, IntegerB>;
  if (!(static_cast<IndexT>(begin) < static_cast<IndexT>(end))) {
    return;
  }
  states.clear();
  states.emplace_back(makeState());
  f(*states.begin(), static_cast<IndexT>(begin), static_cast<IndexT>(end));
#else
  dispenso::parallel_for(
      states,
      makeState,
      detail::makeDispensoRange(begin, end, options),
      std::forward<F>(f),
      detail::toDispensoOptions(options));
#endif
}

/// Number of worker threads available to the parallel loops, not counting the calling thread.
///
/// @return Zero in a single-threaded build.
[[nodiscard]] inline size_t parallelWorkerCount() {
#if defined(MOMENTUM_SINGLE_THREADED)
  return 0;
#else
  return dispenso::globalThreadPool().numThreads();
#endif
}

} // namespace momentum
