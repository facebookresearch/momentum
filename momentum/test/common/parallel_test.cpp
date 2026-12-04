/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <momentum/common/parallel.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <numeric>
#include <thread>
#include <vector>

using namespace momentum;

namespace {

constexpr size_t kNumItems = 1000;

std::vector<ParallelForOptions> schedulingVariants() {
  ParallelForOptions adaptive;
  adaptive.chunking = ParallelChunking::Adaptive;
  adaptive.minItemsPerChunk = 16;

  ParallelForOptions fixedChunks;
  fixedChunks.chunkSize = 7;

  ParallelForOptions callingThreadOnly;
  callingThreadOnly.maxThreads = 0;

  return {ParallelForOptions{}, adaptive, fixedChunks, callingThreadOnly};
}

void expectEachIndexVisitedOnce(const std::deque<std::atomic<uint32_t>>& visits) {
  for (size_t i = 0; i < visits.size(); ++i) {
    ASSERT_EQ(visits[i].load(), 1u) << "index " << i;
  }
}

} // namespace

TEST(ParallelTest, LoopsVisitEachIndexExactlyOnce) {
  const auto variants = schedulingVariants();
  for (size_t iVariant = 0; iVariant < variants.size(); ++iVariant) {
    SCOPED_TRACE(::testing::Message() << "scheduling variant " << iVariant);
    const ParallelForOptions& options = variants[iVariant];

    {
      std::deque<std::atomic<uint32_t>> visits(kNumItems);
      parallelFor(0, kNumItems, [&](size_t i) { ++visits[i]; }, options);
      expectEachIndexVisitedOnce(visits);
    }

    {
      std::deque<std::atomic<uint32_t>> visits(kNumItems);
      parallelForRange(
          0,
          kNumItems,
          [&](size_t rangeBegin, size_t rangeEnd) {
            for (size_t i = rangeBegin; i < rangeEnd; ++i) {
              ++visits[i];
            }
          },
          options);
      expectEachIndexVisitedOnce(visits);
    }

    // Each thread counts the indices it handled; the counts must add up to the range size.
    {
      std::deque<std::atomic<uint32_t>> visits(kNumItems);
      std::vector<size_t> counts;
      parallelForWithState(
          counts,
          [] { return size_t{0}; },
          0,
          kNumItems,
          [&](size_t& count, size_t i) {
            ++visits[i];
            ++count;
          },
          options);
      expectEachIndexVisitedOnce(visits);
      EXPECT_FALSE(counts.empty());
      EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), size_t{0}), kNumItems);
    }

    {
      std::deque<std::atomic<uint32_t>> visits(kNumItems);
      std::vector<size_t> counts;
      parallelForRangeWithState(
          counts,
          [] { return size_t{0}; },
          0,
          kNumItems,
          [&](size_t& count, size_t rangeBegin, size_t rangeEnd) {
            for (size_t i = rangeBegin; i < rangeEnd; ++i) {
              ++visits[i];
            }
            count += rangeEnd - rangeBegin;
          },
          options);
      expectEachIndexVisitedOnce(visits);
      EXPECT_FALSE(counts.empty());
      EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), size_t{0}), kNumItems);
    }
  }
}

TEST(ParallelTest, EmptyRangeCallsNothingAndKeepsStates) {
  std::atomic<uint32_t> calls{0};
  parallelFor(5, 5, [&](int) { ++calls; });
  parallelForRange(5, 5, [&](int, int) { ++calls; });

  const std::vector<int> originalStates = {42};
  std::vector<int> states = originalStates;
  parallelForWithState(states, [] { return 0; }, 5, 5, [&](int&, int) { ++calls; });
  parallelForRangeWithState(states, [] { return 0; }, 5, 5, [&](int&, int, int) { ++calls; });

  EXPECT_EQ(calls.load(), 0u);
  EXPECT_EQ(states, originalStates);
}

TEST(ParallelTest, ZeroMaxThreadsRunsOnCallingThread) {
  const auto callingThread = std::this_thread::get_id();
  std::atomic<bool> ranElsewhere{false};
  ParallelForOptions options;
  options.maxThreads = 0;

  std::vector<int> states;
  parallelForWithState(
      states,
      [] { return 0; },
      0,
      kNumItems,
      [&](int& /*state*/, size_t /*i*/) {
        if (std::this_thread::get_id() != callingThread) {
          ranElsewhere = true;
        }
      },
      options);

  EXPECT_FALSE(ranElsewhere.load());
  EXPECT_EQ(states.size(), 1u);
}

#if defined(MOMENTUM_SINGLE_THREADED)
TEST(ParallelTest, SingleThreadedBuildRunsSeriallyOnCallingThread) {
  EXPECT_EQ(parallelWorkerCount(), 0u);

  const auto callingThread = std::this_thread::get_id();
  std::vector<size_t> visitOrder;
  parallelFor(0, kNumItems, [&](size_t i) {
    EXPECT_EQ(std::this_thread::get_id(), callingThread);
    visitOrder.push_back(i);
  });
  std::vector<size_t> expectedOrder(kNumItems);
  std::iota(expectedOrder.begin(), expectedOrder.end(), size_t{0});
  EXPECT_EQ(visitOrder, expectedOrder);

  ParallelForOptions fixedChunks;
  fixedChunks.chunkSize = 7;
  std::vector<std::pair<size_t, size_t>> subranges;
  parallelForRange(
      0,
      kNumItems,
      [&](size_t rangeBegin, size_t rangeEnd) { subranges.emplace_back(rangeBegin, rangeEnd); },
      fixedChunks);
  const std::vector<std::pair<size_t, size_t>> expectedSubranges = {{0, kNumItems}};
  EXPECT_EQ(subranges, expectedSubranges);
}
#endif
