/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <momentum/common/maybe_atomic.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <type_traits>

using namespace momentum;

#if defined(MOMENTUM_SINGLE_THREADED)
static_assert(!std::is_same_v<MaybeAtomic<uint32_t>, std::atomic<uint32_t>>);
#else
static_assert(std::is_same_v<MaybeAtomic<uint32_t>, std::atomic<uint32_t>>);
#endif

TEST(MaybeAtomicTest, MatchesAtomicSemantics) {
  MaybeAtomic<uint32_t> value{5};
  EXPECT_EQ(value.fetch_add(3), 5u);
  EXPECT_EQ(++value, 9u);
  EXPECT_EQ(value++, 9u);
  EXPECT_EQ(value.load(std::memory_order_relaxed), 10u);

  uint32_t expected = 7;
  EXPECT_FALSE(value.compare_exchange_weak(expected, 20));
  EXPECT_EQ(expected, 10u);
  EXPECT_TRUE(value.compare_exchange_strong(expected, 20));
  EXPECT_EQ(static_cast<uint32_t>(value), 20u);

  EXPECT_EQ(value.exchange(1), 20u);
  value.store(2, std::memory_order_relaxed);
  EXPECT_EQ(value.fetch_sub(2), 2u);
  EXPECT_EQ(value.load(), 0u);

  MaybeAtomic<bool> flag{false};
  flag.store(true, std::memory_order_relaxed);
  EXPECT_TRUE(flag);

  // Arrays of counters are reset by assigning plain values, as the SIMD constraint containers do.
  std::array<MaybeAtomic<uint32_t>, 4> counters{};
  counters[2] = 3;
  std::fill_n(counters.begin(), counters.size(), 0);
  EXPECT_TRUE(std::all_of(counters.begin(), counters.end(), [](const auto& c) { return c == 0u; }));
}

TEST(MaybeAtomicTest, CompareExchangeMatchesStoredBits) {
  // A compare-exchange loop on a NaN must succeed on its first try, as it does for std::atomic.
  MaybeAtomic<float> value{std::numeric_limits<float>::quiet_NaN()};
  float expected = value.load();
  EXPECT_TRUE(value.compare_exchange_strong(expected, 1.0f));
  EXPECT_EQ(value.load(), 1.0f);
}
