/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <cstring>
#include <type_traits>

namespace momentum {

#if defined(MOMENTUM_SINGLE_THREADED)

/// A plain value with the subset of the `std::atomic` interface that Momentum uses.
///
/// Momentum is built with `MOMENTUM_SINGLE_THREADED` defined, so it never touches this value from
/// more than one thread and needs no atomic instructions. Memory-order arguments are accepted for
/// source compatibility and ignored. Code that shares Momentum objects between threads must
/// synchronize access itself.
template <typename T>
class MaybeAtomic {
  static_assert(std::is_trivially_copyable_v<T>, "MaybeAtomic requires a trivially copyable type");

 public:
  constexpr MaybeAtomic() noexcept = default;

  // NOLINTNEXTLINE(google-explicit-constructor): mirrors std::atomic's implicit constructor
  constexpr MaybeAtomic(T desired) noexcept : value_(desired) {}

  MaybeAtomic(const MaybeAtomic&) = delete;
  MaybeAtomic& operator=(const MaybeAtomic&) = delete;

  T operator=(T desired) noexcept {
    value_ = desired;
    return desired;
  }

  // NOLINTNEXTLINE(google-explicit-constructor): mirrors std::atomic's implicit load
  operator T() const noexcept {
    return value_;
  }

  [[nodiscard]] T load(std::memory_order /*order*/ = std::memory_order_seq_cst) const noexcept {
    return value_;
  }

  void store(T desired, std::memory_order /*order*/ = std::memory_order_seq_cst) noexcept {
    value_ = desired;
  }

  T exchange(T desired, std::memory_order /*order*/ = std::memory_order_seq_cst) noexcept {
    const T previous = value_;
    value_ = desired;
    return previous;
  }

  bool compare_exchange_weak(
      T& expected,
      T desired,
      std::memory_order order = std::memory_order_seq_cst) noexcept {
    return compare_exchange_strong(expected, desired, order);
  }

  bool compare_exchange_strong(
      T& expected,
      T desired,
      std::memory_order /*order*/ = std::memory_order_seq_cst) noexcept {
    // Like std::atomic, compare the stored bits rather than using operator==, so that a value
    // such as NaN matches itself.
    if (std::memcmp(&value_, &expected, sizeof(T)) == 0) {
      value_ = desired;
      return true;
    }
    expected = value_;
    return false;
  }

  T fetch_add(T arg, std::memory_order /*order*/ = std::memory_order_seq_cst) noexcept
    requires std::is_integral_v<T>
  {
    const T previous = value_;
    value_ += arg;
    return previous;
  }

  T fetch_sub(T arg, std::memory_order /*order*/ = std::memory_order_seq_cst) noexcept
    requires std::is_integral_v<T>
  {
    const T previous = value_;
    value_ -= arg;
    return previous;
  }

  T operator++() noexcept
    requires std::is_integral_v<T>
  {
    return ++value_;
  }

  T operator++(int) noexcept
    requires std::is_integral_v<T>
  {
    return value_++;
  }

  T operator--() noexcept
    requires std::is_integral_v<T>
  {
    return --value_;
  }

  T operator--(int) noexcept
    requires std::is_integral_v<T>
  {
    return value_--;
  }

  T operator+=(T arg) noexcept
    requires std::is_integral_v<T>
  {
    return value_ += arg;
  }

  T operator-=(T arg) noexcept
    requires std::is_integral_v<T>
  {
    return value_ -= arg;
  }

 private:
  T value_{};
};

#else

/// `std::atomic<T>`, or a plain value when Momentum is built with `MOMENTUM_SINGLE_THREADED`.
///
/// Use this for state that Momentum only needs to synchronize because it runs work on several
/// threads. Single-threaded builds replace it with a non-atomic type that has the same interface.
template <typename T>
using MaybeAtomic = std::atomic<T>;

#endif

} // namespace momentum
