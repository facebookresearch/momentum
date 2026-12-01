/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/common/aligned.h>
#include <momentum/common/checks.h>

#include <Eigen/Core>

#include <vector>

namespace momentum {

/// Reusable dense storage for Jacobian blocks that is kept zero between uses.
///
/// Error functions add their entries into zero-initialized storage and write only the leading
/// rows they report as used. Instead of zeroing the whole block before every use, the caller
/// zeroes just the rows that were written once it is done with them, so the cost scales with the
/// rows written rather than the rows reserved.
///
/// The view is stored contiguously in column-major order with no padding between columns, so a
/// block with few rows stays compact in memory however large earlier blocks were. Because every
/// entry outside the written rows is already zero, a view of any shape over the same storage is
/// zero as well. Storage grows to the largest size requested and is reused after that.
///
/// Typical use:
/// @code
///   scratch.resize(blockSize, numParameters);
///   errorFunction.getJacobian(..., scratch.mat(), ..., usedRows);
///   // ... consume scratch.mat().topRows(usedRows) ...
///   scratch.clearRows(usedRows);
/// @endcode
///
/// Thread safety: not thread-safe. Concurrent calls to any non-const method, or a non-const method
/// concurrent with any other access, are data races.
template <typename T>
class ScratchMatrix {
 public:
  /// Alignment in bytes of the storage, matching the `Eigen::Aligned128` maps returned below.
  static constexpr std::size_t kAlignment = 128;

  using MatrixType = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using VectorType = Eigen::Matrix<T, Eigen::Dynamic, 1>;

  /// Sets the size of the view returned by mat() and vec(); every entry of the view is zero.
  ///
  /// Reallocates only to grow. If the previous view was never cleared, for example because an
  /// exception skipped clearRows(), it is zeroed here in full.
  ///
  /// @param rows Number of rows in the view.
  /// @param cols Number of columns in the view; defaults to 1 (column vector).
  void resize(Eigen::Index rows, Eigen::Index cols = 1) {
    if (dirty_) {
      mat().setZero();
    }
    const auto size = static_cast<std::size_t>(rows * cols);
    if (size > data_.size()) {
      // Existing entries are all zero and new ones are value-initialized.
      data_.resize(size);
    }
    rows_ = rows;
    cols_ = cols;
    dirty_ = true;
  }

  /// Zeroes the first @p usedRows rows of the view, which must cover every row written since
  /// the last resize().
  void clearRows(Eigen::Index usedRows) {
    MT_CHECK(
        usedRows >= 0 && usedRows <= rows_,
        "usedRows {} is outside the {} rows of the view",
        usedRows,
        rows_);
    // Zeroing the whole view is a single contiguous pass, which beats a column-by-column pass
    // unless only a small fraction of the rows was used.
    if (4 * usedRows >= rows_) {
      mat().setZero();
    } else {
      mat().topRows(usedRows).setZero();
    }
    dirty_ = false;
  }

  [[nodiscard]] Eigen::Index rows() const {
    return rows_;
  }

  [[nodiscard]] Eigen::Index cols() const {
    return cols_;
  }

  /// The `rows() x cols()` view set by the last resize().
  Eigen::Map<MatrixType, Eigen::Aligned128> mat() {
    return Eigen::Map<MatrixType, Eigen::Aligned128>(data_.data(), rows_, cols_);
  }

  /// The first column of the view, for a scratch vector.
  Eigen::Map<VectorType, Eigen::Aligned128> vec() {
    return Eigen::Map<VectorType, Eigen::Aligned128>(data_.data(), rows_);
  }

 private:
  std::vector<T, AlignedAllocator<T, kAlignment>> data_;
  Eigen::Index rows_ = 0;
  Eigen::Index cols_ = 0;

  /// Whether the view may hold nonzero entries.
  bool dirty_ = false;
};

} // namespace momentum
