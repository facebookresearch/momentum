/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/math/sparse_online_householder_qr.h"

#include "momentum/common/checks.h"
#include "momentum/common/profile.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace momentum {

namespace {

constexpr Eigen::Index kBitsPerWord = 64;

template <typename T, Eigen::Index kTileRows>
[[nodiscard]] bool hasNonZero(const T* values, Eigen::Index count) {
  if (count == kTileRows) {
    return (Eigen::Map<const Eigen::Array<T, kTileRows, 1>>(values) != T(0)).any();
  }
  return (Eigen::Map<const Eigen::Array<T, Eigen::Dynamic, 1>>(values, count) != T(0)).any();
}

/// Mask of the bits above @p bit within its word.
[[nodiscard]] uint64_t bitsAbove(Eigen::Index bit) {
  return ~((uint64_t(2) << (bit % kBitsPerWord)) - 1);
}

} // namespace

template <typename T>
SparseOnlineHouseholderQR<T>::SparseOnlineHouseholderQR(Eigen::Index n, T lambda) {
  reset(n, lambda);
}

template <typename T>
void SparseOnlineHouseholderQR<T>::reset(Eigen::Index n, T lambda) {
  R_.setZero(n, n);
  R_.diagonal().setConstant(lambda);
  y_.setZero(n);

  wordsPerRow_ = (n + kBitsPerWord - 1) / kBitsPerWord;
  rowPatterns_.assign(n * wordsPerRow_, 0);

  tileMask_.resize(wordsPerRow_);
  tileUnknowns_.resize(n);
  tileR_.resize(n * (n + 1));
  tileA_.resize(kTileRows * (n + 1));
}

template <typename T>
void SparseOnlineHouseholderQR<T>::add(
    const Eigen::Ref<const MatrixType>& A,
    std::span<const Eigen::Index> columns,
    const Eigen::Ref<const VectorType>& b) {
  MT_PROFILE_FUNCTION();
  MT_CHECK(
      std::ssize(columns) == R_.cols(),
      "{} column indices for {} unknowns",
      columns.size(),
      R_.cols());
  MT_CHECK(A.rows() == b.size(), "{} rows but {} residuals", A.rows(), b.size());
  for (const auto c : columns) {
    MT_CHECK(c >= 0 && c < A.cols(), "Column index {} out of range [0, {})", c, A.cols());
  }

  for (Eigen::Index rowStart = 0; rowStart < A.rows(); rowStart += kTileRows) {
    // A short last tile uses a smaller kernel to limit the work on padding rows.
    const Eigen::Index tileRows = std::min(kTileRows, A.rows() - rowStart);
    if (tileRows > kTileRows / 2) {
      addTile<kTileRows>(A, columns, b, rowStart, tileRows);
    } else if (tileRows > kTileRows / 4) {
      addTile<kTileRows / 2>(A, columns, b, rowStart, tileRows);
    } else {
      addTile<kTileRows / 4>(A, columns, b, rowStart, tileRows);
    }
  }
}

template <typename T>
template <Eigen::Index kRows>
void SparseOnlineHouseholderQR<T>::addTile(
    const Eigen::Ref<const MatrixType>& A,
    std::span<const Eigen::Index> columns,
    const Eigen::Ref<const VectorType>& b,
    Eigen::Index rowStart,
    Eigen::Index tileRows) {
  const Eigen::Index n = R_.cols();
  const Eigen::Index nWords = wordsPerRow_;

  // Unknowns with a nonzero entry in the tile.
  std::ranges::fill(tileMask_, 0);
  bool anyNonZero = false;
  for (Eigen::Index k = 0; k < n; ++k) {
    if (hasNonZero<T, kRows>(A.data() + columns[k] * A.outerStride() + rowStart, tileRows)) {
      tileMask_[k / kBitsPerWord] |= uint64_t(1) << (k % kBitsPerWord);
      anyNonZero = true;
    }
  }
  if (!anyNonZero) {
    // All-zero rows leave R and y unchanged.
    return;
  }

  // Add the fill. The step for unknown k mixes row k of R into the tile, so each unknown that row k
  // touches joins the update. Patterns hold only columns right of the diagonal. Thus one pass in
  // increasing order finds all of them.
  Eigen::Index nUnknowns = 0;
  for (Eigen::Index word = 0; word < nWords; ++word) {
    uint64_t bits = tileMask_[word];
    while (bits != 0) {
      const Eigen::Index k = word * kBitsPerWord + std::countr_zero(bits);
      const uint64_t* pattern = rowPatterns_.data() + k * nWords;
      for (Eigen::Index u = word; u < nWords; ++u) {
        tileMask_[u] |= pattern[u];
      }
      tileUnknowns_[nUnknowns++] = k;
      bits = tileMask_[word] & bitsAbove(k);
    }
  }
  const Eigen::Index s = nUnknowns;

  // Copy the coupled part of [R | y] and of the tile rows [A | b]:
  // - [R | y] is row-major, with y in the last column.
  // - [A | b] is column-major and padded with zero rows to kRows. The reflections keep these rows
  //   at zero, so they do not change the result.
  using Column = Eigen::Matrix<T, kRows, 1>;
  const Eigen::Index rStride = s + 1;
  T* const tileR = tileR_.data();
  T* const tileA = tileA_.data();
  for (Eigen::Index i = 0; i < s; ++i) {
    const Eigen::Index ki = tileUnknowns_[i];
    for (Eigen::Index j = i; j < s; ++j) {
      tileR[i * rStride + j] = R_(ki, tileUnknowns_[j]);
    }
    tileR[i * rStride + s] = y_(ki);

    auto dst = Eigen::Map<Column>(tileA + i * kRows);
    dst.setZero();
    dst.head(tileRows) =
        Eigen::Map<const VectorType>(A.data() + columns[ki] * A.outerStride() + rowStart, tileRows);
  }
  {
    auto dst = Eigen::Map<Column>(tileA + s * kRows);
    dst.setZero();
    dst.head(tileRows) = b.segment(rowStart, tileRows);
  }

  // Make [R | y; A | b] upper triangular with one Householder reflection for each column. This is
  // the same as in OnlineHouseholderQR. See Golub and van Loan, Matrix Computations 4e, 5.1.1.
  for (Eigen::Index i = 0; i < s; ++i) {
    Column v = Eigen::Map<const Column>(tileA + i * kRows);
    const T sigma = v.squaredNorm();
    if (sigma == 0) {
      continue;
    }
    T* const rRow = tileR + i * rStride;
    const T x1 = rRow[i];
    const T mu = std::sqrt(x1 * x1 + sigma);
    const T v1 = (x1 <= 0) ? (x1 - mu) : (-sigma / (x1 + mu));
    const T beta = T(2) * v1 * v1 / (sigma + v1 * v1);
    if (beta == 0) {
      // v1 underflowed: the column is too small to change R, and dividing by v1 would give Inf.
      continue;
    }
    v /= v1;
    rRow[i] = mu;

    // Apply (I - beta [1; v] [1; v]^T) to the trailing columns, including [y; b].
    for (Eigen::Index j = i + 1; j <= s; ++j) {
      auto aj = Eigen::Map<Column>(tileA + j * kRows);
      const T w = beta * (rRow[j] + v.dot(aj));
      rRow[j] -= w;
      aj.noalias() -= w * v;
    }
  }

  // Scatter back and record the new couplings.
  for (Eigen::Index i = 0; i < s; ++i) {
    const Eigen::Index ki = tileUnknowns_[i];
    for (Eigen::Index j = i; j < s; ++j) {
      R_(ki, tileUnknowns_[j]) = tileR[i * rStride + j];
    }
    y_(ki) = tileR[i * rStride + s];

    uint64_t* pattern = rowPatterns_.data() + ki * nWords;
    const Eigen::Index kiWord = ki / kBitsPerWord;
    pattern[kiWord] |= tileMask_[kiWord] & bitsAbove(ki);
    for (Eigen::Index u = kiWord + 1; u < nWords; ++u) {
      pattern[u] |= tileMask_[u];
    }
  }
}

template <typename T>
typename SparseOnlineHouseholderQR<T>::VectorType SparseOnlineHouseholderQR<T>::result() const {
  return R_.template triangularView<Eigen::Upper>().solve(y_);
}

template <typename T>
typename SparseOnlineHouseholderQR<T>::VectorType SparseOnlineHouseholderQR<T>::At_times_b() const {
  return R_.template triangularView<Eigen::Upper>().transpose() * y_;
}

template class SparseOnlineHouseholderQR<float>;
template class SparseOnlineHouseholderQR<double>;

} // namespace momentum
