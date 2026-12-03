/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/solver/jtj_accumulator.h"

#include "momentum/common/checks.h"

#include <algorithm>
#include <array>
#include <type_traits>

namespace momentum {

namespace {

// Height of the JtJ micro-kernel block; a multiple of the SIMD width for float and double.
constexpr Eigen::Index kBlock = 8;

template <typename T, Eigen::Index kTileRows>
[[nodiscard]] bool hasNonZero(const T* values, Eigen::Index count) {
  if (count == kTileRows) {
    return (Eigen::Map<const Eigen::Array<T, kTileRows, 1>>(values) != T(0)).any();
  }
  return (Eigen::Map<const Eigen::Array<T, Eigen::Dynamic, 1>>(values, count) != T(0)).any();
}

} // namespace

template <typename T>
void JtJAccumulatorT<T>::accumulate(
    const Eigen::Ref<const MatrixX<T>>& jacobian,
    const Eigen::Ref<const VectorX<T>>& residual,
    Eigen::Ref<MatrixX<T>> jtj,
    Eigen::Ref<VectorX<T>> jtr) {
  accumulateImpl<T>(jacobian, residual, jtj, jtr);
}

template <typename T>
void JtJAccumulatorT<T>::accumulateFromFloat(
    const Eigen::Ref<const MatrixX<float>>& jacobian,
    const Eigen::Ref<const VectorX<float>>& residual,
    Eigen::Ref<MatrixX<T>> jtj,
    Eigen::Ref<VectorX<T>> jtr) {
  accumulateImpl<float>(jacobian, residual, jtj, jtr);
}

template <typename T>
template <typename InputScalar>
void JtJAccumulatorT<T>::accumulateImpl(
    const Eigen::Ref<const MatrixX<InputScalar>>& jacobian,
    const Eigen::Ref<const VectorX<InputScalar>>& residual,
    Eigen::Ref<MatrixX<T>> jtj,
    Eigen::Ref<VectorX<T>> jtr) {
  const Eigen::Index nRows = jacobian.rows();
  const Eigen::Index nCols = jacobian.cols();
  MT_CHECK(
      residual.size() == nRows, "residual size {} != jacobian rows {}", residual.size(), nRows);
  MT_CHECK(
      jtj.rows() == nCols && jtj.cols() == nCols && jtr.size() == nCols,
      "JtJ ({}x{}) and JtR ({}) must match the {} Jacobian columns",
      jtj.rows(),
      jtj.cols(),
      jtr.size(),
      nCols);
  if (nRows == 0 || nCols == 0) {
    return;
  }

  if (std::ssize(activeColumns_) < nCols) {
    activeColumns_.resize(nCols);
  }
  const Eigen::Index paddedCols = (nCols + kBlock - 1) / kBlock * kBlock;
  if (tile_.size() < kTileRows * paddedCols) {
    tile_.resize(kTileRows * paddedCols);
  }
  if (tileJtJ_.size() < paddedCols * paddedCols) {
    tileJtJ_.resize(paddedCols * paddedCols);
    tileJtR_.resize(paddedCols);
  }

  // Consecutive dense tiles are merged into one rank update.
  Eigen::Index denseStart = -1;
  const auto flushDense = [&](Eigen::Index end) {
    if (denseStart < 0) {
      return;
    }
    const auto rows = jacobian.middleRows(denseStart, end - denseStart);
    const auto rowResidual = residual.segment(denseStart, end - denseStart);
    if constexpr (std::is_same_v<InputScalar, T>) {
      jtj.template selfadjointView<Eigen::Lower>().rankUpdate(rows.transpose());
      jtr.noalias() += rows.transpose() * rowResidual;
    } else {
      const Eigen::Index n = end - denseStart;
      if (convertedRows_.rows() < n || convertedRows_.cols() != nCols) {
        convertedRows_.resize(std::max(n, convertedRows_.rows()), nCols);
        convertedResidual_.resize(convertedRows_.rows());
      }
      auto converted = convertedRows_.topRows(n);
      auto convertedResidual = convertedResidual_.head(n);
      converted = rows.template cast<T>();
      convertedResidual = rowResidual.template cast<T>();
      jtj.template selfadjointView<Eigen::Lower>().rankUpdate(converted.transpose());
      jtr.noalias() += converted.transpose() * convertedResidual;
    }
    denseStart = -1;
  };

  using Packet = Eigen::Matrix<T, kBlock, 1>;
  // Use enough sums to hide the FMA latency, but not so many that registers spill.
  constexpr Eigen::Index kCols = sizeof(T) == 4 ? 8 : 4;
  const InputScalar* const jacobianData = jacobian.data();
  const Eigen::Index colStride = jacobian.outerStride();

  for (Eigen::Index r0 = 0; r0 < nRows; r0 += kTileRows) {
    const Eigen::Index tileRows = std::min(kTileRows, nRows - r0);

    Eigen::Index nActive = 0;
    for (Eigen::Index c = 0; c < nCols; ++c) {
      if (hasNonZero<InputScalar, kTileRows>(jacobianData + c * colStride + r0, tileRows)) {
        activeColumns_[nActive++] = c;
      }
    }

    if (nActive == 0) {
      flushDense(r0);
      continue;
    }

    // Gathering and scattering cost more than the dense product once most columns are present.
    if (2 * nActive > nCols) {
      if (denseStart < 0) {
        denseStart = r0;
      }
      continue;
    }
    flushDense(r0);

    // Copy the active columns of the tile in row-major order. Pad each row with zeros to a
    // multiple of kBlock.
    const Eigen::Index rowStride = (nActive + kBlock - 1) / kBlock * kBlock;
    T* const tile = tile_.data();
    for (Eigen::Index r = 0; r < tileRows; ++r) {
      std::fill(tile + r * rowStride + nActive, tile + (r + 1) * rowStride, T(0));
    }
    for (Eigen::Index j = 0; j < nActive; ++j) {
      const InputScalar* src = jacobianData + activeColumns_[j] * colStride + r0;
      for (Eigen::Index r = 0; r < tileRows; ++r) {
        tile[r * rowStride + j] = static_cast<T>(src[r]);
      }
    }

    // Compute the lower triangle of the tile product in kBlock x kCols blocks. Each block is a
    // sum of row outer products. Its sums stay in registers for all the tile rows.
    T* const tileJtJ = tileJtJ_.data();
    for (Eigen::Index jb = 0; jb < nActive; jb += kCols) {
      for (Eigen::Index ib = jb / kBlock * kBlock; ib < nActive; ib += kBlock) {
        std::array<Packet, kCols> acc;
        for (auto& a : acc) {
          a.setZero();
        }
        for (Eigen::Index r = 0; r < tileRows; ++r) {
          const T* row = tile + r * rowStride;
          const Packet a = Eigen::Map<const Packet>(row + ib);
          for (Eigen::Index q = 0; q < kCols; ++q) {
            acc[q].noalias() += a * row[jb + q];
          }
        }
        for (Eigen::Index q = 0; q < kCols; ++q) {
          Eigen::Map<Packet>(tileJtJ + (jb + q) * rowStride + ib) = acc[q];
        }
      }
    }

    T* const tileJtR = tileJtR_.data();
    for (Eigen::Index ib = 0; ib < nActive; ib += kBlock) {
      Packet acc = Packet::Zero();
      for (Eigen::Index r = 0; r < tileRows; ++r) {
        acc.noalias() +=
            Eigen::Map<const Packet>(tile + r * rowStride + ib) * static_cast<T>(residual(r0 + r));
      }
      Eigen::Map<Packet>(tileJtR + ib) = acc;
    }

    // activeColumns_ is increasing, so the lower triangle maps to the lower triangle of jtj.
    for (Eigen::Index j = 0; j < nActive; ++j) {
      const Eigen::Index cj = activeColumns_[j];
      const T* src = tileJtJ + j * rowStride;
      for (Eigen::Index i = j; i < nActive; ++i) {
        jtj(activeColumns_[i], cj) += src[i];
      }
      jtr(cj) += tileJtR[j];
    }
  }
  flushDense(nRows);
}

template class JtJAccumulatorT<float>;
template class JtJAccumulatorT<double>;

} // namespace momentum
