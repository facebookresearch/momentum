/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/math/types.h>

#include <vector>

namespace momentum {

/// Adds up JᵀJ and Jᵀr from dense Jacobian rows and skips the zero entries.
///
/// Skeleton Jacobians are mostly zero. A joint constraint depends only on the parameters of its
/// ancestor joints, so a row of a full-body Jacobian has about 10-20% of its entries set.
///
/// The rows go in tiles of kTileRows rows. For each tile:
/// - Columns that are zero over the whole tile are dropped.
/// - The other columns are copied into a small buffer.
/// - Their product is added to the matching entries of JᵀJ.
///
/// Tiles where most columns are set use a dense rank update.
///
/// Only exact zeros are skipped. For finite input, the result is the dense product up to the order
/// of the float sums. A NaN or Inf Jacobian entry is never skipped, so it reaches JᵀJ and Jᵀr. A
/// skipped zero entry adds nothing, even when its residual is NaN or Inf. The dense product gives
/// 0 * NaN = NaN there. The error still shows that residual, as the solvers compute the error
/// from all residuals.
///
/// The accumulator keeps its scratch buffers. Calls stop to allocate once the buffers reach the
/// problem size.
template <typename T>
class JtJAccumulatorT {
 public:
  /// Number of Jacobian rows per tile.
  static constexpr Eigen::Index kTileRows = 16;

  /// Adds JᵀJ to the lower triangle of `jtj` and Jᵀr to `jtr`.
  ///
  /// The upper triangle of `jtj` is not referenced.
  /// @param[in] jacobian Jacobian rows; its column count must match the size of `jtj` and `jtr`.
  /// @param[in] residual Residuals for the Jacobian rows.
  /// @param[in,out] jtj Square matrix whose lower triangle receives JᵀJ.
  /// @param[in,out] jtr Vector that receives Jᵀr.
  void accumulate(
      const Eigen::Ref<const MatrixX<T>>& jacobian,
      const Eigen::Ref<const VectorX<T>>& residual,
      Eigen::Ref<MatrixX<T>> jtj,
      Eigen::Ref<VectorX<T>> jtr);

  /// Same as `accumulate()` for a float Jacobian, with the products formed in T.
  ///
  /// Used to build double-precision normal equations from float Jacobian rows.
  void accumulateFromFloat(
      const Eigen::Ref<const MatrixX<float>>& jacobian,
      const Eigen::Ref<const VectorX<float>>& residual,
      Eigen::Ref<MatrixX<T>> jtj,
      Eigen::Ref<VectorX<T>> jtr);

 private:
  template <typename InputScalar>
  void accumulateImpl(
      const Eigen::Ref<const MatrixX<InputScalar>>& jacobian,
      const Eigen::Ref<const VectorX<InputScalar>>& residual,
      Eigen::Ref<MatrixX<T>> jtj,
      Eigen::Ref<VectorX<T>> jtr);

  /// Dense row runs of a float Jacobian converted to T, for accumulateFromFloat(); only the top
  /// rows are used.
  MatrixX<T> convertedRows_;
  VectorX<T> convertedResidual_;

  /// Indices of the columns that are nonzero in the current tile.
  std::vector<Eigen::Index> activeColumns_;

  /// Gathered tile in row-major order: row `r` starts at `r * activeColumns_.size()`.
  VectorX<T> tile_;

  /// Compact tile product, column-major with the padded row length as column stride.
  VectorX<T> tileJtJ_;

  /// Compact tile gradient.
  VectorX<T> tileJtR_;
};

} // namespace momentum
