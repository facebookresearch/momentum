/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <span>
#include <vector>

namespace momentum {

/// Online Householder QR for least-squares problems whose matrix rows are mostly zero.
///
/// Solves the damped least-squares problem
/// \code
///   min || [ lambda * I ] x - [ 0 ] ||^2
///       || [     A      ]     [ b ] ||
/// \endcode
/// with the same contract as `OnlineHouseholderQR`: rows are added incrementally, R and
/// `y = Q^T b` are kept up to date, and `result()` back-substitutes for x.
///
/// Rows are processed in tiles of kTileRows rows. For each tile, only the unknowns that the tile
/// touches, plus the unknowns that R couples to them (the fill of the Householder updates), take
/// part in the update: they are gathered into a compact dense problem, reduced, and scattered back
/// into R and y. The sparsity pattern of R is tracked per row, so the cost of a tile depends on how
/// many unknowns it couples rather than on the total number of unknowns. Only exact zeros are
/// skipped, so the result equals dense Householder QR up to rounding.
///
/// Fill depends on the order of the unknowns. For skeletal problems, ordering the unknowns that
/// affect the fewest rows first (leaf joints before their ancestors) keeps R sparse.
template <typename T>
class SparseOnlineHouseholderQR {
 public:
  using MatrixType = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using VectorType = Eigen::Matrix<T, Eigen::Dynamic, 1>;

  /// Number of rows reduced together.
  static constexpr Eigen::Index kTileRows = 32;

  /// Constructs a solver for @p n unknowns with damping @p lambda.
  explicit SparseOnlineHouseholderQR(Eigen::Index n = 0, T lambda = T(0));

  /// Drops all rows added so far and sets the solver up for @p n unknowns.
  void reset(Eigen::Index n, T lambda = T(0));

  /// Adds the rows of @p A and @p b to the factorization.
  ///
  /// Unknown @c k corresponds to column `columns[k]` of @p A; other columns of @p A are ignored.
  /// @param[in] A Matrix rows; neither @p A nor @p b is modified.
  /// @param[in] columns Column of @p A for each unknown; its size must equal the number of
  /// unknowns.
  /// @param[in] b Right-hand side for the rows of @p A.
  void add(
      const Eigen::Ref<const MatrixType>& A,
      std::span<const Eigen::Index> columns,
      const Eigen::Ref<const VectorType>& b);

  /// Solves `R * x = y` and returns x.
  [[nodiscard]] VectorType result() const;

  /// @return `A^T * b` for the rows added so far, computed as `R^T * y`.
  [[nodiscard]] VectorType At_times_b() const;

  /// @return Upper-triangular R factor of the rows added so far.
  [[nodiscard]] const MatrixType& R() const {
    return R_;
  }

  /// @return The transformed right-hand side `Q^T * b` (top @c n entries).
  [[nodiscard]] const VectorType& y() const {
    return y_;
  }

 private:
  template <Eigen::Index kRows>
  void addTile(
      const Eigen::Ref<const MatrixType>& A,
      std::span<const Eigen::Index> columns,
      const Eigen::Ref<const VectorType>& b,
      Eigen::Index rowStart,
      Eigen::Index tileRows);

  MatrixType R_;
  VectorType y_;

  /// For each row of R, a bitmask of the columns right of the diagonal that may be nonzero.
  std::vector<uint64_t> rowPatterns_;
  Eigen::Index wordsPerRow_ = 0;

  // Scratch buffers, sized in reset() so that adding rows does not allocate.
  std::vector<uint64_t> tileMask_;
  std::vector<Eigen::Index> tileUnknowns_;
  VectorType tileR_;
  VectorType tileA_;
  VectorType reflector_;
};

} // namespace momentum
