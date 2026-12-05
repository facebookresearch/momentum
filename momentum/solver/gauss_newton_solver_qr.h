/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/math/online_householder_qr.h>
#include <momentum/math/scratch_matrix.h>
#include <momentum/math/sparse_online_householder_qr.h>
#include <momentum/solver/fwd.h>
#include <momentum/solver/gauss_newton_solver.h>
#include <momentum/solver/solver_function.h>

#include <Eigen/Core>

#include <vector>

namespace momentum {

/// Gauss-Newton solver with QR decomposition specific options
struct GaussNewtonSolverQROptions : GaussNewtonSolverBaseOptions {
  /// Factors the whole Jacobian at once with a QR that skips zero entries
  ///
  /// The parameters go in order of how many Jacobian rows they touch. This keeps R sparse for a
  /// skeleton. The step is the dense QR step up to float rounding. It is faster when most entries
  /// are zero, but it stores the whole Jacobian at once.
  bool useSparseQR = false;

  GaussNewtonSolverQROptions() = default;

  /* implicit */ GaussNewtonSolverQROptions(const SolverOptions& baseOptions)
      : GaussNewtonSolverBaseOptions(baseOptions) {}
};

template <typename T>
class GaussNewtonSolverQRT : public SolverT<T> {
 public:
  GaussNewtonSolverQRT(const SolverOptions& options, SolverFunctionT<T>* solver);
  ~GaussNewtonSolverQRT() override;
  GaussNewtonSolverQRT(const GaussNewtonSolverQRT&) = delete;
  GaussNewtonSolverQRT& operator=(const GaussNewtonSolverQRT&) = delete;
  GaussNewtonSolverQRT(GaussNewtonSolverQRT&&) noexcept = default;
  GaussNewtonSolverQRT& operator=(GaussNewtonSolverQRT&&) noexcept = default;

  [[nodiscard]] std::string_view getName() const override;

  void setOptions(const SolverOptions& options) final;

 protected:
  void doIteration() final;
  void initializeSolver() final;

 private:
  /// Computes the whole Jacobian, picks the order from its sparsity, and factors it with
  /// sparseQrSolver_. Returns the error.
  double factorizeSparse(Eigen::Index nFullParams);

  /// Jacobian rows: one chunk of blocks for the dense QR, or all blocks for the sparse QR. They
  /// stay zero between steps.
  ScratchMatrix<T> jacobian_;
  ScratchMatrix<T> residual_;

  /// Enabled parameters in the order of the factorization. The dense QR uses index order. The
  /// sparse QR puts first the parameters that touch the fewest rows, to keep R sparse on a
  /// skeleton.
  std::vector<Eigen::Index> factorizationOrder_;
  std::vector<Eigen::Index> rowCounts_;

  OnlineHouseholderQR<T> qrSolver_;
  SparseOnlineHouseholderQR<T> sparseQrSolver_;

  Eigen::VectorX<T> subsetDelta_;
  Eigen::VectorX<T> searchDir_;
  Eigen::VectorX<T> parametersOrig_;

  float regularization_;
  bool doLineSearch_;
  bool useSparseQR_;
};

} // namespace momentum
