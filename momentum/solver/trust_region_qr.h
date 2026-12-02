/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/math/online_householder_qr.h>
#include <momentum/math/scratch_matrix.h>
#include <momentum/solver/fwd.h>
#include <momentum/solver/solver.h>
#include <momentum/solver/solver_function.h>

#include <Eigen/Core>

#include <vector>

namespace momentum {

/// Trust Region with QR decomposition specific options
struct TrustRegionQROptions : SolverOptions {
  /// Trust region radius parameter for the Trust Region solver with QR decomposition.
  float trustRegionRadius_ = 1.0f;

  TrustRegionQROptions() = default;

  /* implicit */ TrustRegionQROptions(const SolverOptions& baseOptions)
      : SolverOptions(baseOptions) {
    // Empty
  }
};

namespace detail {

/// Trust region subproblem for the Gauss-Newton model of a least-squares error r^T*r.
///
/// Given the QR factorization J = Q*R of the Jacobian and y = Q^T*r, the regularized step p(lambda)
/// solves (R^T*R + lambda*I) * p = R^T*y.  The constructor reduces R = U*B*V^T with B upper
/// bidiagonal, after which p(lambda) = V*w(lambda) costs O(n) for any lambda; steps are kept in
/// these bidiagonal coordinates w until they are applied.  ||p|| = ||w|| since V is orthogonal.
template <typename T>
class TrustRegionSubproblem {
 public:
  /// @param R Upper triangular n x n factor of the Jacobian, n >= 1.
  /// @param y Q^T times the residual.
  TrustRegionSubproblem(const Eigen::MatrixX<T>& R, const Eigen::VectorX<T>& y);

  /// Computes w(lambda), the step for regularization lambda >= 0 in bidiagonal coordinates.
  void solve(T lambda, Eigen::VectorX<T>& w);

  /// Finds the smallest lambda >= lambdaStart (to 1%) whose step has ||p|| <= radius, using
  /// Newton's method on 1/||p(lambda)|| (Nocedal/Wright section 4.3).
  ///
  /// Lambda only increases, so the result is a valid lambdaStart for any smaller radius.
  /// @param[out] w The step for the returned lambda, in bidiagonal coordinates.
  /// @return The regularization lambda.
  T findLambda(T radius, T lambdaStart, Eigen::VectorX<T>& w);

  /// Decrease of the model error r^T*r - ||R*p - y||^2 for the step p = V*w.
  [[nodiscard]] T predictedDecrease(const Eigen::VectorX<T>& w) const;

  /// Converts a step from bidiagonal coordinates to parameter space, p = V*w.
  [[nodiscard]] Eigen::VectorX<T> parameterStep(const Eigen::VectorX<T>& w) const;

 private:
  Eigen::MatrixX<T> leftV_; // Column k: Householder vector of H_k (rows k..n-1).
  Eigen::VectorX<T> leftBeta_;
  Eigen::MatrixX<T> rightV_; // Column k: Householder vector of G_k (rows k+1..n-1).
  Eigen::VectorX<T> rightBeta_;
  Eigen::VectorX<T> d_; // Diagonal of B.
  Eigen::VectorX<T> e_; // Superdiagonal of B.
  Eigen::VectorX<T> b_; // U^T*y.
  Eigen::VectorX<T> Btb_; // B^T*b = V^T*R^T*y.
  Eigen::VectorX<T> dHat_; // Diagonal of the factor of B^T*B + lambda*I from the last solve().
  Eigen::VectorX<T> eHat_; // Superdiagonal of that factor.
};

} // namespace detail

/// Trust region solver for least-squares problems that factors the Jacobian with an online QR.
///
/// Works with any SolverFunctionT that implements the block-wise Jacobian interface. Blocks are
/// folded into the QR factorization in chunks of a few hundred rows as they are computed, so the
/// full Jacobian is never stored.
template <typename T>
class TrustRegionQRT : public SolverT<T> {
 public:
  TrustRegionQRT(const SolverOptions& options, SolverFunctionT<T>* solverFun);

  [[nodiscard]] std::string_view getName() const override;

  void setOptions(const SolverOptions& options) final;

  void iter() {
    doIteration();
    this->iteration_++;
  }

  void init() {
    this->iteration_ = 0;
    initializeSolver();
  }

  Eigen::VectorX<T> getP() {
    return this->parameters_;
  }

 protected:
  void doIteration() final;
  void initializeSolver() final;

 private:
  /// Factors the Jacobian of the enabled parameters into qrSolver_ and returns the error.
  double accumulateJacobianQR();

  /// Updates the trust region radius from the ratio of actual to predicted decrease of a step.
  void updateTrustRegionRadius(T rho, T stepNorm);

  [[nodiscard]] Eigen::VectorX<T> subsetToFullVector(const Eigen::VectorX<T>& vSubset) const;

  ScratchMatrix<T> jacobian_;
  ScratchMatrix<T> residual_;

  std::vector<Eigen::Index> enabledParameters_;
  OnlineHouseholderQR<T> qrSolver_;
  Eigen::VectorX<T> w_;

  T trustRegionRadius_;
  T maxTrustRegionRadius_ = 10.0;
  T curTrustRegionRadius_ = 1.0;
};

} // namespace momentum
