/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/character_solver/fwd.h>
#include <momentum/math/online_householder_qr.h>
#include <momentum/math/scratch_matrix.h>
#include <momentum/solver/gauss_newton_solver.h>
#include <momentum/solver/solver_function.h>

#include <Eigen/Core>

namespace momentum {

/// Gauss-Newton solver with QR decomposition specific options
struct GaussNewtonSolverQROptions : GaussNewtonSolverBaseOptions {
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
  ScratchMatrix<T> jacobian_;
  ScratchMatrix<T> residual_;

  OnlineHouseholderQR<T> qrSolver_;

  float regularization_;
  bool doLineSearch_;
};

} // namespace momentum
