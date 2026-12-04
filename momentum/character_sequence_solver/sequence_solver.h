/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/character/fwd.h>
#include <momentum/character_sequence_solver/fwd.h>
#include <momentum/character_sequence_solver/sequence_solver_base.h>
#include <momentum/common/fwd.h>
#include <momentum/math/fwd.h>
#include <momentum/math/online_householder_qr.h>

#include <functional>
#include <span>

namespace momentum {

/// Sequence solver specific options
struct SequenceSolverOptions : SequenceSolverOptionsBase {
  /// Uses the sparsity of the frame Jacobian rows in the banded QR
  ///
  /// The QR reduces the banded rows in tiles that skip the zero entries. Each frame starts with the
  /// parameters that move the smallest part of the skeleton, to keep R sparse. The step is the
  /// dense banded QR step up to float rounding.
  bool useSparseQR = false;

  SequenceSolverOptions() = default;

  /* implicit */ SequenceSolverOptions(const SolverOptions& baseOptions)
      : SequenceSolverOptionsBase(baseOptions) {
    // Empty
  }
};

template <typename T>
class SequenceSolverT : public SequenceSolverBaseT<T> {
 public:
  SequenceSolverT(const SolverOptions& options, SequenceSolverFunctionT<T>* function);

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
  bool useSparseQR_ = false;

  // `perFrameOrder` lists the per-frame parameters in the order their columns are factorized.
#if !defined(MOMENTUM_SINGLE_THREADED)
  static double processPerFrameErrors_parallel(
      SequenceSolverFunctionT<T>* fn,
      std::span<const Eigen::Index> perFrameOrder,
      OnlineBandedHouseholderQR<T>& qrSolver,
      ProgressBar* progress);
#endif
  static double processPerFrameErrors_serial(
      SequenceSolverFunctionT<T>* fn,
      std::span<const Eigen::Index> perFrameOrder,
      OnlineBandedHouseholderQR<T>& qrSolver,
      ProgressBar* progress);

  static double processSequenceErrors_serial(
      SequenceSolverFunctionT<T>* fn,
      std::span<const Eigen::Index> perFrameOrder,
      OnlineBandedHouseholderQR<T>& qrSolver,
      ProgressBar* progress);

  struct JacobianResidual {
    size_t frameIndex = SIZE_MAX;
    Eigen::MatrixX<T> jacobian;
    Eigen::VectorX<T> residual;
    double error = 0.0;
    size_t nFunctions = 0;
    Eigen::Index usedRows = 0;

    bool operator<(const JacobianResidual& rhs) const {
      return frameIndex < rhs.frameIndex;
    }

    bool operator>(const JacobianResidual& rhs) const {
      return frameIndex > rhs.frameIndex;
    }
  };

#if !defined(MOMENTUM_SINGLE_THREADED)
  // Here, the processJac function computes the Jacobian/residual, applies it to the banded
  // part of the matrix, and then returns the universal part.
  static double processErrorFunctions_parallel(
      const std::function<JacobianResidual(
          size_t,
          SequenceSolverFunctionT<T>*,
          OnlineBandedHouseholderQR<T>&,
          SkeletonStateT<T> skelState,
          MeshStateT<T>& meshState)>& processJac,
      SequenceSolverFunctionT<T>* fn,
      OnlineBandedHouseholderQR<T>& qrSolver,
      ProgressBar* progress);
#endif

  // Returns the [Jacobian, residual, error] for all the error functions applying to a single frame:
  static JacobianResidual computePerFrameJacobian(
      SequenceSolverFunctionT<T>* fn,
      size_t iFrame,
      SkeletonStateT<T>& skelState,
      MeshStateT<T>& meshState);

  // Returns the [Jacobian, residual, error] for all the sequence error functions starting from a
  // single frame:
  static JacobianResidual computeSequenceJacobian(
      SequenceSolverFunctionT<T>* fn,
      size_t iFrame,
      size_t bandwidth,
      std::span<const SkeletonStateT<T>> skelStates,
      std::span<const MeshStateT<T>> meshStates);
};

} // namespace momentum
