/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/character/skeleton_state.h>
#include <momentum/character_sequence_solver/fwd.h>
#include <momentum/character_sequence_solver/sequence_error_function.h>

#include <span>
#include <vector>

namespace momentum {

/// Error function that penalizes a finite-difference derivative of the model parameters across
/// consecutive frames using a configurable stencil.
///
/// For each model parameter the residual is the stencil combination of its per-frame values:
///   residual_i = w_i * sum_k(stencilCoefficients[k] * x[t+k][i])
///
/// Common stencils:
/// - Velocity: [-1, 1] over 2 frames; identical to ModelParametersSequenceErrorFunction.
/// - Acceleration: [1, -2, 1] over 3 frames, penalizing deviation from constant-velocity motion.
/// - Jerk: [-1, 3, -3, 1] over 4 frames, penalizing sudden changes in acceleration.
///
/// Unlike AccelerationSequenceErrorFunction and JerkSequenceErrorFunction, which penalize
/// derivatives of joint world positions, this function operates directly in model-parameter
/// space, so it also damps rotational parameter jitter.
template <typename T>
class ModelParametersDifferenceSequenceErrorFunctionT : public SequenceErrorFunctionT<T> {
 public:
  ModelParametersDifferenceSequenceErrorFunctionT(
      const Skeleton& skel,
      const ParameterTransform& pt,
      std::vector<T> stencilCoefficients);
  explicit ModelParametersDifferenceSequenceErrorFunctionT(
      const Character& character,
      std::vector<T> stencilCoefficients);

  [[nodiscard]] size_t numFrames() const final {
    return stencilCoefficients_.size();
  }

  double getError(
      std::span<const ModelParametersT<T>> modelParameters,
      std::span<const SkeletonStateT<T>> skelStates,
      std::span<const MeshStateT<T>> meshStates) const final;
  double getGradient(
      std::span<const ModelParametersT<T>> modelParameters,
      std::span<const SkeletonStateT<T>> skelStates,
      std::span<const MeshStateT<T>> meshStates,
      Eigen::Ref<Eigen::VectorX<T>> gradient) const final;

  // modelParameters: [numFrames() * parameterTransform] parameter vector
  // skelStates: [numFrames()] array of skeleton states
  // jacobian: [getJacobianSize()] x [numFrames() * parameterTransform] Jacobian matrix
  // residual: [getJacobianSize()] residual vector.
  double getJacobian(
      std::span<const ModelParametersT<T>> modelParameters,
      std::span<const SkeletonStateT<T>> skelStates,
      std::span<const MeshStateT<T>> meshStates,
      Eigen::Ref<Eigen::MatrixX<T>> jacobian,
      Eigen::Ref<Eigen::VectorX<T>> residual,
      int& usedRows) const final;

  [[nodiscard]] size_t getJacobianSize() const final;

  /// Set the per-parameter weights for the difference error.
  ///
  /// @param weights Per-model-parameter weights. Size must match the number of model parameters;
  ///     parameters with zero weight are excluded from the error.
  void setTargetWeights(const Eigen::VectorX<T>& weights);

  [[nodiscard]] const Eigen::VectorX<T>& getTargetWeights() const {
    return targetWeights_;
  }

  [[nodiscard]] const std::vector<T>& getStencilCoefficients() const {
    return stencilCoefficients_;
  }

  static constexpr T kMotionWeight = 1e-1;

 private:
  /// Stencil combination sum_k(stencilCoefficients[k] * x[k](i)) of model parameter @p i across
  /// the frame window.
  [[nodiscard]] T stencilDiff(std::span<const ModelParametersT<T>> modelParameters, Eigen::Index i)
      const;

  [[nodiscard]] bool isActive(Eigen::Index i) const;

  std::vector<T> stencilCoefficients_;
  Eigen::VectorX<T> targetWeights_;
};

} // namespace momentum
