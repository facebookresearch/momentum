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
#include <momentum/character_solver/position_error_function.h>

#include <span>
#include <vector>

namespace momentum {

/// Constraint penalizing a finite-difference derivative of the world-space trajectory of a point
/// rigidly attached to a joint.
template <typename T>
struct PositionSequenceConstraintT {
  /// Parent joint index the point is rigidly attached to.
  size_t parent = 0;

  /// Offset of the point in the parent joint's local space.
  Eigen::Vector3<T> offset = Eigen::Vector3<T>::Zero();

  /// Target world-space stencil value. For the default velocity stencil [-1, 1] this is the
  /// desired position change between the two frames; for an acceleration stencil [1, -2, 1] it is
  /// the desired acceleration (e.g. a constant acceleration times the squared timestep).
  Eigen::Vector3<T> target = Eigen::Vector3<T>::Zero();

  /// Per-constraint weight.
  T weight = 1;
};

/// Error function that penalizes finite-difference derivatives of world-space point trajectories
/// across consecutive frames using a configurable stencil.
///
/// Each constraint attaches a point rigidly to a joint, like a locator, and asks the stencil
/// combination of its world positions to match a target:
///   residual = sum_k(stencilCoefficients[k] * p[t+k]) - target
///
/// Common stencils:
/// - Velocity (default): [-1, 1] over 2 frames, e.g. matching a desired displacement of a contact
///   point between frames.
/// - Acceleration: [1, -2, 1] over 3 frames, e.g. world-space end-effector smoothing or
///   ballistic targets.
/// - Jerk: [-1, 3, -3, 1] over 4 frames.
///
/// This complements FiniteDifferenceSequenceErrorFunction, which constrains the centers of all
/// joints, by constraining arbitrary attached points with per-constraint offsets, targets, and
/// weights. The error scale matches PositionErrorFunction::kLegacyWeight, so per-frame constraint
/// weights transfer directly.
template <typename T>
class PositionSequenceErrorFunctionT : public SequenceErrorFunctionT<T> {
 public:
  PositionSequenceErrorFunctionT(
      const Skeleton& skel,
      const ParameterTransform& pt,
      std::vector<T> stencilCoefficients = {T(-1), T(1)});
  explicit PositionSequenceErrorFunctionT(
      const Character& character,
      std::vector<T> stencilCoefficients = {T(-1), T(1)});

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

  /// Add a point trajectory constraint.
  ///
  /// @param constraint Parent joint, local offset, target stencil value, and weight.
  void addConstraint(const PositionSequenceConstraintT<T>& constraint);

  /// Remove all constraints.
  void clearConstraints();

  [[nodiscard]] const std::vector<PositionSequenceConstraintT<T>>& getConstraints() const {
    return constraints_;
  }

  [[nodiscard]] const std::vector<T>& getStencilCoefficients() const {
    return stencilCoefficients_;
  }

  static constexpr T kPositionWeight = PositionErrorFunctionT<T>::kLegacyWeight;

 private:
  /// Compute the stencil combination of one constraint's world point across the frame window,
  /// writing each frame's world point to @p points.
  Eigen::Vector3<T> computeStencilValue(
      std::span<const SkeletonStateT<T>> skelStates,
      const PositionSequenceConstraintT<T>& constraint,
      std::span<Eigen::Vector3<T>> points) const;

  /// Accumulate the gradient of one constraint for one frame, given the derivative of the error
  /// with respect to that frame's world point.
  void accumulatePointGradient(
      const SkeletonStateT<T>& skelState,
      size_t parent,
      const Eigen::Vector3<T>& point,
      const Eigen::Vector3<T>& pointGradient,
      Eigen::Ref<Eigen::VectorX<T>> gradient) const;

  /// Accumulate the Jacobian of one constraint for one frame into a 3-row block.
  void accumulatePointJacobian(
      const SkeletonStateT<T>& skelState,
      size_t parent,
      const Eigen::Vector3<T>& point,
      T scale,
      Eigen::Ref<Eigen::MatrixX<T>> jacobianBlock) const;

  std::vector<T> stencilCoefficients_;
  std::vector<PositionSequenceConstraintT<T>> constraints_;
};

} // namespace momentum
