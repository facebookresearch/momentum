/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character_sequence_solver/position_sequence_error_function.h"

#include "momentum/character/character.h"
#include "momentum/character/skeleton.h"
#include "momentum/character_solver/error_function_utils.h"
#include "momentum/common/checks.h"
#include "momentum/common/profile.h"

#include <gsl/gsl>

#include <cmath>
#include <utility>

namespace momentum {

template <typename T>
PositionSequenceErrorFunctionT<T>::PositionSequenceErrorFunctionT(
    const Skeleton& skel,
    const ParameterTransform& pt,
    std::vector<T> stencilCoefficients)
    : SequenceErrorFunctionT<T>(skel, pt), stencilCoefficients_(std::move(stencilCoefficients)) {
  MT_CHECK(stencilCoefficients_.size() >= 2, "Stencil needs at least two coefficients");
}

template <typename T>
PositionSequenceErrorFunctionT<T>::PositionSequenceErrorFunctionT(
    const Character& character,
    std::vector<T> stencilCoefficients)
    : PositionSequenceErrorFunctionT<T>(
          character.skeleton,
          character.parameterTransform,
          std::move(stencilCoefficients)) {}

template <typename T>
void PositionSequenceErrorFunctionT<T>::addConstraint(
    const PositionSequenceConstraintT<T>& constraint) {
  MT_CHECK(constraint.parent < this->skeleton_.joints.size());
  constraints_.push_back(constraint);
}

template <typename T>
void PositionSequenceErrorFunctionT<T>::clearConstraints() {
  constraints_.clear();
}

template <typename T>
Eigen::Vector3<T> PositionSequenceErrorFunctionT<T>::computeStencilValue(
    std::span<const SkeletonStateT<T>> skelStates,
    const PositionSequenceConstraintT<T>& constraint,
    std::span<Eigen::Vector3<T>> points) const {
  MT_CHECK(points.size() == stencilCoefficients_.size());
  Eigen::Vector3<T> result = Eigen::Vector3<T>::Zero();
  for (size_t iFrame = 0; iFrame < stencilCoefficients_.size(); ++iFrame) {
    points[iFrame] = skelStates[iFrame].jointState[constraint.parent].transform * constraint.offset;
    result += stencilCoefficients_[iFrame] * points[iFrame];
  }
  return result;
}

template <typename T>
double PositionSequenceErrorFunctionT<T>::getError(
    std::span<const ModelParametersT<T>> modelParameters,
    std::span<const SkeletonStateT<T>> skelStates,
    std::span<const MeshStateT<T>> /* meshStates */) const {
  MT_PROFILE_FUNCTION();
  MT_CHECK(modelParameters.size() == numFrames());
  MT_CHECK(skelStates.size() == numFrames());

  std::vector<Eigen::Vector3<T>> points(stencilCoefficients_.size());
  double error = 0.0;
  for (const auto& constraint : constraints_) {
    const Eigen::Vector3<T> diff =
        computeStencilValue(skelStates, constraint, points) - constraint.target;
    error += constraint.weight * diff.squaredNorm() * kPositionWeight;
  }
  return error * this->weight_;
}

template <typename T>
void PositionSequenceErrorFunctionT<T>::accumulatePointGradient(
    const SkeletonStateT<T>& skelState,
    const size_t parent,
    const Eigen::Vector3<T>& point,
    const Eigen::Vector3<T>& pointGradient,
    Eigen::Ref<Eigen::VectorX<T>> gradient) const {
  size_t jointIndex = parent;
  while (jointIndex != kInvalidIndex) {
    MT_CHECK(jointIndex < this->skeleton_.joints.size());

    const auto& jointState = skelState.jointState[jointIndex];
    const size_t paramIndex = jointIndex * kParametersPerJoint;
    const Eigen::Vector3<T> posd = point - jointState.translation();

    for (size_t d = 0; d < 3; d++) {
      if (this->activeJointParams_[paramIndex + d]) {
        gradient_jointParams_to_modelParams(
            pointGradient.dot(jointState.getTranslationDerivative(d)),
            paramIndex + d,
            this->parameterTransform_,
            gradient);
      }
      if (this->activeJointParams_[paramIndex + 3 + d]) {
        gradient_jointParams_to_modelParams(
            pointGradient.dot(jointState.getRotationDerivative(d, posd)),
            paramIndex + 3 + d,
            this->parameterTransform_,
            gradient);
      }
    }
    if (this->activeJointParams_[paramIndex + 6]) {
      gradient_jointParams_to_modelParams(
          pointGradient.dot(jointState.getScaleDerivative(posd)),
          paramIndex + 6,
          this->parameterTransform_,
          gradient);
    }

    jointIndex = this->skeleton_.joints[jointIndex].parent;
  }
}

template <typename T>
double PositionSequenceErrorFunctionT<T>::getGradient(
    std::span<const ModelParametersT<T>> modelParameters,
    std::span<const SkeletonStateT<T>> skelStates,
    std::span<const MeshStateT<T>> /* meshStates */,
    Eigen::Ref<Eigen::VectorX<T>> gradient) const {
  MT_PROFILE_FUNCTION();
  MT_CHECK(modelParameters.size() == numFrames());
  MT_CHECK(skelStates.size() == numFrames());

  const Eigen::Index np = this->parameterTransform_.numAllModelParameters();
  std::vector<Eigen::Vector3<T>> points(stencilCoefficients_.size());

  double error = 0.0;
  for (const auto& constraint : constraints_) {
    const Eigen::Vector3<T> diff =
        computeStencilValue(skelStates, constraint, points) - constraint.target;
    error += constraint.weight * diff.squaredNorm() * kPositionWeight;

    const Eigen::Vector3<T> scaledDiff =
        T(2) * constraint.weight * kPositionWeight * this->weight_ * diff;
    for (size_t iFrame = 0; iFrame < stencilCoefficients_.size(); ++iFrame) {
      accumulatePointGradient(
          skelStates[iFrame],
          constraint.parent,
          points[iFrame],
          stencilCoefficients_[iFrame] * scaledDiff,
          gradient.segment(gsl::narrow_cast<Eigen::Index>(iFrame) * np, np));
    }
  }
  return error * this->weight_;
}

template <typename T>
void PositionSequenceErrorFunctionT<T>::accumulatePointJacobian(
    const SkeletonStateT<T>& skelState,
    const size_t parent,
    const Eigen::Vector3<T>& point,
    const T scale,
    Eigen::Ref<Eigen::MatrixX<T>> jacobianBlock) const {
  size_t jointIndex = parent;
  while (jointIndex != kInvalidIndex) {
    MT_CHECK(jointIndex < this->skeleton_.joints.size());

    const auto& jointState = skelState.jointState[jointIndex];
    const size_t paramIndex = jointIndex * kParametersPerJoint;
    const Eigen::Vector3<T> posd = point - jointState.translation();

    for (size_t d = 0; d < 3; d++) {
      if (this->activeJointParams_[paramIndex + d]) {
        jacobian_jointParams_to_modelParams<T>(
            scale * jointState.getTranslationDerivative(d),
            paramIndex + d,
            this->parameterTransform_,
            jacobianBlock);
      }
      if (this->activeJointParams_[paramIndex + 3 + d]) {
        jacobian_jointParams_to_modelParams<T>(
            scale * jointState.getRotationDerivative(d, posd),
            paramIndex + 3 + d,
            this->parameterTransform_,
            jacobianBlock);
      }
    }
    if (this->activeJointParams_[paramIndex + 6]) {
      jacobian_jointParams_to_modelParams<T>(
          scale * jointState.getScaleDerivative(posd),
          paramIndex + 6,
          this->parameterTransform_,
          jacobianBlock);
    }

    jointIndex = this->skeleton_.joints[jointIndex].parent;
  }
}

template <typename T>
double PositionSequenceErrorFunctionT<T>::getJacobian(
    std::span<const ModelParametersT<T>> modelParameters,
    std::span<const SkeletonStateT<T>> skelStates,
    std::span<const MeshStateT<T>> /* meshStates */,
    Eigen::Ref<Eigen::MatrixX<T>> jacobian,
    Eigen::Ref<Eigen::VectorX<T>> residual,
    int& usedRows) const {
  MT_PROFILE_FUNCTION();
  MT_CHECK(modelParameters.size() == numFrames());
  MT_CHECK(skelStates.size() == numFrames());

  const Eigen::Index np = this->parameterTransform_.numAllModelParameters();
  const auto numRows = gsl::narrow_cast<Eigen::Index>(getJacobianSize());
  MT_CHECK(jacobian.cols() == gsl::narrow_cast<Eigen::Index>(numFrames()) * np);
  MT_CHECK(jacobian.rows() >= numRows && residual.rows() >= numRows);

  std::vector<Eigen::Vector3<T>> points(stencilCoefficients_.size());
  double error = 0.0;
  for (size_t iCons = 0; iCons < constraints_.size(); ++iCons) {
    const auto& constraint = constraints_[iCons];
    const auto startRow = gsl::narrow_cast<Eigen::Index>(3 * iCons);

    const Eigen::Vector3<T> diff =
        computeStencilValue(skelStates, constraint, points) - constraint.target;
    const T sqrtWeight = std::sqrt(constraint.weight * kPositionWeight * this->weight_);
    error += sqrtWeight * sqrtWeight * diff.squaredNorm();
    residual.template segment<3>(startRow) = sqrtWeight * diff;

    for (size_t iFrame = 0; iFrame < stencilCoefficients_.size(); ++iFrame) {
      accumulatePointJacobian(
          skelStates[iFrame],
          constraint.parent,
          points[iFrame],
          stencilCoefficients_[iFrame] * sqrtWeight,
          jacobian.block(startRow, gsl::narrow_cast<Eigen::Index>(iFrame) * np, 3, np));
    }
  }

  usedRows = gsl::narrow_cast<int>(numRows);
  return error;
}

template <typename T>
size_t PositionSequenceErrorFunctionT<T>::getJacobianSize() const {
  return 3 * constraints_.size();
}

template class PositionSequenceErrorFunctionT<float>;
template class PositionSequenceErrorFunctionT<double>;

} // namespace momentum
