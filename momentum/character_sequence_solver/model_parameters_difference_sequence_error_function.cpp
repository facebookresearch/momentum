/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character_sequence_solver/model_parameters_difference_sequence_error_function.h"

#include "momentum/character/character.h"
#include "momentum/character/skeleton.h"
#include "momentum/common/checks.h"
#include "momentum/common/profile.h"

#include <gsl/gsl>

#include <cmath>
#include <utility>

namespace momentum {

template <typename T>
ModelParametersDifferenceSequenceErrorFunctionT<T>::ModelParametersDifferenceSequenceErrorFunctionT(
    const Skeleton& skel,
    const ParameterTransform& pt,
    std::vector<T> stencilCoefficients)
    : SequenceErrorFunctionT<T>(skel, pt), stencilCoefficients_(std::move(stencilCoefficients)) {
  MT_CHECK(stencilCoefficients_.size() >= 2, "Stencil needs at least two coefficients");
  targetWeights_.setOnes(pt.numAllModelParameters());
}

template <typename T>
ModelParametersDifferenceSequenceErrorFunctionT<T>::ModelParametersDifferenceSequenceErrorFunctionT(
    const Character& character,
    std::vector<T> stencilCoefficients)
    : ModelParametersDifferenceSequenceErrorFunctionT<T>(
          character.skeleton,
          character.parameterTransform,
          std::move(stencilCoefficients)) {}

template <typename T>
void ModelParametersDifferenceSequenceErrorFunctionT<T>::setTargetWeights(
    const Eigen::VectorX<T>& weights) {
  MT_CHECK(
      weights.size() ==
          gsl::narrow_cast<Eigen::Index>(this->parameterTransform_.numAllModelParameters()),
      "Expected {} per-parameter weights, got {}",
      this->parameterTransform_.numAllModelParameters(),
      weights.size());
  targetWeights_ = weights;
}

template <typename T>
bool ModelParametersDifferenceSequenceErrorFunctionT<T>::isActive(const Eigen::Index i) const {
  return this->enabledParameters_.test(i) && targetWeights_(i) > 0;
}

template <typename T>
T ModelParametersDifferenceSequenceErrorFunctionT<T>::stencilDiff(
    std::span<const ModelParametersT<T>> modelParameters,
    const Eigen::Index i) const {
  T diff = T(0);
  for (size_t k = 0; k < stencilCoefficients_.size(); ++k) {
    diff += stencilCoefficients_[k] * modelParameters[k](i);
  }
  return diff;
}

template <typename T>
double ModelParametersDifferenceSequenceErrorFunctionT<T>::getError(
    std::span<const ModelParametersT<T>> modelParameters,
    std::span<const SkeletonStateT<T>> /* skelStates */,
    std::span<const MeshStateT<T>> /* meshStates */) const {
  MT_PROFILE_FUNCTION();
  MT_CHECK(modelParameters.size() == numFrames());

  double error = 0;
  for (Eigen::Index i = 0; i < targetWeights_.size(); ++i) {
    if (isActive(i)) {
      const T pdiff = targetWeights_(i) * stencilDiff(modelParameters, i);
      error += pdiff * pdiff;
    }
  }
  return error * this->weight_ * kMotionWeight;
}

template <typename T>
double ModelParametersDifferenceSequenceErrorFunctionT<T>::getGradient(
    std::span<const ModelParametersT<T>> modelParameters,
    std::span<const SkeletonStateT<T>> /* skelStates */,
    std::span<const MeshStateT<T>> /* meshStates */,
    Eigen::Ref<Eigen::VectorX<T>> gradient) const {
  MT_PROFILE_FUNCTION();
  MT_CHECK(modelParameters.size() == numFrames());

  const Eigen::Index np = targetWeights_.size();
  double error = 0;
  for (Eigen::Index i = 0; i < np; ++i) {
    if (!isActive(i)) {
      continue;
    }
    const T pdiff = targetWeights_(i) * stencilDiff(modelParameters, i);
    const T gradScale = T(2) * targetWeights_(i) * pdiff * this->weight_ * kMotionWeight;
    for (size_t k = 0; k < stencilCoefficients_.size(); ++k) {
      gradient(gsl::narrow_cast<Eigen::Index>(k) * np + i) += gradScale * stencilCoefficients_[k];
    }
    error += pdiff * pdiff;
  }
  return error * this->weight_ * kMotionWeight;
}

template <typename T>
size_t ModelParametersDifferenceSequenceErrorFunctionT<T>::getJacobianSize() const {
  size_t count = 0;
  for (Eigen::Index i = 0; i < targetWeights_.size(); ++i) {
    if (isActive(i)) {
      ++count;
    }
  }
  return count;
}

template <typename T>
double ModelParametersDifferenceSequenceErrorFunctionT<T>::getJacobian(
    std::span<const ModelParametersT<T>> modelParameters,
    std::span<const SkeletonStateT<T>> /* skelStates */,
    std::span<const MeshStateT<T>> /* meshStates */,
    Eigen::Ref<Eigen::MatrixX<T>> jacobian,
    Eigen::Ref<Eigen::VectorX<T>> residual,
    int& usedRows) const {
  MT_PROFILE_FUNCTION();
  MT_CHECK(modelParameters.size() == numFrames());

  const Eigen::Index np = targetWeights_.size();
  MT_CHECK(jacobian.cols() == gsl::narrow_cast<Eigen::Index>(numFrames()) * np);
  const auto numRows = gsl::narrow_cast<Eigen::Index>(getJacobianSize());
  MT_CHECK(jacobian.rows() >= numRows && residual.rows() >= numRows);

  const T sWeight = std::sqrt(this->weight_ * kMotionWeight);
  Eigen::Index row = 0;
  double error = 0;
  for (Eigen::Index i = 0; i < np; ++i) {
    if (!isActive(i)) {
      continue;
    }
    const T pdiff = targetWeights_(i) * stencilDiff(modelParameters, i);
    error += pdiff * pdiff;
    residual(row) = pdiff * sWeight;
    for (size_t k = 0; k < stencilCoefficients_.size(); ++k) {
      jacobian(row, gsl::narrow_cast<Eigen::Index>(k) * np + i) =
          sWeight * targetWeights_(i) * stencilCoefficients_[k];
    }
    ++row;
  }

  usedRows = gsl::narrow_cast<int>(row);
  return error * this->weight_ * kMotionWeight;
}

template class ModelParametersDifferenceSequenceErrorFunctionT<float>;
template class ModelParametersDifferenceSequenceErrorFunctionT<double>;

} // namespace momentum
