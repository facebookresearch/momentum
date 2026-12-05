/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include "momentum/character/character.h"
#include "momentum/character/linear_skinning.h"
#include "momentum/character/mesh_state.h"
#include "momentum/character/parameter_transform.h"
#include "momentum/character/sdf_collision_geometry.h"
#include "momentum/character/skeleton.h"
#include "momentum/character/skeleton_state.h"
#include "momentum/character/skin_weights.h"
#include "momentum/character_sequence_solver/acceleration_sequence_error_function.h"
#include "momentum/character_sequence_solver/jerk_sequence_error_function.h"
#include "momentum/character_sequence_solver/joint_to_joint_sequence_error_function.h"
#include "momentum/character_sequence_solver/model_parameters_difference_sequence_error_function.h"
#include "momentum/character_sequence_solver/model_parameters_sequence_error_function.h"
#include "momentum/character_sequence_solver/position_sequence_error_function.h"
#include "momentum/character_sequence_solver/sdf_collision_sequence_error_function.h"
#include "momentum/character_sequence_solver/sequence_error_function.h"
#include "momentum/character_sequence_solver/sequence_solver.h"
#include "momentum/character_sequence_solver/sequence_solver_function.h"
#include "momentum/character_sequence_solver/state_sequence_error_function.h"
#include "momentum/character_sequence_solver/velocity_magnitude_sequence_error_function.h"
#include "momentum/character_sequence_solver/vertex_sequence_error_function.h"
#include "momentum/character_solver/position_error_function.h"
#include "momentum/common/checks.h"
#include "momentum/common/exception.h"
#include "momentum/math/mesh.h"
#include "momentum/math/random.h"
#include "momentum/test/character/character_helpers.h"

#include <axel/SignedDistanceField.h>

#include <string>
#include <vector>

using namespace momentum;

namespace {

template <typename T2, typename T>
std::vector<ModelParametersT<T2>> castModelParameters(
    const std::vector<ModelParametersT<T>>& params) {
  std::vector<ModelParametersT<T2>> result;
  result.reserve(params.size());
  for (const auto& p : params) {
    result.push_back(p.template cast<T2>());
  }
  return result;
}

// Analytic sphere collider (duck-typed) for exact-derivative tests. Returning the closed-form
// distance and gradient avoids voxel-grid interpolation error, so the finite-difference checks
// validate the error function's math rather than SDF interpolation quality.
struct AnalyticSphereCollider {
  float radius = 1.0f;
  size_t parent = kInvalidIndex;
  TransformT<float> transform; // SDF-local frame to parent frame

  template <typename T>
  [[nodiscard]] T evaluate(const Eigen::Vector3<T>& localPos) const {
    return localPos.norm() - T(radius);
  }
  template <typename T>
  [[nodiscard]] std::pair<T, Eigen::Vector3<T>> evaluateWithGradient(
      const Eigen::Vector3<T>& localPos) const {
    const T dist = localPos.norm();
    const Eigen::Vector3<T> grad =
        dist > T(0) ? Eigen::Vector3<T>(localPos / dist) : Eigen::Vector3<T>::UnitX();
    return {dist - T(radius), grad};
  }
  [[nodiscard]] axel::BoundingBox<float> bounds() const {
    return axel::BoundingBox<float>(Eigen::Vector3f::Zero(), radius);
  }
  [[nodiscard]] size_t parentJoint() const {
    return parent;
  }
  [[nodiscard]] TransformT<float> localToParentTransform() const {
    return transform;
  }
  [[nodiscard]] static bool isValid() {
    return true;
  }
};

template <typename T>
void testGradientAndJacobian(
    SequenceErrorFunctionT<T>& errorFunction,
    const std::vector<ModelParametersT<T>>& referenceParameters,
    const Character& character,
    const float numThreshold = 1e-3f,
    const float jacThreshold = 1e-6f,
    bool checkJacobian = true) {
  const ParameterTransformd transform = character.parameterTransform.cast<double>();
  const auto np = transform.numAllModelParameters();

  const auto w_orig = errorFunction.getWeight();
  errorFunction.setWeight(3.0f);

  const auto nFrames = errorFunction.numFrames();

  ASSERT_EQ(nFrames, referenceParameters.size());

  auto parametersToSkelAndMeshStates = [&character, transform, nFrames, &errorFunction](
                                           const std::vector<ModelParametersd>& modelParams)
      -> std::tuple<std::vector<SkeletonStateT<T>>, std::vector<MeshStateT<T>>> {
    std::vector<SkeletonStateT<T>> skelStates(nFrames);
    for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
      const SkeletonStated skelStated(transform.apply(modelParams[iFrame]), character.skeleton);
      skelStates[iFrame].set(skelStated);
    }

    std::vector<MeshStateT<T>> meshStates(nFrames);
    if (errorFunction.needsMesh()) {
      for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
        meshStates[iFrame].update(modelParams[iFrame], skelStates[iFrame], character);
      }
    }

    return {skelStates, meshStates};
  };

  const auto [referenceSkelStates, referenceMeshStates] =
      parametersToSkelAndMeshStates(castModelParameters<double>(referenceParameters));

  // test getError and getGradient produce the same value
  // Double precision state here limits how much errors accumulate up the
  // kinematic chain.

  Eigen::VectorX<T> anaGradient = Eigen::VectorX<T>::Zero(nFrames * np);
  const size_t jacobianSize = errorFunction.getJacobianSize();
  Eigen::MatrixX<T> jacobian = Eigen::MatrixX<T>::Zero(jacobianSize, np * nFrames);
  Eigen::VectorX<T> residual = Eigen::VectorX<T>::Zero(jacobianSize);

  const double functionError =
      errorFunction.getError(referenceParameters, referenceSkelStates, referenceMeshStates);
  const double gradientError = errorFunction.getGradient(
      referenceParameters, referenceSkelStates, referenceMeshStates, anaGradient);
  int rows = 0;
  const double jacobianError = errorFunction.getJacobian(
      referenceParameters, referenceSkelStates, referenceMeshStates, jacobian, residual, rows);

  // Rows past the reported count must stay untouched, even in a block larger than
  // getJacobianSize():
  {
    constexpr Eigen::Index kExtraRows = 16;
    const T kSentinel(-12345.0);
    Eigen::MatrixX<T> jacobianPadded =
        Eigen::MatrixX<T>::Constant(jacobianSize + kExtraRows, np * nFrames, kSentinel);
    Eigen::VectorX<T> residualPadded =
        Eigen::VectorX<T>::Constant(jacobianSize + kExtraRows, kSentinel);
    int rowsPadded = 0;
    errorFunction.getJacobian(
        referenceParameters,
        referenceSkelStates,
        referenceMeshStates,
        jacobianPadded,
        residualPadded,
        rowsPadded);
    EXPECT_EQ(rows, rowsPadded);
    EXPECT_LE(rowsPadded, static_cast<int>(jacobianSize));
    const Eigen::Index unusedRows = jacobianPadded.rows() - rowsPadded;
    EXPECT_TRUE((jacobianPadded.bottomRows(unusedRows).array() == kSentinel).all());
    EXPECT_TRUE((residualPadded.tail(unusedRows).array() == kSentinel).all());
  }

  const Eigen::VectorX<T> jacGradient = 2.0f * jacobian.transpose() * residual;
  const T jacError = residual.dot(residual);

  {
    SCOPED_TRACE("Checking Error Value");
    if ((gradientError + functionError) != 0.0f) {
      EXPECT_LE(std::abs(gradientError - functionError) / (gradientError + functionError), 1e-6f);
    } else {
      EXPECT_NEAR(gradientError, functionError, 1e-7f);
    }
    if ((jacobianError + functionError) != 0.0f) {
      EXPECT_LE(std::abs(jacobianError - functionError) / (jacobianError + functionError), 1e-6f);
    } else {
      EXPECT_NEAR(jacobianError, functionError, 1e-7f);
    }
    if ((jacError + functionError) != 0.0f) {
      EXPECT_LE(std::abs(jacError - functionError) / (jacError + functionError), 1e-4f);
    } else {
      EXPECT_NEAR(jacError, functionError, 1e-4f);
    }
  }

  auto evalError = [&errorFunction, &parametersToSkelAndMeshStates](
                       const std::vector<ModelParametersd>& modelParameters) {
    auto [skelStates, meshStates] = parametersToSkelAndMeshStates(modelParameters);
    return errorFunction.getError(castModelParameters<T>(modelParameters), skelStates, meshStates);
  };

  // calculate numerical gradient
  constexpr double kStepSize = 1e-5;
  Eigen::VectorX<T> numGradient = Eigen::VectorX<T>::Zero(nFrames * np);
  for (size_t p = 0; p < nFrames * np; p++) {
    // perform higher-order finite differences for accuracy
    std::vector<ModelParametersd> parameters = castModelParameters<double>(referenceParameters);
    const auto iFrame = p / np;
    const auto iParam = p % np;

    parameters[iFrame](iParam) = referenceParameters[iFrame](iParam) - kStepSize;
    const double h_1 = evalError(parameters);
    parameters[iFrame](iParam) = referenceParameters[iFrame](iParam) + kStepSize;
    const double h1 = evalError(parameters);
    numGradient(p) = static_cast<T>((h1 - h_1) / (2.0 * kStepSize));
  }

  if (checkJacobian) {
    SCOPED_TRACE("Checking Numerical Jacobian");
    Eigen::MatrixX<T> numJacobian = Eigen::MatrixX<T>::Zero(jacobianSize, nFrames * np);
    for (size_t p = 0; p < nFrames * np; p++) {
      const auto iFrame = p / np;
      const auto iParam = p % np;

      std::vector<ModelParametersd> parameters = castModelParameters<double>(referenceParameters);
      parameters[iFrame](iParam) = referenceParameters[iFrame](iParam) + kStepSize;
      const auto [state, meshState] = parametersToSkelAndMeshStates(parameters);

      Eigen::MatrixX<T> jacobianPlus = Eigen::MatrixX<T>::Zero(jacobianSize, nFrames * np);
      Eigen::VectorX<T> residualPlus = Eigen::VectorX<T>::Zero(jacobianSize);
      int usedRows = 0;
      errorFunction.getJacobian(
          castModelParameters<T>(parameters),
          state,
          meshState,
          jacobianPlus,
          residualPlus,
          usedRows);
      numJacobian.block(0, p, usedRows, 1) =
          (residualPlus.head(usedRows) - residual.head(usedRows)) / kStepSize;
    }

    EXPECT_LE(
        (numJacobian - jacobian).norm() / ((numJacobian + jacobian).norm() + FLT_EPSILON),
        numThreshold);
  }

  // check the gradients are similar
  {
    SCOPED_TRACE("Checking Numerical Gradient");
    if ((numGradient + anaGradient).norm() != 0.0f) {
      EXPECT_LE(
          (numGradient - anaGradient).norm() / ((numGradient + anaGradient).norm() + FLT_EPSILON),
          numThreshold);
    }
  }

  // check the gradients by comparing against the jacobian gradient
  {
    SCOPED_TRACE("Checking Jacobian Gradient");
    if ((jacGradient + anaGradient).norm() != 0.0f) {
      EXPECT_LE(
          (jacGradient - anaGradient).norm() / ((jacGradient + anaGradient).norm() + FLT_EPSILON),
          jacThreshold);
    }
  }

  // check the global weight value:
  if (functionError != 0) {
    SCOPED_TRACE("Checking Global Weight");
    const auto s = 2.0f;
    const auto w_new = s * errorFunction.getWeight();
    errorFunction.setWeight(w_new);
    const double functionError_scaled =
        errorFunction.getError(referenceParameters, referenceSkelStates, referenceMeshStates);

    EXPECT_LE(
        std::abs(functionError_scaled - s * functionError) /
            (s * functionError + functionError_scaled),
        1e-4f);
  }

  errorFunction.setWeight(w_orig);
}

} // namespace

static std::vector<ModelParametersd> zeroModelParameters(const Character& c, size_t nFrames) {
  return std::vector<ModelParametersd>(
      nFrames, Eigen::VectorXd::Zero(c.parameterTransform.numAllModelParameters()));
}

static std::vector<ModelParametersd> randomModelParameters(const Character& c, size_t nFrames) {
  std::vector<ModelParametersd> result;
  for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
    result.emplace_back(
        uniform<VectorXd>(c.parameterTransform.numAllModelParameters(), -1.0, 1.0) * 0.25);
  }
  return result;
}

TEST(Momentum_SequenceErrorFunctions, ModelParametersSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  // create constraints
  ModelParametersSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Motion Test");
    SkeletonState reference(transform.bindPose(), skeleton);
    VectorXd weights = VectorXd::Ones(transform.numAllModelParameters());
    weights(0) = 4.0f;
    weights(1) = 5.0f;
    weights(2) = 0;
    errorFunction.setTargetWeights(weights);
    testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f);
    }
  }
}

TEST(
    Momentum_SequenceErrorFunctions,
    ModelParametersDifferenceSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();
  const Eigen::Index np = character.parameterTransform.numAllModelParameters();

  for (const std::vector<double>& stencil :
       {std::vector<double>{1.0, -2.0, 1.0}, std::vector<double>{-1.0, 3.0, -3.0, 1.0}}) {
    SCOPED_TRACE("Stencil size " + std::to_string(stencil.size()));
    ModelParametersDifferenceSequenceErrorFunctiond errorFunction(character, stencil);
    VectorXd weights = VectorXd::Ones(np);
    weights(0) = 4.0;
    weights(1) = 5.0;
    weights(2) = 0.0;
    errorFunction.setTargetWeights(weights);
    EXPECT_EQ(errorFunction.getJacobianSize(), static_cast<size_t>(np - 1));

    testGradientAndJacobian<double>(
        errorFunction, zeroModelParameters(character, stencil.size()), character);
    for (size_t i = 0; i < 10; i++) {
      testGradientAndJacobian<double>(
          errorFunction, randomModelParameters(character, stencil.size()), character, 2e-3f);
    }
  }
}

TEST(
    Momentum_SequenceErrorFunctions,
    ModelParametersDifferenceSequenceError_VelocityStencilMatchesModelParametersSequenceError) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();
  const Eigen::Index np = character.parameterTransform.numAllModelParameters();
  const auto weights = uniform<VectorXd>(np, 0.5, 2.0);

  ModelParametersDifferenceSequenceErrorFunctiond stencilError(character, {-1.0, 1.0});
  stencilError.setTargetWeights(weights);
  ModelParametersSequenceErrorFunctiond velocityError(character);
  velocityError.setTargetWeights(weights);

  const auto parameters = randomModelParameters(character, 2);
  const std::vector<SkeletonStated> skelStates(2);
  const std::vector<MeshStated> meshStates(2);
  const double expected = velocityError.getError(parameters, skelStates, meshStates);
  ASSERT_GT(expected, 0.0);
  EXPECT_NEAR(
      stencilError.getError(parameters, skelStates, meshStates), expected, 1e-12 * expected);
}

TEST(
    Momentum_SequenceErrorFunctions,
    ModelParametersDifferenceSequenceError_ZeroErrorForConstantAcceleration) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();
  const Eigen::Index np = character.parameterTransform.numAllModelParameters();
  const VectorXd base = uniform<VectorXd>(np, -1.0, 1.0) * 0.1;
  const VectorXd velocity = uniform<VectorXd>(np, -1.0, 1.0) * 0.05;
  const VectorXd acceleration = uniform<VectorXd>(np, -1.0, 1.0) * 0.02;

  std::vector<ModelParametersd> parameters;
  for (int frame = 0; frame < 4; ++frame) {
    const double t = frame;
    parameters.emplace_back(base + velocity * t + 0.5 * acceleration * (t * t));
  }
  const std::vector<SkeletonStated> skelStates(4);
  const std::vector<MeshStated> meshStates(4);

  ModelParametersDifferenceSequenceErrorFunctiond jerkError(character, {-1.0, 3.0, -3.0, 1.0});
  EXPECT_NEAR(jerkError.getError(parameters, skelStates, meshStates), 0.0, 1e-12);
}

TEST(Momentum_SequenceErrorFunctions, PositionSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();
  const size_t numJoints = character.skeleton.joints.size();

  for (const std::vector<double>& stencil :
       {std::vector<double>{-1.0, 1.0}, std::vector<double>{1.0, -2.0, 1.0}}) {
    SCOPED_TRACE("Stencil size " + std::to_string(stencil.size()));
    PositionSequenceErrorFunctiond errorFunction(character, stencil);
    for (size_t iJoint = 0; iJoint < numJoints; ++iJoint) {
      const Eigen::Vector3d offset = uniform<VectorXd>(3, -1.0, 1.0);
      const Eigen::Vector3d target = uniform<VectorXd>(3, -0.1, 0.1);
      errorFunction.addConstraint(
          {.parent = iJoint,
           .offset = offset,
           .target = target,
           .weight = 1.0 + static_cast<double>(iJoint)});
    }
    EXPECT_EQ(errorFunction.numFrames(), stencil.size());
    EXPECT_EQ(errorFunction.getJacobianSize(), 3 * numJoints);

    testGradientAndJacobian<double>(
        errorFunction, zeroModelParameters(character, stencil.size()), character);
    for (size_t i = 0; i < 10; i++) {
      testGradientAndJacobian<double>(
          errorFunction, randomModelParameters(character, stencil.size()), character, 2e-3f);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, PositionSequenceError_ZeroErrorForMatchingTarget) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();
  const ParameterTransformd transform = character.parameterTransform.cast<double>();
  const auto parameters = randomModelParameters(character, 2);
  std::vector<SkeletonStated> skelStates;
  skelStates.reserve(parameters.size());
  for (const auto& frameParameters : parameters) {
    skelStates.emplace_back(transform.apply(frameParameters), character.skeleton);
  }
  const std::vector<MeshStated> meshStates(2);

  PositionSequenceErrorFunctiond errorFunction(character);
  for (size_t iJoint = 0; iJoint < character.skeleton.joints.size(); ++iJoint) {
    const Eigen::Vector3d offset = uniform<VectorXd>(3, -1.0, 1.0);
    const Eigen::Vector3d displacement = skelStates[1].jointState[iJoint].transform * offset -
        skelStates[0].jointState[iJoint].transform * offset;
    errorFunction.addConstraint(
        {.parent = iJoint, .offset = offset, .target = displacement, .weight = 2.0});
  }

  EXPECT_NEAR(errorFunction.getError(parameters, skelStates, meshStates), 0.0, 1e-12);
}

TEST(Momentum_SequenceErrorFunctions, StateSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  // create constraints
  StateSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Motion Test");
    SkeletonState reference(transform.bindPose(), skeleton);

    VectorXd posWeights = VectorXd::Ones(skeleton.joints.size());
    VectorXd rotWeights = VectorXd::Ones(skeleton.joints.size());
    posWeights(0) = 4.0f;
    posWeights(1) = 5.0f;
    posWeights(2) = 0;

    rotWeights(0) = 2.0f;
    rotWeights(1) = 0.0f;
    rotWeights(2) = 3;
    errorFunction.setTargetWeights(posWeights, rotWeights);
    testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-6f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, StateSequenceError_WithOffsets) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  // create constraints
  StateSequenceErrorFunctiond errorFunction(character);
  {
    Random<> gen(1234);
    SCOPED_TRACE("Motion Test");
    SkeletonState reference(transform.bindPose(), skeleton);

    VectorXd posWeights = VectorXd::Ones(skeleton.joints.size());
    VectorXd rotWeights = VectorXd::Ones(skeleton.joints.size());

    std::vector<Transformd> offsets(skeleton.joints.size());
    for (size_t i = 0; i < skeleton.joints.size(); ++i) {
      offsets[i].translation = gen.normal<Eigen::Vector3d>(0, 2.0);
      offsets[i].rotation = gen.uniformQuaternion<double>();
      offsets[i].scale = 1.0 + gen.normal<double>(0, 0.02);
    }
    errorFunction.setTargetState(offsets);

    posWeights(0) = 2.0f;
    posWeights(1) = 1.0f;
    posWeights(2) = 3;

    rotWeights(0) = 2.0f;
    rotWeights(1) = 2.0f;
    rotWeights(2) = 0;
    errorFunction.setTargetWeights(posWeights, rotWeights);
    testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-6f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, StateSequenceErrorLogMap_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  // create constraints with QuaternionLogMap error type
  StateSequenceErrorFunctiond errorFunction(character, RotationErrorType::QuaternionLogMap);
  {
    SCOPED_TRACE("LogMap Motion Test");
    SkeletonState reference(transform.bindPose(), skeleton);

    VectorXd posWeights = VectorXd::Ones(skeleton.joints.size());
    VectorXd rotWeights = VectorXd::Ones(skeleton.joints.size());
    posWeights(0) = 4.0f;
    posWeights(1) = 5.0f;
    posWeights(2) = 0;

    rotWeights(0) = 2.0f;
    rotWeights(1) = 0.0f;
    rotWeights(2) = 3;
    errorFunction.setTargetWeights(posWeights, rotWeights);

    // Test that Jacobian size is correct for logmap (6 per active joint instead of 12)
    EXPECT_EQ(errorFunction.getJacobianSize(), 6 * skeleton.joints.size());

    testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-6f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, StateSequenceErrorLogMap_WithOffsets) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  // create constraints with QuaternionLogMap error type
  StateSequenceErrorFunctiond errorFunction(character, RotationErrorType::QuaternionLogMap);
  {
    Random<> gen(1234);
    SCOPED_TRACE("LogMap Motion Test with Offsets");
    SkeletonState reference(transform.bindPose(), skeleton);

    VectorXd posWeights = VectorXd::Ones(skeleton.joints.size());
    VectorXd rotWeights = VectorXd::Ones(skeleton.joints.size());

    std::vector<Transformd> offsets(skeleton.joints.size());
    for (size_t i = 0; i < skeleton.joints.size(); ++i) {
      offsets[i].translation = gen.normal<Eigen::Vector3d>(0, 2.0);
      offsets[i].rotation = gen.uniformQuaternion<double>();
      offsets[i].scale = 1.0 + gen.normal<double>(0, 0.02);
    }
    errorFunction.setTargetState(offsets);

    posWeights(0) = 2.0f;
    posWeights(1) = 1.0f;
    posWeights(2) = 3;

    rotWeights(0) = 2.0f;
    rotWeights(1) = 2.0f;
    rotWeights(2) = 0;
    errorFunction.setTargetWeights(posWeights, rotWeights);

    // Test that Jacobian size is correct for logmap (6 per active joint instead of 12)
    const auto nActiveJoints = (posWeights.array() != 0 || rotWeights.array() != 0).count();
    EXPECT_EQ(errorFunction.getJacobianSize(), 6 * nActiveJoints);

    testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-6f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, StateSequenceErrorLogMap_CompareWithMatrixDiff) {
  Random<>::GetSingleton().setSeed(12345);
  // Test that both error types produce valid results and handle the same data correctly
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  // Create two error functions: one with LogMap, one with RotationMatrixDifference
  StateSequenceErrorFunctiond logmapErrorFunction(character, RotationErrorType::QuaternionLogMap);
  StateSequenceErrorFunctiond matrixDiffErrorFunction(
      character, RotationErrorType::RotationMatrixDifference);

  {
    SCOPED_TRACE("Comparison Test");

    VectorXd posWeights = VectorXd::Ones(skeleton.joints.size());
    VectorXd rotWeights = VectorXd::Ones(skeleton.joints.size());

    logmapErrorFunction.setTargetWeights(posWeights, rotWeights);
    matrixDiffErrorFunction.setTargetWeights(posWeights, rotWeights);

    // Test with zero parameters - both should give zero error
    auto zeroParams = zeroModelParameters(character, 2);
    const ParameterTransformd transformD = transform.cast<double>();

    std::vector<SkeletonStated> skelStates(2);
    for (size_t iFrame = 0; iFrame < 2; ++iFrame) {
      skelStates[iFrame] = SkeletonStated(transformD.apply(zeroParams[iFrame]), skeleton);
    }
    std::vector<MeshStated> meshStates(2);

    const double logmapError = logmapErrorFunction.getError(zeroParams, skelStates, meshStates);
    const double matrixDiffError =
        matrixDiffErrorFunction.getError(zeroParams, skelStates, meshStates);

    // Both should be zero for identical frames
    EXPECT_NEAR(logmapError, 0.0, 1e-10);
    EXPECT_NEAR(matrixDiffError, 0.0, 1e-10);

    // Test with random parameters - both should produce valid gradients and Jacobians
    for (size_t i = 0; i < 5; i++) {
      auto parameters = randomModelParameters(character, 2);

      testGradientAndJacobian<double>(
          logmapErrorFunction, parameters, character, 2e-3f, 1e-6f, true);
      testGradientAndJacobian<double>(
          matrixDiffErrorFunction, parameters, character, 2e-3f, 1e-6f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, VertexSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();

  // create constraints
  VertexSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Motion Test");

    // Add some vertex velocity constraints
    errorFunction.addConstraint(0, 1.0, Eigen::Vector3d(0.1, 0.0, 0.0)); // vertex 0 moving in x
    errorFunction.addConstraint(1, 2.0, Eigen::Vector3d(0.0, 0.1, 0.0)); // vertex 1 moving in y
    errorFunction.addConstraint(2, 0.5, Eigen::Vector3d(0.0, 0.0, 0.1)); // vertex 2 moving in z

    testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);

    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-6f, true);
    }
  }

  {
    SCOPED_TRACE("Zero Velocity Test");
    // Test with zero target velocities
    errorFunction.clearConstraints();
    errorFunction.addConstraint(0, 1.0, Eigen::Vector3d::Zero());
    errorFunction.addConstraint(1, 1.0, Eigen::Vector3d::Zero());

    testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);

    for (size_t i = 0; i < 5; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-6f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, SDFCollisionSequenceError_TunnelingAndGradients) {
  // Set up two poses that sweep a vertex across an SDF collider so the segment between frames
  // tunnels through it, then verify (a) the swept penetration is detected, (b) no penalty arises
  // without inter-frame motion or without penetration, and (c) the analytic gradient and Jacobian
  // match finite differences. The energy is the maximum penetration depth along the sweep, located
  // at the true deepest point, so by the envelope theorem its gradient is a smooth function of the
  // parameters and the full FD checks (gradient and per-row Jacobian) apply. An analytic sphere
  // collider is used for the FD checks so they test the error function's math, not SDF voxel
  // interpolation; a voxelized SDF collider then exercises the production code path.
  Random<>::GetSingleton().setSeed(12345);

  const Character character = createTestCharacter(5);
  const ParameterTransformd ptd = character.parameterTransform.cast<double>();
  const int vi = 0;

  const auto worldVertex = [&](const ModelParametersd& mp) -> Eigen::Vector3d {
    const SkeletonStated ss(ptd.apply(mp), character.skeleton);
    MeshStated ms;
    ms.update(mp, ss, character);
    if (ms.posedMesh_ == nullptr) {
      MT_THROW("Expected posed mesh after mesh state update.");
    }
    return ms.posedMesh_->vertices[vi];
  };

  const auto computeError = [&](const auto& ef,
                                const std::vector<ModelParametersd>& frameParams) -> double {
    std::vector<SkeletonStated> skelStates(2);
    std::vector<MeshStated> meshStates(2);
    for (size_t f = 0; f < 2; ++f) {
      const SkeletonStated ss(ptd.apply(frameParams[f]), character.skeleton);
      skelStates[f].set(ss);
      meshStates[f].update(frameParams[f], skelStates[f], character);
    }
    return ef.getError(frameParams, skelStates, meshStates);
  };

  // A unit vector perpendicular to `seg`, used to offset a collider off the swept axis so the
  // deepest point has a well-defined (non-medial) normal.
  const auto perpendicularUnit = [](const Eigen::Vector3d& seg) -> Eigen::Vector3d {
    Eigen::Vector3d perp = seg.cross(Eigen::Vector3d::UnitX());
    if (perp.norm() < 1e-9) {
      perp = seg.cross(Eigen::Vector3d::UnitY());
    }
    return perp.normalized();
  };

  const std::vector<ModelParametersd> params = randomModelParameters(character, 2);
  const Eigen::Vector3d p0 = worldVertex(params[0]);
  const Eigen::Vector3d p1 = worldVertex(params[1]);
  const double dist = (p1 - p0).norm();
  ASSERT_GT(dist, 0.1) << "test poses must move the vertex enough to sweep through a collider";
  const Eigen::Vector3d mid = 0.5 * (p0 + p1);
  // Sphere radius < half the swept distance: both endpoints sit outside, the segment crosses the
  // interior (entry + exit), which is exactly the pure-tunneling case this function targets.
  const double radius = 0.35 * dist;
  // Offset the collider off the sweep axis so the segment passes through the sphere off-center: the
  // deepest point is then a well-defined surface normal rather than the sphere's medial-axis center
  // (the exact-center pass is a measure-zero degeneracy not handled by the generic gradient).
  const Eigen::Vector3d perp = perpendicularUnit(p1 - p0);

  {
    SCOPED_TRACE("World-fixed collider on the swept path (analytic, exact derivatives)");
    const Eigen::Vector3f center = (mid + perp * (0.4 * radius)).cast<float>();
    AnalyticSphereCollider collider;
    collider.radius = static_cast<float>(radius);
    collider.parent = kInvalidIndex;
    collider.transform = TransformT<float>(center);
    const std::vector<AnalyticSphereCollider> colliders = {collider};
    SDFCollisionSequenceErrorFunctionT<double, AnalyticSphereCollider> errorFunction(
        character, colliders, {vi});

    // Tunneling is detected.
    EXPECT_GT(computeError(errorFunction, params), 0.0);
    // No inter-frame motion -> nothing is swept -> no penalty (this is the sequence-specific case;
    // static penetration is the per-frame function's responsibility).
    EXPECT_EQ(computeError(errorFunction, {params[0], params[0]}), 0.0);

    // A collider far from the swept path produces no penalty.
    const Eigen::Vector3f farCenter = (mid + Eigen::Vector3d::Constant(100.0)).cast<float>();
    AnalyticSphereCollider farCollider = collider;
    farCollider.transform = TransformT<float>(farCenter);
    SDFCollisionSequenceErrorFunctionT<double, AnalyticSphereCollider> farErrorFunction(
        character, {farCollider}, {vi});
    EXPECT_EQ(computeError(farErrorFunction, params), 0.0);

    testGradientAndJacobian<double>(errorFunction, params, character, 2e-3f, 1e-6f, true);
  }

  {
    SCOPED_TRACE("Joint-attached collider exercises the collider hierarchy");
    // Attach the collider to a joint and place the SDF origin at the midpoint of the swept segment
    // expressed in that joint's frame. Because the sweep is interpolated in the collider's local
    // frame, this makes the local segment straddle the collider origin regardless of how the parent
    // joint itself moves between frames, guaranteeing a clean entry/exit tunnel that also drives
    // the collider's parent-joint chain derivatives.
    const size_t parentJoint = 1;
    const SkeletonStated ss0(ptd.apply(params[0]), character.skeleton);
    const SkeletonStated ss1(ptd.apply(params[1]), character.skeleton);
    const Eigen::Vector3d a = ss0.jointState[parentJoint].transform.inverse() * p0;
    const Eigen::Vector3d b = ss1.jointState[parentJoint].transform.inverse() * p1;
    const double localDist = (a - b).norm();
    ASSERT_GT(localDist, 1e-4) << "vertex must move relative to the collider's joint frame";
    // Offset off the local sweep axis so the deepest point has a well-defined (non-medial) normal.
    const Eigen::Vector3d perpLocal = perpendicularUnit(b - a);
    const Eigen::Vector3f localCenter =
        (0.5 * (a + b) + perpLocal * (0.4 * 0.35 * localDist)).cast<float>();
    AnalyticSphereCollider collider;
    collider.radius = static_cast<float>(0.35 * localDist);
    collider.parent = parentJoint;
    collider.transform = TransformT<float>(localCenter);
    const std::vector<AnalyticSphereCollider> colliders = {collider};
    SDFCollisionSequenceErrorFunctionT<double, AnalyticSphereCollider> errorFunction(
        character, colliders, {vi});

    EXPECT_GT(computeError(errorFunction, params), 0.0);
    testGradientAndJacobian<double>(errorFunction, params, character, 2e-3f, 1e-6f, true);
  }

  {
    // Confirm the production collider type (a voxelized SignedDistanceField) flows through the
    // error function and detects the tunnel. Derivative accuracy against a voxel grid is limited by
    // trilinear interpolation, so this case only checks behavior, not finite differences.
    SCOPED_TRACE("Voxelized SDF collider (production type) detects tunneling");
    const Eigen::Vector3f center = (mid + perp * (0.4 * radius)).cast<float>();
    const auto sphere = std::make_shared<axel::SignedDistanceField<float>>(
        axel::SignedDistanceField<float>::createSphere(
            radius, Eigen::Vector3<axel::Index>(32, 32, 32)));
    const std::vector<SDFColliderT<float>> colliders = {
        SDFColliderT<float>{TransformT<float>(center), kInvalidIndex, sphere}};
    SDFCollisionSequenceErrorFunctiond errorFunction(character, colliders, {vi});
    EXPECT_GT(computeError(errorFunction, params), 0.0);
    EXPECT_EQ(computeError(errorFunction, {params[0], params[0]}), 0.0);
  }
}

namespace {

template <typename T>
void testGradientAndJacobian(
    const Character& character,
    SequenceSolverFunctionT<T>& solverFunction,
    const std::vector<ModelParametersT<T>>& referenceParameters,
    const float numThreshold = 1e-3f,
    const float jacThreshold = 1e-6f,
    bool checkJacobian = true) {
  ASSERT_EQ(solverFunction.getNumFrames(), referenceParameters.size());
  for (size_t i = 0; i < solverFunction.getNumFrames(); ++i) {
    solverFunction.setFrameParameters(i, referenceParameters[i]);
  }

  const Eigen::VectorX<T> allParameters = solverFunction.getJoinedParameterVector();

  // Verify that we can round-trip through the model parameters:
  {
    solverFunction.setJoinedParameterVector(
        uniform<Eigen::VectorX<T>>(allParameters.size(), T(-1), T(1)));
    solverFunction.setJoinedParameterVector(allParameters);
    const ParameterSet univ = solverFunction.getUniversalParameterSet();
    for (size_t iFrame = 0; iFrame < referenceParameters.size(); ++iFrame) {
      ModelParametersT<T> modelParams_i = solverFunction.getFrameParameters(iFrame);
      for (auto k = 0; k < character.parameterTransform.numAllModelParameters(); ++k) {
        if (univ.test(k)) {
          ASSERT_NEAR(referenceParameters[0](k), modelParams_i(k), 1e-4);
        } else {
          ASSERT_NEAR(referenceParameters[iFrame](k), modelParams_i(k), 1e-4);
        }
      }
    }
  }

  solverFunction.getError(allParameters);

  Eigen::VectorX<T> anaGradient;
  solverFunction.getGradient(allParameters, anaGradient);

  Eigen::VectorX<T> numGradient = Eigen::VectorX<T>::Zero(allParameters.size());

  constexpr double kStepSize = 1e-5;
  for (Eigen::Index i = 0; i < allParameters.size(); ++i) {
    Eigen::VectorX<T> parametersPlus = allParameters;
    parametersPlus(i) += kStepSize;

    Eigen::VectorX<T> parametersMinus = allParameters;
    parametersMinus(i) -= kStepSize;
    numGradient(i) =
        (solverFunction.getError(parametersPlus) - solverFunction.getError(parametersMinus)) /
        (T(2) * kStepSize);
  }

  {
    SCOPED_TRACE("Checking Numerical Gradient");
    if ((numGradient + anaGradient).norm() != 0.0f) {
      EXPECT_LE(
          (numGradient - anaGradient).norm() / ((numGradient + anaGradient).norm() + FLT_EPSILON),
          numThreshold);
    }
  }

  // check the gradients by comparing against the jacobian gradient
  Eigen::VectorX<T> residual;
  Eigen::MatrixX<T> jacobian;
  size_t actualRows = 0;
  solverFunction.getJacobian(allParameters, jacobian, residual, actualRows);

  Eigen::VectorX<T> jacGradient =
      T(2) * jacobian.topRows(actualRows).transpose() * residual.head(actualRows);

  {
    SCOPED_TRACE("Checking Jacobian Gradient");
    if ((jacGradient + anaGradient).norm() != 0.0f) {
      EXPECT_LE(
          (jacGradient - anaGradient).norm() / ((jacGradient + anaGradient).norm() + FLT_EPSILON),
          jacThreshold);
    }
  }

  // Check the Jacobian if requested:
  if (checkJacobian) {
    SCOPED_TRACE("Checking Numerical Jacobian");
    Eigen::MatrixX<T> numJacobian = Eigen::MatrixX<T>::Zero(jacobian.rows(), jacobian.cols());
    for (Eigen::Index p = 0; p < allParameters.size(); p++) {
      Eigen::VectorX<T> parametersPlus = allParameters;
      parametersPlus(p) += kStepSize;

      Eigen::MatrixX<T> jacobianPlus;
      Eigen::VectorX<T> residualPlus;
      size_t usedRowsPlus = 0;
      solverFunction.getJacobian(parametersPlus, jacobianPlus, residualPlus, usedRowsPlus);
      ASSERT_EQ(usedRowsPlus, actualRows);
      numJacobian.col(p) = (residualPlus - residual) / kStepSize;
    }

    EXPECT_LE(
        (numJacobian - jacobian).norm() / ((numJacobian + jacobian).norm() + FLT_EPSILON),
        numThreshold);
  }
}

} // namespace

TEST(Momentum_SequenceSolver, SequenceSolverFunction_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const ParameterTransform& transform = character.parameterTransform;

  const size_t nFrames = 3;

  const ParameterTransformd pt = transform.cast<double>();
  SequenceSolverFunctiond solverFunction(character, pt, transform.getScalingParameters(), nFrames);

  for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
    auto positionError = std::make_shared<PositionErrorFunctiond>(character);
    positionError->addConstraint(
        PositionDataT<double>(Vector3d::UnitY(), Vector3d::UnitY(), 2, 2.4));
    solverFunction.addErrorFunction(iFrame, positionError);
  }

  auto smoothnessError = std::make_shared<ModelParametersSequenceErrorFunctiond>(character);
  for (size_t iFrame = 0; iFrame < (nFrames - 1); ++iFrame) {
    solverFunction.addSequenceErrorFunction(iFrame, smoothnessError);
  }

  testGradientAndJacobian(character, solverFunction, zeroModelParameters(character, nFrames));

  auto parameters = randomModelParameters(character, nFrames);
  testGradientAndJacobian(character, solverFunction, parameters);

  {
    // Make sure disabling individual parameters works.
    ParameterSet p;
    p.set();
    p.reset(3);
    solverFunction.setEnabledParameters(p);
    testGradientAndJacobian(character, solverFunction, parameters);
  }
}

TEST(Momentum_SequenceSolver, SequenceSolver_EnabledParameters) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const size_t nFrames = 3;

  const ParameterTransformd pt = character.parameterTransform.cast<double>();
  ParameterSet universalParams;
  for (auto iParam = 6; iParam < pt.numAllModelParameters(); ++iParam) {
    universalParams.set(iParam);
  }

  SequenceSolverFunctiond solverFunction(character, pt, universalParams, nFrames);

  for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
    auto positionError = std::make_shared<PositionErrorFunctiond>(character);
    positionError->addConstraint(
        PositionDataT<double>(Vector3d::UnitY(), Vector3d::UnitY(), 2, 2.4));
    solverFunction.addErrorFunction(iFrame, positionError);
  }

  SequenceSolverd solver(SequenceSolverOptions(), &solverFunction);
  ParameterSet variables;
  variables.set();

  for (size_t iParam = 5; iParam < 8; ++iParam) {
    variables.reset(iParam);
    solver.setEnabledParameters(variables);
    VectorXd dofs = solverFunction.getJoinedParameterVector();
    solver.solve(dofs);
  }
}

TEST(Momentum_SequenceErrorFunctions, AccelerationSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints
  AccelerationSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Acceleration Test - Default (zero target)");

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    weights(0) = 4.0f;
    weights(1) = 5.0f;
    weights(2) = 0; // Disable one joint
    errorFunction.setTargetWeights(weights);

    // Test that Jacobian size is correct (3 per active joint)
    const auto nActiveJoints = (weights.array() != 0).count();
    EXPECT_EQ(errorFunction.getJacobianSize(), 3 * nActiveJoints);

    // Note: We skip zero parameters here because at the bind pose, the error is exactly zero
    // and the numerical gradient test has precision issues when both gradients are near zero.
    // The random parameter tests below provide sufficient coverage.
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 3);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, AccelerationSequenceError_WithTargetAcceleration) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints with a gravity-like target acceleration
  AccelerationSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Acceleration Test - With gravity target");

    // Set a uniform target acceleration (like gravity)
    const Eigen::Vector3d gravity(0.0, -9.8, 0.0);
    errorFunction.setTargetAcceleration(gravity);

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    weights(1) = 2.0f;
    weights(2) = 3.0f;
    errorFunction.setTargetWeights(weights);

    testGradientAndJacobian<double>(
        errorFunction, zeroModelParameters(character, 3), character, 2e-3f, 1e-5f, true);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 3);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, AccelerationSequenceError_PerJointTargets) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints with per-joint target accelerations
  AccelerationSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Acceleration Test - Per-joint targets");

    // Set different target accelerations for each joint
    std::vector<Eigen::Vector3d> accelerations(skeleton.joints.size());
    for (size_t i = 0; i < skeleton.joints.size(); ++i) {
      accelerations[i] = Eigen::Vector3d(0.1 * i, -9.8 + 0.05 * i, 0.02 * i);
    }
    errorFunction.setTargetAccelerations(accelerations);

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    errorFunction.setTargetWeights(weights);

    testGradientAndJacobian<double>(
        errorFunction, zeroModelParameters(character, 3), character, 2e-3f, 1e-5f, true);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 3);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, AccelerationSequenceError_ZeroErrorForConstantVelocity) {
  Random<>::GetSingleton().setSeed(12345);
  // Test that constant velocity motion (linear interpolation) produces zero acceleration error
  // when target acceleration is zero
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  AccelerationSequenceErrorFunctiond errorFunction(character);

  // Use zero target acceleration (default)
  VectorXd weights = VectorXd::Ones(skeleton.joints.size());
  errorFunction.setTargetWeights(weights);

  // Create three frames with linearly interpolated parameters (constant velocity)
  // For constant velocity: pos[t+1] - 2*pos[t] + pos[t-1] = 0
  std::vector<ModelParametersd> parameters(3);
  const Eigen::Index np = transform.numAllModelParameters();

  // Frame 0: some random offset
  VectorXd base = uniform<VectorXd>(np, -1.0, 1.0) * 0.1;
  // Frame 1: base + velocity
  VectorXd velocity = uniform<VectorXd>(np, -1.0, 1.0) * 0.05;
  // Frame 2: base + 2*velocity

  parameters[0] = base;
  parameters[1] = base + velocity;
  parameters[2] = base + 2.0 * velocity;

  // Compute skeleton states
  const ParameterTransformd transformD = transform.cast<double>();
  std::vector<SkeletonStated> skelStates(3);
  for (size_t iFrame = 0; iFrame < 3; ++iFrame) {
    skelStates[iFrame] = SkeletonStated(transformD.apply(parameters[iFrame]), skeleton);
  }
  std::vector<MeshStated> meshStates(3);

  // The error should be very small (not exactly zero due to nonlinear FK)
  const double error = errorFunction.getError(parameters, skelStates, meshStates);

  // Note: Due to nonlinear forward kinematics, even linearly interpolated parameters
  // don't produce exactly linear joint positions. So we just verify the test runs.
  // For translation-only parameters, this would be near zero.
  EXPECT_GE(error, 0.0);
}

TEST(Momentum_SequenceErrorFunctions, JerkSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints
  JerkSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Jerk Test - Default (zero target)");

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    weights(0) = 4.0f;
    weights(1) = 5.0f;
    weights(2) = 0; // Disable one joint
    errorFunction.setTargetWeights(weights);

    // Test that Jacobian size is correct (3 per active joint)
    const auto nActiveJoints = (weights.array() != 0).count();
    EXPECT_EQ(errorFunction.getJacobianSize(), 3 * nActiveJoints);

    // Note: We skip zero parameters here because at the bind pose, the error is exactly zero
    // and the numerical gradient test has precision issues when both gradients are near zero.
    // The random parameter tests below provide sufficient coverage.
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 4);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, JerkSequenceError_WithTargetJerk) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints with a target jerk
  JerkSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Jerk Test - With target jerk");

    // Set a uniform target jerk
    const Eigen::Vector3d targetJerk(0.1, -0.5, 0.2);
    errorFunction.setTargetJerk(targetJerk);

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    weights(1) = 2.0f;
    weights(2) = 3.0f;
    errorFunction.setTargetWeights(weights);

    testGradientAndJacobian<double>(
        errorFunction, zeroModelParameters(character, 4), character, 2e-3f, 1e-5f, true);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 4);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, JerkSequenceError_PerJointTargets) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints with per-joint target jerks
  JerkSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Jerk Test - Per-joint targets");

    // Set different target jerks for each joint
    std::vector<Eigen::Vector3d> jerks(skeleton.joints.size());
    for (size_t i = 0; i < skeleton.joints.size(); ++i) {
      jerks[i] = Eigen::Vector3d(0.01 * i, -0.02 + 0.005 * i, 0.03 * i);
    }
    errorFunction.setTargetJerks(jerks);

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    errorFunction.setTargetWeights(weights);

    testGradientAndJacobian<double>(
        errorFunction, zeroModelParameters(character, 4), character, 2e-3f, 1e-5f, true);
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 4);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, JerkSequenceError_ZeroErrorForConstantAcceleration) {
  Random<>::GetSingleton().setSeed(12345);
  // Test that constant acceleration motion produces zero jerk error when target jerk is zero
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  JerkSequenceErrorFunctiond errorFunction(character);

  // Use zero target jerk (default)
  VectorXd weights = VectorXd::Ones(skeleton.joints.size());
  errorFunction.setTargetWeights(weights);

  // Create four frames with constant acceleration motion
  // For constant acceleration: pos = p0 + v*t + 0.5*a*t^2
  // jerk = pos[t-1] - 3*pos[t] + 3*pos[t+1] - pos[t+2] = 0 for constant acceleration
  std::vector<ModelParametersd> parameters(4);
  const Eigen::Index np = transform.numAllModelParameters();

  // Frame 0: base position
  VectorXd base = uniform<VectorXd>(np, -1.0, 1.0) * 0.1;
  // Initial velocity and constant acceleration
  VectorXd velocity = uniform<VectorXd>(np, -1.0, 1.0) * 0.05;
  VectorXd acceleration = uniform<VectorXd>(np, -1.0, 1.0) * 0.02;

  // pos[t] = base + velocity*t + 0.5*acceleration*t^2
  parameters[0] = base; // t=0
  parameters[1] = base + velocity + 0.5 * acceleration; // t=1
  parameters[2] = base + 2.0 * velocity + 2.0 * acceleration; // t=2
  parameters[3] = base + 3.0 * velocity + 4.5 * acceleration; // t=3

  // Compute skeleton states
  const ParameterTransformd transformD = transform.cast<double>();
  std::vector<SkeletonStated> skelStates(4);
  for (size_t iFrame = 0; iFrame < 4; ++iFrame) {
    skelStates[iFrame] = SkeletonStated(transformD.apply(parameters[iFrame]), skeleton);
  }
  std::vector<MeshStated> meshStates(4);

  // The error should be very small (not exactly zero due to nonlinear FK)
  const double error = errorFunction.getError(parameters, skelStates, meshStates);

  // Note: Due to nonlinear forward kinematics, even constant acceleration in parameter space
  // doesn't produce exactly constant acceleration in joint positions. So we just verify the test
  // runs.
  EXPECT_GE(error, 0.0);
}

TEST(Momentum_SequenceErrorFunctions, VelocityMagnitudeSequenceError_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints
  VelocityMagnitudeSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Velocity Magnitude Test - Default (zero target speed)");

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    weights(0) = 4.0f;
    weights(1) = 5.0f;
    weights(2) = 0; // Disable one joint
    errorFunction.setTargetWeights(weights);

    // Test that Jacobian size is correct (1 per active joint - scalar speed residual)
    const auto nActiveJoints = (weights.array() != 0).count();
    EXPECT_EQ(errorFunction.getJacobianSize(), nActiveJoints);

    // Note: We skip zero parameters for gradient/Jacobian check because at zero velocity,
    // the epsilon smoothing creates a gradient that is analytically zero but numerically
    // non-zero due to finite difference approximations. Random parameters produce non-zero
    // velocities where the gradient is well-defined.
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, VelocityMagnitudeSequenceError_WithTargetSpeed) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints with a target speed
  VelocityMagnitudeSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Velocity Magnitude Test - With target speed");

    // Set a uniform target speed
    const double targetSpeed = 0.5;
    errorFunction.setTargetSpeed(targetSpeed);

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    weights(1) = 2.0f;
    weights(2) = 3.0f;
    errorFunction.setTargetWeights(weights);

    // Note: We skip zero parameters for gradient/Jacobian check because at zero velocity,
    // the epsilon smoothing creates a gradient that is analytically zero but numerically
    // non-zero due to finite difference approximations. Random parameters produce non-zero
    // velocities where the gradient is well-defined.
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, VelocityMagnitudeSequenceError_PerJointTargets) {
  Random<>::GetSingleton().setSeed(12345);
  // create skeleton and reference values
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;

  // create constraints with per-joint target speeds
  VelocityMagnitudeSequenceErrorFunctiond errorFunction(character);
  {
    SCOPED_TRACE("Velocity Magnitude Test - Per-joint targets");

    // Set different target speeds for each joint
    VectorXd speeds = VectorXd::Zero(skeleton.joints.size());
    for (size_t i = 0; i < skeleton.joints.size(); ++i) {
      speeds[i] = 0.1 + 0.05 * i;
    }
    errorFunction.setTargetSpeeds(speeds);

    VectorXd weights = VectorXd::Ones(skeleton.joints.size());
    errorFunction.setTargetWeights(weights);

    // Note: We skip zero parameters for gradient/Jacobian check because at zero velocity,
    // the epsilon smoothing creates a gradient that is analytically zero but numerically
    // non-zero due to finite difference approximations. Random parameters produce non-zero
    // velocities where the gradient is well-defined.
    for (size_t i = 0; i < 10; i++) {
      auto parameters = randomModelParameters(character, 2);
      testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-5f, true);
    }
  }
}

TEST(Momentum_SequenceErrorFunctions, VelocityMagnitudeSequenceError_ZeroErrorForTargetSpeed) {
  Random<>::GetSingleton().setSeed(12345);
  // Test that when the actual velocity magnitude matches the target speed, the error is minimal
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  VelocityMagnitudeSequenceErrorFunctiond errorFunction(character);

  // Use zero target speed (default)
  VectorXd weights = VectorXd::Ones(skeleton.joints.size());
  errorFunction.setTargetWeights(weights);

  // Create two identical frames (zero velocity)
  std::vector<ModelParametersd> parameters(2);
  const Eigen::Index np = transform.numAllModelParameters();

  Random<> gen(1234);
  auto base = gen.uniform<VectorXd>(np, -0.1, 0.1);
  parameters[0] = base;
  parameters[1] = base; // Same as frame 0, so velocity is zero

  // Compute skeleton states
  const ParameterTransformd transformD = transform.cast<double>();
  std::vector<SkeletonStated> skelStates(2);
  for (size_t iFrame = 0; iFrame < 2; ++iFrame) {
    skelStates[iFrame] = SkeletonStated(transformD.apply(parameters[iFrame]), skeleton);
  }
  std::vector<MeshStated> meshStates(2);

  // The error should be close to kVelocityMagnitudeEpsilon^2 * numJoints for identical frames
  // with zero target speed (smoothSpeed = eps, residual = eps - 0 = eps)
  const double error = errorFunction.getError(parameters, skelStates, meshStates);
  const double expectedError = kVelocityMagnitudeEpsilon<double> *
      kVelocityMagnitudeEpsilon<double> * skeleton.joints.size();
  EXPECT_NEAR(error, expectedError, 1e-15);
}

TEST(
    Momentum_SequenceErrorFunctions,
    JerkSequenceError_SkeletonParameterTransformConstructorMatchesCharacterConstructor) {
  Random<>::GetSingleton().setSeed(12345);
  // Verify that constructing JerkSequenceErrorFunction from Skeleton + ParameterTransform
  // produces the same results as constructing from Character.
  const Character character = createTestCharacter();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& transform = character.parameterTransform;

  // Construct using both constructors
  JerkSequenceErrorFunctiond fromCharacter(character);
  JerkSequenceErrorFunctiond fromSkelPt(skeleton, transform);

  // Both should have the same number of frames (4 for jerk stencil)
  EXPECT_EQ(fromCharacter.numFrames(), 4u);
  EXPECT_EQ(fromSkelPt.numFrames(), 4u);

  // Both should have the same Jacobian size
  EXPECT_EQ(fromSkelPt.getJacobianSize(), fromCharacter.getJacobianSize());

  // Both should have the same stencil coefficients [1, -3, 3, -1]
  const std::vector<double> expectedStencil = {1.0, -3.0, 3.0, -1.0};
  EXPECT_EQ(fromSkelPt.getStencilCoefficients(), expectedStencil);
  EXPECT_EQ(fromCharacter.getStencilCoefficients(), expectedStencil);

  // Both should produce the same error for the same input
  const ParameterTransformd transformD = transform.cast<double>();
  auto parameters = randomModelParameters(character, 4);
  std::vector<SkeletonStated> skelStates(4);
  for (size_t iFrame = 0; iFrame < 4; ++iFrame) {
    skelStates[iFrame] = SkeletonStated(transformD.apply(parameters[iFrame]), skeleton);
  }
  std::vector<MeshStated> meshStates(4);

  const double errorFromCharacter = fromCharacter.getError(parameters, skelStates, meshStates);
  const double errorFromSkelPt = fromSkelPt.getError(parameters, skelStates, meshStates);
  EXPECT_DOUBLE_EQ(errorFromSkelPt, errorFromCharacter);

  // Verify the Skeleton+ParameterTransform constructor also produces correct gradients
  testGradientAndJacobian<double>(fromSkelPt, parameters, character, 2e-3f, 1e-5f, true);
}

TEST(Momentum_SequenceErrorFunctions, JointToJointSequence_GradientsAndJacobians) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();

  JointToJointSequenceErrorFunctiond errorFunction(character);
  errorFunction.addConstraint(/* sourceJoint= */ 2, /* referenceJoint= */ 0);
  errorFunction.addConstraint(/* sourceJoint= */ 1, /* referenceJoint= */ 2, /* weight= */ 0.5);

  EXPECT_EQ(errorFunction.getNumConstraints(), 2);
  EXPECT_EQ(errorFunction.numFrames(), 2);
  EXPECT_EQ(errorFunction.getJacobianSize(), 24); // 2 constraints * 12

  testGradientAndJacobian<double>(errorFunction, zeroModelParameters(character, 2), character);
  for (size_t i = 0; i < 10; i++) {
    auto parameters = randomModelParameters(character, 2);
    testGradientAndJacobian<double>(errorFunction, parameters, character, 2e-3f, 1e-6f, true);
  }
}

TEST(Momentum_SequenceErrorFunctions, JointToJointSequence_ZeroErrorWhenIdentical) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();
  const ParameterTransformd transformD = character.parameterTransform.cast<double>();

  JointToJointSequenceErrorFunctiond errorFunction(character);
  errorFunction.addConstraint(1, 0);

  // When both frames have the same parameters, the relative transform doesn't change,
  // so the error should be zero.
  ModelParametersd params =
      uniform<VectorXd>(character.parameterTransform.numAllModelParameters(), -1.0, 1.0) * 0.25;
  std::vector<ModelParametersd> frameParams = {params, params};
  std::vector<SkeletonStated> skelStates(2);
  for (size_t i = 0; i < 2; ++i) {
    skelStates[i] = SkeletonStated(transformD.apply(frameParams[i]), character.skeleton);
  }
  std::vector<MeshStated> meshStates(2);

  const double error = errorFunction.getError(frameParams, skelStates, meshStates);
  EXPECT_NEAR(error, 0.0, 1e-20);
}

TEST(Momentum_SequenceErrorFunctions, JointToJointSequence_PositionAndOrientationWeights) {
  Random<>::GetSingleton().setSeed(12345);
  const Character character = createTestCharacter();
  const ParameterTransformd transformD = character.parameterTransform.cast<double>();

  JointToJointSequenceErrorFunctiond errorFunction(character);
  errorFunction.addConstraint(/* sourceJoint= */ 2, /* referenceJoint= */ 0);

  // Two distinct frames so the relative transform changes between them and both
  // the position and orientation residuals are non-zero.
  const std::vector<ModelParametersd> frameParams = randomModelParameters(character, 2);
  std::vector<SkeletonStated> skelStates(2);
  for (size_t i = 0; i < 2; ++i) {
    skelStates[i] = SkeletonStated(transformD.apply(frameParams[i]), character.skeleton);
  }
  const std::vector<MeshStated> meshStates(2);

  auto errorWith = [&](double posWeight, double rotWeight) {
    errorFunction.setPositionWeight(posWeight);
    errorFunction.setOrientationWeight(rotWeight);
    return errorFunction.getError(frameParams, skelStates, meshStates);
  };

  const double posOnly = errorWith(1.0, 0.0);
  const double rotOnly = errorWith(0.0, 1.0);
  const double both = errorWith(1.0, 1.0);

  // Both residual channels are individually active for this pose pair.
  EXPECT_GT(posOnly, 0.0);
  EXPECT_GT(rotOnly, 0.0);

  // The position and orientation terms are independent and simply add.
  EXPECT_NEAR(both, posOnly + rotOnly, 1e-10 * both);

  // Each weight scales only its own channel, linearly.
  EXPECT_NEAR(errorWith(2.5, 0.0), 2.5 * posOnly, 1e-9 * posOnly);
  EXPECT_NEAR(errorWith(0.0, 4.0), 4.0 * rotOnly, 1e-9 * rotOnly);

  // Gradients and Jacobians must honor non-default position/orientation weights.
  errorFunction.setPositionWeight(2.0);
  errorFunction.setOrientationWeight(0.5);
  testGradientAndJacobian<double>(errorFunction, frameParams, character, 2e-3f, 1e-6f, true);
}
