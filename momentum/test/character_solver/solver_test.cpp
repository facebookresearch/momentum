/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character/character.h"
#include "momentum/character/skeleton_state.h"
#include "momentum/character/types.h"
#include "momentum/character_solver/gauss_newton_solver_qr.h"
#include "momentum/character_solver/limit_error_function.h"
#include "momentum/character_solver/model_parameters_error_function.h"
#include "momentum/character_solver/orientation_error_function.h"
#include "momentum/character_solver/position_error_function.h"
#include "momentum/character_solver/skeleton_solver_function.h"
#include "momentum/character_solver/transform_pose.h"
#include "momentum/character_solver/trust_region_qr.h"
#include "momentum/math/fmt_eigen.h"
#include "momentum/math/random.h"
#include "momentum/math/types.h"
#include "momentum/solver/gauss_newton_solver.h"
#include "momentum/solver/subset_gauss_newton_solver.h"
#include "momentum/test/character/character_helpers.h"
#include "momentum/test/solver/solver_test_helpers.h"

#include <gtest/gtest.h>

#include <chrono>
#include <limits>
#include <type_traits>

using namespace momentum;

using Types = testing::Types<float, double>;

template <typename T>
struct GaussNewtonQRTest : testing::Test {
  using Type = T;
  Random<> rng{12345};
};

TYPED_TEST_SUITE(GaussNewtonQRTest, Types);

TYPED_TEST(GaussNewtonQRTest, CompareGaussNewton) {
  using T = typename TestFixture::Type;

  const Character character = createTestCharacter();
  ParameterTransformT<T> castedCharacterParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& parameterTransform = character.parameterTransform;

  SkeletonState initialBodySkeletonState(parameterTransform.zero(), skeleton);

  const Eigen::VectorX<T> parametersInit =
      Eigen::VectorX<T>::Zero(parameterTransform.numAllModelParameters());

  const size_t nFrames = 10;

  std::vector<Eigen::VectorX<T>> targetParams;

  SolverOptions solverOptions;
  solverOptions.minIterations = 2;
  solverOptions.maxIterations = 10;

  auto subsetGaussNewtonSolverOptions = SubsetGaussNewtonSolverOptions(solverOptions);
  subsetGaussNewtonSolverOptions.doLineSearch = true;
  subsetGaussNewtonSolverOptions.regularization = 0.05;

  auto gaussNewtonSolverOptions = GaussNewtonSolverOptions(solverOptions);
  gaussNewtonSolverOptions.doLineSearch = true;
  gaussNewtonSolverOptions.regularization = 0.05;

  auto gaussNewtonSolverQROptions = GaussNewtonSolverQROptions(solverOptions);
  gaussNewtonSolverQROptions.doLineSearch = true;
  gaussNewtonSolverQROptions.regularization = 0.05;

  for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
    SkeletonSolverFunctionT<T> solverFunction(character, castedCharacterParameterTransform);

    ModelParametersT<T> randomParams_cur = this->rng.template uniform<VectorX<T>>(
        parameterTransform.numAllModelParameters(), T(-1), T(1));

    targetParams.push_back(randomParams_cur.v);

    auto positionErrorFunction =
        std::make_shared<PositionErrorFunctionT<T>>(skeleton, parameterTransform);
    auto orientErrorFunction =
        std::make_shared<OrientationErrorFunctionT<T>>(skeleton, parameterTransform);
    SkeletonStateT<T> skelState_cur(
        castedCharacterParameterTransform.apply(randomParams_cur), character.skeleton);
    for (size_t iJoint = 0; iJoint < skelState_cur.jointState.size(); ++iJoint) {
      positionErrorFunction->addConstraint(
          PositionDataT<T>(
              Eigen::Vector3<T>::Zero(),
              skelState_cur.jointState[iJoint].translation().template cast<T>(),
              iJoint,
              1.0));
      orientErrorFunction->addConstraint(
          OrientationDataT<T>(
              Eigen::Quaternion<T>::Identity(),
              skelState_cur.jointState[iJoint].rotation().template cast<T>(),
              iJoint,
              1.0));
    }

    solverFunction.addErrorFunction(positionErrorFunction);
    solverFunction.addErrorFunction(orientErrorFunction);

    SubsetGaussNewtonSolverT<T> solver_sub(subsetGaussNewtonSolverOptions, &solverFunction);
    const T err_sub = test::checkAndTimeSolver<T>(solverFunction, solver_sub, parametersInit);
    GaussNewtonSolverOptions options(test::defaultSolverOptions());
    options.useBlockJtJ = true;
    GaussNewtonSolverT<T> solver_gn(gaussNewtonSolverOptions, &solverFunction);
    const T err_gn = test::checkAndTimeSolver<T>(solverFunction, solver_gn, parametersInit);
    GaussNewtonSolverQRT<T> solver_qr(gaussNewtonSolverQROptions, &solverFunction);
    const T err_qr = test::checkAndTimeSolver<T>(solverFunction, solver_qr, parametersInit);

    // QR solver should do at least as well as Gauss-Newton.
    EXPECT_LE(err_qr, (T(1.001) * err_gn + T(0.001)));
    EXPECT_LE(err_sub, (T(1.001) * err_gn + T(0.001)));
  }
}

template <typename T>
struct TrustRegionTest : public testing::Test {
  using Type = T;
  Random<> rng{12345};
};

TYPED_TEST_SUITE(TrustRegionTest, Types);

TYPED_TEST(TrustRegionTest, PerfectQuadratic) {
  using T = typename TestFixture::Type;

  const Character character = createTestCharacter();
  ParameterTransformT<T> castedCharacterParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;
  const ParameterTransform& parameterTransform = character.parameterTransform;

  const Eigen::VectorX<T> parametersInit =
      Eigen::VectorX<T>::Zero(parameterTransform.numAllModelParameters());

  const size_t nFrames = 10;

  for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
    SkeletonSolverFunctionT<T> solverFunction(character, castedCharacterParameterTransform);

    ModelParametersT<T> randomParams_cur = this->rng.template uniform<VectorX<T>>(
        parameterTransform.numAllModelParameters(), T(-1), T(1));

    auto mpErrorFunction =
        std::make_shared<ModelParametersErrorFunctionT<T>>(skeleton, parameterTransform);
    Eigen::VectorX<T> weights =
        this->rng
            .template uniform<VectorX<T>>(parameterTransform.numAllModelParameters(), T(-1), T(1))
            .array()
            .abs();
    mpErrorFunction->setTargetParameters(randomParams_cur, weights);
    solverFunction.addErrorFunction(mpErrorFunction);

    TrustRegionQRT<T> solver_tr(test::defaultSolverOptions(), &solverFunction);
    const T err_tr = test::checkAndTimeSolver<T>(solverFunction, solver_tr, parametersInit);
    GaussNewtonSolverOptions options(test::defaultSolverOptions());
    options.useBlockJtJ = true;
    GaussNewtonSolverT<T> solver_gn(test::defaultSolverOptions(), &solverFunction);
    const T err_gn = test::checkAndTimeSolver<T>(solverFunction, solver_gn, parametersInit);

    // Trust Region solver should do at least as well as Gauss-Newton.
    EXPECT_LE(err_tr, (1.001 * err_gn + 0.001));
  }
}

TYPED_TEST(TrustRegionTest, SanityCheck) {
  using T = typename TestFixture::Type;

  const Character character = createTestCharacter();
  ParameterTransformT<T> castedCharacterParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;

  SkeletonState initialBodySkeletonState(character.parameterTransform.zero(), skeleton);

  const Eigen::VectorX<T> parametersInit =
      Eigen::VectorX<T>::Zero(character.parameterTransform.numAllModelParameters());

  const size_t nFrames = 10;

  std::vector<Eigen::VectorX<T>> targetParams;

  for (size_t iFrame = 0; iFrame < nFrames; ++iFrame) {
    SkeletonSolverFunctionT<T> solverFunction(character, castedCharacterParameterTransform);

    ModelParametersT<T> randomParams_cur = this->rng.template uniform<VectorX<T>>(
        character.parameterTransform.numAllModelParameters(), T(-1), T(1));

    targetParams.push_back(randomParams_cur.v);

    auto positionErrorFunction =
        std::make_shared<PositionErrorFunctionT<T>>(skeleton, character.parameterTransform);
    auto orientErrorFunction =
        std::make_shared<OrientationErrorFunctionT<T>>(skeleton, character.parameterTransform);
    SkeletonStateT<T> skelState_cur(
        castedCharacterParameterTransform.apply(randomParams_cur), character.skeleton);
    for (size_t iJoint = 0; iJoint < skelState_cur.jointState.size(); ++iJoint) {
      positionErrorFunction->addConstraint(
          PositionDataT<T>(
              Eigen::Vector3<T>::Zero(),
              skelState_cur.jointState[iJoint].translation().template cast<T>(),
              iJoint,
              1.0));
      orientErrorFunction->addConstraint(
          OrientationDataT<T>(
              Eigen::Quaternion<T>::Identity(),
              skelState_cur.jointState[iJoint].rotation().template cast<T>(),
              iJoint,
              1.0));
    }

    solverFunction.addErrorFunction(positionErrorFunction);
    solverFunction.addErrorFunction(orientErrorFunction);

    TrustRegionQRT<T> solver_tr(test::defaultSolverOptions(), &solverFunction);
    const T err_tr = test::checkAndTimeSolver<T>(solverFunction, solver_tr, parametersInit);
    GaussNewtonSolverQRT<T> solver_qr(test::defaultSolverOptions(), &solverFunction);
    const T err_qr = test::checkAndTimeSolver<T>(solverFunction, solver_qr, parametersInit);
    GaussNewtonSolverOptions options(test::defaultSolverOptions());
    options.useBlockJtJ = true;
    GaussNewtonSolverT<T> solver_gn(options, &solverFunction);
    const T err_gn = test::checkAndTimeSolver<T>(solverFunction, solver_gn, parametersInit);

    // Trust Region solver and QR solver should do at least as well as Gauss-Newton.
    EXPECT_LE(err_tr, (1.001 * err_gn + 0.001));
    EXPECT_LE(err_qr, (1.001 * err_gn + 0.001));
  }
}

// The bidiagonal subproblem must reproduce the dense regularized step and model decrease, and
// findLambda must land the step on the trust region boundary.
TYPED_TEST(TrustRegionTest, SubproblemMatchesDenseSolve) {
  using T = typename TestFixture::Type;
  using MatrixT = Eigen::MatrixX<T>;
  using VectorT = Eigen::VectorX<T>;
  const T tol = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);

  const Eigen::Index n = 20;
  MatrixT R = this->rng.template uniform<MatrixT>(n, n, T(-1), T(1))
                  .template triangularView<Eigen::Upper>();
  R.diagonal().array() += T(2);
  const auto y = this->rng.template uniform<VectorT>(n, T(-1), T(1));
  const VectorT Rty = R.transpose() * y;

  detail::TrustRegionSubproblem<T> subproblem(R, y);
  VectorT w;
  for (const T lambda : {T(0), T(1e-3), T(0.1), T(10)}) {
    subproblem.solve(lambda, w);
    const VectorT p = subproblem.parameterStep(w);
    const VectorT pRef = (R.transpose() * R + lambda * MatrixT::Identity(n, n)).ldlt().solve(Rty);
    EXPECT_LE((p - pRef).norm(), tol * pRef.norm()) << "lambda = " << lambda;
    EXPECT_NEAR(w.norm(), p.norm(), tol * p.norm());

    const T decreaseRef = y.squaredNorm() - (R * pRef - y).squaredNorm();
    EXPECT_NEAR(subproblem.predictedDecrease(w), decreaseRef, tol * std::abs(decreaseRef));
  }

  subproblem.solve(T(0), w);
  const T radius = T(0.3) * w.norm();
  subproblem.findLambda(radius, T(0), w);
  EXPECT_LE(w.norm(), T(1.01) * radius);
  EXPECT_GE(w.norm(), T(0.99) * radius);
}

// A zero column in R makes the unregularized step undefined; findLambda must still return a
// finite step inside the trust region.
TYPED_TEST(TrustRegionTest, SubproblemSingular) {
  using T = typename TestFixture::Type;
  using MatrixT = Eigen::MatrixX<T>;
  using VectorT = Eigen::VectorX<T>;

  const Eigen::Index n = 10;
  MatrixT R = this->rng.template uniform<MatrixT>(n, n, T(-1), T(1))
                  .template triangularView<Eigen::Upper>();
  R.col(3).setZero();
  const auto y = this->rng.template uniform<VectorT>(n, T(-1), T(1));

  detail::TrustRegionSubproblem<T> subproblem(R, y);
  VectorT w;
  const T radius = T(0.5);
  subproblem.findLambda(radius, T(0), w);
  EXPECT_TRUE(w.allFinite());
  EXPECT_LE(w.norm(), T(1.01) * radius);
  EXPECT_GT(subproblem.predictedDecrease(w), T(0));
}

// Constraining only a few joints leaves many parameters with (nearly) zero Jacobian columns, which
// makes the unregularized trust region subproblem singular.
TYPED_TEST(TrustRegionTest, RankDeficient) {
  using T = typename TestFixture::Type;

  const Character character = createTestCharacter(26);
  const ParameterTransformT<T> castedParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;
  const auto nParams = character.parameterTransform.numAllModelParameters();
  const Eigen::VectorX<T> parametersInit = Eigen::VectorX<T>::Zero(nParams);

  for (size_t iFrame = 0; iFrame < 10; ++iFrame) {
    SkeletonSolverFunctionT<T> solverFunction(character, castedParameterTransform);

    const ModelParametersT<T> targetParams =
        this->rng.template uniform<VectorX<T>>(nParams, T(-1), T(1));
    const SkeletonStateT<T> targetState(castedParameterTransform.apply(targetParams), skeleton);

    auto positionErrorFunction =
        std::make_shared<PositionErrorFunctionT<T>>(skeleton, character.parameterTransform);
    for (size_t iJoint = 0; iJoint < skeleton.joints.size(); iJoint += 6) {
      positionErrorFunction->addConstraint(
          PositionDataT<T>(
              Eigen::Vector3<T>::Zero(),
              targetState.jointState[iJoint].translation(),
              iJoint,
              1.0));
    }
    solverFunction.addErrorFunction(positionErrorFunction);
    solverFunction.addErrorFunction(std::make_shared<LimitErrorFunctionT<T>>(character));

    const double errInit = solverFunction.getError(parametersInit);
    TrustRegionQRT<T> solver(test::defaultSolverOptions(), &solverFunction);
    solver.setEnabledParameters(allParams());
    Eigen::VectorX<T> parameters = parametersInit;
    solver.solve(parameters);
    const double errFinal = solverFunction.getError(parameters);

    EXPECT_TRUE(parameters.allFinite());
    EXPECT_LT(errFinal, 0.01 * errInit);
  }
}

namespace {

// Extended Rosenbrock function as a least-squares problem with no character behind it, one
// Jacobian block per pair of parameters:
//   r_{2i} = 10 * (x_{2i+1} - x_{2i}^2),  r_{2i+1} = 1 - x_{2i}.
template <typename T>
class RosenbrockSolverFunction : public SolverFunctionT<T> {
 public:
  explicit RosenbrockSolverFunction(size_t numPairs) {
    this->numParameters_ = 2 * numPairs;
    this->actualParameters_ = this->numParameters_;
  }

  double getError(const Eigen::VectorX<T>& parameters) override {
    double error = 0.0;
    for (size_t iPair = 0; iPair < this->numParameters_ / 2; ++iPair) {
      error += residual(parameters, iPair).squaredNorm();
    }
    return error;
  }

  double getGradient(const Eigen::VectorX<T>& parameters, Eigen::VectorX<T>& gradient) override {
    gradient.setZero(parameters.size());
    for (size_t iPair = 0; iPair < this->numParameters_ / 2; ++iPair) {
      gradient.template segment<2>(2 * iPair) +=
          T(2) * jacobian(parameters, iPair).transpose() * residual(parameters, iPair);
    }
    return getError(parameters);
  }

  void initializeJacobianComputation(const Eigen::VectorX<T>& /* parameters */) override {}

  [[nodiscard]] size_t getJacobianBlockCount() const override {
    return this->numParameters_ / 2;
  }

  [[nodiscard]] size_t getJacobianBlockSize(size_t /* blockIndex */) const override {
    return 2;
  }

  double computeJacobianBlock(
      const Eigen::VectorX<T>& parameters,
      size_t blockIndex,
      Eigen::Ref<Eigen::MatrixX<T>> jacobianBlock,
      Eigen::Ref<Eigen::VectorX<T>> residualBlock,
      size_t& actualRows) override {
    jacobianBlock.template block<2, 2>(0, 2 * blockIndex) = jacobian(parameters, blockIndex);
    residualBlock.template head<2>() = residual(parameters, blockIndex);
    actualRows = 2;
    return residualBlock.template head<2>().squaredNorm();
  }

  void updateParameters(Eigen::VectorX<T>& parameters, const Eigen::VectorX<T>& delta) override {
    parameters -= delta;
  }

 private:
  static Eigen::Vector2<T> residual(const Eigen::VectorX<T>& x, size_t iPair) {
    const T x0 = x[2 * iPair];
    const T x1 = x[2 * iPair + 1];
    return {T(10) * (x1 - x0 * x0), T(1) - x0};
  }

  static Eigen::Matrix2<T> jacobian(const Eigen::VectorX<T>& x, size_t iPair) {
    Eigen::Matrix2<T> result;
    result << T(-20) * x[2 * iPair], T(10), T(-1), T(0);
    return result;
  }
};

} // namespace

// TrustRegionQR only needs the block-wise Jacobian interface, so it can solve problems that are
// not built from a character.
TYPED_TEST(TrustRegionTest, GenericSolverFunction) {
  using T = typename TestFixture::Type;

  const size_t numPairs = 3;
  RosenbrockSolverFunction<T> solverFunction(numPairs);

  SolverOptions options;
  options.minIterations = 4;
  options.maxIterations = 200;
  options.threshold = 1.0f;
  TrustRegionQRT<T> solver(options, &solverFunction);
  solver.setEnabledParameters(allParams());

  // The standard Rosenbrock starting point, which lies on the far side of the curved valley.
  Eigen::VectorX<T> parameters(2 * numPairs);
  for (size_t iPair = 0; iPair < numPairs; ++iPair) {
    parameters.template segment<2>(2 * iPair) << T(-1.2), T(1);
  }
  solver.solve(parameters);

  EXPECT_LE((parameters - Eigen::VectorX<T>::Ones(2 * numPairs)).norm(), T(1e-3)) << parameters;
}

template <typename T>
struct TransformPoseTest : testing::Test {
  using Type = T;
  Random<> rng{12345};
};

TYPED_TEST_SUITE(TransformPoseTest, Types);

// Create a character where the transform parameters are divided between two joints:
[[nodiscard]] Character createDividedRootCharacter() {
  Skeleton skel;

  auto createJoint = [&](const char* name, Eigen::Quaternionf preRot, Eigen::Vector3f trans) {
    Joint joint;
    joint.name = name;
    joint.parent = (skel.joints.empty() ? kInvalidIndex : skel.joints.size() - 1);
    joint.preRotation = preRot;
    joint.translationOffset = trans;
    const size_t jointIndex = skel.joints.size();
    skel.joints.push_back(joint);
    return jointIndex;
  };

  const auto worldJoint =
      createJoint("root", Eigen::Quaternionf::Identity(), Eigen::Vector3f::Zero());
  const auto rootJoint =
      createJoint("world", Eigen::Quaternionf::Identity(), Eigen::Vector3f::UnitY());
  const auto childJoint =
      createJoint("child", Eigen::Quaternionf::Identity(), Eigen::Vector3f::UnitX());

  ParameterTransform paramTransform;
  const auto numJointParameters = skel.joints.size() * kParametersPerJoint;
  paramTransform.name = {
      {"root_tx",
       "root_ty",
       "root_tz",
       "root_rx",
       "root_ry",
       "root_rz",
       "scale_global",
       "joint1_rx"}};

  paramTransform.offsets = Eigen::VectorXf::Zero(numJointParameters);
  paramTransform.transform.resize(numJointParameters, static_cast<int>(paramTransform.name.size()));

  std::vector<Eigen::Triplet<float>> triplets;
  triplets.emplace_back(static_cast<int>(worldJoint * kParametersPerJoint + 0), 0, 1.0f); // root_tx
  triplets.emplace_back(static_cast<int>(rootJoint * kParametersPerJoint + 1), 1, 1.0f); // root_ty
  triplets.emplace_back(static_cast<int>(rootJoint * kParametersPerJoint + 2), 2, 1.0f); // root_tz
  triplets.emplace_back(static_cast<int>(rootJoint * kParametersPerJoint + 3), 3, 1.0f); // root_rx
  triplets.emplace_back(static_cast<int>(worldJoint * kParametersPerJoint + 4), 4, 1.0f); // root_ry
  triplets.emplace_back(static_cast<int>(rootJoint * kParametersPerJoint + 5), 5, 1.0f); // root_rz
  triplets.emplace_back(
      static_cast<int>(worldJoint * kParametersPerJoint + 6), 6, 1.0f); // scale_global
  triplets.emplace_back(
      static_cast<int>(childJoint * kParametersPerJoint + 3), 7, 1.0f); // joint1_rx

  paramTransform.transform.setFromTriplets(triplets.begin(), triplets.end());
  paramTransform.activeJointParams = paramTransform.computeActiveJointParams();

  return {skel, paramTransform};
}

TYPED_TEST(TransformPoseTest, ValidateTransformSimple) {
  using T = typename TestFixture::Type;

  const Character character = createTestCharacter();
  ParameterTransformT<T> castedCharacterParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;

  SkeletonState initialBodySkeletonState(character.parameterTransform.zero(), skeleton);

  ModelParametersT<T> randomParams_init = this->rng.template uniform<VectorX<T>>(
      character.parameterTransform.numAllModelParameters(), -1.0, 1.0);

  std::vector<TransformT<T>> transforms;
  transforms.emplace_back(
      Vector3<T>::Zero(), Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitY())));
  transforms.emplace_back(
      Vector3<T>(5, 15, 3), Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitX())));
  transforms.emplace_back(
      Vector3<T>(205, -15, -304),
      Quaternion<T>(
          AngleAxis<T>(pi<T>() / 2, Vector3<T>::UnitZ()) *
          AngleAxis<T>(pi<T>() / 4, Vector3<T>::UnitX())));

  const std::vector<ModelParametersT<T>> modelParams_final = transformPose(
      character,
      std::vector<ModelParametersT<T>>(transforms.size(), randomParams_init),
      transforms);

  const SkeletonStateT<T> skelState_init(
      castedCharacterParameterTransform.apply(randomParams_init), character.skeleton);
  for (size_t iTransform = 0; iTransform < transforms.size(); ++iTransform) {
    const auto transform = transforms[iTransform];
    const SkeletonStateT<T> skelState_final(
        castedCharacterParameterTransform.apply(modelParams_final[iTransform]), character.skeleton);

    for (size_t iJoint = 0; iJoint < skelState_init.jointState.size(); ++iJoint) {
      const TransformT<T> targetTransform = transform * skelState_init.jointState[iJoint].transform;
      const TransformT<T> actualTransform = skelState_final.jointState[iJoint].transform;

      EXPECT_LE((targetTransform.toMatrix() - actualTransform.toMatrix()).norm(), 5e-4);
    }
  }
}

TYPED_TEST(TransformPoseTest, ValidateTransformDividedRoot) {
  using T = typename TestFixture::Type;

  const Character character = createDividedRootCharacter();
  ParameterTransformT<T> castedCharacterParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;

  SkeletonState initialBodySkeletonState(character.parameterTransform.zero(), skeleton);

  ModelParametersT<T> randomParams_init = this->rng.template uniform<VectorX<T>>(
      character.parameterTransform.numAllModelParameters(), -1.0, 1.0);

  std::vector<TransformT<T>> transforms;
  transforms.emplace_back(
      Vector3<T>::Zero(), Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitY())));
  transforms.emplace_back(
      Vector3<T>(5, 15, 3), Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitX())));
  transforms.emplace_back(
      Vector3<T>(205, -15, -304),
      Quaternion<T>(
          AngleAxis<T>(pi<T>() / 2, Vector3<T>::UnitZ()) *
          AngleAxis<T>(pi<T>() / 4, Vector3<T>::UnitX())));

  const std::vector<ModelParametersT<T>> modelParams_final = transformPose(
      character,
      std::vector<ModelParametersT<T>>(transforms.size(), randomParams_init),
      transforms);

  const SkeletonStateT<T> skelState_init(
      castedCharacterParameterTransform.apply(randomParams_init), character.skeleton);
  for (size_t iTransform = 0; iTransform < transforms.size(); ++iTransform) {
    const auto transform = transforms[iTransform];
    const SkeletonStateT<T> skelState_final(
        castedCharacterParameterTransform.apply(modelParams_final[iTransform]), character.skeleton);

    // Start at the root joint, the world joint doesn't have all the parameters it needs to match
    // the transform:
    const auto expectedError = T(50) * std::sqrt(std::numeric_limits<T>::epsilon());
    for (size_t iJoint = 1; iJoint < skelState_init.jointState.size(); ++iJoint) {
      const TransformT<T> targetTransform = transform * skelState_init.jointState[iJoint].transform;
      const TransformT<T> actualTransform = skelState_final.jointState[iJoint].transform;

      EXPECT_LE((targetTransform.toMatrix() - actualTransform.toMatrix()).norm(), expectedError);
    }
  }
}

TYPED_TEST(TransformPoseTest, ValidateTransformsContinuous) {
  using T = typename TestFixture::Type;

  const Character character = createDividedRootCharacter();
  ParameterTransformT<T> castedCharacterParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;

  SkeletonState initialBodySkeletonState(character.parameterTransform.zero(), skeleton);

  const auto root_rx_param = character.parameterTransform.getParameterIdByName("root_rx");
  const auto root_ry_param = character.parameterTransform.getParameterIdByName("root_ry");
  const auto root_rz_param = character.parameterTransform.getParameterIdByName("root_rz");
  ASSERT_LT(root_rx_param, character.parameterTransform.numAllModelParameters());
  ASSERT_LT(root_ry_param, character.parameterTransform.numAllModelParameters());
  ASSERT_LT(root_rz_param, character.parameterTransform.numAllModelParameters());

  std::vector<ModelParametersT<T>> modelParams_init;
  {
    ModelParametersT<T> randomParams_init = this->rng.template uniform<VectorX<T>>(
        character.parameterTransform.numAllModelParameters(), -1.0, 1.0);
    // 100 frames ensures we go around several times.
    for (size_t iFrame = 0; iFrame < 100; ++iFrame) {
      modelParams_init.push_back(randomParams_init);
      randomParams_init(root_rx_param) += 0.1;
      randomParams_init(root_ry_param) -= 0.05;
    }
  }

  const TransformT<T> transform(
      Vector3<T>(0, 0, 0),
      Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitY())) *
          Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitX())));

  const std::vector<ModelParametersT<T>> modelParams_final =
      transformPose(character, modelParams_init, transform);

  ASSERT_EQ(modelParams_init.size(), modelParams_final.size());

  for (size_t iPose = 0; iPose < modelParams_init.size(); ++iPose) {
    const SkeletonStateT<T> skelState_init(
        castedCharacterParameterTransform.apply(modelParams_init[iPose]), character.skeleton);
    const SkeletonStateT<T> skelState_final(
        castedCharacterParameterTransform.apply(modelParams_final[iPose]), character.skeleton);

    // Start at the root joint, the world joint doesn't have all the parameters it needs to match
    // the transform:
    const auto expectedError = T(10) * std::sqrt(std::numeric_limits<T>::epsilon());
    for (size_t iJoint = 1; iJoint < skelState_init.jointState.size(); ++iJoint) {
      const TransformT<T> targetTransform = transform * skelState_init.jointState[iJoint].transform;
      const TransformT<T> actualTransform = skelState_final.jointState[iJoint].transform;

      EXPECT_LE((targetTransform.toMatrix() - actualTransform.toMatrix()).norm(), expectedError);
    }
  }

  // Check for Euler flips:
  for (size_t iPose = 1; iPose < modelParams_init.size(); ++iPose) {
    ASSERT_NEAR(
        modelParams_final[iPose][root_rx_param], modelParams_final[iPose - 1][root_rx_param], 0.2);
    ASSERT_NEAR(
        modelParams_final[iPose][root_ry_param], modelParams_final[iPose - 1][root_ry_param], 0.2);
    ASSERT_NEAR(
        modelParams_final[iPose][root_rz_param], modelParams_final[iPose - 1][root_rz_param], 0.2);
  }
}

TYPED_TEST(TransformPoseTest, ValidateTransformsContinuousWithSkips) {
  using T = typename TestFixture::Type;

  const Character character = createDividedRootCharacter();
  ParameterTransformT<T> castedCharacterParameterTransform = character.parameterTransform.cast<T>();
  const Skeleton& skeleton = character.skeleton;

  SkeletonState initialBodySkeletonState(character.parameterTransform.zero(), skeleton);

  const auto root_rx_param = character.parameterTransform.getParameterIdByName("root_rx");
  const auto root_ry_param = character.parameterTransform.getParameterIdByName("root_ry");
  const auto root_rz_param = character.parameterTransform.getParameterIdByName("root_rz");
  ASSERT_LT(root_rx_param, character.parameterTransform.numAllModelParameters());
  ASSERT_LT(root_ry_param, character.parameterTransform.numAllModelParameters());
  ASSERT_LT(root_rz_param, character.parameterTransform.numAllModelParameters());

  std::vector<ModelParametersT<T>> modelParams_init;
  {
    ModelParametersT<T> randomParams_init = this->rng.template uniform<VectorX<T>>(
        character.parameterTransform.numAllModelParameters(), -1.0, 1.0);
    // 100 frames ensures we go around several times.
    for (size_t iFrame = 0; iFrame < 400; ++iFrame) {
      if (iFrame % 2 == 0) {
        modelParams_init.push_back(ModelParametersT<T>());
        continue;
      }

      modelParams_init.push_back(randomParams_init);
      randomParams_init(root_rx_param) -= 0.05;
      randomParams_init(root_ry_param) += 0.03;
      if (iFrame % 25 == 0) {
        randomParams_init(root_ry_param) += 2 * pi<T>();
      }
    }
  }

  const TransformT<T> transform(
      Vector3<T>(0, 0, 0),
      Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitY())) *
          Quaternion<T>(AngleAxis<T>(pi<T>(), Vector3<T>::UnitX())));

  const std::vector<ModelParametersT<T>> modelParams_final =
      transformPose(character, modelParams_init, transform);

  ASSERT_EQ(modelParams_init.size(), modelParams_final.size());

  for (size_t iPose = 0; iPose < modelParams_init.size(); ++iPose) {
    ASSERT_EQ(modelParams_final[iPose].size(), modelParams_init[iPose].size());

    if (modelParams_init[iPose].size() == 0) {
      continue;
    }

    const SkeletonStateT<T> skelState_init(
        castedCharacterParameterTransform.apply(modelParams_init[iPose]), character.skeleton);
    const SkeletonStateT<T> skelState_final(
        castedCharacterParameterTransform.apply(modelParams_final[iPose]), character.skeleton);

    // Start at the root joint, the world joint doesn't have all the parameters it needs to match
    // the transform:
    const auto expectedError = T(10) * std::sqrt(std::numeric_limits<T>::epsilon());
    for (size_t iJoint = 1; iJoint < skelState_init.jointState.size(); ++iJoint) {
      const TransformT<T> targetTransform = transform * skelState_init.jointState[iJoint].transform;
      const TransformT<T> actualTransform = skelState_final.jointState[iJoint].transform;

      EXPECT_LE((targetTransform.toMatrix() - actualTransform.toMatrix()).norm(), expectedError);
    }
  }

  // Check for Euler flips:
  ModelParametersT<T> lastPose;
  for (size_t iPose = 0; iPose < modelParams_init.size(); ++iPose) {
    ASSERT_EQ(modelParams_final[iPose].size(), modelParams_init[iPose].size());

    if (modelParams_init[iPose].size() == 0) {
      continue;
    }

    if (lastPose.size() != 0) {
      ASSERT_NEAR(modelParams_final[iPose][root_rx_param], lastPose[root_rx_param], 0.2);
      ASSERT_NEAR(modelParams_final[iPose][root_ry_param], lastPose[root_ry_param], 0.2);
      ASSERT_NEAR(modelParams_final[iPose][root_rz_param], lastPose[root_rz_param], 0.2);
    }

    lastPose = modelParams_final[iPose];
  }
}
