/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <momentum/math/random.h>
#include <momentum/math/utility.h>
#include <momentum/solver/solver_function.h>
#include <momentum/solver/trust_region_qr.h>

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>

namespace {

using namespace momentum;

using Types = testing::Types<float, double>;

template <typename T>
struct TrustRegionQRTest : testing::Test {
  using Type = T;
  Random<> rng{12345};
};

TYPED_TEST_SUITE(TrustRegionQRTest, Types);

// The bidiagonal subproblem must reproduce the dense regularized step and model decrease, and
// findLambda must land the step on the trust region boundary.
TYPED_TEST(TrustRegionQRTest, SubproblemMatchesDenseSolve) {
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
TYPED_TEST(TrustRegionQRTest, SubproblemSingular) {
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

// TrustRegionQR only needs the block-wise Jacobian interface, so it can solve problems that are
// not built from a character.
TYPED_TEST(TrustRegionQRTest, GenericSolverFunction) {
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

} // namespace
