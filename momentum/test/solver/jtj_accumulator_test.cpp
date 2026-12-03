/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/math/random.h"
#include "momentum/solver/jtj_accumulator.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace {

using namespace momentum;

using Types = testing::Types<float, double>;

/// A Jacobian with rows in groups of three. Each group has one random column pattern, like the rows
/// of a 3D position constraint. `density` is the part of the columns that a group sets.
template <typename T>
MatrixX<T> makeSparseJacobian(Random<>& rng, Eigen::Index rows, Eigen::Index cols, float density) {
  MatrixX<T> result = MatrixX<T>::Zero(rows, cols);
  for (Eigen::Index r0 = 0; r0 < rows; r0 += 3) {
    for (Eigen::Index c = 0; c < cols; ++c) {
      if (rng.uniform<float>(0.0f, 1.0f) >= density) {
        continue;
      }
      for (Eigen::Index r = r0; r < std::min(r0 + 3, rows); ++r) {
        result(r, c) = rng.uniform<T>(T(-1), T(1));
      }
    }
  }
  return result;
}

template <typename T>
struct JtJAccumulatorTest : testing::Test {
  using Type = T;
  Random<> rng{12345};

  MatrixX<T> makeSparseJacobian(Eigen::Index rows, Eigen::Index cols, float density) {
    return ::makeSparseJacobian<T>(rng, rows, cols, density);
  }
};

TYPED_TEST_SUITE(JtJAccumulatorTest, Types);

// The result is the dense product for sparse, dense and mixed Jacobians. The row count need not be
// a multiple of the tile height. The result adds to the existing JtJ and JtR.
TYPED_TEST(JtJAccumulatorTest, MatchesDenseProduct) {
  using T = typename TestFixture::Type;
  const T tolerance = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);

  JtJAccumulatorT<T> accumulator;
  for (const Eigen::Index rows : {1, 15, 16, 17, 100, 257}) {
    for (const Eigen::Index cols : {1, 7, 40, 130}) {
      for (const float density : {0.0f, 0.1f, 0.3f, 1.0f}) {
        MatrixX<T> jacobian = this->makeSparseJacobian(rows, cols, density);
        // Make the first rows dense so that sparse and dense tiles are mixed.
        if (density > 0.0f && density < 0.5f && rows > 20) {
          jacobian.topRows(20) = this->rng.template uniform<MatrixX<T>>(20, cols, T(-1), T(1));
        }
        const auto residual = this->rng.template uniform<VectorX<T>>(rows, T(-1), T(1));

        const auto initialJtJ = this->rng.template uniform<MatrixX<T>>(cols, cols, T(-1), T(1));
        const auto initialJtR = this->rng.template uniform<VectorX<T>>(cols, T(-1), T(1));
        MatrixX<T> jtj = initialJtJ;
        VectorX<T> jtr = initialJtR;
        accumulator.accumulate(jacobian, residual, jtj, jtr);

        const MatrixX<T> expectedJtJ = initialJtJ + jacobian.transpose() * jacobian;
        const VectorX<T> expectedJtR = initialJtR + jacobian.transpose() * residual;
        const MatrixX<T> lowerError = (jtj - expectedJtJ).template triangularView<Eigen::Lower>();
        const MatrixX<T> upperChange =
            (jtj - initialJtJ).template triangularView<Eigen::StrictlyUpper>();
        const T scale = T(1) + T(rows);
        EXPECT_LE(lowerError.cwiseAbs().maxCoeff(), tolerance * scale)
            << "rows=" << rows << " cols=" << cols << " density=" << density;
        EXPECT_LE((jtr - expectedJtR).cwiseAbs().maxCoeff(), tolerance * scale)
            << "rows=" << rows << " cols=" << cols << " density=" << density;
        EXPECT_EQ(upperChange.cwiseAbs().maxCoeff(), T(0));
      }
    }
  }
}

// The Jacobian can be a block of a larger matrix. The solver passes such a block: the active rows
// and columns of its storage.
TYPED_TEST(JtJAccumulatorTest, AcceptsBlockOfLargerMatrix) {
  using T = typename TestFixture::Type;
  const T tolerance = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);

  const MatrixX<T> storage = this->makeSparseJacobian(90, 60, 0.2f);
  const auto residualStorage = this->rng.template uniform<VectorX<T>>(90, T(-1), T(1));
  const auto jacobian = storage.block(5, 0, 70, 45);
  const auto residual = residualStorage.segment(5, 70);

  JtJAccumulatorT<T> accumulator;
  MatrixX<T> jtj = MatrixX<T>::Zero(45, 45);
  VectorX<T> jtr = VectorX<T>::Zero(45);
  accumulator.accumulate(jacobian, residual, jtj, jtr);

  const MatrixX<T> expectedJtJ = jacobian.transpose() * jacobian;
  const MatrixX<T> lowerError = (jtj - expectedJtJ).template triangularView<Eigen::Lower>();
  EXPECT_LE(lowerError.cwiseAbs().maxCoeff(), tolerance * 70);
  EXPECT_LE((jtr - jacobian.transpose() * residual).cwiseAbs().maxCoeff(), tolerance * 70);
}

// A NaN or Inf Jacobian entry is not skipped. It reaches the diagonal and the gradient entry of its
// column. Thus JtJ fails to factor, as with the dense product.
TYPED_TEST(JtJAccumulatorTest, NonFiniteEntriesPropagate) {
  using T = typename TestFixture::Type;

  MatrixX<T> jacobian = this->makeSparseJacobian(40, 50, 0.1f);
  jacobian(21, 13) = std::numeric_limits<T>::quiet_NaN();
  jacobian(3, 30) = std::numeric_limits<T>::infinity();
  const VectorX<T> residual = VectorX<T>::Ones(40);

  JtJAccumulatorT<T> accumulator;
  MatrixX<T> jtj = MatrixX<T>::Zero(50, 50);
  VectorX<T> jtr = VectorX<T>::Zero(50);
  accumulator.accumulate(jacobian, residual, jtj, jtr);

  EXPECT_TRUE(std::isnan(jtj(13, 13)));
  EXPECT_TRUE(std::isnan(jtr(13)));
  EXPECT_TRUE(std::isinf(jtj(30, 30)));
  EXPECT_TRUE(std::isinf(jtr(30)));
}

// Add a float Jacobian to double normal equations. The result is the double product of the float
// entries, for sparse and dense tiles.
TEST(JtJAccumulatorMixedPrecisionTest, FloatJacobianDoubleNormalEquations) {
  Random<> rng{12345};
  MatrixX<float> jacobian = makeSparseJacobian<float>(rng, 70, 50, 0.1f);
  jacobian.topRows(20) = rng.uniform<MatrixX<float>>(20, 50, -1.0f, 1.0f);
  const auto residual = rng.uniform<VectorX<float>>(70, -1.0f, 1.0f);

  JtJAccumulatorT<double> accumulator;
  MatrixX<double> jtj = MatrixX<double>::Zero(50, 50);
  VectorX<double> jtr = VectorX<double>::Zero(50);
  accumulator.accumulateFromFloat(jacobian, residual, jtj, jtr);

  const MatrixX<double> jacobianDouble = jacobian.cast<double>();
  const MatrixX<double> expectedJtJ = jacobianDouble.transpose() * jacobianDouble;
  const MatrixX<double> lowerError = (jtj - expectedJtJ).triangularView<Eigen::Lower>();
  EXPECT_LE(lowerError.cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LE(
      (jtr - jacobianDouble.transpose() * residual.cast<double>()).cwiseAbs().maxCoeff(), 1e-12);
}

} // namespace
