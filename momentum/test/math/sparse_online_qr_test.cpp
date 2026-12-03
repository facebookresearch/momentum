/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/math/sparse_online_householder_qr.h"

#include "momentum/math/random.h"

#include <gtest/gtest.h>
#include <Eigen/Cholesky>

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using namespace momentum;

using Types = testing::Types<float, double>;

template <typename T>
struct SparseOnlineQRTest : testing::Test {
  using Type = T;
  Random<> rng{12345};

  /// Rows in groups of three with one random column pattern. About `density` of the columns are
  /// set. Every tenth group is empty.
  Eigen::MatrixX<T> makeSparseRows(Eigen::Index rows, Eigen::Index cols, double density) {
    Eigen::MatrixX<T> result = Eigen::MatrixX<T>::Zero(rows, cols);
    for (Eigen::Index r0 = 0; r0 < rows; r0 += 3) {
      if ((r0 / 3) % 10 == 9) {
        continue;
      }
      for (Eigen::Index c = 0; c < cols; ++c) {
        if (rng.uniform(0.0, 1.0) >= density) {
          continue;
        }
        for (Eigen::Index r = r0; r < std::min(r0 + 3, rows); ++r) {
          result(r, c) = rng.template normal<T>(T(0), T(1));
        }
      }
    }
    return result;
  }

  Eigen::VectorX<T> makeVector(Eigen::Index size) {
    return rng.template normal<Eigen::VectorX<T>>(size, T(0), T(1));
  }

  /// Shuffle `values` in place with `rng`.
  void shuffle(std::vector<Eigen::Index>& values) {
    for (auto i = static_cast<Eigen::Index>(values.size()) - 1; i > 0; --i) {
      std::swap(values[i], values[rng.uniform(Eigen::Index(0), i)]);
    }
  }
};

TYPED_TEST_SUITE(SparseOnlineQRTest, Types);

// Add rows in batches of different sizes, through a column map that picks and shuffles some of the
// columns. The solution, the Gram matrix and the gradient must match the dense damped problem.
TYPED_TEST(SparseOnlineQRTest, MatchesDenseLeastSquares) {
  using T = typename TestFixture::Type;
  const double tolerance = std::is_same_v<T, float> ? 1e-3 : 1e-9;

  for (const double density : {0.05, 0.2, 1.0}) {
    for (const Eigen::Index nUnknowns : {1, 9, 40, 70}) {
      SCOPED_TRACE(testing::Message() << "density=" << density << " unknowns=" << nUnknowns);
      // Unknown k reads column columns[k] of a wider matrix; the other columns must be ignored.
      const Eigen::Index nMatrixCols = nUnknowns + 5;
      std::vector<Eigen::Index> columns(nMatrixCols);
      std::iota(columns.begin(), columns.end(), 0);
      this->shuffle(columns);
      columns.resize(nUnknowns);

      const T lambda = T(0.5);
      SparseOnlineHouseholderQR<T> qr(nUnknowns, lambda);
      Eigen::MatrixXd gram = Eigen::MatrixXd::Identity(nUnknowns, nUnknowns) * (0.5 * 0.5);
      Eigen::VectorXd gradient = Eigen::VectorXd::Zero(nUnknowns);
      for (const Eigen::Index rows : {1, 7, 16, 31, 32, 33, 70}) {
        const Eigen::MatrixX<T> A = this->makeSparseRows(rows, nMatrixCols, density);
        const Eigen::VectorX<T> b = this->makeVector(rows);
        qr.add(A, columns, b);

        Eigen::MatrixXd selected(rows, nUnknowns);
        for (Eigen::Index k = 0; k < nUnknowns; ++k) {
          selected.col(k) = A.col(columns[k]).template cast<double>();
        }
        gram += selected.transpose() * selected;
        gradient += selected.transpose() * b.template cast<double>();
      }

      const Eigen::VectorXd expected = gram.llt().solve(gradient);
      const Eigen::MatrixXd R = qr.R().template cast<double>();
      const double scale = gram.cwiseAbs().maxCoeff();
      EXPECT_LE((R.transpose() * R - gram).cwiseAbs().maxCoeff(), tolerance * scale);
      EXPECT_LE(
          (qr.At_times_b().template cast<double>() - gradient).cwiseAbs().maxCoeff(),
          tolerance * scale * (1.0 + gradient.cwiseAbs().maxCoeff()));
      EXPECT_LE(
          (qr.result().template cast<double>() - expected).cwiseAbs().maxCoeff(),
          tolerance * 10 * (1.0 + expected.cwiseAbs().maxCoeff()));
    }
  }
}

// After reset, the solver gives the same result as a new one.
TYPED_TEST(SparseOnlineQRTest, ResetDiscardsRows) {
  using T = typename TestFixture::Type;
  const Eigen::Index n = 20;
  std::vector<Eigen::Index> columns(n);
  std::iota(columns.begin(), columns.end(), 0);

  const Eigen::MatrixX<T> A1 = this->makeSparseRows(50, n, 0.3);
  const Eigen::VectorX<T> b1 = this->makeVector(50);
  const Eigen::MatrixX<T> A2 = this->makeSparseRows(40, n, 0.3);
  const Eigen::VectorX<T> b2 = this->makeVector(40);

  SparseOnlineHouseholderQR<T> reused(n, T(0.1));
  reused.add(A1, columns, b1);
  reused.reset(n, T(0.1));
  reused.add(A2, columns, b2);

  SparseOnlineHouseholderQR<T> fresh(n, T(0.1));
  fresh.add(A2, columns, b2);

  EXPECT_EQ(reused.R(), fresh.R());
  EXPECT_EQ(reused.y(), fresh.y());
}

// A row entry so small that its Householder vector underflows must keep R finite and give the
// dense solution.
TEST(SparseOnlineQRTinyEntryTest, StaysFinite) {
  const float lambda = 1.0f;
  SparseOnlineHouseholderQR<float> qr(2, lambda);

  Eigen::MatrixXf A(1, 2);
  A << 3e-23f, 1.0f;
  Eigen::VectorXf b(1);
  b << 1.0f;
  const std::vector<Eigen::Index> columns = {0, 1};
  const Eigen::MatrixXd gram = Eigen::MatrixXd::Identity(2, 2) * lambda * lambda +
      A.cast<double>().transpose() * A.cast<double>();
  const Eigen::VectorXd expected =
      gram.llt().solve(A.cast<double>().transpose() * b.cast<double>());

  qr.add(A, columns, b);

  EXPECT_TRUE(qr.R().allFinite());
  EXPECT_LE((qr.result().cast<double>() - expected).cwiseAbs().maxCoeff(), 1e-6);
}

} // namespace
