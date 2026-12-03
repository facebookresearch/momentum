/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <momentum/math/online_householder_qr.h>
#include <momentum/math/random.h>
#include <momentum/math/scratch_matrix.h>
#include <momentum/solver/online_qr_accumulation.h>
#include <momentum/solver/solver_function.h>

#include <gtest/gtest.h>

#include <vector>

namespace {

using namespace momentum;

// A linear least-squares problem split into Jacobian blocks of varying sizes. Some blocks are
// empty and some use fewer rows than they reserve, to exercise how blocks are packed into chunks.
class BlockedLinearSolverFunction : public SolverFunctionT<double> {
 public:
  BlockedLinearSolverFunction(Random<>& rng, size_t numParameters) {
    this->numParameters_ = numParameters;
    this->actualParameters_ = numParameters;
    for (const auto& [reserved, used] : std::vector<std::pair<size_t, size_t>>{
             {3, 3}, {0, 0}, {5, 2}, {4, 4}, {1, 0}, {6, 6}, {2, 1}}) {
      reservedRows_.push_back(reserved);
      jacobians_.push_back(rng.uniform<Eigen::MatrixXd>(used, numParameters, -1.0, 1.0));
      residuals_.push_back(rng.uniform<Eigen::VectorXd>(used, -1.0, 1.0));
    }
  }

  // Stacks the rows every block actually uses.
  void denseProblem(Eigen::MatrixXd& jacobian, Eigen::VectorXd& residual) const {
    Eigen::Index rows = 0;
    for (const auto& j : jacobians_) {
      rows += j.rows();
    }
    jacobian.resize(rows, static_cast<Eigen::Index>(this->numParameters_));
    residual.resize(rows);
    Eigen::Index row = 0;
    for (size_t i = 0; i < jacobians_.size(); ++i) {
      jacobian.middleRows(row, jacobians_[i].rows()) = jacobians_[i];
      residual.segment(row, residuals_[i].size()) = residuals_[i];
      row += jacobians_[i].rows();
    }
  }

  double getError(const Eigen::VectorXd& /* parameters */) override {
    double error = 0.0;
    for (const auto& r : residuals_) {
      error += r.squaredNorm();
    }
    return error;
  }

  double getGradient(const Eigen::VectorXd& parameters, Eigen::VectorXd& gradient) override {
    gradient.setZero(parameters.size());
    return getError(parameters);
  }

  void initializeJacobianComputation(const Eigen::VectorXd& /* parameters */) override {}

  [[nodiscard]] size_t getJacobianBlockCount() const override {
    return reservedRows_.size();
  }

  [[nodiscard]] size_t getJacobianBlockSize(size_t blockIndex) const override {
    return reservedRows_[blockIndex];
  }

  double computeJacobianBlock(
      const Eigen::VectorXd& /* parameters */,
      size_t blockIndex,
      Eigen::Ref<Eigen::MatrixXd> jacobianBlock,
      Eigen::Ref<Eigen::VectorXd> residualBlock,
      size_t& actualRows) override {
    const auto& j = jacobians_[blockIndex];
    jacobianBlock.topRows(j.rows()) = j;
    residualBlock.head(j.rows()) = residuals_[blockIndex];
    actualRows = static_cast<size_t>(j.rows());
    return residuals_[blockIndex].squaredNorm();
  }

  void updateParameters(Eigen::VectorXd& parameters, const Eigen::VectorXd& delta) override {
    parameters -= delta;
  }

 private:
  std::vector<size_t> reservedRows_;
  std::vector<Eigen::MatrixXd> jacobians_;
  std::vector<Eigen::VectorXd> residuals_;
};

// However the blocks are grouped into chunks, the accumulated QR must solve the same least-squares
// problem as the stacked Jacobian, restricted to the enabled columns.
TEST(OnlineQrAccumulationTest, ChunkingMatchesDenseSolve) {
  Random<> rng{12345};
  const size_t numParameters = 6;
  BlockedLinearSolverFunction solverFunction(rng, numParameters);
  const std::vector<Eigen::Index> enabledParameters = {0, 2, 3, 5};

  Eigen::MatrixXd denseJacobian;
  Eigen::VectorXd denseResidual;
  solverFunction.denseProblem(denseJacobian, denseResidual);
  Eigen::MatrixXd enabledJacobian(denseJacobian.rows(), enabledParameters.size());
  for (size_t i = 0; i < enabledParameters.size(); ++i) {
    enabledJacobian.col(i) = denseJacobian.col(enabledParameters[i]);
  }
  const Eigen::VectorXd expected = (enabledJacobian.transpose() * enabledJacobian)
                                       .ldlt()
                                       .solve(enabledJacobian.transpose() * denseResidual);
  const double expectedError = denseResidual.squaredNorm();

  const Eigen::VectorXd parameters = Eigen::VectorXd::Zero(numParameters);
  ScratchMatrix<double> jacobian;
  ScratchMatrix<double> residual;
  // One block per update, several blocks per update (packing the partly used block in front of
  // a full one), and everything in one update.
  for (const size_t targetRowsPerChunk : {size_t(1), size_t(12), size_t(1000)}) {
    OnlineHouseholderQR<double> qr(static_cast<Eigen::Index>(enabledParameters.size()));
    const double error = detail::accumulateJacobianQR<double>(
        solverFunction, parameters, enabledParameters, qr, jacobian, residual, targetRowsPerChunk);

    EXPECT_NEAR(error, expectedError, 1e-12) << "targetRowsPerChunk = " << targetRowsPerChunk;
    EXPECT_LE((qr.result() - expected).norm(), 1e-10 * expected.norm())
        << "targetRowsPerChunk = " << targetRowsPerChunk;
  }
}

} // namespace
