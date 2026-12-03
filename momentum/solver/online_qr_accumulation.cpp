/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/solver/online_qr_accumulation.h"

#include "momentum/common/checks.h"
#include "momentum/common/profile.h"

#include <algorithm>

namespace momentum::detail {

template <typename T>
double accumulateJacobianQR(
    SolverFunctionT<T>& solverFunction,
    const Eigen::VectorX<T>& parameters,
    span<const Eigen::Index> enabledParameters,
    OnlineHouseholderQR<T>& qr,
    ScratchMatrix<T>& jacobian,
    ScratchMatrix<T>& residual,
    size_t targetRowsPerChunk) {
  MT_PROFILE_FUNCTION();

  solverFunction.initializeJacobianComputation(parameters);

  const auto nFullParams = static_cast<Eigen::Index>(parameters.size());
  const size_t numBlocks = solverFunction.getJacobianBlockCount();
  const size_t targetRows = std::max<size_t>(targetRowsPerChunk, 1);

  double error = 0.0;
  size_t iBlock = 0;
  while (iBlock < numBlocks) {
    // Pack whole blocks into this chunk until the next one would exceed the target.
    const size_t chunkStart = iBlock;
    size_t chunkRows = 0;
    for (; iBlock < numBlocks; ++iBlock) {
      const size_t blockSize = solverFunction.getJacobianBlockSize(iBlock);
      if (chunkRows > 0 && chunkRows + blockSize > targetRows) {
        break;
      }
      chunkRows += blockSize;
    }
    if (chunkRows == 0) {
      continue;
    }

    jacobian.resize(static_cast<Eigen::Index>(padToSimdAlignment(chunkRows)), nFullParams);
    residual.resize(static_cast<Eigen::Index>(padToSimdAlignment(chunkRows)));

    // Blocks that use fewer rows than they reserve are packed together, leaving the unused rows
    // at the end of the chunk.
    Eigen::Index usedRows = 0;
    for (size_t jBlock = chunkStart; jBlock < iBlock; ++jBlock) {
      const auto blockSize = static_cast<Eigen::Index>(solverFunction.getJacobianBlockSize(jBlock));
      if (blockSize == 0) {
        continue;
      }
      size_t blockUsedRows = 0;
      error += solverFunction.computeJacobianBlock(
          parameters,
          jBlock,
          jacobian.mat().middleRows(usedRows, blockSize),
          residual.vec().segment(usedRows, blockSize),
          blockUsedRows);
      MT_CHECK(
          blockUsedRows <= static_cast<size_t>(blockSize),
          "Jacobian block {} used {} rows but only {} rows were allocated",
          jBlock,
          blockUsedRows,
          blockSize);
      usedRows += static_cast<Eigen::Index>(blockUsedRows);
    }

    if (usedRows > 0) {
      qr.addMutating(
          ColumnIndexedMatrix<Eigen::MatrixX<T>>(
              jacobian.mat().topRows(usedRows), enabledParameters),
          residual.vec().head(usedRows));
    }
    jacobian.clearRows(usedRows);
    residual.clearRows(usedRows);
  }

  solverFunction.finalizeJacobianComputation();
  return error;
}

template double accumulateJacobianQR<float>(
    SolverFunctionT<float>&,
    const Eigen::VectorXf&,
    span<const Eigen::Index>,
    OnlineHouseholderQR<float>&,
    ScratchMatrix<float>&,
    ScratchMatrix<float>&,
    size_t);
template double accumulateJacobianQR<double>(
    SolverFunctionT<double>&,
    const Eigen::VectorXd&,
    span<const Eigen::Index>,
    OnlineHouseholderQR<double>&,
    ScratchMatrix<double>&,
    ScratchMatrix<double>&,
    size_t);

} // namespace momentum::detail
