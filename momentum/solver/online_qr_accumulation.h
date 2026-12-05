/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <momentum/math/online_householder_qr.h>
#include <momentum/math/scratch_matrix.h>
#include <momentum/math/span_compat.h>
#include <momentum/solver/solver_function.h>

#include <Eigen/Core>

#include <cstddef>

namespace momentum::detail {

/// Default number of Jacobian rows folded into the QR factorization per update.
///
/// Every OnlineHouseholderQR update sweeps the whole R factor, so updating once per small Jacobian
/// block wastes most of the work on that sweep, while assembling the full Jacobian of a tall
/// problem falls out of cache. Chunks of a few hundred rows avoid both.
inline constexpr size_t kQrTargetRowsPerChunk = 256;

/// Computes the Jacobian of a solver function block by block and folds it into an online QR.
///
/// Consecutive blocks are packed into chunks of up to @p targetRowsPerChunk rows (a chunk always
/// holds at least one block, since blocks are never split), and each chunk is added to @p qr with
/// one update. Calls initializeJacobianComputation() and finalizeJacobianComputation() on
/// @p solverFunction.
///
/// @param solverFunction The solver function whose Jacobian blocks are accumulated.
/// @param parameters The full parameter vector to evaluate the Jacobian at.
/// @param enabledParameters Indices of the parameters (Jacobian columns) the QR solves for; @p qr
///   must have been reset to this many columns.
/// @param qr The QR factorization to add the Jacobian rows and residuals to.
/// @param jacobian Scratch storage for a chunk of Jacobian rows.
/// @param residual Scratch storage for a chunk of residuals.
/// @param targetRowsPerChunk Target number of rows per QR update.
/// @return The total error summed over all blocks.
template <typename T>
double accumulateJacobianQR(
    SolverFunctionT<T>& solverFunction,
    const Eigen::VectorX<T>& parameters,
    span<const Eigen::Index> enabledParameters,
    OnlineHouseholderQR<T>& qr,
    ScratchMatrix<T>& jacobian,
    ScratchMatrix<T>& residual,
    size_t targetRowsPerChunk = kQrTargetRowsPerChunk);

} // namespace momentum::detail
