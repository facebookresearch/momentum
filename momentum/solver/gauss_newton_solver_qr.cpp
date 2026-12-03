/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/solver/gauss_newton_solver_qr.h"

#include "momentum/common/profile.h"
#include "momentum/solver/online_qr_accumulation.h"
#include "momentum/solver/solver_function.h"

#include <algorithm>

namespace momentum {

template <typename T>
GaussNewtonSolverQRT<T>::GaussNewtonSolverQRT(
    const SolverOptions& options,
    SolverFunctionT<T>* solverFun)
    : SolverT<T>(options, solverFun), qrSolver_(0) {
  // Set default values from GaussNewtonSolverQROptions
  regularization_ = GaussNewtonSolverQROptions().regularization;
  doLineSearch_ = GaussNewtonSolverQROptions().doLineSearch;
  useSparseQR_ = GaussNewtonSolverQROptions().useSparseQR;

  // Update values based on provided options
  setOptions(options);
}

template <typename T>
GaussNewtonSolverQRT<T>::~GaussNewtonSolverQRT() = default;

template <typename T>
std::string_view GaussNewtonSolverQRT<T>::getName() const {
  return "GaussNewtonQR";
}

template <typename T>
void GaussNewtonSolverQRT<T>::initializeSolver() {}

template <typename T>
void GaussNewtonSolverQRT<T>::setOptions(const SolverOptions& options) {
  SolverT<T>::setOptions(options);

  if (const auto* derivedOptions = dynamic_cast<const GaussNewtonSolverQROptions*>(&options)) {
    regularization_ = derivedOptions->regularization;
    doLineSearch_ = derivedOptions->doLineSearch;
    useSparseQR_ = derivedOptions->useSparseQR;
  }
}

template <typename T>
double GaussNewtonSolverQRT<T>::factorizeSparse(Eigen::Index nFullParams) {
  // This sets up SkeletonState, MeshState and the like.
  {
    MT_PROFILE_EVENT("Initialize Jacobian computation");
    this->solverFunction_->initializeJacobianComputation(this->parameters_);
  }

  // Compute all Jacobian blocks first, so the sparsity of the whole Jacobian can set the order of
  // the factorization. Blocks are stacked with no gaps. A block writes nothing past the rows that
  // it uses, so the next block starts on zero rows.
  double error = 0.0;
  const size_t numBlocks = this->solverFunction_->getJacobianBlockCount();
  size_t maxRows = 0;
  for (size_t blockIdx = 0; blockIdx < numBlocks; ++blockIdx) {
    maxRows += padToSimdAlignment(this->solverFunction_->getJacobianBlockSize(blockIdx));
  }

  jacobian_.resize(static_cast<Eigen::Index>(maxRows), nFullParams);
  residual_.resize(static_cast<Eigen::Index>(maxRows));

  Eigen::Index usedRows = 0;
  for (size_t blockIdx = 0; blockIdx < numBlocks; ++blockIdx) {
    const size_t blockSize = this->solverFunction_->getJacobianBlockSize(blockIdx);
    if (blockSize == 0) {
      continue;
    }

    const auto rows = static_cast<Eigen::Index>(padToSimdAlignment(blockSize));
    size_t blockRows = 0;
    error += this->solverFunction_->computeJacobianBlock(
        this->parameters_,
        blockIdx,
        jacobian_.mat().middleRows(usedRows, rows),
        residual_.vec().segment(usedRows, rows),
        blockRows);
    usedRows += static_cast<Eigen::Index>(blockRows);
  }
  const auto jacobian = jacobian_.mat().topRows(usedRows);
  const auto residual = residual_.vec().head(usedRows);

  // Factor first the parameters that touch the fewest rows. On a skeleton, these are the joints
  // far from the root. To remove them before their ancestors keeps R sparse.
  rowCounts_.assign(nFullParams, 0);
  for (const auto iFullParam : factorizationOrder_) {
    const T* column = jacobian.col(iFullParam).data();
    Eigen::Index count = 0;
    for (Eigen::Index r = 0; r < usedRows; ++r) {
      count += column[r] != T(0) ? 1 : 0;
    }
    rowCounts_[iFullParam] = count;
  }
  std::stable_sort(
      factorizationOrder_.begin(), factorizationOrder_.end(), [&](Eigen::Index a, Eigen::Index b) {
        return rowCounts_[a] < rowCounts_[b];
      });

  // momentum solves the problem (J^T*J + lambda*I) x = J^T*r;
  // the QR solver wants the square root of that lambda.
  sparseQrSolver_.reset(
      static_cast<Eigen::Index>(factorizationOrder_.size()), std::sqrt(regularization_));
  {
    MT_PROFILE_EVENT("QR factorization");
    sparseQrSolver_.add(jacobian, factorizationOrder_, residual);
  }

  jacobian_.clearRows(usedRows);
  residual_.clearRows(usedRows);

  // Finalize Jacobian computation
  {
    MT_PROFILE_EVENT("Finalize Jacobian computation");
    this->solverFunction_->finalizeJacobianComputation();
  }

  return error;
}

template <typename T>
void GaussNewtonSolverQRT<T>::doIteration() {
  MT_PROFILE_FUNCTION();

  const auto nFullParams = static_cast<Eigen::Index>(this->parameters_.size());

  factorizationOrder_.clear();
  for (Eigen::Index iFullParam = 0; iFullParam < nFullParams; ++iFullParam) {
    if (this->activeParameters_.test(iFullParam)) {
      factorizationOrder_.push_back(iFullParam);
    }
  }

  const auto nSubsetParams = static_cast<Eigen::Index>(factorizationOrder_.size());

  if (factorizationOrder_.empty()) {
    return;
  }

  double error_orig = 0.0;
  if (useSparseQR_) {
    error_orig = factorizeSparse(nFullParams);
    subsetDelta_ = sparseQrSolver_.result();
  } else {
    // momentum solves the problem (J^T*J + lambda*I) x = J^T*r;
    // the QR solver wants the square root of that lambda.
    qrSolver_.reset(nSubsetParams, std::sqrt(regularization_));
    error_orig = detail::accumulateJacobianQR<T>(
        *this->solverFunction_,
        this->parameters_,
        factorizationOrder_,
        qrSolver_,
        jacobian_,
        residual_);
    subsetDelta_ = qrSolver_.result();
  }

  this->error_ = error_orig;

  searchDir_.setZero(nFullParams);
  for (Eigen::Index iSubsetParam = 0; iSubsetParam < nSubsetParams; ++iSubsetParam) {
    searchDir_(factorizationOrder_[iSubsetParam]) = subsetDelta_(iSubsetParam);
  }

  if (doLineSearch_) {
    const double innerProd = useSparseQR_ ? -sparseQrSolver_.At_times_b().dot(subsetDelta_)
                                          : -qrSolver_.At_times_b().dot(subsetDelta_);

    // Line search:
    const float c_1 = 1e-4f;
    const float tau = 0.5f;
    float alpha = 1.0f;

    parametersOrig_ = this->parameters_;
    for (size_t kStep = 0; kStep < 10 && std::fpclassify(alpha) == FP_NORMAL; ++kStep) {
      // update the this->parameters_
      this->parameters_ = parametersOrig_;
      this->solverFunction_->updateParameters(this->parameters_, alpha * searchDir_);

      const double error_new = this->solverFunction_->getError(this->parameters_);

      if ((error_orig - error_new) >= c_1 * alpha * -innerProd) {
        break;
      }

      // Reduce step size:
      alpha = alpha * tau;
    }
  } else {
    this->solverFunction_->updateParameters(this->parameters_, searchDir_);
  }
}

template class GaussNewtonSolverQRT<float>;
template class GaussNewtonSolverQRT<double>;

} // namespace momentum
