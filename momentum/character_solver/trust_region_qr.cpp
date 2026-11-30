/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character_solver/trust_region_qr.h"

#include "momentum/character/mesh_state.h"
#include "momentum/character_solver/skeleton_error_function.h"
#include "momentum/common/log.h"
#include "momentum/common/profile.h"
#include "momentum/solver/solver_function.h"

#include <cmath>
#include <limits>

namespace momentum {

template <typename T>
TrustRegionQRT<T>::TrustRegionQRT(
    const SolverOptions& options,
    SkeletonSolverFunctionT<T>* solverFun)
    : SolverT<T>(options, solverFun), qrSolver_(0) {
  // Set default values from TrustRegionQROptions
  trustRegionRadius_ = TrustRegionQROptions().trustRegionRadius_;

  // Update values based on provided options
  setOptions(options);
}

template <typename T>
std::string_view TrustRegionQRT<T>::getName() const {
  return "TrustRegionQR";
}

template <typename T>
void TrustRegionQRT<T>::initializeSolver() {
  this->curTrustRegionRadius_ = this->trustRegionRadius_;
}

template <typename T>
void TrustRegionQRT<T>::setOptions(const SolverOptions& options) {
  SolverT<T>::setOptions(options);

  if (const auto* derivedOptions = dynamic_cast<const TrustRegionQROptions*>(&options)) {
    this->trustRegionRadius_ = derivedOptions->trustRegionRadius_;
  }
}

template <typename T>
void TrustRegionQRT<T>::doIteration() {
  MT_PROFILE_FUNCTION();

  const auto sf = static_cast<SkeletonSolverFunctionT<T>*>(this->solverFunction_);

  const auto skeleton = sf->getSkeleton();
  const auto parameterTransform = sf->getParameterTransform();

  {
    MT_PROFILE_EVENT("JtJR - update state");
    skeletonState_.set(parameterTransform->apply(this->parameters_), *skeleton);
  }

  if (sf->needsMeshState()) {
    MT_PROFILE_EVENT("JtJR - update mesh state");
    meshState_.update(this->parameters_, skeletonState_, sf->getCharacter());
  }

  const auto nFullParams = gsl::narrow_cast<Eigen::Index>(this->parameters_.size());

  std::vector<Eigen::Index> enabledParameters;
  enabledParameters.reserve(nFullParams);
  for (Eigen::Index iFullParam = 0; iFullParam < nFullParams; ++iFullParam) {
    if (this->activeParameters_.test(iFullParam)) {
      enabledParameters.push_back(iFullParam);
    }
  }

  const auto nSubsetParams = gsl::narrow_cast<Eigen::Index>(enabledParameters.size());

  // Add a tiny lambda just to make sure we don't divide by zero when back-substituting into R,
  // this isn't intended to regularize the problem at all (searching for the actual lambda parameter
  // that respects the trust region radius happens below).
  T lambda = 1e-10;
  this->qrSolver_.reset(nSubsetParams, lambda);

  // Compute the QR factorization of the Jacobian:
  double error_orig = 0.0;
  for (const auto& errorFunction : sf->getErrorFunctions()) {
    if (errorFunction->getWeight() <= 0) {
      continue;
    }

    const auto rows = padToSimdAlignment(errorFunction->getJacobianSize());

    jacobian_.resizeAndSetZero(rows, nFullParams);
    residual_.resizeAndSetZero(rows);

    int usedRows = 0;
    error_orig += errorFunction->getJacobian(
        this->parameters_, skeletonState_, meshState_, jacobian_.mat(), residual_.mat(), usedRows);
    if (usedRows == 0) {
      continue;
    }

    this->qrSolver_.addMutating(
        ColumnIndexedMatrix<Eigen::MatrixX<T>>(
            jacobian_.mat().topRows(usedRows), enabledParameters),
        residual_.mat().topRows(usedRows));
  }

  this->error_ = error_orig;

  // Because the error function is computed r^t*r, the gradient is
  // 2*J^T*r.
  this->gradientSub_ = T(2) * qrSolver_.At_times_b();

  // Save the R matrix before we start adding lambdas:
  this->Rmatrix_ = this->qrSolver_.R();

  // The Hessian is approximated by 2*J^T*J.
  // In the QR solver, we compute J = Q*R.
  //    2*J^T*J = (Q*R)^T * (Q*R)
  //            = R^T * Q^T * Q * R
  //            = 2 * R^T * R
  // To compute v^T * H * v, we can then compute
  //            2 * ||R * v||^2

  // This is the local approximation to the function used in the trust region solve:
  auto evalQuadraticModel = [&](Eigen::Ref<const Eigen::VectorX<T>> p) -> T {
    T result = this->error_;
    result -= this->gradientSub_.dot(p);
    // Normally in textbooks you'd see this multiplied by 1/2 for the proper Taylor series
    // expansion but remember that our Hessian is actually 2*J^T*J:
    result += (this->Rmatrix_.template triangularView<Eigen::Upper>() * p).squaredNorm();
    return result;
  };

  auto subsetToFullVector = [&](Eigen::Ref<const Eigen::VectorX<T>> v_subset) -> Eigen::VectorX<T> {
    Eigen::VectorX<T> result = Eigen::VectorX<T>::Zero(nFullParams);
    for (Eigen::Index iSubsetParam = 0; iSubsetParam < nSubsetParams; ++iSubsetParam) {
      const Eigen::Index iFullParam = enabledParameters[iSubsetParam];
      result[iFullParam] = v_subset[iSubsetParam];
    }
    return result;
  };

  // Minimum ratio of actual to predicted decrease for accepting a step.
  const T nu = 1e-4;

  // Upper bound on the lambda that solves the trust region subproblem: since
  // ||(J^T*J + lambda*I)^-1 * J^T*r|| <= ||J^T*r|| / lambda, any lambda >= ||J^T*r|| / delta
  // gives a step within the trust region.  Used to safeguard the Newton iteration below.
  const T JtrNorm = T(0.5) * this->gradientSub_.norm();

  for (size_t iTrustStep = 0; iTrustStep < 10; ++iTrustStep) {
    Eigen::VectorX<T> searchDir_sub = this->qrSolver_.result();

    // We use a standard Newton approach for quickly converging to the lambda that limits
    // the step size to the trust region.  This is described in section 4.3 of Nocedal/Wright,
    // "Iterative solution of the subproblem."
    //
    // We will only allow the value of lambda to _increase_, which corresponds to shrinking the
    // step.  This is easy to do because adding to lambda just appends rows to the QR
    // factorization, while decreasing it would require refactoring.  Newton's method on
    // 1/||p(lambda)|| approaches the root from below without overshooting, so starting from
    // lambda ~ 0 is consistent with only increasing lambda.
    for (size_t iIter = 0; iIter < 10; ++iIter) {
      const T stepNorm = searchDir_sub.norm();
      if (stepNorm <= T(1.1) * this->curTrustRegionRadius_) {
        break;
      }

      // This is equation 4.44 in Nocedal/Wright.  Our error function is r^T*r, but the QR
      // solver works with J^T*J and J^T*r, so we stay in that convention here; the current
      // search direction is the solution of (J^T*J + lambda*I) * p = J^T*r.
      const Eigen::MatrixX<T>& Rmat = this->qrSolver_.R();
      const Eigen::VectorX<T> q_l =
          Rmat.template triangularView<Eigen::Upper>().transpose().solve(searchDir_sub);
      const T q_l_norm2 = q_l.squaredNorm();

      const T maxDeltaLambda = JtrNorm / this->curTrustRegionRadius_ - lambda;
      T deltaLambda = std::numeric_limits<T>::quiet_NaN();
      if (std::isfinite(q_l_norm2) && q_l_norm2 > 0) {
        deltaLambda = (stepNorm * stepNorm / q_l_norm2) *
            ((stepNorm - this->curTrustRegionRadius_) / this->curTrustRegionRadius_);
      }
      // A non-finite or non-positive Newton step happens when J^T*J is (nearly) singular;
      // fall back to the bound, which is guaranteed to produce a step inside the region.
      if (!std::isfinite(deltaLambda) || deltaLambda <= 0) {
        deltaLambda = maxDeltaLambda;
      }
      deltaLambda = std::min(deltaLambda, maxDeltaLambda);
      if (!(deltaLambda > 0)) {
        break;
      }

      // Adding the rows sqrt(deltaLambda)*I to the system adds deltaLambda*I to J^T*J.
      // TODO make this faster than O(n^2):
      this->lambdaDiag_.setZero(nSubsetParams, nSubsetParams);
      this->lambdaDiag_.diagonal().setConstant(std::sqrt(deltaLambda));
      this->lambdaZero_.setZero(nSubsetParams);
      this->qrSolver_.addMutating(this->lambdaDiag_, this->lambdaZero_);
      lambda += deltaLambda;

      searchDir_sub = this->qrSolver_.result();

      MT_LOGI_IF(
          this->verbose_,
          "    Iter: {}; Search dir cur norm: {}; delta: {}; lambda: {}",
          iIter,
          searchDir_sub.norm(),
          this->curTrustRegionRadius_,
          lambda);
    }

    // If the model predicts no measurable decrease, the step is noise; stop instead of letting
    // rho capture rounding error and drive the trust region to zero.
    const T quadraticModelEval = evalQuadraticModel(searchDir_sub);
    const T predictedDecrease = T(this->error_) - quadraticModelEval;
    if (!(predictedDecrease > std::numeric_limits<T>::epsilon() * T(this->error_))) {
      break;
    }

    const Eigen::VectorX<T> parameters_orig = this->parameters_;
    this->solverFunction_->updateParameters(this->parameters_, subsetToFullVector(searchDir_sub));
    const double error_new = this->solverFunction_->getError(this->parameters_);

    // This is the decrease of the function relative to what we _expected_ the function to
    // decrease by.  It is eq. 4.4 in Nocedal and Wright.
    const T rho = T(this->error_ - error_new) / predictedDecrease;
    MT_LOGI_IF(
        this->verbose_,
        "Error orig: {}; error new: {}; quadratic model: {}; rho: {}",
        this->error_,
        error_new,
        quadraticModelEval,
        rho);

    const T stepNorm = searchDir_sub.norm();
    if (!(rho >= T(0.25))) {
      // Model is no good; shrink the region below the step we just took so the next attempt
      // differs from it even when the step was well inside the region.
      this->curTrustRegionRadius_ = T(0.25) * std::min(this->curTrustRegionRadius_, stepNorm);
    } else if (rho > T(0.75) && stepNorm >= T(0.9) * this->curTrustRegionRadius_) {
      // Model is good and the step was limited by the trust region, so increase it:
      this->curTrustRegionRadius_ =
          std::min(T(2) * this->curTrustRegionRadius_, this->maxTrustRegionRadius_);
    }

    if (rho > nu) {
      break;
    }

    // Reject the step and try again with the smaller trust region:
    this->parameters_ = parameters_orig;
  }
}

template class TrustRegionQRT<float>;
template class TrustRegionQRT<double>;

} // namespace momentum
