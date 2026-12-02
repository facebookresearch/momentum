/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character_solver/trust_region_qr.h"

#include "momentum/character/mesh_state.h"
#include "momentum/character_solver/skeleton_error_function.h"
#include "momentum/common/checks.h"
#include "momentum/common/log.h"
#include "momentum/common/profile.h"
#include "momentum/solver/solver_function.h"

#include <cmath>
#include <limits>
#include <utility>

namespace momentum {

namespace {

// Solves min ||B*w - b||^2 + lambda*||w||^2 for an upper bidiagonal B with diagonal d and
// superdiagonal e, in O(n), by eliminating the sqrt(lambda)*I rows with Givens rotations
// (Elden, "Algorithms for the regularization of ill-conditioned least squares problems", 1977).
// On return dHat/eHat hold the upper bidiagonal factor Bhat of [B; sqrt(lambda)*I], so that
// B^T*B + lambda*I = Bhat^T*Bhat.
template <typename T>
void solveRegularizedBidiagonal(
    const Eigen::VectorX<T>& d,
    const Eigen::VectorX<T>& e,
    const Eigen::VectorX<T>& b,
    T lambda,
    Eigen::VectorX<T>& w,
    Eigen::VectorX<T>& dHat,
    Eigen::VectorX<T>& eHat) {
  const Eigen::Index n = d.size();
  w.resize(n);
  dHat.resize(n);
  eHat.resize(e.size());

  const T sqrtLambda = std::sqrt(lambda);
  // Diagonal entry and right-hand side of the regularization row currently being eliminated.
  T mu = sqrtLambda;
  T ell = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    // Rotate the regularization row into row i of B, zeroing its diagonal entry:
    const T r = std::hypot(d[i], mu);
    const T c = r > 0 ? d[i] / r : T(1);
    const T s = r > 0 ? mu / r : T(0);
    dHat[i] = r;
    w[i] = c * b[i] + s * ell;
    const T ellRotated = c * ell - s * b[i];
    if (i + 1 == n) {
      break;
    }

    // That leaves fill-in -s*e[i] in column i+1, which we rotate into the next regularization
    // row (sqrt(lambda) in column i+1, zero right-hand side):
    eHat[i] = c * e[i];
    const T fill = -s * e[i];
    mu = std::hypot(sqrtLambda, fill);
    ell = mu > 0 ? (fill / mu) * ellRotated : T(0);
  }

  // Back substitution with Bhat:
  for (Eigen::Index i = n - 1; i >= 0; --i) {
    const T rhs = w[i] - (i + 1 < n ? eHat[i] * w[i + 1] : T(0));
    w[i] = dHat[i] > 0 ? rhs / dHat[i] : T(0);
  }
}

// Computes a Householder reflector H = I - beta*v*v^T with v[0] = 1 such that H*x = alpha*e_0
// (Golub/Van Loan, Algorithm 5.1.1).  Writes v and returns {beta, alpha}; beta = 0 means H = I.
template <typename T>
std::pair<T, T> makeHouseholder(
    Eigen::Ref<const Eigen::VectorX<T>> x,
    Eigen::Ref<Eigen::VectorX<T>> v) {
  const Eigen::Index m = x.size();
  const T x0 = x[0];
  const T sigma = x.tail(m - 1).squaredNorm();
  v[0] = T(1);
  v.tail(m - 1) = x.tail(m - 1);
  if (sigma == 0) {
    return {T(0), x0};
  }

  const T mu = std::sqrt(x0 * x0 + sigma);
  const T v0 = x0 <= 0 ? x0 - mu : -sigma / (x0 + mu);
  v.tail(m - 1) /= v0;
  return {T(2) * v0 * v0 / (sigma + v0 * v0), mu};
}

} // namespace

namespace detail {

template <typename T>
TrustRegionSubproblem<T>::TrustRegionSubproblem(
    const Eigen::MatrixX<T>& R,
    const Eigen::VectorX<T>& y) {
  const Eigen::Index n = R.cols();
  MT_CHECK(n >= 1 && R.rows() == n && y.size() == n);

  // Golub-Kahan bidiagonalization R = U*B*V^T with U = H_0*...*H_{n-1} and V = G_0*...*G_{n-2},
  // where H_k zeroes column k below the diagonal and G_k zeroes row k right of the
  // superdiagonal.  This is deliberately unblocked and written with vector operations only: n is
  // at most a few hundred, and Eigen's blocked version pulls in several times this file's code
  // size in matrix-product kernels.
  Eigen::MatrixX<T> A = R;
  leftV_.setZero(n, n);
  rightV_.setZero(n, n);
  leftBeta_.setZero(n);
  rightBeta_.setZero(n);
  d_.resize(n);
  e_.resize(n - 1);
  Eigen::VectorX<T> Au(n);
  for (Eigen::Index k = 0; k < n; ++k) {
    const Eigen::Index m = n - k;
    auto v = leftV_.col(k).segment(k, m);
    const auto [beta, alpha] = makeHouseholder<T>(A.col(k).segment(k, m), v);
    leftBeta_[k] = beta;
    d_[k] = alpha;
    if (beta != 0) {
      for (Eigen::Index j = k + 1; j < n; ++j) {
        auto col = A.col(j).segment(k, m);
        col -= (beta * v.dot(col)) * v;
      }
    }

    if (k + 1 == n) {
      break;
    }

    const Eigen::Index mr = m - 1;
    auto u = rightV_.col(k).segment(k + 1, mr);
    const auto [gamma, alphaRight] = makeHouseholder<T>(A.row(k).segment(k + 1, mr).transpose(), u);
    rightBeta_[k] = gamma;
    e_[k] = alphaRight;
    if (gamma != 0) {
      // A(k+1:, k+1:) -= gamma * (A(k+1:, k+1:) * u) * u^T, column by column:
      auto AuSeg = Au.head(mr);
      AuSeg.setZero();
      for (Eigen::Index j = 0; j < mr; ++j) {
        AuSeg += u[j] * A.col(k + 1 + j).segment(k + 1, mr);
      }
      for (Eigen::Index j = 0; j < mr; ++j) {
        A.col(k + 1 + j).segment(k + 1, mr) -= (gamma * u[j]) * AuSeg;
      }
    }
  }

  // b = U^T*y = H_{n-1}*...*H_0*y:
  b_ = y;
  for (Eigen::Index k = 0; k < n; ++k) {
    if (leftBeta_[k] != 0) {
      const auto v = leftV_.col(k).segment(k, n - k);
      auto seg = b_.segment(k, n - k);
      seg -= (leftBeta_[k] * v.dot(seg)) * v;
    }
  }

  Btb_ = d_.cwiseProduct(b_);
  Btb_.tail(n - 1) += e_.cwiseProduct(b_.head(n - 1));
}

template <typename T>
void TrustRegionSubproblem<T>::solve(T lambda, Eigen::VectorX<T>& w) {
  solveRegularizedBidiagonal<T>(d_, e_, b_, lambda, w, dHat_, eHat_);
}

template <typename T>
T TrustRegionSubproblem<T>::findLambda(T radius, T lambdaStart, Eigen::VectorX<T>& w) {
  // Since ||p(lambda)|| <= ||R^T*y|| / lambda, this lambda always gives a step within the region.
  const T lambdaMax = Btb_.norm() / radius;

  // 1/||p(lambda)|| is concave and increasing in lambda, so Newton iterations from below never
  // overshoot the root.
  T lambda = lambdaStart;
  for (size_t iIter = 0; iIter < 50; ++iIter) {
    solve(lambda, w);
    const T pNorm2 = w.squaredNorm();
    const T pNorm = std::sqrt(pNorm2);
    if (pNorm <= T(1.01) * radius) {
      break;
    }

    // d||p||/dlambda = -||q||^2/||p|| with q = Bhat^-T * w (forward substitution).
    T qNorm2 = 0;
    T qPrev = 0;
    for (Eigen::Index i = 0; i < w.size(); ++i) {
      const T rhs = w[i] - (i > 0 ? eHat_[i - 1] * qPrev : T(0));
      qPrev = dHat_[i] > 0 ? rhs / dHat_[i] : T(0);
      qNorm2 += qPrev * qPrev;
    }

    // Eq. 4.44 in Nocedal/Wright.  It is non-finite or non-positive only when B^T*B is (nearly)
    // singular; fall back to the bound then.
    const T deltaLambda = (pNorm2 / qNorm2) * ((pNorm - radius) / radius);
    if (!std::isfinite(deltaLambda) || deltaLambda <= 0) {
      lambda = lambdaMax;
    } else {
      lambda = std::min(lambda + deltaLambda, lambdaMax);
    }
  }
  return lambda;
}

template <typename T>
T TrustRegionSubproblem<T>::predictedDecrease(const Eigen::VectorX<T>& w) const {
  // r^T*r - ||R*p - y||^2 = 2*(R^T*y)^T*p - ||R*p||^2 = 2*(B^T*b)^T*w - ||B*w||^2.
  const Eigen::Index n = w.size();
  Eigen::VectorX<T> Bw = d_.cwiseProduct(w);
  Bw.head(n - 1) += e_.cwiseProduct(w.tail(n - 1));
  return T(2) * Btb_.dot(w) - Bw.squaredNorm();
}

template <typename T>
Eigen::VectorX<T> TrustRegionSubproblem<T>::parameterStep(const Eigen::VectorX<T>& w) const {
  // p = V*w = G_0*...*G_{n-2}*w:
  const Eigen::Index n = w.size();
  Eigen::VectorX<T> p = w;
  for (Eigen::Index k = n - 2; k >= 0; --k) {
    if (rightBeta_[k] != 0) {
      const auto u = rightV_.col(k).segment(k + 1, n - k - 1);
      auto seg = p.segment(k + 1, n - k - 1);
      seg -= (rightBeta_[k] * u.dot(seg)) * u;
    }
  }
  return p;
}

template class TrustRegionSubproblem<float>;
template class TrustRegionSubproblem<double>;

} // namespace detail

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
double TrustRegionQRT<T>::accumulateJacobianQR() {
  const auto sf = static_cast<SkeletonSolverFunctionT<T>*>(this->solverFunction_);

  {
    MT_PROFILE_EVENT("JtJR - update state");
    skeletonState_.set(sf->getParameterTransform()->apply(this->parameters_), *sf->getSkeleton());
  }

  if (sf->needsMeshState()) {
    MT_PROFILE_EVENT("JtJR - update mesh state");
    meshState_.update(this->parameters_, skeletonState_, sf->getCharacter());
  }

  const auto nFullParams = gsl::narrow_cast<Eigen::Index>(this->parameters_.size());
  enabledParameters_.clear();
  for (Eigen::Index iFullParam = 0; iFullParam < nFullParams; ++iFullParam) {
    if (this->activeParameters_.test(iFullParam)) {
      enabledParameters_.push_back(iFullParam);
    }
  }

  this->qrSolver_.reset(gsl::narrow_cast<Eigen::Index>(enabledParameters_.size()));

  double error = 0.0;
  for (const auto& errorFunction : sf->getErrorFunctions()) {
    if (errorFunction->getWeight() <= 0) {
      continue;
    }

    const auto rows = padToSimdAlignment(errorFunction->getJacobianSize());
    jacobian_.resize(rows, nFullParams);
    residual_.resize(rows);

    int usedRows = 0;
    error += errorFunction->getJacobian(
        this->parameters_, skeletonState_, meshState_, jacobian_.mat(), residual_.vec(), usedRows);
    if (usedRows > 0) {
      this->qrSolver_.addMutating(
          ColumnIndexedMatrix<Eigen::MatrixX<T>>(
              jacobian_.mat().topRows(usedRows), enabledParameters_),
          residual_.vec().head(usedRows));
    }

    jacobian_.clearRows(usedRows);
    residual_.clearRows(usedRows);
  }
  return error;
}

template <typename T>
Eigen::VectorX<T> TrustRegionQRT<T>::subsetToFullVector(const Eigen::VectorX<T>& vSubset) const {
  Eigen::VectorX<T> result = Eigen::VectorX<T>::Zero(this->parameters_.size());
  for (size_t iSubsetParam = 0; iSubsetParam < enabledParameters_.size(); ++iSubsetParam) {
    result[enabledParameters_[iSubsetParam]] = vSubset[iSubsetParam];
  }
  return result;
}

template <typename T>
void TrustRegionQRT<T>::updateTrustRegionRadius(T rho, T stepNorm) {
  if (!(rho >= T(0.25))) {
    // Model is no good; shrink the region below the step we just took so the next attempt
    // differs from it even when the step was well inside the region.
    this->curTrustRegionRadius_ = T(0.25) * std::min(this->curTrustRegionRadius_, stepNorm);
  } else if (rho > T(0.75) && stepNorm >= T(0.9) * this->curTrustRegionRadius_) {
    // Model is good and the step was limited by the trust region, so increase it:
    this->curTrustRegionRadius_ =
        std::min(T(2) * this->curTrustRegionRadius_, this->maxTrustRegionRadius_);
  }
}

template <typename T>
void TrustRegionQRT<T>::doIteration() {
  MT_PROFILE_FUNCTION();

  // The error is r^T*r, so the Gauss-Newton model for a step p applied as parameters -= p is
  //   m(p) = error - 2*(J^T*r)^T*p + ||J*p||^2,
  // which only depends on J through the QR factorization J = Q*R and y = Q^T*r.
  const double errorOrig = accumulateJacobianQR();
  this->error_ = errorOrig;
  if (enabledParameters_.empty()) {
    return;
  }

  detail::TrustRegionSubproblem<T> subproblem = [&]() {
    MT_PROFILE_EVENT("TrustRegion - bidiagonalize");
    return detail::TrustRegionSubproblem<T>(this->qrSolver_.R(), this->qrSolver_.y());
  }();

  // Minimum ratio of actual to predicted decrease for accepting a step.
  const T nu = 1e-4;

  T lambda = 0;
  for (size_t iTrustStep = 0; iTrustStep < 10; ++iTrustStep) {
    lambda = subproblem.findLambda(this->curTrustRegionRadius_, lambda, w_);

    // If the model predicts no measurable decrease, the step is noise; stop instead of letting
    // rho capture rounding error and drive the trust region to zero.
    const T predicted = subproblem.predictedDecrease(w_);
    if (!(predicted > std::numeric_limits<T>::epsilon() * T(errorOrig))) {
      break;
    }

    const Eigen::VectorX<T> parametersOrig = this->parameters_;
    this->solverFunction_->updateParameters(
        this->parameters_, subsetToFullVector(subproblem.parameterStep(w_)));
    const double errorNew = this->solverFunction_->getError(this->parameters_);

    // This is the decrease of the function relative to what we _expected_ the function to
    // decrease by.  It is eq. 4.4 in Nocedal and Wright.
    const T rho = T(errorOrig - errorNew) / predicted;
    MT_LOGI_IF(
        this->verbose_,
        "Error orig: {}; error new: {}; predicted decrease: {}; lambda: {}; rho: {}",
        errorOrig,
        errorNew,
        predicted,
        lambda,
        rho);

    updateTrustRegionRadius(rho, w_.norm());
    if (rho > nu) {
      break;
    }

    // Reject the step and try again with the smaller trust region:
    this->parameters_ = parametersOrig;
  }
}

template class TrustRegionQRT<float>;
template class TrustRegionQRT<double>;

} // namespace momentum
