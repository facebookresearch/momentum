/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character_sequence_solver/sequence_solver.h"

#include "momentum/character/character.h"
#include "momentum/character/mesh_state.h"
#include "momentum/character/skeleton.h"
#include "momentum/character/skeleton_state.h"
#include "momentum/character_sequence_solver/sequence_error_function.h"
#include "momentum/character_sequence_solver/sequence_solver_function.h"
#include "momentum/character_solver/skeleton_error_function.h"
#include "momentum/common/checks.h"
#include "momentum/common/log.h"
#include "momentum/common/parallel.h"
#include "momentum/common/profile.h"
#include "momentum/common/progress_bar.h"
#include "momentum/math/online_householder_qr.h"
#include "momentum/solver/solver_function.h"

#include <algorithm>
#include <mutex>

namespace momentum {

template <typename T>
SequenceSolverT<T>::SequenceSolverT(
    const SolverOptions& options,
    SequenceSolverFunctionT<T>* function)
    : SequenceSolverBaseT<T>(options, function) {
  setOptions(options);
}

template <typename T>
std::string_view SequenceSolverT<T>::getName() const {
  return "SequenceSolver";
}

template <typename T>
void SequenceSolverT<T>::setOptions(const SolverOptions& options) {
  SequenceSolverBaseT<T>::setOptions(options);

  if (const auto* derivedOptions = dynamic_cast<const SequenceSolverOptions*>(&options)) {
    useSparseQR_ = derivedOptions->useSparseQR;
  }
}

template <typename T>
void SequenceSolverT<T>::initializeSolver() {
  MT_PROFILE_FUNCTION();

  auto* fn = dynamic_cast<SequenceSolverFunctionT<T>*>(this->solverFunction_);
  MT_CHECK(fn != nullptr);

  this->bandwidth_ = 1;
  for (const auto& frameErrf : fn->sequenceErrorFunctions_) {
    for (const auto& errf : frameErrf) {
      this->bandwidth_ = std::max(this->bandwidth_, errf->numFrames());
    }
  }
}

// Compute the full per-frame Jacobian and update the skeleton state:
template <typename T>
typename SequenceSolverT<T>::JacobianResidual SequenceSolverT<T>::computePerFrameJacobian(
    SequenceSolverFunctionT<T>* fn,
    size_t iFrame,
    SkeletonStateT<T>& skelState,
    MeshStateT<T>& meshState) {
  const auto& frameParameters = fn->frameParameters_[iFrame];

  const auto& character = fn->getCharacter();

  skelState.set(fn->parameterTransform_.apply(frameParameters), character.skeleton);

  if (fn->needsMeshPerFrame()) {
    meshState.update(frameParameters, skelState, character);
  }

  const auto nFullParameters = fn->parameterTransform_.numAllModelParameters();
  const auto jacobianSize =
      padToSimdAlignment(detail::computeJacobianSize(fn->perFrameErrorFunctions_[iFrame]));
  Eigen::MatrixX<T> jacobian = Eigen::MatrixX<T>::Zero(jacobianSize, nFullParameters);
  Eigen::VectorX<T> residual = Eigen::VectorX<T>::Zero(jacobianSize);

  Eigen::Index offset = 0;
  double errorCur = 0;
  for (const auto& errf : fn->perFrameErrorFunctions_[iFrame]) {
    if (errf->getWeight() <= 0.0f) {
      continue;
    }

    const auto n = errf->getJacobianSize();

    int rows = 0;
    errorCur += errf->getJacobian(
        frameParameters,
        skelState,
        meshState,
        jacobian.block(offset, 0, n, nFullParameters),
        residual.middleRows(offset, n),
        rows);

    MT_CHECK(rows >= 0 && rows <= static_cast<Eigen::Index>(n));

    offset += rows;
  }

  return {
      .frameIndex = iFrame,
      .jacobian = std::move(jacobian),
      .residual = std::move(residual),
      .error = errorCur,
      .nFunctions = fn->perFrameErrorFunctions_[iFrame].size(),
      .usedRows = offset};
}

template <typename T>
typename SequenceSolverT<T>::JacobianResidual SequenceSolverT<T>::computeSequenceJacobian(
    SequenceSolverFunctionT<T>* fn,
    size_t iFrame,
    size_t bandwidth,
    std::span<const SkeletonStateT<T>> skelStates,
    std::span<const MeshStateT<T>> meshStates) {
  const size_t bandwidth_cur = std::min(fn->getNumFrames() - iFrame, bandwidth);
  MT_CHECK(skelStates.size() >= bandwidth_cur);
  MT_CHECK(meshStates.size() >= bandwidth_cur);

  const auto nFullParameters = fn->parameterTransform_.numAllModelParameters();
  const size_t jacobianSize =
      padToSimdAlignment(detail::computeJacobianSize(fn->sequenceErrorFunctions_[iFrame]));
  Eigen::MatrixX<T> jacobian =
      Eigen::MatrixX<T>::Zero(jacobianSize, bandwidth_cur * nFullParameters);
  Eigen::VectorX<T> residual = Eigen::VectorX<T>::Zero(jacobianSize);

  Eigen::Index offset = 0;
  double errorCur = 0;
  for (const auto& errf : fn->sequenceErrorFunctions_[iFrame]) {
    if (errf->getWeight() <= 0.0f) {
      continue;
    }

    const auto nFrames = errf->numFrames();
    MT_CHECK(nFrames <= bandwidth_cur);
    const size_t n = errf->getJacobianSize();
    int rows = 0;
    errorCur += errf->getJacobian(
        std::span(fn->frameParameters_).subspan(iFrame, nFrames),
        skelStates.subspan(0, nFrames),
        meshStates.subspan(0, nFrames),
        jacobian.block(offset, 0, n, nFrames * nFullParameters),
        residual.middleRows(offset, n),
        rows);

    MT_CHECK(rows >= 0 && rows <= static_cast<Eigen::Index>(n));
    offset += rows;
  }

  // Because we have only one copy of the universal parameters, we need to merge all the
  // per-frame Jacobians into the first block.
  for (size_t iUnivParam = 0; iUnivParam < fn->universalParameterIndices_.size(); ++iUnivParam) {
    for (size_t kSubFrame = 1; kSubFrame < bandwidth_cur; ++kSubFrame) {
      jacobian.col(fn->universalParameterIndices_[iUnivParam]) +=
          jacobian.col(kSubFrame * nFullParameters + fn->universalParameterIndices_[iUnivParam]);
    }
  }

  return {
      .frameIndex = iFrame,
      .jacobian = std::move(jacobian),
      .residual = std::move(residual),
      .error = errorCur,
      .nFunctions = fn->sequenceErrorFunctions_[iFrame].size(),
      .usedRows = offset};
}

template <typename T>
double SequenceSolverT<T>::processPerFrameErrors_serial(
    SequenceSolverFunctionT<T>* fn,
    std::span<const Eigen::Index> perFrameOrder,
    OnlineBandedHouseholderQR<T>& qrSolver,
    ProgressBar* progress) {
  SkeletonStateT<T> skelState;
  MeshStateT<T> meshState;
  double errorSum = 0;
  for (size_t iFrame = 0; iFrame < fn->getNumFrames(); ++iFrame) {
    auto jacRes = computePerFrameJacobian(fn, iFrame, skelState, meshState);
    errorSum += jacRes.error;

    if (jacRes.usedRows > 0) {
      qrSolver.addMutating(
          iFrame * perFrameOrder.size(),
          ColumnIndexedMatrix<Eigen::MatrixX<T>>(
              jacRes.jacobian.topRows(jacRes.usedRows), perFrameOrder),
          ColumnIndexedMatrix<Eigen::MatrixX<T>>(
              jacRes.jacobian.topRows(jacRes.usedRows), fn->universalParameterIndices_),
          jacRes.residual.topRows(jacRes.usedRows));
    }

    if (progress) {
      progress->increment(jacRes.nFunctions);
    }
  }
  return errorSum;
}

namespace {

#if !defined(MOMENTUM_SINGLE_THREADED)
template <typename T, typename Comparator>
class PriorityQueue {
 public:
  void push(T value) {
    queue.push_back(std::move(value));
    std::push_heap(queue.begin(), queue.end(), Comparator());
  }

  void pop() {
    std::pop_heap(queue.begin(), queue.end(), Comparator());
    queue.pop_back();
  }

  [[nodiscard]] T& top() {
    return queue.front();
  }

  [[nodiscard]] bool empty() const {
    return queue.empty();
  }

 private:
  std::vector<T> queue;
};
#endif

// Sorts the frame parameters so that those that move the smallest part of the skeleton come first.
// The cost of a parameter is the size of the largest subtree of the joints that it drives. To
// remove the joints far from the root before their ancestors keeps the factor sparse.
template <typename T>
std::vector<Eigen::Index> computePerFrameOrder(const SequenceSolverFunctionT<T>& fn) {
  const Skeleton& skeleton = fn.getCharacter().skeleton;
  std::vector<size_t> subtreeSize(skeleton.joints.size(), 0);
  for (size_t iJoint = 0; iJoint < skeleton.joints.size(); ++iJoint) {
    for (size_t k = iJoint; k != kInvalidIndex; k = skeleton.joints[k].parent) {
      ++subtreeSize[k];
    }
  }

  const auto& transform = (*fn.getParameterTransform()).transform;
  std::vector<size_t> cost(transform.cols(), 0);
  for (Eigen::Index iJointParam = 0; iJointParam < transform.outerSize(); ++iJointParam) {
    const size_t iJoint = static_cast<size_t>(iJointParam) / kParametersPerJoint;
    for (typename SparseRowMatrix<T>::InnerIterator it(transform, iJointParam); it; ++it) {
      cost[it.col()] = std::max(cost[it.col()], subtreeSize[iJoint]);
    }
  }

  const auto& perFrameIndices = fn.getPerFrameParameterIndices();
  std::vector<Eigen::Index> result(perFrameIndices.begin(), perFrameIndices.end());
  std::stable_sort(result.begin(), result.end(), [&](Eigen::Index a, Eigen::Index b) {
    return cost[a] < cost[b];
  });
  return result;
}

} // namespace

#if !defined(MOMENTUM_SINGLE_THREADED)
template <typename T>
double SequenceSolverT<T>::processErrorFunctions_parallel(
    const std::function<JacobianResidual(
        size_t,
        SequenceSolverFunctionT<T>*,
        OnlineBandedHouseholderQR<T>&,
        SkeletonStateT<T>,
        MeshStateT<T>&)>& processJac,
    SequenceSolverFunctionT<T>* fn,
    OnlineBandedHouseholderQR<T>& qrSolver,
    ProgressBar* progress) {
  const size_t end = fn->getNumFrames();

  // We will buffer at the end of the pipeline to ensure the universal parts of the matrices are
  // always processed in the same order; this will make it deterministic and simplify debugging.
  PriorityQueue<JacobianResidual, std::greater<>> reorderBuffer;
  std::mutex reorderBufferMutex;

  std::deque<JacobianResidual> readyJacobians;
  std::mutex readyJacobiansMutex;
  std::size_t nextToProcess{0};

  // Mutex to lock access to the universal part of the matrix.
  double errorSum = 0;
  std::mutex qrSolverMutex;

  // The way this pipeline works is:
  //   1. We compute the full Jacobian/residual for each from each frame.
  //   2. We zero out the non-shared parts of the Jacobian in parallel
  //   3. We zero out the shared parts of the Jacobian serially in order in the last stage.
  ParallelForOptions oneFramePerChunk;
  oneFramePerChunk.chunkSize = 1;
  std::vector<PerFrameStateT<T>> states;
  parallelForRangeWithState(
      states,
      []() -> PerFrameStateT<T> { return PerFrameStateT<T>(); },
      0,
      end,
      [&](PerFrameStateT<T>& state, size_t rangeStart, size_t rangeEnd) {
        for (size_t iFrame = rangeStart; iFrame < rangeEnd; ++iFrame) {
          if (iFrame >= end) {
            // nothing to do:
            return;
          }

          JacobianResidual universalJacRes =
              processJac(iFrame, fn, qrSolver, state.skeletonState, state.meshState);

          // Need to push into the queue:
          std::unique_lock<std::mutex> reorderBufferLock(reorderBufferMutex);
          reorderBuffer.push(std::move(universalJacRes));

          // Move any Jacobians that are "ready" out of the reorder buffer and into the
          // "up-next" queue.
          while (!reorderBuffer.empty() && reorderBuffer.top().frameIndex == nextToProcess) {
            {
              std::unique_lock<std::mutex> readyJacobiansLock(readyJacobiansMutex);
              readyJacobians.push_back(std::move(reorderBuffer.top()));
            }
            nextToProcess++;
            reorderBuffer.pop();
          }
        }

        // Now maybe drain the queue:
        std::unique_lock<std::mutex> qrSolverLock(qrSolverMutex, std::try_to_lock);
        if (qrSolverLock.owns_lock()) {
          while (true) {
            JacobianResidual toProcess;
            {
              std::unique_lock<std::mutex> lock(readyJacobiansMutex);
              if (!readyJacobians.empty()) {
                toProcess = std::move(readyJacobians.front());
                readyJacobians.pop_front();
              }
            }

            MT_CHECK(toProcess.usedRows <= toProcess.residual.rows());

            if (toProcess.frameIndex == SIZE_MAX) {
              break;
            } else {
              if (toProcess.residual.rows() > 0) {
                qrSolver.addMutating(
                    toProcess.jacobian.topRows(toProcess.usedRows),
                    toProcess.residual.topRows(toProcess.usedRows));
              }
              errorSum += toProcess.error;
              if (progress) {
                progress->increment(toProcess.nFunctions);
              }
            }
          }
        }
      },
      oneFramePerChunk);

  // Drain the rest of the queue:
  {
    std::unique_lock<std::mutex> solverLock(qrSolverMutex);

    {
      std::unique_lock<std::mutex> reorderLock(readyJacobiansMutex);
      while (!readyJacobians.empty()) {
        if (readyJacobians.front().usedRows > 0) {
          qrSolver.addMutating(
              readyJacobians.front().jacobian.topRows(readyJacobians.front().usedRows),
              readyJacobians.front().residual.topRows(readyJacobians.front().usedRows));
        }
        errorSum += readyJacobians.front().error;
        if (progress) {
          progress->increment(readyJacobians.front().nFunctions);
        }
        readyJacobians.pop_front();
      }
    }

    {
      std::unique_lock<std::mutex> reorderLock(reorderBufferMutex);
      while (!reorderBuffer.empty()) {
        if (reorderBuffer.top().usedRows > 0) {
          qrSolver.addMutating(
              reorderBuffer.top().jacobian.topRows(reorderBuffer.top().usedRows),
              reorderBuffer.top().residual.topRows(reorderBuffer.top().usedRows));
        }
        errorSum += reorderBuffer.top().error;
        if (progress) {
          progress->increment(reorderBuffer.top().nFunctions);
        }
        reorderBuffer.pop();
      }
    }
  }

  return errorSum;
}

// Process the per-frame error functions that lie along the diagonal:
template <typename T>
double SequenceSolverT<T>::processPerFrameErrors_parallel(
    SequenceSolverFunctionT<T>* fn,
    std::span<const Eigen::Index> perFrameOrder,
    OnlineBandedHouseholderQR<T>& qrSolver,
    ProgressBar* progress) {
  return processErrorFunctions_parallel(
      [perFrameOrder](
          size_t iFrame,
          SequenceSolverFunctionT<T>* fn,
          OnlineBandedHouseholderQR<T>& qrSolver,
          SkeletonStateT<T> skelState,
          MeshStateT<T>& meshState) -> JacobianResidual {
        // Construct the Jacobian/residual for a single frame and zero out the parts
        // of the Jacobian that only affect that frame; this is safe to do because
        // the non-shared parameters for each frame don't overlap.
        auto jacRes = computePerFrameJacobian(fn, iFrame, skelState, meshState);

        if (jacRes.usedRows > 0) {
          qrSolver.zeroBandedPart(
              iFrame * perFrameOrder.size(),
              ColumnIndexedMatrix<Eigen::MatrixX<T>>(
                  jacRes.jacobian.topRows(jacRes.usedRows), perFrameOrder),
              ColumnIndexedMatrix<Eigen::MatrixX<T>>(
                  jacRes.jacobian.topRows(jacRes.usedRows), fn->universalParameterIndices_),
              jacRes.residual.topRows(jacRes.usedRows));
        }

        if (fn->universalParameterIndices_.empty()) {
          // Optimization: don't hang onto the residual if we aren't going to need it later.
          return {
              .frameIndex = iFrame,
              .jacobian = Eigen::MatrixX<T>(),
              .residual = Eigen::VectorX<T>(),
              .error = jacRes.error,
              .nFunctions = jacRes.nFunctions,
              .usedRows = 0};
        } else {
          // Now, pass the Jacobian/residual pair for the universal parameters to be handled by the
          // last stage.  These Jacobians must be handled one at a time because the universal
          // parameters are shared between all frames.
          return {
              .frameIndex = iFrame,
              .jacobian = jacRes.jacobian.topRows(jacRes.usedRows)(
                  Eigen::indexing::all, fn->universalParameterIndices_),
              .residual = jacRes.residual.topRows(jacRes.usedRows),
              .error = jacRes.error,
              .nFunctions = jacRes.nFunctions,
              .usedRows = jacRes.usedRows};
        }
      },
      fn,
      qrSolver,
      progress);
}
#endif // !defined(MOMENTUM_SINGLE_THREADED)

// Process the "sequence" error functions that span multiple frames:
template <typename T>
double SequenceSolverT<T>::processSequenceErrors_serial(
    SequenceSolverFunctionT<T>* fn,
    std::span<const Eigen::Index> perFrameOrder,
    OnlineBandedHouseholderQR<T>& qrSolver,
    ProgressBar* progress) {
  if (fn->numTotalSequenceErrorFunctions_ == 0) {
    return 0;
  }

  const size_t nPerFrame = perFrameOrder.size();
  const size_t bandwidth = qrSolver.bandwidth() / nPerFrame;
  MT_CHECK(qrSolver.bandwidth() % nPerFrame == 0);

  // Our per-frame matrices our now (bandwidth) frames wide, so we need (bandwidth)
  // copies of the per-frame columns:
  const auto nFullParameters = fn->parameterTransform_.numAllModelParameters();
  std::vector<Eigen::Index> sequenceColumnIndices;
  sequenceColumnIndices.reserve(bandwidth * nPerFrame);
  for (size_t iSubFrame = 0; iSubFrame < bandwidth; ++iSubFrame) {
    for (const auto iParam : perFrameOrder) {
      sequenceColumnIndices.push_back(iParam + iSubFrame * nFullParameters);
    }
  }

  std::vector<SkeletonStateT<T>> skelStates(bandwidth);
  std::vector<MeshStateT<T>> meshStates(bandwidth);

  double errorSum = 0;
  for (size_t iFrame = 0; iFrame < fn->getNumFrames(); ++iFrame) {
    const size_t bandwidth_cur = std::min<size_t>(fn->getNumFrames() - iFrame, bandwidth);

    // Determine how many frames are already valid from the previous iteration
    // First frame: 0 (compute all), subsequent frames: bandwidth_cur - 1 (reuse all but last)
    const size_t numValidFrames = (iFrame == 0) ? 0 : (bandwidth_cur - 1);

    // Shift valid frames left by 1 to reuse already-computed states
    for (size_t kSubFrame = 0; kSubFrame < numValidFrames; ++kSubFrame) {
      skelStates[kSubFrame] = std::move(skelStates[kSubFrame + 1]);
      if (fn->needsMeshSequence()) {
        meshStates[kSubFrame] = std::move(meshStates[kSubFrame + 1]);
      }
    }

    // Compute new frames (all frames if iFrame == 0, or just the last frame if iFrame > 0)
    for (size_t kSubFrame = numValidFrames; kSubFrame < bandwidth_cur; ++kSubFrame) {
      skelStates[kSubFrame].set(
          fn->parameterTransform_.apply(fn->frameParameters_[iFrame + kSubFrame]),
          fn->getCharacter().skeleton);

      if (fn->needsMeshSequence()) {
        meshStates[kSubFrame].update(
            fn->frameParameters_[iFrame + kSubFrame], skelStates[kSubFrame], fn->getCharacter());
      }
    }

    auto jacRes = computeSequenceJacobian(fn, iFrame, bandwidth, skelStates, meshStates);
    errorSum += jacRes.error;

    if (jacRes.usedRows > 0) {
      qrSolver.addMutating(
          iFrame * nPerFrame,
          ColumnIndexedMatrix<Eigen::MatrixX<T>>(
              jacRes.jacobian.topRows(jacRes.usedRows),
              std::span(sequenceColumnIndices).subspan(0, bandwidth_cur * nPerFrame)),
          ColumnIndexedMatrix<Eigen::MatrixX<T>>(
              jacRes.jacobian.topRows(jacRes.usedRows), fn->universalParameterIndices_),
          jacRes.residual.topRows(jacRes.usedRows));
    }

    if (progress) {
      progress->increment(jacRes.nFunctions);
    }
  }
  return errorSum;
}

template <typename T>
void SequenceSolverT<T>::doIteration() {
  MT_PROFILE_FUNCTION();

  auto* fn = dynamic_cast<SequenceSolverFunctionT<T>*>(this->solverFunction_);
  MT_CHECK(fn != nullptr);

  OnlineBandedHouseholderQR<T> qrSolver(
      fn->getNumFrames() * fn->perFrameParameterIndices_.size(),
      fn->universalParameterIndices_.size(),
      this->bandwidth_ * fn->perFrameParameterIndices_.size(),
      std::sqrt(this->regularization_),
      useSparseQR_);

  fn->setFrameParametersFromJoinedParameterVector(this->parameters_);

  std::unique_ptr<ProgressBar> progress;
  if (this->progressBar_) {
    progress = std::make_unique<ProgressBar>(
        "Solving sequence",
        fn->numTotalPerFrameErrorFunctions_ + fn->numTotalSequenceErrorFunctions_);
  }

  const std::vector<Eigen::Index> perFrameOrder = useSparseQR_
      ? computePerFrameOrder(*fn)
      : std::vector<Eigen::Index>(
            fn->perFrameParameterIndices_.begin(), fn->perFrameParameterIndices_.end());

  this->error_ = 0;
#if defined(MOMENTUM_SINGLE_THREADED)
  MT_LOGW_ONCE_IF(
      this->multithreaded_,
      "Ignoring the multithreaded sequence solver option: Momentum is built with "
      "MOMENTUM_SINGLE_THREADED.");
  this->error_ += processPerFrameErrors_serial(fn, perFrameOrder, qrSolver, progress.get());
#else
  if (this->multithreaded_) {
    this->error_ += processPerFrameErrors_parallel(fn, perFrameOrder, qrSolver, progress.get());
  } else {
    this->error_ += processPerFrameErrors_serial(fn, perFrameOrder, qrSolver, progress.get());
  }
#endif

  // Sequence errors still have to be be processed serially, at least for now.
  this->error_ += processSequenceErrors_serial(fn, perFrameOrder, qrSolver, progress.get());

  // Get the delta. Map the frame parameters from the factor order back to the order of the joined
  // parameter vector.
  const Eigen::VectorX<T> factorizationDelta = qrSolver.x_dense();
  const double innerProd =
      this->doLineSearch_ ? -qrSolver.At_times_b().dot(factorizationDelta) : 0.0;
  Eigen::VectorX<T> searchDir = factorizationDelta;
  {
    const auto& perFrameIndices = fn->perFrameParameterIndices_;
    std::vector<Eigen::Index> joinedPosition(fn->parameterTransform_.numAllModelParameters(), -1);
    for (size_t k = 0; k < perFrameIndices.size(); ++k) {
      joinedPosition[perFrameIndices[k]] = static_cast<Eigen::Index>(k);
    }
    const auto nPerFrame = static_cast<Eigen::Index>(perFrameOrder.size());
    for (size_t iFrame = 0; iFrame < fn->getNumFrames(); ++iFrame) {
      const Eigen::Index frameOffset = static_cast<Eigen::Index>(iFrame) * nPerFrame;
      for (Eigen::Index q = 0; q < nPerFrame; ++q) {
        searchDir(frameOffset + joinedPosition[perFrameOrder[q]]) =
            factorizationDelta(frameOffset + q);
      }
    }
  }

  const double error_orig = this->error_;
  if (this->doLineSearch_) {
    // Line search:
    const float c_1 = 1e-4f;
    const float tau = 0.5f;
    float alpha = 1.0f;

    const Eigen::VectorX<T> parameters_orig = this->parameters_;
    for (size_t kStep = 0; kStep < 10 && std::fpclassify(alpha) == FP_NORMAL; ++kStep) {
      // update the this->parameters_
      this->parameters_ = parameters_orig;
      this->solverFunction_->updateParameters(this->parameters_, alpha * searchDir);

      const double error_new = this->solverFunction_->getError(this->parameters_);

      if ((error_orig - error_new) >= c_1 * alpha * -innerProd) {
        break;
      }

      // Reduce step size:
      alpha = alpha * tau;
    }
  } else {
    this->solverFunction_->updateParameters(this->parameters_, searchDir);
  }
}

template class SequenceSolverT<float>;
template class SequenceSolverT<double>;

} // namespace momentum
