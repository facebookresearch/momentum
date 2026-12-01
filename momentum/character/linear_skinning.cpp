/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character/linear_skinning.h"

#include "momentum/character/skeleton_state.h"
#include "momentum/character/skin_weights.h"
#include "momentum/common/checks.h"
#include "momentum/common/exception.h"
#include "momentum/common/profile.h"
#include "momentum/math/mesh.h"

#include <dispenso/parallel_for.h>
#include <gsl/narrow>

#include <array>

namespace momentum {

template <typename T>
std::vector<Eigen::Matrix4<T>> computeSkinningTransforms(
    typename DeduceSpanType<const JointStateT<T>>::type jointState,
    const TransformationListT<T>& inverseBindPose) {
  MT_CHECK(
      jointState.size() == inverseBindPose.size(),
      "{} vs {}",
      jointState.size(),
      inverseBindPose.size());

  std::vector<Eigen::Matrix4<T>> transforms(inverseBindPose.size());
  for (size_t i = 0; i < inverseBindPose.size(); i++) {
    transforms[i].noalias() = (jointState[i].transform * inverseBindPose[i]).matrix();
  }
  return transforms;
}

namespace {

// The top three rows of a skinning transform, stored row-major so that each row is four
// contiguous values.
template <typename T>
using SkinningRows = Eigen::Matrix<T, 3, 4, Eigen::RowMajor>;

template <typename T>
using Row4 = Eigen::Array<T, 4, 1>;

// The weighted sum of the skinning transforms that influence one vertex, as three rows.
template <typename T>
using BlendedTransform = std::array<Row4<T>, 3>;

template <typename T>
[[nodiscard]] std::vector<SkinningRows<T>> toSkinningRows(
    typename DeduceSpanType<const Eigen::Matrix4<T>>::type skinningTransforms) {
  std::vector<SkinningRows<T>> result(skinningTransforms.size());
  for (size_t i = 0; i < skinningTransforms.size(); ++i) {
    result[i] = skinningTransforms[i].template topRows<3>();
  }
  return result;
}

template <typename T>
[[nodiscard]] const T* influencingTransform(
    const SkinWeights& skin,
    typename DeduceSpanType<const SkinningRows<T>>::type skinningRows,
    size_t vertex,
    size_t slot) {
  const auto jointIndex = skin.index(vertex, slot);
  MT_CHECK(
      jointIndex < skinningRows.size(),
      "skin.index({}, {}): {} vs {}",
      vertex,
      slot,
      jointIndex,
      skinningRows.size());
  return skinningRows[jointIndex].data();
}

// Computes the weighted sum of the skinning transforms that influence `vertex`, so the vertex
// (and its normal) can be transformed once instead of once per influence. Returns false if the
// vertex has no influences, in which case `blended` is left unset.
//
// Each row is accumulated as a four-wide array with the weight broadcast explicitly, which maps
// directly onto SIMD registers; scalar-times-matrix expressions were about 2x slower on AArch64.
// Force-inlined because the compiler otherwise keeps it out of line.
template <typename T>
[[nodiscard]] EIGEN_ALWAYS_INLINE bool blendSkinningTransforms(
    const SkinWeights& skin,
    typename DeduceSpanType<const SkinningRows<T>>::type skinningRows,
    size_t vertex,
    BlendedTransform<T>& blended) {
  // Unused influence slots are zero-filled (see `SkinWeights`); the first zero
  // weight terminates the active influences for this vertex.
  // TODO: This break assumes used slots are packed contiguously at the front
  // (no zero gaps before non-zero entries). `SkinWeights::set` enforces this
  // for ragged inputs, but other loaders may not — consider documenting the
  // invariant on `SkinWeights` or replacing the break with a continue.
  const float firstWeight = skin.weight(vertex, 0);
  if (firstWeight == 0.0f) {
    return false;
  }
  {
    const Row4<T> weight = Row4<T>::Constant(static_cast<T>(firstWeight));
    const T* const transform = influencingTransform<T>(skin, skinningRows, vertex, 0);
    for (int r = 0; r < 3; ++r) {
      blended[r] = weight * Eigen::Map<const Row4<T>>(transform + 4 * r);
    }
  }
  for (size_t j = 1; j < kMaxSkinJoints; j++) {
    const float influenceWeight = skin.weight(vertex, j);
    if (influenceWeight == 0.0f) {
      break;
    }
    const Row4<T> weight = Row4<T>::Constant(static_cast<T>(influenceWeight));
    const T* const transform = influencingTransform<T>(skin, skinningRows, vertex, j);
    for (int r = 0; r < 3; ++r) {
      blended[r] += weight * Eigen::Map<const Row4<T>>(transform + 4 * r);
    }
  }
  return true;
}

// Applies the blended transform to the homogeneous vector (v, w): w = 1 for points, 0 for
// directions.
template <typename T>
[[nodiscard]] EIGEN_ALWAYS_INLINE Vector3<T>
transform(const BlendedTransform<T>& blended, const Vector3<T>& v, T w) {
  const Row4<T> homogeneous(v.x(), v.y(), v.z(), w);
  return {
      (blended[0] * homogeneous).sum(),
      (blended[1] * homogeneous).sum(),
      (blended[2] * homogeneous).sum()};
}

} // namespace

template <typename T>
std::vector<Vector3<T>> applySSD(
    const SkinWeights& skin,
    typename DeduceSpanType<const Vector3<T>>::type points,
    typename DeduceSpanType<const Eigen::Matrix4<T>>::type skinningTransforms) {
  MT_PROFILE_FUNCTION();

  MT_CHECK(
      skin.index.rows() == static_cast<int>(points.size()),
      "{} vs {}",
      skin.index.rows(),
      points.size());
  MT_CHECK(
      skin.weight.rows() == static_cast<int>(points.size()),
      "{} vs {}",
      skin.weight.rows(),
      points.size());

  std::vector<Vector3<T>> result(points.size(), Vector3<T>::Zero());
  const auto skinningRowsStorage = toSkinningRows<T>(skinningTransforms);
  const typename DeduceSpanType<const SkinningRows<T>>::type skinningRows(skinningRowsStorage);

  dispenso::ParForOptions options;
  options.minItemsPerChunk = 1024u;

  dispenso::parallel_for(
      dispenso::makeChunkedRange(0, skin.index.rows(), dispenso::ParForChunking::kAdaptive),
      [&](const size_t rangeBegin, const size_t rangeEnd) {
        Vector3<T>* const output = result.data();
        for (size_t i = rangeBegin; i != rangeEnd; i++) {
          BlendedTransform<T> blended;
          if (!blendSkinningTransforms<T>(skin, skinningRows, i, blended)) {
            continue;
          }
          output[i] = transform<T>(blended, points[i], T(1));
        }
      },
      options);

  return result;
}

template <typename T>
std::vector<Vector3<T>> applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    typename DeduceSpanType<const Vector3<T>>::type points,
    typename DeduceSpanType<const JointStateT<T>>::type jointState) {
  const auto skinningTransforms = computeSkinningTransforms<T>(jointState, inverseBindPose);
  return applySSD<T>(skin, points, skinningTransforms);
}

template <typename T>
std::vector<Vector3<T>> applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    typename DeduceSpanType<const Vector3<T>>::type points,
    const SkeletonStateT<T>& state) {
  return applySSD<T>(inverseBindPose, skin, points, state.jointState);
}

template <typename T>
std::vector<Vector3<T>> applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    typename DeduceSpanType<const Vector3<T>>::type points,
    const TransformationListT<T>& worldTransforms) {
  MT_CHECK(
      worldTransforms.size() == inverseBindPose.size(),
      "{} vs {}",
      worldTransforms.size(),
      inverseBindPose.size());

  std::vector<Eigen::Matrix4<T>> skinningTransforms(inverseBindPose.size());
  for (size_t i = 0; i < inverseBindPose.size(); i++) {
    skinningTransforms[i].noalias() = (worldTransforms[i] * inverseBindPose[i]).matrix();
  }
  return applySSD<T>(skin, points, skinningTransforms);
}

template <typename T>
std::vector<Vector3<T>> applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    typename DeduceSpanType<const Vector3<T>>::type points,
    typename DeduceSpanType<const TransformT<T>>::type worldTransforms) {
  MT_CHECK(
      worldTransforms.size() == inverseBindPose.size(),
      "{} vs {}",
      worldTransforms.size(),
      inverseBindPose.size());

  std::vector<Eigen::Matrix4<T>> skinningTransforms(inverseBindPose.size());
  for (size_t i = 0; i < inverseBindPose.size(); i++) {
    skinningTransforms[i].noalias() = (worldTransforms[i] * inverseBindPose[i]).matrix();
  }
  return applySSD<T>(skin, points, skinningTransforms);
}

template <typename T>
void applySSD(
    const SkinWeights& skin,
    const MeshT<T>& mesh,
    typename DeduceSpanType<const Eigen::Matrix4<T>>::type skinningTransforms,
    MeshT<T>& outputMesh) {
  MT_PROFILE_FUNCTION();

  MT_CHECK(
      skin.index.rows() == static_cast<int>(mesh.vertices.size()),
      "{} vs {}",
      skin.index.rows(),
      mesh.vertices.size());
  MT_CHECK(
      skin.weight.rows() == static_cast<int>(mesh.vertices.size()),
      "{} vs {}",
      skin.weight.rows(),
      mesh.vertices.size());
  MT_CHECK(
      outputMesh.vertices.size() == mesh.vertices.size(),
      "{} vs {}",
      outputMesh.vertices.size(),
      mesh.vertices.size());
  MT_CHECK(
      outputMesh.normals.size() == mesh.normals.size(),
      "{} vs {}",
      outputMesh.normals.size(),
      mesh.normals.size());
  MT_CHECK(
      outputMesh.faces.size() == mesh.faces.size(),
      "{} vs {}",
      outputMesh.faces.size(),
      mesh.faces.size());

  const auto skinningRowsStorage = toSkinningRows<T>(skinningTransforms);
  const typename DeduceSpanType<const SkinningRows<T>>::type skinningRows(skinningRowsStorage);

  dispenso::ParForOptions options;
  options.minItemsPerChunk = 1024u;

  dispenso::parallel_for(
      dispenso::makeChunkedRange(0, skin.index.rows(), dispenso::ParForChunking::kAdaptive),
      [&](const size_t rangeBegin, const size_t rangeEnd) {
        // Raw pointers, so the compiler need not reload the vectors' storage after every store.
        const Vector3<T>* const inputPositions = mesh.vertices.data();
        const Vector3<T>* const inputNormals = mesh.normals.data();
        Vector3<T>* const outputPositions = outputMesh.vertices.data();
        Vector3<T>* const outputNormals = outputMesh.normals.data();
        for (size_t i = rangeBegin; i != rangeEnd; i++) {
          BlendedTransform<T> blended;
          if (!blendSkinningTransforms<T>(skin, skinningRows, i, blended)) {
            outputPositions[i].setZero();
            outputNormals[i].setZero();
            continue;
          }

          // Both results are computed before either is written, so that `mesh` and
          // `outputMesh` may be the same mesh.
          const Vector3<T> position = transform<T>(blended, inputPositions[i], T(1));
          // Normals transform with the rotation/scale block only (no translation).
          // TODO: This is the inverse-transpose only for rigid transforms; for
          // non-uniform scale the normal direction will be incorrect.
          Vector3<T> normal = transform<T>(blended, inputNormals[i], T(0));
          const T squaredLength = normal.squaredNorm();
          if (squaredLength != T(0)) {
            normal *= T(1) / std::sqrt(squaredLength);
          }
          outputPositions[i] = position;
          outputNormals[i] = normal;
        }
      },
      options);
}

template <typename T>
void applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<T>& mesh,
    typename DeduceSpanType<const JointStateT<T>>::type jointState,
    MeshT<T>& outputMesh) {
  const auto skinningTransforms = computeSkinningTransforms(jointState, inverseBindPose);
  applySSD(skin, mesh, skinningTransforms, outputMesh);
}

template <typename T>
void applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<T>& mesh,
    const SkeletonStateT<T>& state,
    MeshT<T>& outputMesh) {
  applySSD(inverseBindPose, skin, mesh, state.jointState, outputMesh);
}

template <typename T>
void applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<T>& mesh,
    const TransformationListT<T>& worldTransforms,
    MeshT<T>& outputMesh) {
  MT_CHECK(
      worldTransforms.size() == inverseBindPose.size(),
      "{} vs {}",
      worldTransforms.size(),
      inverseBindPose.size());

  std::vector<Eigen::Matrix4<T>> skinningTransforms(inverseBindPose.size());
  for (size_t i = 0; i < inverseBindPose.size(); i++) {
    skinningTransforms[i].noalias() = (worldTransforms[i] * inverseBindPose[i]).matrix();
  }
  applySSD(skin, mesh, skinningTransforms, outputMesh);
}

template <typename T>
void applySSD(
    const TransformationListT<T>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<T>& mesh,
    typename DeduceSpanType<const TransformT<T>>::type worldTransforms,
    MeshT<T>& outputMesh) {
  MT_CHECK(
      worldTransforms.size() == inverseBindPose.size(),
      "{} vs {}",
      worldTransforms.size(),
      inverseBindPose.size());

  std::vector<Eigen::Matrix4<T>> skinningTransforms(inverseBindPose.size());
  for (size_t i = 0; i < inverseBindPose.size(); i++) {
    skinningTransforms[i].noalias() = (worldTransforms[i] * inverseBindPose[i]).matrix();
  }
  applySSD(skin, mesh, skinningTransforms, outputMesh);
}

Affine3f getInverseSSDTransformation(
    const TransformationList& inverseBindPose,
    const SkinWeights& skin,
    const SkeletonState& state,
    const size_t index) {
  MT_CHECK(
      state.jointState.size() == inverseBindPose.size(),
      "{} vs {}",
      state.jointState.size(),
      inverseBindPose.size());
  MT_CHECK(
      gsl::narrow_cast<Eigen::Index>(index) < skin.index.rows(),
      "{} vs {}",
      index,
      skin.index.rows());

  Affine3f transform;
  transform.matrix().setZero();

  for (size_t j = 0; j < kMaxSkinJoints; j++) {
    const auto& weight = skin.weight(index, j);
    if (weight == 0.0f) {
      break;
    }

    auto jointIndex = skin.index(index, j);
    MT_CHECK(
        jointIndex < inverseBindPose.size(),
        "skin.index({}, {}): {} vs {}",
        index,
        j,
        jointIndex,
        inverseBindPose.size());
    const auto transformation =
        state.jointState[jointIndex].transform * inverseBindPose[jointIndex];

    transform.matrix().noalias() += transformation.matrix() * weight;
  }

  return transform.inverse();
}

void applyInverseSSD(
    const TransformationList& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3f> points,
    const SkeletonState& state,
    Mesh& mesh) {
  MT_CHECK(points.size() == mesh.vertices.size(), "{} vs {}", points.size(), mesh.vertices.size());

  mesh.vertices = applyInverseSSD(inverseBindPose, skin, points, state);
}

std::vector<Vector3f> applyInverseSSD(
    const TransformationList& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3f> points,
    const SkeletonState& state) {
  MT_CHECK(
      state.jointState.size() == inverseBindPose.size(),
      "{} vs {}",
      state.jointState.size(),
      inverseBindPose.size());
  MT_CHECK(
      skin.index.rows() == static_cast<int>(points.size()),
      "{} vs {}",
      skin.index.rows(),
      points.size());
  MT_CHECK(
      skin.weight.rows() == static_cast<int>(points.size()),
      "{} vs {}",
      skin.weight.rows(),
      points.size());

  std::vector<Vector3f> res(points.size());

  TransformationList transformations(state.jointState.size());
  for (size_t i = 0; i < transformations.size(); i++) {
    transformations[i] = state.jointState[i].transform * inverseBindPose[i];
  }

  for (int i = 0; i != (int)skin.index.rows(); i++) {
    const Vector3f& pos = points[i];

    Affine3f transform;
    transform.matrix().setZero();

    for (size_t j = 0; j < kMaxSkinJoints; j++) {
      const auto& weight = skin.weight(i, j);
      if (weight == 0.0f) {
        break;
      }

      MT_CHECK(
          skin.index(i, j) < transformations.size(),
          "skin.index({}, {}): {} vs {}",
          i,
          j,
          skin.index(i, j),
          transformations.size());
      const auto& transformation = transformations[skin.index(i, j)];

      transform.matrix().noalias() += transformation.matrix() * weight;
    }

    res[i].noalias() = transform.inverse() * pos;
  }

  return res;
}

template std::vector<Eigen::Matrix4f> computeSkinningTransforms<float>(
    momentum::span<const JointStateT<float>> jointState,
    const TransformationListT<float>& inverseBindPose);
template std::vector<Eigen::Matrix4d> computeSkinningTransforms<double>(
    momentum::span<const JointStateT<double>> jointState,
    const TransformationListT<double>& inverseBindPose);

template std::vector<Vector3f> applySSD<float>(
    const SkinWeights& skin,
    momentum::span<const Vector3f> points,
    momentum::span<const Eigen::Matrix4f> skinningTransforms);
template std::vector<Vector3d> applySSD<double>(
    const SkinWeights& skin,
    momentum::span<const Vector3d> points,
    momentum::span<const Eigen::Matrix4d> skinningTransforms);

template std::vector<Vector3f> applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3f> points,
    momentum::span<const JointStateT<float>> jointState);
template std::vector<Vector3d> applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3d> points,
    momentum::span<const JointStateT<double>> jointState);

template std::vector<Vector3f> applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3f> points,
    const SkeletonStateT<float>& state);
template std::vector<Vector3d> applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3d> points,
    const SkeletonStateT<double>& state);

template std::vector<Vector3f> applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3f> points,
    const TransformationListT<float>& worldTransforms);
template std::vector<Vector3d> applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3d> points,
    const TransformationListT<double>& worldTransforms);

template std::vector<Vector3f> applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3f> points,
    momentum::span<const TransformT<float>> worldTransforms);
template std::vector<Vector3d> applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    momentum::span<const Vector3d> points,
    momentum::span<const TransformT<double>> worldTransforms);

template void applySSD<float>(
    const SkinWeights& skin,
    const MeshT<float>& mesh,
    momentum::span<const Eigen::Matrix4f> skinningTransforms,
    MeshT<float>& outputMesh);
template void applySSD<double>(
    const SkinWeights& skin,
    const MeshT<double>& mesh,
    momentum::span<const Eigen::Matrix4d> skinningTransforms,
    MeshT<double>& outputMesh);

template void applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<float>& mesh,
    momentum::span<const JointStateT<float>> jointState,
    MeshT<float>& outputMesh);
template void applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<double>& mesh,
    momentum::span<const JointStateT<double>> jointState,
    MeshT<double>& outputMesh);

template void applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<float>& mesh,
    const SkeletonStateT<float>& state,
    MeshT<float>& outputMesh);
template void applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<double>& mesh,
    const SkeletonStateT<double>& state,
    MeshT<double>& outputMesh);

template void applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<float>& mesh,
    const TransformationListT<float>& worldTransforms,
    MeshT<float>& outputMesh);
template void applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<double>& mesh,
    const TransformationListT<double>& worldTransforms,
    MeshT<double>& outputMesh);

template void applySSD<float>(
    const TransformationListT<float>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<float>& mesh,
    momentum::span<const TransformT<float>> worldTransforms,
    MeshT<float>& outputMesh);
template void applySSD<double>(
    const TransformationListT<double>& inverseBindPose,
    const SkinWeights& skin,
    const MeshT<double>& mesh,
    momentum::span<const TransformT<double>> worldTransforms,
    MeshT<double>& outputMesh);

template <typename T>
Vector3<T> getSkinnedLocatorPosition(
    const SkinnedLocator& locator,
    const Vector3<T>& restPosition,
    const TransformationList& inverseBindPose,
    const SkeletonStateT<T>& state) {
  Vector3<T> worldPos = Vector3<T>::Zero();
  T weightSum = 0;
  for (int k = 0; k < locator.skinWeights.size(); ++k) {
    const auto weight = static_cast<T>(locator.skinWeights[k]);
    if (weight == 0) {
      break;
    }
    const auto boneIndex = locator.parents[k];
    MT_THROW_IF(
        boneIndex >= state.jointState.size() || boneIndex >= inverseBindPose.size(),
        "Bone index {} exceeds jointState size {} or inverseBindPose size {}",
        boneIndex,
        state.jointState.size(),
        inverseBindPose.size());
    const auto& jointState = state.jointState[boneIndex];

    worldPos +=
        weight * (jointState.transform * (inverseBindPose[boneIndex].cast<T>() * restPosition));
    weightSum += weight;
  }

  return worldPos / weightSum;
}

template Vector3<float> getSkinnedLocatorPosition<float>(
    const SkinnedLocator& locator,
    const Vector3<float>& restPosition,
    const TransformationList& inverseBindPose,
    const SkeletonStateT<float>& state);
template Vector3<double> getSkinnedLocatorPosition<double>(
    const SkinnedLocator& locator,
    const Vector3<double>& restPosition,
    const TransformationList& inverseBindPose,
    const SkeletonStateT<double>& state);

template <typename T>
Vector3<T> getSkinnedLocatorPosition(
    const SkinnedLocator& locator,
    const TransformationList& inverseBindPose,
    const SkeletonStateT<T>& state) {
  const Vector3<T> restPosition = locator.position.template cast<T>();
  return getSkinnedLocatorPosition(locator, restPosition, inverseBindPose, state);
}

template Vector3<float> getSkinnedLocatorPosition<float>(
    const SkinnedLocator& locator,
    const TransformationList& inverseBindPose,
    const SkeletonStateT<float>& state);
template Vector3<double> getSkinnedLocatorPosition<double>(
    const SkinnedLocator& locator,
    const TransformationList& inverseBindPose,
    const SkeletonStateT<double>& state);

} // namespace momentum
