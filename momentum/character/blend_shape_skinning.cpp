/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character/blend_shape_skinning.h"

#include "momentum/character/blend_shape.h"
#include "momentum/character/character.h"
#include "momentum/character/linear_skinning.h"
#include "momentum/character/skeleton_state.h"
#include "momentum/character/skin_weights.h"
#include "momentum/common/checks.h"
#include "momentum/math/mesh.h"

namespace momentum {

template <typename T>
BlendWeightsT<T> extractBlendWeights(
    const ParameterTransform& paramTransform,
    const ModelParametersT<T>& modelParams) {
  BlendWeightsT<T> result = Eigen::VectorX<T>::Zero(paramTransform.blendShapeParameters.size());
  for (Eigen::Index iBasis = 0; iBasis < result.size(); ++iBasis) {
    const auto paramIdx = paramTransform.blendShapeParameters[iBasis];
    if (paramIdx >= 0 && paramIdx < modelParams.size()) {
      result(iBasis) = modelParams(paramIdx);
    }
  }
  return result;
}

template <typename T>
BlendWeightsT<T> extractFaceExpressionBlendWeights(
    const ParameterTransform& paramTransform,
    const ModelParametersT<T>& modelParams) {
  BlendWeightsT<T> result = Eigen::VectorX<T>::Zero(paramTransform.faceExpressionParameters.size());
  for (Eigen::Index iBasis = 0; iBasis < result.size(); ++iBasis) {
    const auto paramIdx = paramTransform.faceExpressionParameters[iBasis];
    if (paramIdx >= 0 && paramIdx < modelParams.size()) {
      result(iBasis) = modelParams(paramIdx);
    }
  }
  return result;
}

template <typename T>
void skinWithBlendShapes(
    const Character& character,
    const SkeletonStateT<T>& state,
    const ModelParametersT<T>& modelParams,
    MeshT<T>& outputMesh) {
  skinWithBlendShapes(
      character, state, extractBlendWeights(character.parameterTransform, modelParams), outputMesh);
}

template <typename T>
void skinWithBlendShapes(
    const Character& character,
    const SkeletonStateT<T>& state,
    const BlendWeightsT<T>& blendWeights,
    MeshT<T>& outputMesh) {
  MT_CHECK((bool)character.skinWeights);
  MT_CHECK((bool)character.mesh);

  const auto& inverseBindPose = character.inverseBindPose;
  const auto& skin = *character.skinWeights;

  MT_CHECK(
      state.jointState.size() == inverseBindPose.size(),
      "{} is not {}",
      state.jointState.size(),
      inverseBindPose.size());
  MT_CHECK(
      skin.index.rows() == static_cast<int>(character.mesh->vertices.size()),
      "{} is not {}",
      skin.index.rows(),
      character.mesh->vertices.size());
  MT_CHECK(
      skin.weight.rows() == static_cast<int>(character.mesh->vertices.size()),
      "{} is not {}",
      skin.weight.rows(),
      character.mesh->vertices.size());

  // Compose per-joint world transforms with the inverse bind pose, so each matrix
  // maps a vertex from bind-pose space directly to the posed (skinned) space.
  std::vector<Eigen::Matrix4<T>> transformations(state.jointState.size());
  for (size_t i = 0; i < state.jointState.size(); i++) {
    transformations[i] = (state.jointState[i].transform * inverseBindPose[i].cast<T>()).matrix();
  }

  MT_CHECK(
      !character.blendShape ||
          blendWeights.size() <= character.blendShape->getShapeVectors().cols(),
      "blendWeights.size(): {}; ShapeVectors.cols(): {}",
      blendWeights.size(),
      character.blendShape->getShapeVectors().cols());

  // Rest shape for all vertices, as a single matrix-vector product over the shape basis.
  std::vector<Eigen::Vector3<T>> restPositions;
  if (character.blendShape) {
    character.blendShape->computeShape(blendWeights, restPositions);
  } else {
    restPositions.reserve(character.mesh->vertices.size());
    for (const auto& v : character.mesh->vertices) {
      restPositions.push_back(v.template cast<T>());
    }
  }

  outputMesh.vertices = applySSD<T>(skin, restPositions, transformations);

  // Because of the blend shapes, we can't "skin" the normals so we just have to compute them from
  // the mesh.
  outputMesh.updateNormals();
}

template void skinWithBlendShapes(
    const Character& character,
    const SkeletonStateT<float>& state,
    const BlendWeightsT<float>& modelParams,
    MeshT<float>& outputMesh);

template void skinWithBlendShapes(
    const Character& character,
    const SkeletonStateT<double>& state,
    const BlendWeightsT<double>& modelParams,
    MeshT<double>& outputMesh);

template void skinWithBlendShapes(
    const Character& character,
    const SkeletonStateT<float>& state,
    const ModelParametersT<float>& modelParams,
    MeshT<float>& outputMesh);

template void skinWithBlendShapes(
    const Character& character,
    const SkeletonStateT<double>& state,
    const ModelParametersT<double>& modelParams,
    MeshT<double>& outputMesh);

template BlendWeightsT<float> extractBlendWeights<float>(
    const ParameterTransform& paramTransform,
    const ModelParametersT<float>& modelParams);

template BlendWeightsT<double> extractBlendWeights<double>(
    const ParameterTransform& paramTransform,
    const ModelParametersT<double>& modelParams);

template BlendWeightsT<float> extractFaceExpressionBlendWeights<float>(
    const ParameterTransform& paramTransform,
    const ModelParametersT<float>& modelParams);

template BlendWeightsT<double> extractFaceExpressionBlendWeights<double>(
    const ParameterTransform& paramTransform,
    const ModelParametersT<double>& modelParams);

} // namespace momentum
