/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/math/mesh.h"

#include "momentum/common/checks.h"
#include "momentum/math/utility.h"

#include <algorithm>

namespace momentum {

template <typename T>
void MeshT<T>::updateNormals() {
  normals.assign(vertices.size(), Eigen::Vector3<T>::Zero());
  // Raw pointers, so the compiler need not reload the vectors' storage after every store.
  const Eigen::Vector3<T>* const v = vertices.data();
  Eigen::Vector3<T>* const n = normals.data();
  const auto numVertices = static_cast<uint32_t>(vertices.size());
  for (const auto& face : faces) {
    // One unsigned comparison also catches negative indices.
    MT_CHECK(
        std::max(
            {static_cast<uint32_t>(face[0]),
             static_cast<uint32_t>(face[1]),
             static_cast<uint32_t>(face[2])}) < numVertices,
        "Face ({}, {}, {}) has an index out of range for {} vertices",
        face[0],
        face[1],
        face[2],
        numVertices);
    // The unnormalized cross product has magnitude equal to 2 * triangle area, so accumulating it
    // across faces produces area-weighted vertex normals (larger faces contribute more). This is
    // the standard Gouraud-style averaging and tends to produce better results than uniform
    // averaging for meshes with mixed triangle sizes.
    const Eigen::Vector3<T> origin = v[face[0]];
    const Eigen::Vector3<T> normal = (v[face[1]] - origin).cross(v[face[2]] - origin);
    // Skip degenerate faces that produced NaN (e.g., from non-finite vertex coordinates).
    // Collinear/zero-area triangles produce a zero vector, which contributes nothing and is safe.
    // Inspect all components so a NaN limited to y or z is also caught.
    if (IsNanNoOpt(normal[0]) || IsNanNoOpt(normal[1]) || IsNanNoOpt(normal[2])) {
      continue;
    }
    n[face[0]] += normal;
    n[face[1]] += normal;
    n[face[2]] += normal;
  }
  if (normals.empty()) {
    return;
  }
  // Normalize all normals in one vectorizable pass. Vertices that no face references keep a zero
  // normal: their length is replaced by 1 rather than dividing by zero.
  Eigen::Map<Eigen::Matrix<T, 3, Eigen::Dynamic>> normalMatrix(
      n->data(), 3, static_cast<Eigen::Index>(normals.size()));
  const Eigen::Matrix<T, 1, Eigen::Dynamic> lengths = normalMatrix.colwise().norm();
  normalMatrix.array().rowwise() /= (lengths.array() != T(0)).select(lengths.array(), T(1));
}

template <typename T, typename T2, int N>
std::vector<Eigen::Vector<T2, N>> castVectors(const std::vector<Eigen::Vector<T, N>>& vec_in) {
  std::vector<Eigen::Vector<T2, N>> result;
  result.reserve(vec_in.size());
  for (const auto& v : vec_in) {
    result.push_back(v.template cast<T2>());
  }
  return result;
}

template <typename T>
template <typename T2>
MeshT<T2> MeshT<T>::cast() const {
  MeshT<T2> result;
  result.vertices = castVectors<T, T2, 3>(this->vertices);
  result.normals = castVectors<T, T2, 3>(this->normals);
  result.faces = this->faces;
  result.lines = this->lines;
  result.colors = this->colors;
  result.confidence = std::vector<T2>(this->confidence.begin(), this->confidence.end());
  result.texcoords = this->texcoords;
  result.texcoord_faces = this->texcoord_faces;
  result.texcoord_lines = this->texcoord_lines;
  result.polyFaces = this->polyFaces;
  result.polyFaceSizes = this->polyFaceSizes;
  result.polyTexcoordFaces = this->polyTexcoordFaces;
  return result;
}

template <typename T>
void MeshT<T>::reset() {
  vertices.clear();
  normals.clear();
  faces.clear();
  lines.clear();
  colors.clear();
  confidence.clear();
  texcoords.clear();
  texcoord_faces.clear();
  texcoord_lines.clear();
  polyFaces.clear();
  polyFaceSizes.clear();
  polyTexcoordFaces.clear();
}

template MeshT<float> MeshT<float>::cast<float>() const;
template MeshT<double> MeshT<float>::cast<double>() const;
template MeshT<float> MeshT<double>::cast<float>() const;
template MeshT<double> MeshT<double>::cast<double>() const;

template struct MeshT<float>;
template struct MeshT<double>;

} // namespace momentum
