/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/character/skin_weights.h"

#include "momentum/common/checks.h"

#include <gsl/util>

namespace momentum {

void SkinWeights::set(
    const std::vector<std::vector<size_t>>& ind,
    const std::vector<std::vector<float>>& wgt) {
  MT_CHECK(ind.size() == wgt.size(), "{} is not {}", ind.size(), wgt.size());
  index = IndexMatrix::Zero(ind.size(), kMaxSkinJoints);
  weight = WeightMatrix::Zero(ind.size(), kMaxSkinJoints);

  // TODO: silently truncates per-vertex influences beyond kMaxSkinJoints; consider
  // warning or renormalizing the kept weights when ind[i].size() > kMaxSkinJoints.
  for (size_t i = 0; i < ind.size(); i++) {
    for (size_t j = 0; j < std::min(ind[i].size(), size_t(kMaxSkinJoints)); j++) {
      index(i, j) = gsl::narrow_cast<uint32_t>(ind[i][j]);
      weight(i, j) = wgt[i][j];
    }
  }
}

void SkinWeights::sortByWeight() {
  MT_CHECK(index.rows() == weight.rows(), "{} is not {}", index.rows(), weight.rows());
  for (Eigen::Index v = 0; v < weight.rows(); ++v) {
    // Insertion sort, which is stable and fast for the few slots of a vertex.
    for (Eigen::Index j = 1; j < weight.cols(); ++j) {
      const float w = weight(v, j);
      const uint32_t idx = index(v, j);
      Eigen::Index k = j;
      for (; k > 0 && weight(v, k - 1) < w; --k) {
        weight(v, k) = weight(v, k - 1);
        index(v, k) = index(v, k - 1);
      }
      weight(v, k) = w;
      index(v, k) = idx;
    }
  }
}

bool SkinWeights::operator==(const SkinWeights& skinWeights) const {
  return index.isApprox(skinWeights.index) && weight.isApprox(skinWeights.weight);
}

} // namespace momentum
