/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "axel/MeshToSdf.h"

#include <array>
#include <chrono>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>
#include <span>

#include "axel/SignedDistanceField.h"
#include "axel/TriBvh.h"
#include "axel/math/PointTriangleProjection.h"
#include "axel/test/Helper.h"

namespace axel {

class MeshToSdfTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a simple cube mesh for testing
    createCubeMesh();
    createTetrahedronMesh();
  }

  void createCubeMesh() {
    // Define vertices of a unit cube centered at origin as vector
    cubeVertices = {
        Eigen::Vector3f(-0.5f, -0.5f, -0.5f), // 0: ---
        Eigen::Vector3f(0.5f, -0.5f, -0.5f), // 1: +--
        Eigen::Vector3f(0.5f, 0.5f, -0.5f), // 2: ++-
        Eigen::Vector3f(-0.5f, 0.5f, -0.5f), // 3: -+-
        Eigen::Vector3f(-0.5f, -0.5f, 0.5f), // 4: --+
        Eigen::Vector3f(0.5f, -0.5f, 0.5f), // 5: +-+
        Eigen::Vector3f(0.5f, 0.5f, 0.5f), // 6: +++
        Eigen::Vector3f(-0.5f, 0.5f, 0.5f) // 7: -++
    };

    // Define faces (12 triangles, 2 per cube face) as vector
    cubeFaces = {
        // Bottom face (z = -0.5)
        Eigen::Vector3i(0, 1, 2),
        Eigen::Vector3i(0, 2, 3),
        // Top face (z = +0.5)
        Eigen::Vector3i(4, 6, 5),
        Eigen::Vector3i(4, 7, 6),
        // Front face (y = -0.5)
        Eigen::Vector3i(0, 5, 1),
        Eigen::Vector3i(0, 4, 5),
        // Back face (y = +0.5)
        Eigen::Vector3i(2, 7, 3),
        Eigen::Vector3i(2, 6, 7),
        // Left face (x = -0.5)
        Eigen::Vector3i(0, 3, 7),
        Eigen::Vector3i(0, 7, 4),
        // Right face (x = +0.5)
        Eigen::Vector3i(1, 6, 2),
        Eigen::Vector3i(1, 5, 6)};
  }

  void createTetrahedronMesh() {
    // Define vertices of a simple tetrahedron as vector
    tetraVertices = {
        Eigen::Vector3f(0.5f, 0.5f, 0.5f), // Vertex 0
        Eigen::Vector3f(0.5f, -0.5f, -0.5f), // Vertex 1
        Eigen::Vector3f(-0.5f, 0.5f, -0.5f), // Vertex 2
        Eigen::Vector3f(-0.5f, -0.5f, 0.5f) // Vertex 3
    };

    // Define faces (4 triangular faces) as vector
    tetraFaces = {
        Eigen::Vector3i(0, 1, 2), // Face 0
        Eigen::Vector3i(0, 3, 1), // Face 1
        Eigen::Vector3i(0, 2, 3), // Face 2
        Eigen::Vector3i(1, 3, 2) // Face 3
    };
  }

  // Helper function: Compute brute force distance from point to all triangles
  static float bruteForceDistanceToMesh(
      const Eigen::Vector3f& point,
      std::span<const Eigen::Vector3f> vertices,
      std::span<const Eigen::Vector3i> triangles) {
    float minDistance = std::numeric_limits<float>::max();

    for (const auto& triangle : triangles) {
      const auto& v0 = vertices[triangle.x()];
      const auto& v1 = vertices[triangle.y()];
      const auto& v2 = vertices[triangle.z()];

      Eigen::Vector3f closestPoint;
      projectOnTriangle(point, v0, v1, v2, closestPoint);
      const float distance = (point - closestPoint).norm();
      minDistance = std::min(minDistance, distance);
    }

    return minDistance;
  }

  // Helper function: Check if point is inside unit cube
  static bool isInsideUnitCube(const Eigen::Vector3f& point) {
    return point.x() >= -0.5f && point.x() <= 0.5f && point.y() >= -0.5f && point.y() <= 0.5f &&
        point.z() >= -0.5f && point.z() <= 0.5f;
  }

  // Helper function: Exact distance to unit cube surface
  static float exactDistanceToUnitCube(const Eigen::Vector3f& point) {
    // Distance to unit cube centered at origin with half-size 0.5
    Eigen::Vector3f abs_point = point.cwiseAbs();
    Eigen::Vector3f half_size(0.5f, 0.5f, 0.5f);

    if (isInsideUnitCube(point)) {
      // Inside: distance to nearest face
      Eigen::Vector3f dist_to_faces = half_size - abs_point;
      return dist_to_faces.minCoeff();
    } else {
      // Outside: distance to nearest point on cube
      Eigen::Vector3f clamped = abs_point.cwiseMin(half_size);
      return (abs_point - clamped).norm();
    }
  }

  std::vector<Eigen::Vector3f> cubeVertices;
  std::vector<Eigen::Vector3i> cubeFaces;
  std::vector<Eigen::Vector3f> tetraVertices;
  std::vector<Eigen::Vector3i> tetraFaces;
};

// ================================================================================================
// RIGOROUS TESTS FOR EACH ALGORITHM STEP
// ================================================================================================

TEST_F(MeshToSdfTest, Step1_NarrowBandInitialization_ExactDistances) {
  // Test the narrow band initialization with exact distance verification
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(20, 20, 20);
  SignedDistanceField<float> sdf(bounds, resolution);

  const float bandWidth = 0.3f; // Wide enough to capture several voxel layers
  const float epsilon = 1e-5f; // Machine epsilon tolerance

  // Initialize narrow band
  detail::initializeNarrowBand(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      sdf,
      bandWidth);

  // Count voxels that have been initialized (values less than max)
  int knownVoxelCount = 0;
  for (Index i = 0; i < resolution.x(); ++i) {
    for (Index j = 0; j < resolution.y(); ++j) {
      for (Index k = 0; k < resolution.z(); ++k) {
        if (sdf.at(i, j, k) < std::numeric_limits<float>::max()) {
          knownVoxelCount++;
        }
      }
    }
  }

  EXPECT_GT(knownVoxelCount, 0) << "Narrow band should contain voxels";

  // Verify every voxel in the narrow band has correct distance
  int verifiedVoxels = 0;
  for (Index i = 0; i < resolution.x(); ++i) {
    for (Index j = 0; j < resolution.y(); ++j) {
      for (Index k = 0; k < resolution.z(); ++k) {
        const float sdfValue = sdf.at(i, j, k);

        // This voxel should be in the narrow band
        const Eigen::Vector3f gridPos(
            static_cast<float>(i), static_cast<float>(j), static_cast<float>(k));
        const Eigen::Vector3f worldPos = sdf.gridToWorld(gridPos);

        // Compute exact distance using brute force
        const float exactDistance = bruteForceDistanceToMesh(
            worldPos,
            std::span<const Eigen::Vector3f>(cubeVertices),
            std::span<const Eigen::Vector3i>(cubeFaces));

        if (exactDistance > bandWidth) {
          continue;
        }

        // Verify the SDF value matches the exact distance
        EXPECT_NEAR(sdfValue, exactDistance, epsilon)
            << "Voxel (" << i << "," << j << "," << k << ") " << "at world pos "
            << worldPos.transpose() << " has SDF value " << sdfValue << " but exact distance is "
            << exactDistance;

        // Verify it's within the narrow band
        EXPECT_LE(exactDistance, bandWidth + epsilon) << "Voxel should be within narrow band width";

        verifiedVoxels++;
      }
    }
  }

  EXPECT_GT(verifiedVoxels, 100) << "Should have verified many narrow band voxels";
  std::cout << "Step 1: Verified " << verifiedVoxels << " narrow band voxels with exact distances"
            << std::endl;
}

TEST_F(MeshToSdfTest, Step2_FastMarchingPropagation_NearSurfaceAccuracy) {
  // Test that areas close to surface still have accurate distance-to-mesh values
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(20, 20, 20);
  SignedDistanceField<float> sdf(bounds, resolution);

  const float bandWidth = 1.5f * sdf.voxelSize().norm(); // Wide enough to capture several voxel
  const float maxError = 0.05f; // Stricter tolerance for near-surface regions

  // Step 1: Initialize narrow band
  detail::initializeNarrowBand(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      sdf,
      bandWidth);

  // Step 2: Fast marching propagation
  detail::fastMarchingPropagate(sdf);

  // Verify distances are accurate near the surface
  int nearSurfaceVoxels = 0;
  int accurateNearSurfaceVoxels = 0;

  for (Index i = 0; i < resolution.x(); ++i) {
    for (Index j = 0; j < resolution.y(); ++j) {
      for (Index k = 0; k < resolution.z(); ++k) {
        const float sdfValue = sdf.at(i, j, k);

        // All voxels should now have finite values
        EXPECT_TRUE(std::isfinite(sdfValue))
            << "All voxels should have finite distances after fast marching";

        const Eigen::Vector3f gridPos(
            static_cast<float>(i), static_cast<float>(j), static_cast<float>(k));
        const Eigen::Vector3f worldPos = sdf.gridToWorld(gridPos);

        // Compute exact distance using brute force
        const float exactDistance = bruteForceDistanceToMesh(
            worldPos,
            std::span<const Eigen::Vector3f>(cubeVertices),
            std::span<const Eigen::Vector3i>(cubeFaces));

        // Only test voxels that are near the surface
        if (exactDistance <= bandWidth) {
          nearSurfaceVoxels++;

          // SDF should be very close to exact distance near the surface
          const float error = std::abs(sdfValue - exactDistance);
          if (error <= maxError) {
            accurateNearSurfaceVoxels++;
          }

          EXPECT_NEAR(sdfValue, exactDistance, maxError)
              << "Near-surface voxel at " << worldPos.transpose()
              << " should have accurate distance. SDF: " << sdfValue << ", Exact: " << exactDistance
              << ", Error: " << error;
        }

        // Basic sanity checks for all voxels
        EXPECT_GE(sdfValue, 0.0f) << "Distance should be positive (no signs applied yet)";
        EXPECT_LT(sdfValue, 5.0f) << "Distance should be reasonable for this grid";
      }
    }
  }

  const float nearSurfaceAccuracy =
      static_cast<float>(accurateNearSurfaceVoxels) / nearSurfaceVoxels;
  EXPECT_GT(nearSurfaceAccuracy, 0.95f) << "Near-surface distance accuracy should be very high";
  EXPECT_GT(nearSurfaceVoxels, 50) << "Should have tested many near-surface voxels";

  std::cout << "Step 2 (Near-Surface): Verified " << nearSurfaceVoxels << " near-surface voxels, "
            << nearSurfaceAccuracy * 100.0f << "% accurate within " << maxError << std::endl;
}

TEST_F(MeshToSdfTest, Step2_FastMarchingPropagation_EikonalEquation) {
  // Test that fast marching satisfies the Eikonal equation |grad(f)| ≈ 1 away from surface
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.2f, -1.2f, -1.2f), Eigen::Vector3f(1.2f, 1.2f, 1.2f));
  const Eigen::Vector3<Index> resolution(24, 24, 24);
  SignedDistanceField<float> sdf(bounds, resolution);

  const float bandWidth = 0.15f;
  const float farFromSurfaceThreshold = 0.4f; // Test Eikonal equation beyond this distance
  const float gradientTolerance = 0.25f; // Allow some deviation from |grad| = 1

  // Step 1: Initialize narrow band
  detail::initializeNarrowBand(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      sdf,
      bandWidth);

  // Step 2: Fast marching propagation
  detail::fastMarchingPropagate(sdf);

  // Verify Eikonal equation |grad(f)| ≈ 1 away from surface
  int farFromSurfaceVoxels = 0;
  int validGradientVoxels = 0;

  for (Index i = 1; i < resolution.x() - 1; ++i) { // Avoid boundaries for gradient computation
    for (Index j = 1; j < resolution.y() - 1; ++j) {
      for (Index k = 1; k < resolution.z() - 1; ++k) {
        const Eigen::Vector3f gridPos(
            static_cast<float>(i), static_cast<float>(j), static_cast<float>(k));
        const Eigen::Vector3f worldPos = sdf.gridToWorld(gridPos);

        // Compute exact distance to determine if we're far from surface
        const float exactDistance = bruteForceDistanceToMesh(
            worldPos,
            std::span<const Eigen::Vector3f>(cubeVertices),
            std::span<const Eigen::Vector3i>(cubeFaces));

        // Only test Eikonal equation for voxels far from surface
        if (exactDistance >= farFromSurfaceThreshold) {
          farFromSurfaceVoxels++;

          // Compute gradient magnitude using SDF's analytical gradient
          const Eigen::Vector3f gradient = sdf.gradient(worldPos);
          const float gradientMagnitude = gradient.norm();

          // For the Eikonal equation |∇u| = 1, gradient magnitude should be close to 1
          if (std::abs(gradientMagnitude - 1.0f) <= gradientTolerance) {
            validGradientVoxels++;
          }

          // More lenient check - gradient magnitude should be reasonable
          EXPECT_GT(gradientMagnitude, 0.5f)
              << "Gradient magnitude too small at " << worldPos.transpose()
              << ", magnitude: " << gradientMagnitude;
          EXPECT_LT(gradientMagnitude, 2.0f)
              << "Gradient magnitude too large at " << worldPos.transpose()
              << ", magnitude: " << gradientMagnitude;
        }
      }
    }
  }

  const float eikonalAccuracy = static_cast<float>(validGradientVoxels) / farFromSurfaceVoxels;
  EXPECT_GT(eikonalAccuracy, 0.8f)
      << "Eikonal equation should be satisfied for most far-surface voxels";
  EXPECT_GT(farFromSurfaceVoxels, 100) << "Should have tested many far-from-surface voxels";

  std::cout << "Step 2 (Eikonal): Verified " << farFromSurfaceVoxels << " far-surface voxels, "
            << eikonalAccuracy * 100.0f << "% satisfy |grad| ≈ 1 within tolerance "
            << gradientTolerance << std::endl;
}

TEST_F(MeshToSdfTest, Step3_SignDetermination_InsideOutsideAccuracy) {
  // Test sign determination: inside cube should be negative, outside positive
  // Only test voxels that are clearly inside or outside (not on/near boundary)
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(12, 12, 12);

  MeshToSdfConfigf config;

  // Generate complete SDF
  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      config);

  // Distance threshold to exclude boundary voxels from accuracy calculation
  const float boundaryThreshold = 0.05f; // Exclude voxels within 0.05 units of surface

  int clearlyInsideVoxels = 0;
  int clearlyOutsideVoxels = 0;
  int correctInsideVoxels = 0;
  int correctOutsideVoxels = 0;
  int boundaryVoxels = 0;

  for (Index i = 0; i < resolution.x(); ++i) {
    for (Index j = 0; j < resolution.y(); ++j) {
      for (Index k = 0; k < resolution.z(); ++k) {
        const float sdfValue = sdf.at(i, j, k);

        const Eigen::Vector3f gridPos(
            static_cast<float>(i), static_cast<float>(j), static_cast<float>(k));
        const Eigen::Vector3f worldPos = sdf.gridToWorld(gridPos);

        // Compute exact distance to surface to determine if this is a boundary voxel
        const float exactDistance = exactDistanceToUnitCube(worldPos);
        const bool shouldBeInside = isInsideUnitCube(worldPos);
        const bool sdfSaysInside = sdfValue < 0.0f;

        // Skip voxels that are very close to the boundary
        if (exactDistance < boundaryThreshold) {
          boundaryVoxels++;
          continue;
        }

        // Only test voxels that are clearly inside or outside
        if (shouldBeInside) {
          clearlyInsideVoxels++;
          if (sdfSaysInside) {
            correctInsideVoxels++;
          } else {
            std::cout << "ERROR: Clearly inside voxel " << worldPos.transpose()
                      << " (dist=" << exactDistance << ") has positive SDF value " << sdfValue
                      << std::endl;
          }
        } else {
          clearlyOutsideVoxels++;
          if (!sdfSaysInside) {
            correctOutsideVoxels++;
          } else {
            std::cout << "ERROR: Clearly outside voxel " << worldPos.transpose()
                      << " (dist=" << exactDistance << ") has negative SDF value " << sdfValue
                      << std::endl;
          }
        }
      }
    }
  }

  const float insideAccuracy = clearlyInsideVoxels > 0
      ? static_cast<float>(correctInsideVoxels) / clearlyInsideVoxels
      : 1.0f;
  const float outsideAccuracy = clearlyOutsideVoxels > 0
      ? static_cast<float>(correctOutsideVoxels) / clearlyOutsideVoxels
      : 1.0f;

  std::cout << "Step 3: Clearly inside accuracy: " << insideAccuracy * 100.0f << "% ("
            << correctInsideVoxels << "/" << clearlyInsideVoxels << ")" << std::endl;
  std::cout << "Step 3: Clearly outside accuracy: " << outsideAccuracy * 100.0f << "% ("
            << correctOutsideVoxels << "/" << clearlyOutsideVoxels << ")" << std::endl;
  std::cout << "Step 3: Excluded " << boundaryVoxels << " boundary voxels within "
            << boundaryThreshold << " units of surface" << std::endl;

  // These should be very high accuracy for a simple cube (excluding boundary cases)
  EXPECT_GT(insideAccuracy, 0.95f) << "Clearly inside classification should be very accurate";
  EXPECT_GT(outsideAccuracy, 0.95f) << "Clearly outside classification should be very accurate";

  EXPECT_GT(clearlyInsideVoxels, 0) << "Should have some clearly inside voxels";
  EXPECT_GT(clearlyOutsideVoxels, 0) << "Should have some clearly outside voxels";
}

TEST_F(MeshToSdfTest, Step3_WindingNumber_OutwardNormals) {
  // Test WindingNumber (signed, wn > 0.5) with a cube that has outward-facing normals.
  // Flip the test cube's winding order so normals point outward.
  std::vector<Eigen::Vector3i> outwardFaces;
  outwardFaces.reserve(cubeFaces.size());
  for (const auto& f : cubeFaces) {
    outwardFaces.emplace_back(f.x(), f.z(), f.y());
  }

  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(10, 10, 10);

  MeshToSdfConfigf config;
  config.narrowBandWidth = 2.0f;
  config.signMethod = SignMethod::WindingNumber;

  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(outwardFaces),
      bounds,
      resolution,
      config);

  const float centerValue = sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f));
  EXPECT_LT(centerValue, 0.0f) << "Center should be inside with outward normals";

  const float outsideValue = sdf.sample(Eigen::Vector3f(0.9f, 0.9f, 0.9f));
  EXPECT_GT(outsideValue, 0.0f) << "Outside point should be positive";
}

TEST_F(MeshToSdfTest, Step3_WindingNumber_RejectsFlippedNormals) {
  // WindingNumber (signed) should classify inside as outside when normals point inward,
  // since winding number will be -1 (not > 0.5). This is the desired behavior —
  // it catches orientation errors rather than silently accepting them.
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(10, 10, 10);

  MeshToSdfConfigf config;
  config.narrowBandWidth = 2.0f;
  config.signMethod = SignMethod::WindingNumber;

  // The test cube has inward-pointing normals
  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      config);

  // Center should be classified as OUTSIDE (positive) because normals are flipped
  const float centerValue = sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f));
  EXPECT_GT(centerValue, 0.0f) << "Signed winding number should reject inward normals";
}

TEST_F(MeshToSdfTest, Step3_WindingNumberPermissive_AcceptsBothOrientations) {
  // WindingNumberPermissive should work regardless of normal orientation.
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(10, 10, 10);

  MeshToSdfConfigf config;
  config.narrowBandWidth = 2.0f;
  config.signMethod = SignMethod::WindingNumberPermissive;

  const float boundaryThreshold = 0.05f;
  int correctSigns = 0;
  int totalVoxels = 0;

  // Test with the inward-normal cube — Permissive should handle it
  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      config);

  for (Index i = 0; i < resolution.x(); ++i) {
    for (Index j = 0; j < resolution.y(); ++j) {
      for (Index k = 0; k < resolution.z(); ++k) {
        const Eigen::Vector3f gridPos(
            static_cast<float>(i), static_cast<float>(j), static_cast<float>(k));
        const Eigen::Vector3f worldPos = sdf.gridToWorld(gridPos);

        if (exactDistanceToUnitCube(worldPos) < boundaryThreshold) {
          continue;
        }

        const bool shouldBeInside = isInsideUnitCube(worldPos);
        const bool sdfSaysInside = sdf.at(i, j, k) < 0.0f;

        if (shouldBeInside == sdfSaysInside) {
          correctSigns++;
        }
        totalVoxels++;
      }
    }
  }

  const float accuracy = static_cast<float>(correctSigns) / totalVoxels;
  EXPECT_GT(accuracy, 0.95f) << "Permissive winding number should handle either orientation";
}

TEST_F(MeshToSdfTest, Step3_WindingNumberPermissive_NonWatertightMesh) {
  // Test that permissive winding numbers handle a non-watertight mesh.
  std::vector<Eigen::Vector3i> openCubeFaces(cubeFaces.begin(), cubeFaces.end());
  openCubeFaces.erase(openCubeFaces.begin() + 2, openCubeFaces.begin() + 4);

  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(10, 10, 10);

  MeshToSdfConfigf config;
  config.narrowBandWidth = 2.0f;
  config.signMethod = SignMethod::WindingNumberPermissive;

  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(openCubeFaces),
      bounds,
      resolution,
      config);

  const float centerValue = sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f));
  EXPECT_LT(centerValue, 0.0f) << "Center should be inside even with missing face";

  const float outsideValue = sdf.sample(Eigen::Vector3f(0.9f, 0.9f, 0.9f));
  EXPECT_GT(outsideValue, 0.0f) << "Clearly outside point should be positive";
}

TEST_F(MeshToSdfTest, Step3_WindingNumberPermissive_MatchesRayCastingOnWatertight) {
  // On a watertight mesh, both methods should produce the same sign classification.
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(10, 10, 10);

  MeshToSdfConfigf configRay;
  configRay.narrowBandWidth = 2.0f;
  configRay.signMethod = SignMethod::RayCasting;

  MeshToSdfConfigf configWind;
  configWind.narrowBandWidth = 2.0f;
  configWind.signMethod = SignMethod::WindingNumberPermissive;

  const auto sdfRay = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      configRay);

  const auto sdfWind = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      configWind);

  const float boundaryThreshold = 0.05f;
  int agreements = 0;
  int total = 0;

  for (Index i = 0; i < resolution.x(); ++i) {
    for (Index j = 0; j < resolution.y(); ++j) {
      for (Index k = 0; k < resolution.z(); ++k) {
        const Eigen::Vector3f gridPos(
            static_cast<float>(i), static_cast<float>(j), static_cast<float>(k));
        const Eigen::Vector3f worldPos = sdfRay.gridToWorld(gridPos);

        if (exactDistanceToUnitCube(worldPos) < boundaryThreshold) {
          continue;
        }

        const bool rayInside = sdfRay.at(i, j, k) < 0.0f;
        const bool windInside = sdfWind.at(i, j, k) < 0.0f;
        if (rayInside == windInside) {
          agreements++;
        }
        total++;
      }
    }
  }

  const float agreement = static_cast<float>(agreements) / total;
  EXPECT_GT(agreement, 0.99f) << "Both methods should agree on watertight mesh";
}

TEST_F(MeshToSdfTest, IntegratedTest_CubeSDFProperties) {
  // Test the complete SDF has the expected mathematical properties
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(16, 16, 16);

  MeshToSdfConfigf config;
  config.narrowBandWidth = 3.0f;

  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      config);

  // Test center (should be inside with distance ~0.5)
  const float centerValue = sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f));
  EXPECT_LT(centerValue, 0.0f) << "Center should be inside (negative)";
  EXPECT_NEAR(std::abs(centerValue), 0.5f, 0.1f) << "Center distance should be ~0.5";

  // Test corners (should be outside with distance 0)
  const float cornerValue = sdf.sample(Eigen::Vector3f(0.5f, 0.5f, 0.5f));
  EXPECT_NEAR(cornerValue, 0.0f, 0.05f) << "Corner should be on surface";

  // Test outside point
  const float outsideValue = sdf.sample(Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  EXPECT_GT(outsideValue, 0.0f) << "Outside point should be positive";
  EXPECT_NEAR(outsideValue, std::sqrt(3.0f) * 0.5f, 0.15f) << "Outside distance should be correct";

  // Test face centers (should be exactly 0 or very close)
  const float faceValue = sdf.sample(Eigen::Vector3f(0.5f, 0.0f, 0.0f));
  EXPECT_NEAR(faceValue, 0.0f, 0.05f) << "Face center should be on surface";
}

TEST_F(MeshToSdfTest, VoxelSizeOverload_UniformVoxels) {
  // Test that the voxel-size overload produces uniform (isotropic) voxels
  const float voxelSize = 0.1f;

  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      voxelSize);

  const auto actualVoxelSize = sdf.voxelSize();

  // All three voxel dimensions should be exactly equal to the requested voxel size
  EXPECT_NEAR(actualVoxelSize.x(), voxelSize, 1e-6f) << "X voxel size should match requested size";
  EXPECT_NEAR(actualVoxelSize.y(), voxelSize, 1e-6f) << "Y voxel size should match requested size";
  EXPECT_NEAR(actualVoxelSize.z(), voxelSize, 1e-6f) << "Z voxel size should match requested size";

  // Resolution should be consistent with the voxel size
  const auto& bounds = sdf.bounds();
  const auto& resolution = sdf.resolution();
  const auto extent = bounds.max() - bounds.min();

  for (int i = 0; i < 3; ++i) {
    const float expectedExtent = voxelSize * static_cast<float>(resolution[i]);
    EXPECT_NEAR(extent[i], expectedExtent, 1e-5f)
        << "Extent[" << i << "] should be voxelSize * resolution";
  }

  // The SDF should contain the mesh (test center is inside)
  const float centerValue = sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f));
  EXPECT_LT(centerValue, 0.0f) << "Center of cube should be inside (negative)";
}

TEST_F(MeshToSdfTest, VoxelSizeOverload_AnisotropicBboxIsotropicVoxels) {
  // Create an elongated mesh (anisotropic bounding box) and verify
  // voxels are still isotropic
  std::vector<Eigen::Vector3f> elongatedVertices;
  elongatedVertices.reserve(cubeVertices.size());
  for (const auto& v : cubeVertices) {
    // Scale x by 3 to create a 3:1:1 aspect ratio
    elongatedVertices.emplace_back(v.x() * 3.0f, v.y(), v.z());
  }

  const float voxelSize = 0.1f;

  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(elongatedVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      voxelSize);

  const auto actualVoxelSize = sdf.voxelSize();

  // All three dimensions should still be the same voxel size
  EXPECT_NEAR(actualVoxelSize.x(), voxelSize, 1e-6f);
  EXPECT_NEAR(actualVoxelSize.y(), voxelSize, 1e-6f);
  EXPECT_NEAR(actualVoxelSize.z(), voxelSize, 1e-6f);

  // X resolution should be approximately 3x larger than Y and Z resolutions
  const auto& resolution = sdf.resolution();
  EXPECT_GT(resolution.x(), resolution.y() * 2)
      << "X resolution should be much larger for elongated mesh";
  EXPECT_NEAR(resolution.y(), resolution.z(), 1)
      << "Y and Z resolutions should be similar for a cube cross-section";

  std::cout << "Anisotropic mesh resolution: " << resolution.transpose() << std::endl;
}

TEST_F(MeshToSdfTest, VoxelSizeOverload_CustomPadding) {
  // Test that custom padding configuration works
  const float voxelSize = 0.1f;

  MeshToSdfPaddingf padding;
  padding.fractional = 0.2f;
  padding.absolute = 0.3f;

  const auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      voxelSize,
      padding);

  const auto& bounds = sdf.bounds();

  // Mesh extent is 1.0 per axis, so fractional padding = 0.2 * 1.0 = 0.2
  // Absolute padding = 0.3
  // max(0.2, 0.3) = 0.3 per side
  // Total extent should be approximately 1.0 + 2 * 0.3 = 1.6 per axis
  // (then adjusted to fit exact voxel sizes)
  const auto extent = bounds.max() - bounds.min();
  for (int i = 0; i < 3; ++i) {
    EXPECT_GT(extent[i], 1.5f) << "Padded extent[" << i
                               << "] should be > 1.5 with absolute padding 0.3";
  }

  // Voxels should still be isotropic
  const auto actualVoxelSize = sdf.voxelSize();
  EXPECT_NEAR(actualVoxelSize.x(), voxelSize, 1e-6f);
  EXPECT_NEAR(actualVoxelSize.y(), voxelSize, 1e-6f);
  EXPECT_NEAR(actualVoxelSize.z(), voxelSize, 1e-6f);
}

TEST_F(MeshToSdfTest, InPlaceOverload_MatchesReturnOverload) {
  // Test that the in-place overload produces the same result as the return overload
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(12, 12, 12);

  MeshToSdfConfigf config;

  // Generate SDF using return overload
  const auto sdf1 = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      config);

  // Generate SDF using in-place overload
  SignedDistanceField<float> sdf2(bounds, resolution);
  meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      sdf2,
      config);

  // Compare values at all grid points
  for (Index i = 0; i < resolution.x(); ++i) {
    for (Index j = 0; j < resolution.y(); ++j) {
      for (Index k = 0; k < resolution.z(); ++k) {
        EXPECT_NEAR(sdf1.at(i, j, k), sdf2.at(i, j, k), 1e-6f)
            << "In-place and return overloads should produce identical results at (" << i << ","
            << j << "," << k << ")";
      }
    }
  }
}

TEST_F(MeshToSdfTest, FloodFillExteriorNegatesInteriorVoids) {
  // Create a simple SDF with an artificial interior void:
  // A 6x6x6 grid where the boundary is positive (outside) and the center has
  // a pocket of positive values surrounded by negative values (interior void).
  const BoundingBox<float> bounds(
      Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(5.0f, 5.0f, 5.0f));
  const Eigen::Vector3<Index> resolution(6, 6, 6);
  SignedDistanceField<float> sdf(bounds, resolution, 1.0f); // All positive (outside)

  // Create a negative shell (inside) from grid indices 1-4 in each axis
  for (Index i = 1; i <= 4; ++i) {
    for (Index j = 1; j <= 4; ++j) {
      for (Index k = 1; k <= 4; ++k) {
        sdf.set(i, j, k, -1.0f);
      }
    }
  }

  // Create an interior void: positive pocket at center (grid 2-3)
  for (Index i = 2; i <= 3; ++i) {
    for (Index j = 2; j <= 3; ++j) {
      for (Index k = 2; k <= 3; ++k) {
        sdf.set(i, j, k, 0.5f);
      }
    }
  }

  // Before flood fill: center voxels are positive
  EXPECT_GT(sdf.at(2, 2, 2), 0.0f);
  EXPECT_GT(sdf.at(3, 3, 3), 0.0f);

  // Boundary voxels should remain positive (they're connected to exterior)
  EXPECT_GT(sdf.at(0, 0, 0), 0.0f);

  floodFillExterior(sdf);

  // After flood fill: interior void voxels should be negated
  EXPECT_LT(sdf.at(2, 2, 2), 0.0f);
  EXPECT_LT(sdf.at(3, 3, 3), 0.0f);

  // Boundary positive voxels remain positive (connected to true exterior)
  EXPECT_GT(sdf.at(0, 0, 0), 0.0f);
  EXPECT_GT(sdf.at(5, 5, 5), 0.0f);

  // Negative voxels remain negative (unaffected)
  EXPECT_LT(sdf.at(1, 1, 1), 0.0f);
}

TEST_F(MeshToSdfTest, FloodFillExteriorNoVoidsIsNoOp) {
  // A simple SDF with no interior voids should be unchanged
  const BoundingBox<float> bounds(
      Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(3.0f, 3.0f, 3.0f));
  const Eigen::Vector3<Index> resolution(4, 4, 4);
  SignedDistanceField<float> sdf(bounds, resolution, 1.0f); // All positive

  // Make center negative (no voids, just a proper inside region)
  sdf.set(1, 1, 1, -1.0f);
  sdf.set(2, 2, 2, -1.0f);

  // Copy original data
  auto originalData = sdf.data();

  floodFillExterior(sdf);

  // Data should be unchanged since all positive voxels are boundary-connected
  EXPECT_EQ(sdf.data(), originalData);
}

TEST_F(MeshToSdfTest, CloseInteriorFillsOpenPocketFloodFillCannot) {
  // A 5x5x5 negative block with a 1-voxel-wide slot carved from one face into
  // its center. The slot stays positive and is connected to the exterior, so a
  // flood fill cannot reach-and-fill it, but a morphological close bridges it.
  const BoundingBox<float> bounds(
      Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(6.0f, 6.0f, 6.0f));
  const Eigen::Vector3<Index> resolution(7, 7, 7);
  SignedDistanceField<float> sdf(bounds, resolution, 1.0f); // outside

  for (Index i = 1; i <= 5; ++i) {
    for (Index j = 1; j <= 5; ++j) {
      for (Index k = 1; k <= 5; ++k) {
        sdf.set(i, j, k, -1.0f);
      }
    }
  }
  // Carve an open slot along -j at column (i=3, k=3): positive, opening at j=0.
  for (Index j = 1; j <= 3; ++j) {
    sdf.set(3, j, 3, 0.5f);
  }

  // Flood fill cannot close the slot: it is reachable from the j=0 face.
  SignedDistanceField<float> sdfFlood = sdf;
  floodFillExterior(sdfFlood);
  EXPECT_GT(sdfFlood.at(3, 3, 3), 0.0f) << "open slot must remain exterior under flood fill";

  // Closing bridges the 1-voxel slot at depth.
  closeInterior(sdf, 1);
  EXPECT_LT(sdf.at(3, 3, 3), 0.0f) << "closing must fill the deep slot voxel";
  // Original interior stays interior; true exterior stays exterior.
  EXPECT_LT(sdf.at(2, 2, 2), 0.0f);
  EXPECT_GT(sdf.at(0, 0, 0), 0.0f);
}

TEST_F(MeshToSdfTest, CloseInteriorIsNoOpOnSolidBlock) {
  // Closing a solid convex interior region adds nothing (it is extensive and the
  // dilate/erode round-trip restores a pocket-free block).
  const BoundingBox<float> bounds(
      Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(5.0f, 5.0f, 5.0f));
  const Eigen::Vector3<Index> resolution(6, 6, 6);
  SignedDistanceField<float> sdf(bounds, resolution, 1.0f);
  for (Index i = 1; i <= 4; ++i) {
    for (Index j = 1; j <= 4; ++j) {
      for (Index k = 1; k <= 4; ++k) {
        sdf.set(i, j, k, -1.0f);
      }
    }
  }

  const auto originalData = sdf.data();
  closeInterior(sdf, 1);
  EXPECT_EQ(sdf.data(), originalData);
}

TEST_F(MeshToSdfTest, OpenInteriorRemovesIsolatedSpeckButKeepsSolid) {
  // A solid interior block plus one isolated interior speck floating in free
  // space. Opening should remove the speck while preserving the block.
  const BoundingBox<float> bounds(
      Eigen::Vector3f(0.0f, 0.0f, 0.0f), Eigen::Vector3f(7.0f, 7.0f, 7.0f));
  const Eigen::Vector3<Index> resolution(8, 8, 8);
  SignedDistanceField<float> sdf(bounds, resolution, 1.0f);
  for (Index i = 1; i <= 4; ++i) {
    for (Index j = 1; j <= 4; ++j) {
      for (Index k = 1; k <= 4; ++k) {
        sdf.set(i, j, k, -1.0f);
      }
    }
  }
  sdf.set(6, 6, 6, -1.0f); // isolated interior speck

  openInterior(sdf, 1);

  EXPECT_GT(sdf.at(6, 6, 6), 0.0f) << "isolated speck must be removed";
  EXPECT_LT(sdf.at(2, 2, 2), 0.0f) << "solid block interior must survive";
}

TEST_F(MeshToSdfTest, PublicApplySignsToDistanceField) {
  // Create an unsigned SDF from the cube mesh
  const BoundingBox<float> bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  const Eigen::Vector3<Index> resolution(8, 8, 8);

  MeshToSdfConfig<float> config;
  config.signMethod = SignMethod::RayCasting;
  auto sdf = meshToSdf<float>(
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      bounds,
      resolution,
      config);

  // Center should be negative (inside the cube)
  EXPECT_LT(sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f)), 0.0f);

  // Now make all values positive (unsigned) and re-apply signs using public API
  auto& data = sdf.data();
  for (auto& v : data) {
    v = std::abs(v);
  }

  // Center should now be positive (unsigned)
  EXPECT_GT(sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f)), 0.0f);

  // Re-apply signs using public API
  applySignsToDistanceField<float>(
      sdf,
      std::span<const Eigen::Vector3f>(cubeVertices),
      std::span<const Eigen::Vector3i>(cubeFaces),
      SignMethod::RayCasting);

  // Center should be negative again
  EXPECT_LT(sdf.sample(Eigen::Vector3f(0.0f, 0.0f, 0.0f)), 0.0f);
}

namespace {

template <typename ScalarType>
bool classifyPointByRayCasting(
    const Eigen::Vector3<ScalarType>& point,
    std::span<const Eigen::Vector3<ScalarType>> vertices,
    std::span<const Eigen::Vector3i> triangles) {
  const BoundingBox<ScalarType> bounds(point, point + Eigen::Vector3<ScalarType>::Ones());
  SignedDistanceField<ScalarType> sdf(bounds, Eigen::Vector3<Index>(1, 1, 1), ScalarType{1});
  applySignsToDistanceField<ScalarType>(sdf, vertices, triangles, SignMethod::RayCasting);
  return sdf.at(0, 0, 0) < ScalarType{0};
}

template <typename ScalarType>
void appendOctahedron(
    const Eigen::Vector3<ScalarType>& center,
    ScalarType radius,
    std::vector<Eigen::Vector3<ScalarType>>& vertices,
    std::vector<Eigen::Vector3i>& triangles) {
  const auto base = static_cast<int>(vertices.size());
  vertices.emplace_back(center + Eigen::Vector3<ScalarType>(radius, 0, 0)); // 0: +x
  vertices.emplace_back(center + Eigen::Vector3<ScalarType>(-radius, 0, 0)); // 1: -x
  vertices.emplace_back(center + Eigen::Vector3<ScalarType>(0, radius, 0)); // 2: +y
  vertices.emplace_back(center + Eigen::Vector3<ScalarType>(0, -radius, 0)); // 3: -y
  vertices.emplace_back(center + Eigen::Vector3<ScalarType>(0, 0, radius)); // 4: +z
  vertices.emplace_back(center + Eigen::Vector3<ScalarType>(0, 0, -radius)); // 5: -z

  triangles.emplace_back(base + 0, base + 2, base + 4);
  triangles.emplace_back(base + 2, base + 1, base + 4);
  triangles.emplace_back(base + 1, base + 3, base + 4);
  triangles.emplace_back(base + 3, base + 0, base + 4);
  triangles.emplace_back(base + 2, base + 0, base + 5);
  triangles.emplace_back(base + 1, base + 2, base + 5);
  triangles.emplace_back(base + 3, base + 1, base + 5);
  triangles.emplace_back(base + 0, base + 3, base + 5);
}

template <typename ScalarType>
void makeUnweldedCopy(
    std::span<const Eigen::Vector3<ScalarType>> srcVertices,
    std::span<const Eigen::Vector3i> srcTriangles,
    std::vector<Eigen::Vector3<ScalarType>>& dstVertices,
    std::vector<Eigen::Vector3i>& dstTriangles) {
  dstVertices.clear();
  dstTriangles.clear();
  dstVertices.reserve(srcTriangles.size() * 3);
  dstTriangles.reserve(srcTriangles.size());
  for (const auto& tri : srcTriangles) {
    const auto base = static_cast<int>(dstVertices.size());
    dstVertices.push_back(srcVertices[tri.x()]);
    dstVertices.push_back(srcVertices[tri.y()]);
    dstVertices.push_back(srcVertices[tri.z()]);
    dstTriangles.emplace_back(base, base + 1, base + 2);
  }
}

} // namespace

TEST_F(MeshToSdfTest, Step3_RayCasting_ScaleInvariantAtMeterAndMillimeterScales) {
  // Check exact signs and same sign mask from 1 mm (0.001 m) to 100 units.
  const std::array<float, 3> scales = {0.001f, 0.01f, 100.0f};
  const Eigen::Vector3<Index> resolution(11, 11, 11);

  std::vector<bool> referenceSigns;
  for (const float scale : scales) {
    std::vector<Eigen::Vector3f> scaledVertices;
    scaledVertices.reserve(cubeVertices.size());
    for (const auto& v : cubeVertices) {
      scaledVertices.emplace_back(v * scale);
    }

    const BoundingBoxf bounds(
        Eigen::Vector3f(-1.0f, -1.0f, -1.0f) * scale, Eigen::Vector3f(1.0f, 1.0f, 1.0f) * scale);
    MeshToSdfConfigf config;
    config.signMethod = SignMethod::RayCasting;

    const auto sdf = meshToSdf<float>(
        std::span<const Eigen::Vector3f>(scaledVertices),
        std::span<const Eigen::Vector3i>(cubeFaces),
        bounds,
        resolution,
        config);

    std::vector<bool> signs;
    signs.reserve(sdf.totalVoxels());
    const float halfSize = 0.5f * scale;
    const float boundaryEps = 1e-4f * scale;
    int interiorChecked = 0;
    int exteriorChecked = 0;

    for (Index i = 0; i < resolution.x(); ++i) {
      for (Index j = 0; j < resolution.y(); ++j) {
        for (Index k = 0; k < resolution.z(); ++k) {
          const bool isNeg = sdf.at(i, j, k) < 0.0f;
          signs.push_back(isNeg);

          const Eigen::Vector3f p = sdf.gridLocation(i, j, k);
          const float maxAbs = p.cwiseAbs().maxCoeff();
          if (maxAbs < halfSize - boundaryEps) {
            EXPECT_TRUE(isNeg) << "Interior voxel at scale " << scale << " pos " << p.transpose()
                               << " must be negative";
            ++interiorChecked;
          } else if (maxAbs > halfSize + boundaryEps) {
            EXPECT_FALSE(isNeg) << "Exterior voxel at scale " << scale << " pos " << p.transpose()
                                << " must be positive";
            ++exteriorChecked;
          }
        }
      }
    }

    EXPECT_GT(interiorChecked, 0);
    EXPECT_GT(exteriorChecked, 0);

    if (referenceSigns.empty()) {
      referenceSigns = signs;
    } else {
      EXPECT_EQ(signs, referenceSigns) << "Sign mask must be invariant at scale " << scale;
    }
  }
}

TEST_F(MeshToSdfTest, Step3_RayCasting_VoxelsCloseToSurfaceInMeters) {
  // 10 cm cube in meters: [-0.05, 0.05]^3. Test points 0.05 mm (5e-5 m) inside
  // and outside faces, edges, and corners.
  constexpr float kScale = 0.1f;
  constexpr float kHalf = 0.5f * kScale;
  constexpr float kOffset = 5e-5f;

  std::vector<Eigen::Vector3f> scaledVertices;
  scaledVertices.reserve(cubeVertices.size());
  for (const auto& v : cubeVertices) {
    scaledVertices.emplace_back(v * kScale);
  }
  const std::span<const Eigen::Vector3f> verts(scaledVertices);
  const std::span<const Eigen::Vector3i> tris(cubeFaces);

  // Near face center, edge midpoint, and corner: strictly inside
  EXPECT_TRUE(classifyPointByRayCasting(Eigen::Vector3f(kHalf - kOffset, 0.0f, 0.0f), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(
      Eigen::Vector3f(kHalf - kOffset, kHalf - kOffset, 0.0f), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(
      Eigen::Vector3f(kHalf - kOffset, kHalf - kOffset, kHalf - kOffset), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(
      Eigen::Vector3f(-kHalf + kOffset, -kHalf + kOffset, -kHalf + kOffset), verts, tris));

  // Just outside face center, edge midpoint, and corner: strictly outside
  EXPECT_FALSE(
      classifyPointByRayCasting(Eigen::Vector3f(kHalf + kOffset, 0.0f, 0.0f), verts, tris));
  EXPECT_FALSE(classifyPointByRayCasting(
      Eigen::Vector3f(kHalf + kOffset, kHalf - kOffset, 0.0f), verts, tris));
  EXPECT_FALSE(classifyPointByRayCasting(
      Eigen::Vector3f(kHalf + kOffset, kHalf + kOffset, kHalf + kOffset), verts, tris));
}

TEST_F(MeshToSdfTest, Step3_RayCasting_ThinShellInMeters) {
  // Hollow box in meters: outer [-0.05, 0.05]^3, inner cavity [-0.049, 0.049]^3
  // (1 mm wall thickness). All 6 rays from the cavity center cross two walls
  // separated by 0.001 m.
  constexpr double kOuterScale = 0.1;
  constexpr double kInnerScale = 0.098;

  std::vector<Eigen::Vector3d> shellVertices;
  std::vector<Eigen::Vector3i> shellTriangles;
  shellVertices.reserve(cubeVertices.size() * 2);
  shellTriangles.reserve(cubeFaces.size() * 2);

  for (const auto& v : cubeVertices) {
    shellVertices.emplace_back(v.cast<double>() * kOuterScale);
  }
  for (const auto& f : cubeFaces) {
    shellTriangles.push_back(f);
  }

  const auto innerOffset = static_cast<int>(shellVertices.size());
  for (const auto& v : cubeVertices) {
    shellVertices.emplace_back(v.cast<double>() * kInnerScale);
  }
  for (const auto& f : cubeFaces) {
    shellTriangles.emplace_back(f.x() + innerOffset, f.z() + innerOffset, f.y() + innerOffset);
  }

  const std::span<const Eigen::Vector3d> verts(shellVertices);
  const std::span<const Eigen::Vector3i> tris(shellTriangles);

  // Center and off-center points in the void must be OUTSIDE.
  EXPECT_FALSE(classifyPointByRayCasting(Eigen::Vector3d(0.0, 0.0, 0.0), verts, tris));
  EXPECT_FALSE(classifyPointByRayCasting(Eigen::Vector3d(0.048, -0.02, 0.01), verts, tris));

  // Points inside the 1 mm wall on all 6 faces must be INSIDE
  EXPECT_TRUE(classifyPointByRayCasting(Eigen::Vector3d(0.0495, 0.0, 0.0), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(Eigen::Vector3d(-0.0495, 0.0, 0.0), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(Eigen::Vector3d(0.0, 0.0495, 0.0), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(Eigen::Vector3d(0.0, -0.0495, 0.0), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(Eigen::Vector3d(0.0, 0.0, 0.0495), verts, tris));
  EXPECT_TRUE(classifyPointByRayCasting(Eigen::Vector3d(0.0, 0.0, -0.0495), verts, tris));

  // Exterior points must be OUTSIDE
  EXPECT_FALSE(classifyPointByRayCasting(Eigen::Vector3d(0.06, 0.0, 0.0), verts, tris));
  EXPECT_FALSE(classifyPointByRayCasting(Eigen::Vector3d(-0.0505, 0.0, 0.0), verts, tris));
}

TEST_F(MeshToSdfTest, Step3_RayCasting_PiercingSharedEdgesAndVertices) {
  // 1) Cube center: all 6 rays hit shared face edges. Test both welded and
  //    unwelded (copied per-triangle) vertices.
  EXPECT_TRUE(classifyPointByRayCasting<float>(Eigen::Vector3f::Zero(), cubeVertices, cubeFaces));

  std::vector<Eigen::Vector3f> unweldedCubeVerts;
  std::vector<Eigen::Vector3i> unweldedCubeTris;
  makeUnweldedCopy<float>(cubeVertices, cubeFaces, unweldedCubeVerts, unweldedCubeTris);
  EXPECT_TRUE(
      classifyPointByRayCasting<float>(
          Eigen::Vector3f::Zero(), unweldedCubeVerts, unweldedCubeTris));

  // 2) Octahedron center: all 6 rays hit degree-4 vertices.
  std::vector<Eigen::Vector3f> octVerts;
  std::vector<Eigen::Vector3i> octTris;
  appendOctahedron<float>(Eigen::Vector3f::Zero(), 0.05f, octVerts, octTris);
  EXPECT_TRUE(classifyPointByRayCasting<float>(Eigen::Vector3f::Zero(), octVerts, octTris));

  std::vector<Eigen::Vector3f> unweldedOctVerts;
  std::vector<Eigen::Vector3i> unweldedOctTris;
  makeUnweldedCopy<float>(octVerts, octTris, unweldedOctVerts, unweldedOctTris);
  EXPECT_TRUE(
      classifyPointByRayCasting<float>(Eigen::Vector3f::Zero(), unweldedOctVerts, unweldedOctTris));
}

TEST_F(MeshToSdfTest, Step3_RayCasting_GrazingSilhouetteRidgesAndVertices) {
  // 1) Six meshes placed so all 6 rays from the origin graze a 90-deg outer ridge.
  //    Three hit from the + side (2 hits) and three from the - side (0 hits).
  std::vector<Eigen::Vector3f> ridgeVerts;
  std::vector<Eigen::Vector3i> ridgeTris;
  appendOctahedron<float>(Eigen::Vector3f(2.0f, 0.25f, 0.25f), 0.5f, ridgeVerts, ridgeTris);
  appendOctahedron<float>(Eigen::Vector3f(-2.0f, -0.25f, -0.25f), 0.5f, ridgeVerts, ridgeTris);
  appendOctahedron<float>(Eigen::Vector3f(0.25f, 2.0f, 0.25f), 0.5f, ridgeVerts, ridgeTris);
  appendOctahedron<float>(Eigen::Vector3f(-0.25f, -2.0f, -0.25f), 0.5f, ridgeVerts, ridgeTris);
  appendOctahedron<float>(Eigen::Vector3f(0.25f, 0.25f, 2.0f), 0.5f, ridgeVerts, ridgeTris);
  appendOctahedron<float>(Eigen::Vector3f(-0.25f, -0.25f, -2.0f), 0.5f, ridgeVerts, ridgeTris);

  EXPECT_FALSE(classifyPointByRayCasting<float>(Eigen::Vector3f::Zero(), ridgeVerts, ridgeTris))
      << "Origin in free space grazing 6 silhouette ridges must remain outside";

  // 2) Six meshes placed so all 6 rays from the origin graze a degree-4 tip.
  std::vector<Eigen::Vector3f> apexVerts;
  std::vector<Eigen::Vector3i> apexTris;
  appendOctahedron<float>(Eigen::Vector3f(2.0f, 0.5f, 0.0f), 0.5f, apexVerts, apexTris);
  appendOctahedron<float>(Eigen::Vector3f(-2.0f, -0.5f, 0.0f), 0.5f, apexVerts, apexTris);
  appendOctahedron<float>(Eigen::Vector3f(0.0f, 2.0f, 0.5f), 0.5f, apexVerts, apexTris);
  appendOctahedron<float>(Eigen::Vector3f(0.0f, -2.0f, -0.5f), 0.5f, apexVerts, apexTris);
  appendOctahedron<float>(Eigen::Vector3f(0.5f, 0.0f, 2.0f), 0.5f, apexVerts, apexTris);
  appendOctahedron<float>(Eigen::Vector3f(-0.5f, 0.0f, -2.0f), 0.5f, apexVerts, apexTris);

  EXPECT_FALSE(classifyPointByRayCasting<float>(Eigen::Vector3f::Zero(), apexVerts, apexTris))
      << "Origin in free space grazing 6 silhouette vertices must remain outside";

  // 3) Outside points in the plane of cube faces (rays run along the faces).
  EXPECT_FALSE(
      classifyPointByRayCasting<float>(
          Eigen::Vector3f(-1.0f, 0.5f, 0.0f), cubeVertices, cubeFaces));
  EXPECT_FALSE(
      classifyPointByRayCasting<float>(
          Eigen::Vector3f(-1.0f, -0.5f, 0.0f), cubeVertices, cubeFaces));
  EXPECT_FALSE(
      classifyPointByRayCasting<float>(
          Eigen::Vector3f(-1.0f, 0.5f, 0.5f), cubeVertices, cubeFaces));
  EXPECT_FALSE(
      classifyPointByRayCasting<float>(
          Eigen::Vector3f(-1.0f, -0.5f, -0.5f), cubeVertices, cubeFaces));
}

TEST_F(MeshToSdfTest, Step3_RayCasting_EmptyMeshLeavesDistancesPositive) {
  const BoundingBoxf bounds(
      Eigen::Vector3f(-1.0f, -1.0f, -1.0f), Eigen::Vector3f(1.0f, 1.0f, 1.0f));
  SignedDistanceField<float> sdf(bounds, Eigen::Vector3<Index>(3, 3, 3), 1.0f);
  const std::vector<Eigen::Vector3f> emptyVerts;
  const std::vector<Eigen::Vector3i> emptyTris;

  applySignsToDistanceField<float>(sdf, emptyVerts, emptyTris, SignMethod::RayCasting);
  for (const float v : sdf.data()) {
    EXPECT_GT(v, 0.0f);
  }
}

} // namespace axel
