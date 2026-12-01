/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <axel/math/RayTriangleIntersection.h>
#include <gtest/gtest.h>
#include <momentum/camera/camera.h>
#include <momentum/math/constants.h>
#include <momentum/rasterizer/geometry.h>
#include <momentum/rasterizer/image.h>
#include <momentum/rasterizer/rasterizer.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <random>
#include <span>

using namespace momentum;
using namespace momentum::rasterizer;

Eigen::Matrix4d
frustumMatrix(const double right, const double top, const double zNear, const double zFar) {
  Eigen::Matrix4d projectionMatrix;
  const double C = -(zFar + zNear) / (zFar - zNear);
  const double D = -2.0 * zFar * zNear / (zFar - zNear);
  projectionMatrix << zNear / right, 0, 0, 0, 0, zNear / top, 0, 0, 0, 0, C, D, 0, 0, -1, 0;
  return projectionMatrix;
}

void rasterizeMeshWithRayTracer(
    const Camera& camera,
    const Mesh& mesh,
    Span2f zBuffer,
    Span2i triangleIndexBuffer) {
  const auto height = camera.imageHeight();
  const auto width = camera.imageWidth();

  ASSERT_GE(zBuffer.extent(0), height);
  ASSERT_GE(zBuffer.extent(1), width);
  ASSERT_GE(triangleIndexBuffer.extent(0), height);
  ASSERT_GE(triangleIndexBuffer.extent(1), width);

  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      float min_dist = FLT_MAX;
      int triangle_index = -1;

      // Create ray through pixel using new camera system
      Eigen::Vector3f imagePoint(x, y, 1.0f);
      auto [rayDirection, valid] = camera.intrinsicsModel()->unproject(imagePoint);
      if (!valid) {
        continue;
      }

      // Transform ray to world space
      Eigen::Vector3f rayOrigin = camera.worldFromEye().translation();
      Eigen::Vector3f worldRayDirection = camera.worldFromEye().linear() * rayDirection;
      worldRayDirection.normalize();

      for (int iTri = 0; iTri < static_cast<int>(mesh.faces.size()); ++iTri) {
        const auto& tri = mesh.faces[iTri];
        Eigen::Vector3f intersectionPoint = Eigen::Vector3f::Zero();
        float t = 0;
        Eigen::Vector3f v0 = mesh.vertices[tri.x()];
        Eigen::Vector3f v1 = mesh.vertices[tri.y()];
        Eigen::Vector3f v2 = mesh.vertices[tri.z()];
        bool intersected = axel::rayTriangleIntersect(
            rayOrigin, worldRayDirection, v0, v1, v2, intersectionPoint, t);
        if (intersected && t >= 0.0f && t < min_dist) {
          min_dist = t;
          triangle_index = iTri;
        }
      }

      if (triangle_index >= 0) {
        // Transform intersection point to eye space to get Z depth
        Eigen::Vector3f worldIntersection = rayOrigin + min_dist * worldRayDirection;
        Eigen::Vector3f eyeIntersection = camera.eyeFromWorld() * worldIntersection;
        auto zView = zBuffer;
        auto triView = triangleIndexBuffer;
        zView(y, x) = eyeIntersection.z();
        triView(y, x) = triangle_index;
      } else {
        auto zView = zBuffer;
        auto triView = triangleIndexBuffer;
        zView(y, x) = FLT_MAX;
        triView(y, x) = -1;
      }
    }
  }
}

void visualizeZBuffer(Span2f zBuffer) {
  for (int i = 0; i < zBuffer.extent(0); ++i) {
    std::cout << std::setw(5) << i << ": ";
    for (int j = 0; j < zBuffer.extent(1); ++j) {
      const auto zVal = zBuffer(i, j);
      if (zVal < FLT_MAX) {
        std::cout << "x";
      } else {
        std::cout << " ";
      }
    }
    std::cout << "\n";
  }
}

void testRasterizerWithGeometry(const Camera& camera, const Mesh& mesh) {
  auto zBuffer_rasterizer = makeRasterizerZBuffer(camera);
  auto triangleIndexBuffer_rasterizer = makeRasterizerIndexBuffer(camera);
  auto rgbBuffer_rasterizer = makeRasterizerRGBBuffer(camera);

  const auto height = camera.imageHeight();
  const auto width = camera.imageWidth();

  rasterizeMesh(
      mesh,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      PhongMaterial{Eigen::Vector3f(1, 1, 0)},
      zBuffer_rasterizer.view(),
      rgbBuffer_rasterizer.view(),
      {},
      {},
      triangleIndexBuffer_rasterizer.view(),
      std::vector<Light>{createAmbientLight()},
      true);
  visualizeZBuffer(zBuffer_rasterizer.view());

  auto zBuffer_rayTrace = makeRasterizerZBuffer(camera);
  auto triangleIndexBuffer_rayTrace = makeRasterizerIndexBuffer(camera);
  rasterizeMeshWithRayTracer(
      camera, mesh, zBuffer_rayTrace.view(), triangleIndexBuffer_rayTrace.view());
  visualizeZBuffer(zBuffer_rayTrace.view());

  int numTriDifferences = 0;
  int numDepthDifferences = 0;
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      if (std::abs(zBuffer_rayTrace(y, x) - zBuffer_rasterizer(y, x)) > 1e-3f) {
        numDepthDifferences += 1;
      }
      if (zBuffer_rayTrace(y, x) < FLT_MAX && zBuffer_rasterizer(y, x) < FLT_MAX) {
        // We sometimes see small numerical differences in where the triangle edges are.
        // If the triangle is hit by both the rasterizer and the ray tracer, though, the
        // depth should be very similar:
        ASSERT_NEAR(zBuffer_rayTrace(y, x), zBuffer_rasterizer(y, x), 1e-3f);
      }

      if (triangleIndexBuffer_rayTrace(y, x) != triangleIndexBuffer_rasterizer(y, x)) {
        numTriDifferences += 1;
      }
      // triangle index buffer should agree with the z buffer:
      if (zBuffer_rasterizer(y, x) == FLT_MAX) {
        ASSERT_EQ(-1, triangleIndexBuffer_rasterizer(y, x));
      } else {
        ASSERT_NE(-1, triangleIndexBuffer_rasterizer(y, x));
      }

      // RGB buffer should be black if the triangle index buffer is -1,
      // else should be the color of the mesh (1, 1, 0) with ambient light:
      if (zBuffer_rasterizer(y, x) == FLT_MAX) {
        ASSERT_TRUE(rgbBuffer_rasterizer(y, x, 0) == 0);
        ASSERT_TRUE(rgbBuffer_rasterizer(y, x, 1) == 0);
        ASSERT_TRUE(rgbBuffer_rasterizer(y, x, 2) == 0);
      } else {
        ASSERT_NEAR(1.0f, rgbBuffer_rasterizer(y, x, 0), 1e-3f);
        ASSERT_NEAR(1.0f, rgbBuffer_rasterizer(y, x, 1), 1e-3f);
        ASSERT_NEAR(0.0f, rgbBuffer_rasterizer(y, x, 2), 1e-3f);
      }
    }
  }

  // Allow some variation along the boundary between the two triangles:
  ASSERT_LE(numTriDifferences, 3);
  ASSERT_LE(numDepthDifferences, 3);
}

Camera makeTestCamera() {
  const int width = 20;
  const int height = 10;
  momentum::OpenCVDistortionParametersT<float> distortionParams;
  auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
      width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);
  return Camera(intrinsics);
}

Mesh makeTexturedTriangleMesh() {
  Mesh mesh;
  mesh.vertices = {
      Eigen::Vector3f(-0.51f, -0.51f, 1.5f),
      Eigen::Vector3f(-0.51f, 0.51f, 1.5f),
      Eigen::Vector3f(0.51f, -0.51f, 1.5f)};
  mesh.normals = {Eigen::Vector3f::UnitZ(), Eigen::Vector3f::UnitZ(), Eigen::Vector3f::UnitZ()};
  mesh.faces = {Eigen::Vector3i(0, 1, 2)};
  mesh.texcoords = {Eigen::Vector2f(0, 0), Eigen::Vector2f(0, 1), Eigen::Vector2f(1, 0)};
  mesh.texcoord_faces = {Eigen::Vector3i(0, 1, 2)};
  return mesh;
}

void rasterizeValidationMesh(const Mesh& mesh) {
  const Camera camera = makeTestCamera();
  auto zBuffer = makeRasterizerZBuffer(camera);
  auto rgbBuffer = makeRasterizerRGBBuffer(camera);

  rasterizeMesh(
      mesh,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      PhongMaterial{Eigen::Vector3f(1, 1, 0)},
      zBuffer.view(),
      rgbBuffer.view(),
      {},
      {},
      {},
      std::vector<Light>{createAmbientLight()},
      true);
}

TEST(SoftwareRasterizer, ValidatesTextureTriangleIndicesWithoutTextureMap) {
  Mesh mesh = makeTexturedTriangleMesh();
  mesh.texcoord_faces = {Eigen::Vector3i(0, -1, 2)};

  EXPECT_THROW(rasterizeValidationMesh(mesh), std::runtime_error);
}

TEST(SoftwareRasterizer, ValidatesTextureTrianglesRequireTextureCoords) {
  Mesh mesh = makeTexturedTriangleMesh();
  mesh.texcoords.clear();

  EXPECT_THROW(rasterizeValidationMesh(mesh), std::runtime_error);
}

TEST(SoftwareRasterizer, ValidatesVertexAlignedTextureCoordsWhenTextureTrianglesMissing) {
  Mesh mesh = makeTexturedTriangleMesh();
  mesh.texcoord_faces.clear();
  mesh.texcoords.pop_back();

  EXPECT_THROW(rasterizeValidationMesh(mesh), std::runtime_error);
}

TEST(SoftwareRasterizer, SkipsTextureExtractionWhenTextureMapMissing) {
  Mesh mesh = makeTexturedTriangleMesh();
  mesh.texcoords.emplace_back(0.5f, 0.5f);
  mesh.texcoord_faces = {Eigen::Vector3i(3, 1, 0)};

  EXPECT_NO_THROW(rasterizeValidationMesh(mesh));
}

namespace {

// A triangle given directly by its window coordinates and eye-space depths.
struct WindowTriangle {
  std::array<Eigen::Vector2f, 3> window{};
  std::array<float, 3> depth{};
};

// Interpolation of a window-space triangle at a pixel, evaluated in double
// precision from the exact vertex coordinates.
struct ReferenceInterpolation {
  Eigen::Vector3d screenBary; // Affine (screen-space) barycentrics; determine coverage.
  Eigen::Vector3d bary; // Perspective-correct barycentrics.
  double depth;
};

ReferenceInterpolation referenceInterpolation(const WindowTriangle& tri, double x, double y) {
  const auto edge = [&](int i, int j) {
    const Eigen::Vector2d a = tri.window[i].cast<double>();
    const Eigen::Vector2d b = tri.window[j].cast<double>();
    return (b.x() - a.x()) * (y - a.y()) - (b.y() - a.y()) * (x - a.x());
  };
  const Eigen::Vector3d edges(edge(1, 2), edge(2, 0), edge(0, 1));
  const Eigen::Vector3d screenBary = edges / edges.sum();
  const Eigen::Vector3d perspective(
      screenBary[0] / tri.depth[0], screenBary[1] / tri.depth[1], screenBary[2] / tri.depth[2]);
  return {
      .screenBary = screenBary,
      .bary = perspective / perspective.sum(),
      .depth = 1.0 / perspective.sum()};
}

// Thin triangles far from the image origin, with widths from 0.1 down to 1e-4
// pixels and strongly varying depth.  Depths are powers of two so that, with
// an identity-intrinsics pinhole camera, the window coordinates are exact.
std::vector<WindowTriangle> makeThinWindowTriangles(int count) {
  std::mt19937 rng(12345);
  const auto uniform = [&]() { return static_cast<double>(rng()) / 4294967296.0; };
  std::vector<WindowTriangle> result;
  for (int k = 0; k < count; ++k) {
    const double angle = twopi<double>() * uniform();
    const double length = 1.0 + 6.0 * uniform();
    const double width = std::pow(10.0, -1.0 - 3.0 * uniform()) * (k % 2 == 0 ? 1.0 : -1.0);
    const double apexOffset = -0.3 + 0.6 * uniform();
    const Eigen::Vector2d dir(std::cos(angle), std::sin(angle));
    const Eigen::Vector2d normal(-dir.y(), dir.x());
    // Place the base edge so that a pixel center lies within or just outside
    // the triangle:
    const Eigen::Vector2d pixel(
        std::round(280.0 + 40.0 * uniform()), std::round(560.0 + 80.0 * uniform()));
    const Eigen::Vector2d center = pixel - width * (-0.5 + 2.0 * uniform()) * normal;
    WindowTriangle tri;
    tri.window = {
        (center - 0.5 * length * dir).cast<float>(),
        (center + 0.5 * length * dir).cast<float>(),
        (center + apexOffset * length * dir + width * normal).cast<float>()};
    const std::array<float, 3> depths = {64.0f, 128.0f, 256.0f};
    tri.depth = {depths[k % 3], depths[(k + 1) % 3], depths[(k + 2) % 3]};
    result.push_back(tri);
  }
  return result;
}

// Renders a single triangle with per-vertex colors and normals equal to the
// basis vectors, so the RGB buffer holds the interpolated barycentrics.
void rasterizeBasisTriangle(
    std::span<const Eigen::Vector3f> vertices,
    const Eigen::Vector3i& face,
    const Camera& camera,
    Span2f zBuffer,
    Span3f rgbBuffer,
    Span3f normalBuffer,
    Span2i triangleIndexBuffer) {
  Eigen::VectorXf colors(9);
  colors << 1, 0, 0, 0, 1, 0, 0, 0, 1;
  const std::vector<Eigen::Vector3f> normals = {
      Eigen::Vector3f::UnitX(), Eigen::Vector3f::UnitY(), Eigen::Vector3f::UnitZ()};
  const std::vector<Eigen::Vector3i> faces = {face};
  rasterizeMesh(
      vertices,
      normals,
      faces,
      {},
      {},
      colors,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      PhongMaterial{},
      zBuffer,
      rgbBuffer,
      normalBuffer,
      {},
      triangleIndexBuffer,
      std::vector<Light>{createAmbientLight()},
      false);
}

} // namespace

TEST(SoftwareRasterizer, ThinTrianglesMatchExactInterpolation) {
  // With unit focal length and a zero principal point, window coordinates are
  // exactly x/z and y/z.
  const Camera camera(std::make_shared<PinholeIntrinsicsModel>(448, 768, 1.0f, 1.0f, 0.0f, 0.0f));
  auto zBuffer = makeRasterizerZBuffer(camera);
  auto rgbBuffer = makeRasterizerRGBBuffer(camera);
  auto normalBuffer = makeRasterizerRGBBuffer(camera);
  auto triangleIndexBuffer = makeRasterizerIndexBuffer(camera);

  size_t nCovered = 0;
  for (const auto& tri : makeThinWindowTriangles(1000)) {
    std::vector<Eigen::Vector3f> vertices;
    for (int i = 0; i < 3; ++i) {
      const float z = tri.depth[i];
      vertices.emplace_back(tri.window[i].x() * z, tri.window[i].y() * z, z);
    }
    rasterizeBasisTriangle(
        vertices,
        Eigen::Vector3i(0, 1, 2),
        camera,
        zBuffer.view(),
        rgbBuffer.view(),
        normalBuffer.view(),
        triangleIndexBuffer.view());

    Eigen::AlignedBox2f bounds;
    for (const auto& p : tri.window) {
      bounds.extend(p);
    }
    const Eigen::Vector2d e1 = (tri.window[1] - tri.window[0]).cast<double>();
    const Eigen::Vector2d e2 = (tri.window[2] - tri.window[0]).cast<double>();
    const double doubleArea = std::abs(e1.x() * e2.y() - e1.y() * e2.x());
    // FP32 evaluation of the edge functions over the scanned pixels can't
    // resolve barycentrics better than about eps * extent^2 / (2 * area),
    // independent of where the triangle lies in the image.  Coverage is
    // conservative by that error bound, and the scanned range includes SIMD
    // packet padding (at most 16 pixels):
    const auto tolerance = [&](double extent) {
      return std::max(
          4.0 * std::numeric_limits<float>::epsilon() * extent * extent / doubleArea, 1e-6);
    };
    const double baryTol = tolerance(bounds.sizes().maxCoeff() + 1.0);
    const double coverageTol = tolerance(bounds.sizes().maxCoeff() + 16.0);
    const auto [minDepth, maxDepth] = std::ranges::minmax_element(tri.depth);
    const double depthRange = *maxDepth - *minDepth;

    for (int y = std::floor(bounds.min().y()) - 2; y <= std::ceil(bounds.max().y()) + 2; ++y) {
      for (int x = std::floor(bounds.min().x()) - 2; x <= std::ceil(bounds.max().x()) + 2; ++x) {
        const auto ref = referenceInterpolation(tri, x, y);
        const double minScreenBary = ref.screenBary.minCoeff();
        if (triangleIndexBuffer(y, x) != 0) {
          EXPECT_LT(minScreenBary, 0) << "Missed interior pixel (" << x << ", " << y << ")";
          continue;
        }

        ++nCovered;
        EXPECT_GE(minScreenBary, -coverageTol)
            << "Covered exterior pixel (" << x << ", " << y << ")";
        for (int c = 0; c < 3; ++c) {
          EXPECT_TRUE(std::isfinite(normalBuffer(y, x, c)));
        }
        EXPECT_GE(zBuffer(y, x), *minDepth - coverageTol * depthRange);
        EXPECT_LE(zBuffer(y, x), *maxDepth + coverageTol * depthRange);
        if (minScreenBary >= 0) {
          for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(rgbBuffer(y, x, c), ref.bary[c], baryTol);
          }
          EXPECT_NEAR(zBuffer(y, x), ref.depth, baryTol * depthRange);
        }

        zBuffer(y, x) = FLT_MAX;
        triangleIndexBuffer(y, x) = -1;
      }
    }
  }
  // Roughly half of the triangles are constructed to cover a pixel center:
  EXPECT_GT(nCovered, 300);
}

TEST(SoftwareRasterizer, NearlyDegenerateTrianglesHaveExactCoverage) {
  // Triangles only a few ulps wide, along lines through pixel centers, so the
  // coverage of those pixel centers is decided by the last bits of the vertex
  // coordinates.  Triangles along horizontal lines are exactly degenerate and
  // must not cover anything.
  const Camera camera(std::make_shared<PinholeIntrinsicsModel>(448, 768, 1.0f, 1.0f, 0.0f, 0.0f));
  auto zBuffer = makeRasterizerZBuffer(camera);
  auto rgbBuffer = makeRasterizerRGBBuffer(camera);
  auto normalBuffer = makeRasterizerRGBBuffer(camera);
  auto triangleIndexBuffer = makeRasterizerIndexBuffer(camera);

  std::mt19937 rng(7);
  const auto uniform = [&]() { return static_cast<double>(rng()) / 4294967296.0; };
  size_t nInside = 0;
  for (int k = 0; k < 1000; ++k) {
    const double angle = (k % 4 == 0) ? 0.0
        : (k % 4 == 1)                ? 0.25 * pi<double>()
                                      : twopi<double>() * uniform();
    const double length = 1.0 + 30.0 * uniform();
    const Eigen::Vector2d dir(std::cos(angle), std::sin(angle));
    const Eigen::Vector2d center(
        std::round(280.0 + 40.0 * uniform()), std::round(560.0 + 80.0 * uniform()));
    WindowTriangle tri;
    tri.window = {
        (center - 0.5 * length * dir).cast<float>(),
        (center + 0.5 * length * dir).cast<float>(),
        (center + (uniform() - 0.5) * length * dir).cast<float>()};
    const int nudges = 1 + (k / 4) % 4;
    for (int s = 0; s < nudges; ++s) {
      tri.window[2].x() = std::nextafter(tri.window[2].x(), (k % 2 == 0) ? 1e9f : -1e9f);
    }
    tri.depth = {64.0f, 128.0f, 256.0f};

    std::vector<Eigen::Vector3f> vertices;
    for (int i = 0; i < 3; ++i) {
      const float z = tri.depth[i];
      vertices.emplace_back(tri.window[i].x() * z, tri.window[i].y() * z, z);
    }
    rasterizeBasisTriangle(
        vertices,
        Eigen::Vector3i(0, 1, 2),
        camera,
        zBuffer.view(),
        rgbBuffer.view(),
        normalBuffer.view(),
        triangleIndexBuffer.view());

    const Eigen::Vector2d e1 = (tri.window[1] - tri.window[0]).cast<double>();
    const Eigen::Vector2d e2 = (tri.window[2] - tri.window[0]).cast<double>();
    const bool degenerate = e1.x() * e2.y() - e1.y() * e2.x() == 0;
    Eigen::AlignedBox2f bounds;
    for (const auto& p : tri.window) {
      bounds.extend(p);
    }
    for (int y = std::floor(bounds.min().y()) - 2; y <= std::ceil(bounds.max().y()) + 2; ++y) {
      for (int x = std::floor(bounds.min().x()) - 2; x <= std::ceil(bounds.max().x()) + 2; ++x) {
        const bool covered = triangleIndexBuffer(y, x) == 0;
        if (degenerate) {
          EXPECT_FALSE(covered) << "Degenerate triangle covers (" << x << ", " << y << ")";
          continue;
        }
        const double minScreenBary = referenceInterpolation(tri, x, y).screenBary.minCoeff();
        if (minScreenBary > 0) {
          ++nInside;
          EXPECT_TRUE(covered) << "Missed interior pixel (" << x << ", " << y << ")";
        }
        if (!covered) {
          continue;
        }
#if defined(__FMA__) || defined(__AVX2__) || defined(__aarch64__)
        // With fused multiply-add, the edge values are accurate enough to
        // decide coverage and keep the depth in range.
        EXPECT_GE(minScreenBary, -1e-6) << "Covered exterior pixel (" << x << ", " << y << ")";
        EXPECT_GE(zBuffer(y, x), 64.0f);
        EXPECT_LE(zBuffer(y, x), 256.0f);
#endif
        for (int c = 0; c < 3; ++c) {
          EXPECT_TRUE(std::isfinite(normalBuffer(y, x, c)));
        }
        zBuffer(y, x) = FLT_MAX;
        triangleIndexBuffer(y, x) = -1;
      }
    }
  }
  EXPECT_GT(nInside, 300);
}

TEST(SoftwareRasterizer, NearDegenerateTrianglesProduceFiniteFragments) {
  // Thin triangles from a production failure where FP32 cancellation in the
  // interpolants produced zero barycentrics (and hence NaN normals) for
  // fragments that passed the coverage and depth tests.
  const std::vector<Eigen::Vector3f> vertices = {
      Eigen::Vector3f(6.124031066894531f, 24.24877166748047f, 162.6909637451172f),
      Eigen::Vector3f(6.06937837600708f, 24.291336059570312f, 162.6158905029297f),
      Eigen::Vector3f(5.991206169128418f, 24.390331268310547f, 162.7111053466797f)};
  std::vector<Eigen::Vector3f> perturbed = vertices;
  perturbed[0].y() = 24.248756408691406f;

  struct Case {
    float fx;
    std::span<const Eigen::Vector3f> vertices;
    Eigen::Vector3i face;
  };
  const std::vector<Case> cases = {
      {1289.2694091796875f, vertices, Eigen::Vector3i(0, 1, 2)},
      {1289.2694091796875f, perturbed, Eigen::Vector3i(0, 2, 1)},
      {1289.269287109375f, perturbed, Eigen::Vector3i(0, 2, 1)}};
  for (const auto& c : cases) {
    const Camera camera(
        std::make_shared<PinholeIntrinsicsModel>(448, 768, c.fx, 1244.3544921875f, 224.0f, 384.0f));
    auto zBuffer = makeRasterizerZBuffer(camera);
    auto rgbBuffer = makeRasterizerRGBBuffer(camera);
    auto normalBuffer = makeRasterizerRGBBuffer(camera);
    auto triangleIndexBuffer = makeRasterizerIndexBuffer(camera);
    rasterizeBasisTriangle(
        c.vertices,
        c.face,
        camera,
        zBuffer.view(),
        rgbBuffer.view(),
        normalBuffer.view(),
        triangleIndexBuffer.view());

    for (int y = 0; y < camera.imageHeight(); ++y) {
      for (int x = 0; x < camera.imageWidth(); ++x) {
        if (triangleIndexBuffer(y, x) != 0) {
          continue;
        }
        EXPECT_GE(zBuffer(y, x), 162.6158905029297f);
        EXPECT_LE(zBuffer(y, x), 162.7111053466797f);
        float baryTotal = 0;
        for (int k = 0; k < 3; ++k) {
          baryTotal += rgbBuffer(y, x, k);
          EXPECT_TRUE(std::isfinite(normalBuffer(y, x, k)));
        }
        EXPECT_NEAR(baryTotal, 1.0f, 1e-5f);
      }
    }
  }
}

TEST(SoftwareRasterizer, ClosedMeshHasNoCracks) {
  // Pixel centers that lie on an edge shared by two triangles must be covered
  // by at least one of them.
  const int width = 1920;
  const int height = 1080;
  const Camera camera(
      std::make_shared<PinholeIntrinsicsModel>(width, height, 1500.0f, 1500.0f, 960.0f, 540.0f));
  for (const int subdivisions : {3, 5, 7}) {
    Mesh mesh = makeSphere(subdivisions);
    for (auto& v : mesh.vertices) {
      v = 0.5f * v + Eigen::Vector3f(0.4f, 0.1f, 3.0f);
    }
    auto zBuffer = makeRasterizerZBuffer(camera);
    auto triangleIndexBuffer = makeRasterizerIndexBuffer(camera);
    rasterizeMesh(
        mesh,
        camera,
        Eigen::Matrix4f::Identity(),
        0.1f,
        PhongMaterial{},
        zBuffer.view(),
        {},
        {},
        {},
        triangleIndexBuffer.view());

    size_t nCracks = 0;
    for (int y = 1; y + 1 < height; ++y) {
      for (int x = 1; x + 1 < width; ++x) {
        if (triangleIndexBuffer(y, x) < 0 && triangleIndexBuffer(y - 1, x) >= 0 &&
            triangleIndexBuffer(y + 1, x) >= 0 && triangleIndexBuffer(y, x - 1) >= 0 &&
            triangleIndexBuffer(y, x + 1) >= 0) {
          ++nCracks;
        }
      }
    }
    EXPECT_EQ(nCracks, 0) << "subdivisions=" << subdivisions;
  }
}

TEST(SoftwareRasterizer, OneQuad) {
  const int width = 20;
  const int height = 10;

  // Create OpenCV intrinsics with no distortion
  momentum::OpenCVDistortionParametersT<float> distortionParams; // All zeros by default
  auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
      width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);

  Camera camera(intrinsics);

  Mesh mesh;
  mesh.vertices = {
      Eigen::Vector3f(-0.51f, -0.51f, 1.5f),
      Eigen::Vector3f(-0.51f, 0.51f, 1.5f),
      Eigen::Vector3f(0.51f, -0.51f, 1.5f),
      Eigen::Vector3f(0.51f, 0.51f, 1.5f)};

  mesh.normals = {
      Eigen::Vector3f::UnitZ(),
      Eigen::Vector3f::UnitZ(),
      Eigen::Vector3f::UnitZ(),
      Eigen::Vector3f::UnitZ()};

  // triangles need to be clockwise:
  //  1---3
  //  | \ |
  //  0---2

  mesh.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(1, 3, 2)};

  testRasterizerWithGeometry(camera, mesh);

  // Move the positions around a bit:
  mesh.vertices[0].z() = 1.4f;
  mesh.vertices[1].z() = 1.5f;
  mesh.vertices[2].z() = 1.6f;
  mesh.vertices[3].z() = 1.7f;

  testRasterizerWithGeometry(camera, mesh);
}

TEST(SoftwareRasterizer, EyeZIsZero) {
  const int width = 20;
  const int height = 10;

  // Create OpenCV intrinsics with no distortion
  momentum::OpenCVDistortionParametersT<float> distortionParams; // All zeros by default
  auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
      width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);

  Camera camera(intrinsics);

  Mesh mesh;
  mesh.vertices = {
      Eigen::Vector3f(-0.51f, -0.51f, 0.0f),
      Eigen::Vector3f(-0.51f, 0.51f, 1.5f),
      Eigen::Vector3f(0.51f, -0.51f, 1.5f),
      Eigen::Vector3f(0.51f, 0.51f, 0.0f)};

  mesh.normals = {
      Eigen::Vector3f::UnitZ(),
      Eigen::Vector3f::UnitZ(),
      Eigen::Vector3f::UnitZ(),
      Eigen::Vector3f::UnitZ()};

  // triangles need to be clockwise:
  //  1---3
  //  | \ |
  //  0---2

  mesh.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(1, 3, 2)};

  auto zBuffer_rasterizer = makeRasterizerZBuffer(camera);
  auto triangleIndexBuffer_rasterizer = makeRasterizerIndexBuffer(camera);

  rasterizeMesh(
      mesh,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      PhongMaterial{},
      zBuffer_rasterizer.view(),
      {},
      {},
      {},
      triangleIndexBuffer_rasterizer.view(),
      std::vector<Light>{},
      true);

  // Both triangles should not get rasterized due to having z==0
  // (and it shouldn't throw an error)
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      ASSERT_EQ(zBuffer_rasterizer(y, x), FLT_MAX);
      ASSERT_EQ(triangleIndexBuffer_rasterizer(y, x), -1);
    }
  }

  mesh.vertices[3] = Eigen::Vector3f(0.51f, 0.51f, 1.5f);

  rasterizeMesh(
      mesh,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      PhongMaterial{},
      zBuffer_rasterizer.view(),
      {},
      {},
      {},
      triangleIndexBuffer_rasterizer.view(),
      std::vector<Light>{},
      true);

  // One triangle should get rasterized:
  size_t count = 0;
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      if (zBuffer_rasterizer(y, x) < FLT_MAX) {
        count++;
      }
    }
  }

  ASSERT_GT(count, 1);
}

TEST(SoftwareRasterizer, Splats) {
  // Rasterize a splat and a circle mesh and make sure they match up:
  const int width = 50;
  const int height = 40;

  // Create OpenCV intrinsics with no distortion
  momentum::OpenCVDistortionParametersT<float> distortionParams; // All zeros by default
  auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
      width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);

  Camera camera(intrinsics);

  const Eigen::Vector3f splatOrigin = Eigen::Vector3f(0, 0, 1.5);
  const Eigen::Vector3f splatNormal = Eigen::Vector3f::UnitZ();
  const float splatRadius = 0.5f;

  std::vector<Eigen::Vector3f> vertices;
  std::vector<Eigen::Vector3f> normals;
  std::vector<Eigen::Vector3i> triangles;

  size_t nCircleSamples = 72;
  vertices.push_back(splatOrigin);
  normals.push_back(splatNormal);

  for (size_t i = 0; i < nCircleSamples; ++i) {
    float theta_i = momentum::twopi<float>() * float(i) / float(nCircleSamples);
    vertices.emplace_back(
        splatOrigin +
        Eigen::Vector3f(splatRadius * std::cos(theta_i), splatRadius * std::sin(theta_i), 0));
    normals.push_back(splatNormal);
    triangles.emplace_back(
        static_cast<int>(i + 1), 0, static_cast<int>((i + 1) % nCircleSamples + 1));
  }

  auto zBuffer_triangles = makeRasterizerZBuffer(camera);
  rasterizeMesh(
      vertices,
      normals,
      triangles,
      {},
      {},
      Eigen::VectorXf{},
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      PhongMaterial{},
      zBuffer_triangles.view(),
      {},
      {},
      {},
      {},
      std::vector<Light>{},
      true);
  visualizeZBuffer(zBuffer_triangles.view());

  auto zBuffer_splats = makeRasterizerZBuffer(camera);
  rasterizeSplats(
      std::vector<Eigen::Vector3f>{splatOrigin},
      std::vector<Eigen::Vector3f>{splatNormal},
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      PhongMaterial{},
      PhongMaterial{},
      splatRadius,
      zBuffer_splats.view(),
      {},
      std::vector<Light>{},
      0);
  visualizeZBuffer(zBuffer_triangles.view());

  int numDepthDifferences = 0;
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      if (std::abs(zBuffer_triangles(y, x) - zBuffer_splats(y, x)) > 1e-3f) {
        numDepthDifferences += 1;
      }
    }
  }

  ASSERT_LE(numDepthDifferences, 2);
}

// Renders a scene with and without an image offset and checks that the offset render is the
// original render translated by the offset.
void expectRenderShiftedByImageOffset(
    const Camera& camera,
    const std::function<void(Span2f, const Eigen::Vector2f&)>& render) {
  const Eigen::Vector2i offset(4, 3);

  auto zBuffer = makeRasterizerZBuffer(camera);
  render(zBuffer.view(), Eigen::Vector2f::Zero());

  auto zBufferShifted = makeRasterizerZBuffer(camera);
  render(zBufferShifted.view(), offset.cast<float>());

  int numCovered = 0;
  int numMismatched = 0;
  for (int y = 0; y < camera.imageHeight(); ++y) {
    for (int x = 0; x < camera.imageWidth(); ++x) {
      const int srcX = x - offset.x();
      const int srcY = y - offset.y();
      const float expected = (srcX >= 0 && srcY >= 0) ? zBuffer(srcY, srcX) : FLT_MAX;
      if (zBufferShifted(y, x) < FLT_MAX) {
        ++numCovered;
      }
      if (std::abs(zBufferShifted(y, x) - expected) > 1e-4f) {
        ++numMismatched;
      }
    }
  }

  EXPECT_GT(numCovered, 10);
  EXPECT_LE(numMismatched, 2);
}

TEST(SoftwareRasterizer, ImageOffsetShifts3dPrimitives) {
  const Camera camera = [] {
    const int width = 50;
    const int height = 40;
    momentum::OpenCVDistortionParametersT<float> distortionParams;
    return Camera(
        std::make_shared<OpenCVIntrinsicsModel>(
            width,
            height,
            width / 2.0f,
            height / 2.0f,
            width / 2.0f,
            height / 2.0f,
            distortionParams));
  }();

  // triangles need to be clockwise:
  //  1---3
  //  | \ |
  //  0---2
  const std::vector<Eigen::Vector3f> vertices = {
      Eigen::Vector3f(-0.4f, -0.4f, 1.4f),
      Eigen::Vector3f(-0.4f, 0.4f, 1.5f),
      Eigen::Vector3f(0.4f, -0.4f, 1.6f),
      Eigen::Vector3f(0.4f, 0.4f, 1.7f)};
  const std::vector<Eigen::Vector3f> normals(vertices.size(), Eigen::Vector3f::UnitZ());
  const std::vector<Eigen::Vector3i> triangles = {
      Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(1, 3, 2)};
  const std::vector<Eigen::Vector3f> lineEndpoints = {
      vertices[0], vertices[3], vertices[1], vertices[2]};
  const Eigen::Matrix4f modelMatrix = Eigen::Matrix4f::Identity();
  const float nearClip = 0.1f;
  const Eigen::Vector3f color = Eigen::Vector3f::Ones();

  expectRenderShiftedByImageOffset(camera, [&](Span2f zBuffer, const Eigen::Vector2f& offset) {
    rasterizeMesh(
        vertices,
        normals,
        triangles,
        {},
        {},
        Eigen::VectorXf{},
        camera,
        modelMatrix,
        nearClip,
        PhongMaterial{},
        zBuffer,
        {},
        {},
        {},
        {},
        std::vector<Light>{},
        true,
        0.0f,
        offset);
  });

  expectRenderShiftedByImageOffset(camera, [&](Span2f zBuffer, const Eigen::Vector2f& offset) {
    rasterizeWireframe(
        vertices,
        triangles,
        camera,
        modelMatrix,
        nearClip,
        color,
        2.0f,
        zBuffer,
        {},
        true,
        0.0f,
        offset);
  });

  expectRenderShiftedByImageOffset(camera, [&](Span2f zBuffer, const Eigen::Vector2f& offset) {
    rasterizeLines(
        lineEndpoints, camera, modelMatrix, nearClip, color, 2.0f, zBuffer, {}, 0.0f, offset);
  });

  expectRenderShiftedByImageOffset(camera, [&](Span2f zBuffer, const Eigen::Vector2f& offset) {
    rasterizeCircles(
        vertices,
        camera,
        modelMatrix,
        nearClip,
        color,
        color,
        1.0f,
        3.0f,
        zBuffer,
        {},
        0.0f,
        offset);
  });

  expectRenderShiftedByImageOffset(camera, [&](Span2f zBuffer, const Eigen::Vector2f& offset) {
    rasterizeSplats(
        std::vector<Eigen::Vector3f>{Eigen::Vector3f(0, 0, 1.5f)},
        std::vector<Eigen::Vector3f>{Eigen::Vector3f::UnitZ()},
        camera,
        modelMatrix,
        nearClip,
        PhongMaterial{},
        PhongMaterial{},
        0.3f,
        zBuffer,
        {},
        std::vector<Light>{},
        0.0f,
        offset);
  });
}

TEST(SoftwareRasterizer, AlphaMatte) {
  const std::vector<int> testWidths{1, 11, 32, 60};
  for (const auto width : testWidths) {
    const int height = 40;

    // Create OpenCV intrinsics with no distortion
    momentum::OpenCVDistortionParametersT<float> distortionParams; // All zeros by default
    auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
        width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);

    Camera camera(intrinsics);

    auto zBuffer = makeRasterizerZBuffer(camera);
    auto rgbBuffer = makeRasterizerRGBBuffer(camera);

    for (size_t iRow = height / 4; iRow < 3 * height / 4; ++iRow) {
      for (size_t jCol = width / 4; jCol < 3 * width / 4; ++jCol) {
        zBuffer(iRow, jCol) = 1.0f;
        rgbBuffer(iRow, jCol, 0) = 1.0f;
      }
    }

    Tensor<uint8_t, 3> targetImage({height, width, 3});

    alphaMatte(zBuffer.view(), rgbBuffer.view(), targetImage.view());
    for (size_t iRow = 0; iRow < height; ++iRow) {
      for (size_t jCol = 0; jCol < width; ++jCol) {
        bool set = (zBuffer(iRow, jCol) < FLT_MAX);
        if (set) {
          ASSERT_EQ(targetImage(iRow, jCol, 0), 255);
        } else {
          ASSERT_EQ(targetImage(iRow, jCol, 0), 0);
        }
      }
    }

    Tensor<uint8_t, 3> targetImage2({height, width, 3});
    alphaMatte(zBuffer.view(), rgbBuffer.view(), targetImage2.view());
    for (size_t iRow = 0; iRow < height; ++iRow) {
      for (size_t jCol = 0; jCol < width; ++jCol) {
        ASSERT_EQ(targetImage2(iRow, jCol, 0), targetImage(iRow, jCol, 0));
      }
    }
  }
}

namespace {

// View of a padded rasterizer buffer with the logical image width as its extent, as produced by
// pymomentum's create_z_buffer/create_rgb_buffer: the row stride stays padded.
template <typename T, size_t R>
Span<T, R> withLogicalWidth(Span<T, R> padded, index_t width) {
  std::array<index_t, R> extents{};
  std::array<index_t, R> strides{};
  for (size_t i = 0; i < R; ++i) {
    extents[i] = padded.extent(i);
    strides[i] = padded.stride(i);
  }
  extents[1] = width;
  using Extents = Kokkos::dextents<index_t, R>;
  return Span<T, R>(
      padded.data_handle(), Kokkos::layout_stride::mapping<Extents>(Extents(extents), strides));
}

} // namespace

TEST(SoftwareRasterizer, AlphaMatteLogicalWidthNotPacketMultiple) {
  // Widths that are not a multiple of the SIMD packet size.
  for (const int width : {11, 30, 100}) {
    const int height = 4;
    momentum::OpenCVDistortionParametersT<float> distortionParams;
    auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
        width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);
    const Camera camera(intrinsics);

    auto zBuffer = makeRasterizerZBuffer(camera);
    auto rgbBuffer = makeRasterizerRGBBuffer(camera);
    for (int iRow = 0; iRow < height; ++iRow) {
      zBuffer(iRow, width - 1) = 1.0f;
      rgbBuffer(iRow, width - 1, 1) = 1.0f;
    }

    Tensor<uint8_t, 3> targetImage({height, width, 3}, 0);
    for (int iter = 0; iter < 4; ++iter) {
      alphaMatte(
          withLogicalWidth<float, 2>(zBuffer.view(), width),
          withLogicalWidth<float, 3>(rgbBuffer.view(), width),
          targetImage.view());
    }
    for (int iRow = 0; iRow < height; ++iRow) {
      EXPECT_EQ(targetImage(iRow, width - 1, 1), 255) << "width=" << width;
      EXPECT_EQ(targetImage(iRow, 0, 1), 0) << "width=" << width;
    }
  }
}

TEST(SoftwareRasterizer, AlphaMatteGlobalAlphaScalesSourceColor) {
  const int width = 16;
  const int height = 8;
  momentum::OpenCVDistortionParametersT<float> distortionParams;
  auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
      width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);
  const Camera camera(intrinsics);

  // One fully covered white pixel at (2, 2); everything else is uncovered.
  auto zBuffer = makeRasterizerZBuffer(camera);
  auto rgbBuffer = makeRasterizerRGBBuffer(camera);
  zBuffer(2, 2) = 1.0f;
  for (int c = 0; c < 3; ++c) {
    rgbBuffer(2, 2, c) = 1.0f;
  }

  Tensor<uint8_t, 3> targetImage({height, width, 3}, 128);
  alphaMatte(zBuffer.view(), rgbBuffer.view(), targetImage.view(), 0.5f);

  // 0.5 * 255 + (1 - 0.5) * 128 for the covered pixel; uncovered pixels are unchanged.
  EXPECT_NEAR(targetImage(2, 2, 0), 191.5f, 1.0f);
  EXPECT_EQ(targetImage(0, 0, 0), 128);
}

/// Compute bounding box for a line in window space
/// @param camera The camera to use for projection
/// @param lineStart The line start point in eye space
/// @param lineEnd The line end point in eye space
/// @param thickness The line thickness in pixels
/// @return Bounding box in pixel coordinates, clamped to image bounds
Eigen::AlignedBox2i computeLineBoundingBox(
    const Camera& camera,
    const Eigen::Vector3f& lineStart,
    const Eigen::Vector3f& lineEnd,
    float thickness) {
  const auto height = camera.imageHeight();
  const auto width = camera.imageWidth();

  // Project line endpoints to window space
  auto [lineStartWindow, validStart] = camera.intrinsicsModel()->project(lineStart);
  auto [lineEndWindow, validEnd] = camera.intrinsicsModel()->project(lineEnd);

  if (!validStart || !validEnd) {
    // Return empty box if projection failed
    return {};
  }

  // Calculate bounding box with padding for thickness
  const float padding = std::ceil(thickness / 2.0f) + 1.0f; // Add 1 for safety margin

  const int minX = std::clamp(
      static_cast<int>(std::floor(std::min(lineStartWindow.x(), lineEndWindow.x()) - padding)),
      0,
      width - 1);
  const int maxX = std::clamp(
      static_cast<int>(std::ceil(std::max(lineStartWindow.x(), lineEndWindow.x()) + padding)),
      0,
      width - 1);
  const int minY = std::clamp(
      static_cast<int>(std::floor(std::min(lineStartWindow.y(), lineEndWindow.y()) - padding)),
      0,
      height - 1);
  const int maxY = std::clamp(
      static_cast<int>(std::ceil(std::max(lineStartWindow.y(), lineEndWindow.y()) + padding)),
      0,
      height - 1);

  return {Eigen::Vector2i(minX, minY), Eigen::Vector2i(maxX, maxY)};
}

/// Count modified pixels within and outside a bounding box
/// @param zBuffer The z-buffer to check for modified pixels
/// @param bbox The bounding box in pixel coordinates
/// @return Pair of (pixels inside box, pixels outside box)
std::pair<int, int> countModifiedPixelsInBox(Span2f zBuffer, const Eigen::AlignedBox2i& bbox) {
  const auto height = zBuffer.extent(0);
  const auto width = zBuffer.extent(1);

  int64_t pixelsInBox = 0;
  int64_t pixelsOutsideBox = 0;

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (zBuffer(y, x) < FLT_MAX) {
        if (bbox.contains(Eigen::Vector2i(x, y))) {
          pixelsInBox++;
        } else {
          pixelsOutsideBox++;
        }
      }
    }
  }

  return {pixelsInBox, pixelsOutsideBox};
}

TEST(SoftwareRasterizer, LinesWithPaddedBuffer) {
  // This test specifically checks that line rasterization works correctly with
  // buffers that have padding (stride > imageWidth). This is important because
  // SIMD alignment requirements often mean buffers are wider than the actual
  // image dimensions.
  const int width = 23; // Deliberately not a multiple of kSimdPacketSize (8)
  const int height = 30;

  momentum::OpenCVDistortionParametersT<float> distortionParams;
  auto intrinsics = std::make_shared<OpenCVIntrinsicsModel>(
      width, height, width / 2.0f, height / 2.0f, width / 2.0f, height / 2.0f, distortionParams);

  Camera camera(intrinsics);

  // makeRasterizerZBuffer creates a buffer with proper SIMD padding
  auto zBuffer = makeRasterizerZBuffer(camera);
  auto rgbBuffer = makeRasterizerRGBBuffer(camera);

  // Verify that the buffer is indeed padded
  ASSERT_GE(zBuffer.extent(1), width);
  ASSERT_EQ(zBuffer.extent(1), padImageWidthForRasterizer(width));

  // Create a diagonal line across the image
  std::vector<Eigen::Vector3f> linePositions = {
      Eigen::Vector3f(-0.5f, -0.5f, 2.0f), // Start point
      Eigen::Vector3f(0.5f, 0.5f, 2.0f) // End point
  };

  const Eigen::Vector3f lineColor(1.0f, 0.0f, 0.0f); // Red
  const float thickness = 2.0f;

  rasterizeLines(
      linePositions,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      lineColor,
      thickness,
      zBuffer.view(),
      rgbBuffer.view());

  // Calculate expected bounding box and verify all pixels are within it
  Eigen::AlignedBox2i bbox =
      computeLineBoundingBox(camera, linePositions[0], linePositions[1], thickness);
  ASSERT_FALSE(bbox.isEmpty());

  auto [pixelsDrawn, pixelsOutsideBox] = countModifiedPixelsInBox(zBuffer.view(), bbox);

  ASSERT_EQ(pixelsOutsideBox, 0) << "Found " << pixelsOutsideBox
                                 << " pixels drawn outside the expected line bounding box ["
                                 << bbox.min().x() << ", " << bbox.max().x() << "] x ["
                                 << bbox.min().y() << ", " << bbox.max().y() << "]";

  // Verify colors for all drawn pixels
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (zBuffer(y, x) < FLT_MAX) {
        // Verify the color is correct (red)
        ASSERT_NEAR(rgbBuffer(y, x, 0), 1.0f, 1e-5f);
        ASSERT_NEAR(rgbBuffer(y, x, 1), 0.0f, 1e-5f);
        ASSERT_NEAR(rgbBuffer(y, x, 2), 0.0f, 1e-5f);
      }
    }
  }

  // We should have drawn a reasonable number of pixels for a diagonal line
  ASSERT_GT(pixelsDrawn, 10);
  ASSERT_LT(pixelsDrawn, width * height / 2);

  // Test a horizontal line that spans the width
  auto zBuffer2 = makeRasterizerZBuffer(camera);
  auto rgbBuffer2 = makeRasterizerRGBBuffer(camera);

  std::vector<Eigen::Vector3f> horizontalLine = {
      Eigen::Vector3f(-1.2f, 0.0f, 2.0f), // Start point
      Eigen::Vector3f(1.2f, 0.0f, 2.0f) // End point
  };

  rasterizeLines(
      horizontalLine,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      lineColor,
      thickness,
      zBuffer2.view(),
      rgbBuffer2.view());

  // Calculate bounding box and verify all pixels are within it
  Eigen::AlignedBox2i horizBbox =
      computeLineBoundingBox(camera, horizontalLine[0], horizontalLine[1], thickness);
  ASSERT_FALSE(horizBbox.isEmpty());

  auto [horizontalPixels, horizPixelsOutside] =
      countModifiedPixelsInBox(zBuffer2.view(), horizBbox);

  ASSERT_EQ(horizPixelsOutside, 0)
      << "Found " << horizPixelsOutside
      << " pixels drawn outside the expected horizontal line bounding box";

  // Horizontal line should draw a substantial number of pixels
  ASSERT_GT(horizontalPixels, width / 2);

  // Test a vertical line that spans the height
  auto zBuffer3 = makeRasterizerZBuffer(camera);
  auto rgbBuffer3 = makeRasterizerRGBBuffer(camera);

  std::vector<Eigen::Vector3f> verticalLine = {
      Eigen::Vector3f(0.0f, -1.0f, 2.0f), // Start point
      Eigen::Vector3f(0.0f, 1.0f, 2.0f) // End point
  };

  rasterizeLines(
      verticalLine,
      camera,
      Eigen::Matrix4f::Identity(),
      0.1f,
      lineColor,
      thickness,
      zBuffer3.view(),
      rgbBuffer3.view());

  // Calculate bounding box and verify all pixels are within it
  Eigen::AlignedBox2i vertBbox =
      computeLineBoundingBox(camera, verticalLine[0], verticalLine[1], thickness);
  ASSERT_FALSE(vertBbox.isEmpty());

  auto [verticalPixels, vertPixelsOutside] = countModifiedPixelsInBox(zBuffer3.view(), vertBbox);

  ASSERT_EQ(vertPixelsOutside, 0)
      << "Found " << vertPixelsOutside
      << " pixels drawn outside the expected vertical line bounding box";

  // Vertical line should draw a substantial number of pixels
  ASSERT_GT(verticalPixels, height / 2);
}
