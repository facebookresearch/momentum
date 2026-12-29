/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/io/legacy_json/legacy_json_io.h"

#include "momentum/character/character.h"
#include "momentum/character/collision_geometry.h"
#include "momentum/character/linear_skinning.h"
#include "momentum/character/locator.h"
#include "momentum/character/skeleton.h"
#include "momentum/character/skeleton_state.h"
#include "momentum/character/skin_weights.h"
#include "momentum/math/mesh.h"
#include "momentum/test/character/character_helpers.h"
#include "momentum/test/character/character_helpers_gtest.h"
#include "momentum/test/io/io_helpers.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

using namespace momentum;

class LegacyJsonIOTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a simple test character
    testCharacter_ = createTestCharacter();
  }

  static Character createTestCharacter() {
    // Create a simple skeleton with 3 joints
    JointList joints;

    // Root joint
    Joint root;
    root.name = "root";
    root.parent = kInvalidIndex;
    root.preRotation = Eigen::Quaternionf::Identity();
    root.translationOffset = Eigen::Vector3f(0.0f, 0.0f, 0.0f);
    joints.push_back(root);

    // Child joint 1
    Joint child1;
    child1.name = "child1";
    child1.parent = 0;
    child1.preRotation = Eigen::Quaternionf::Identity();
    child1.translationOffset = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
    joints.push_back(child1);

    // Child joint 2
    Joint child2;
    child2.name = "child2";
    child2.parent = 1;
    child2.preRotation = Eigen::Quaternionf::Identity();
    child2.translationOffset = Eigen::Vector3f(0.0f, 1.0f, 0.0f);
    joints.push_back(child2);

    Skeleton skeleton(joints);

    // Create a simple mesh
    auto mesh = std::make_unique<Mesh>();
    mesh->vertices = {
        Eigen::Vector3f(0.0f, 0.0f, 0.0f),
        Eigen::Vector3f(1.0f, 0.0f, 0.0f),
        Eigen::Vector3f(0.0f, 1.0f, 0.0f)};
    mesh->faces = {Eigen::Vector3i(0, 1, 2)};
    mesh->normals = {
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f)};

    // Create skin weights
    auto skinWeights = std::make_unique<SkinWeights>();
    skinWeights->index = IndexMatrix::Zero(3, kMaxSkinJoints);
    skinWeights->weight = WeightMatrix::Zero(3, kMaxSkinJoints);

    // Simple skinning: each vertex influenced by one joint
    skinWeights->index(0, 0) = 0;
    skinWeights->weight(0, 0) = 1.0f;
    skinWeights->index(1, 0) = 1;
    skinWeights->weight(1, 0) = 1.0f;
    skinWeights->index(2, 0) = 2;
    skinWeights->weight(2, 0) = 1.0f;

    // Create locators
    LocatorList locators;
    Locator locator;
    locator.name = "test_locator";
    locator.parent = 0;
    locator.offset = Eigen::Vector3f(0.5f, 0.5f, 0.5f);
    locator.locked = Eigen::Vector3i::Zero();
    locator.weight = 1.0f;
    locator.limitOrigin = locator.offset;
    locator.limitWeight = Eigen::Vector3f::Zero();
    locators.push_back(locator);

    // Create collision geometry
    auto collision = std::make_unique<CollisionGeometry>();
    TaperedCapsule capsule;
    capsule.transformation = Eigen::Affine3f::Identity();
    capsule.radius = Eigen::Vector2f(0.1f, 0.05f);
    capsule.parent = 0;
    capsule.length = 1.0f;
    collision->push_back(capsule);
    CollisionEllipsoid ellipsoid;
    ellipsoid.transformation = Eigen::Affine3f::Identity();
    ellipsoid.transformation.translation = Eigen::Vector3f(0.2f, 0.3f, 0.4f);
    ellipsoid.radii = Eigen::Vector3f(0.3f, 0.2f, 0.1f);
    ellipsoid.parent = 1;
    collision->push_back(ellipsoid);
    CollisionBox box;
    box.transformation = Eigen::Affine3f::Identity();
    box.transformation.translation = Eigen::Vector3f(0.4f, 0.3f, 0.2f);
    box.halfExtents = Eigen::Vector3f(0.5f, 0.4f, 0.3f);
    box.parent = 2;
    collision->push_back(box);

    // Create parameter transform
    ParameterTransform parameterTransform =
        ParameterTransform::empty(skeleton.joints.size() * kParametersPerJoint);

    return {
        skeleton,
        parameterTransform,
        ParameterLimits(),
        locators,
        mesh.get(),
        skinWeights.get(),
        collision.get()};
  }

  Character testCharacter_;
};

TEST_F(LegacyJsonIOTest, RoundTripConversion) {
  // Convert character to legacy JSON
  nlohmann::json legacyJson = characterToLegacyJson(testCharacter_);

  // Verify the JSON structure
  EXPECT_TRUE(legacyJson.contains("Skeleton"));
  EXPECT_TRUE(legacyJson.contains("SkinnedModel"));
  EXPECT_TRUE(legacyJson.contains("Collision"));
  EXPECT_TRUE(legacyJson.contains("Locators"));

  // Convert back to character
  Character roundTripCharacter = loadCharacterFromLegacyJsonString(legacyJson.dump());

  // Verify skeleton structure
  EXPECT_EQ(roundTripCharacter.skeleton.joints.size(), testCharacter_.skeleton.joints.size());

  for (size_t i = 0; i < testCharacter_.skeleton.joints.size(); ++i) {
    const auto& originalJoint = testCharacter_.skeleton.joints[i];
    const auto& roundTripJoint = roundTripCharacter.skeleton.joints[i];

    EXPECT_EQ(originalJoint.name, roundTripJoint.name);
    EXPECT_EQ(originalJoint.parent, roundTripJoint.parent);
    EXPECT_TRUE(originalJoint.preRotation.isApprox(roundTripJoint.preRotation, 1e-5f));
    EXPECT_TRUE(originalJoint.translationOffset.isApprox(roundTripJoint.translationOffset, 1e-5f));
  }

  // Verify mesh data
  ASSERT_NE(roundTripCharacter.mesh, nullptr);
  EXPECT_EQ(roundTripCharacter.mesh->vertices.size(), testCharacter_.mesh->vertices.size());
  EXPECT_EQ(roundTripCharacter.mesh->faces.size(), testCharacter_.mesh->faces.size());

  // Verify locators
  EXPECT_EQ(roundTripCharacter.locators.size(), testCharacter_.locators.size());
  if (!roundTripCharacter.locators.empty()) {
    const auto& originalLocator = testCharacter_.locators[0];
    const auto& roundTripLocator = roundTripCharacter.locators[0];

    EXPECT_EQ(originalLocator.name, roundTripLocator.name);
    EXPECT_EQ(originalLocator.parent, roundTripLocator.parent);
    EXPECT_TRUE(originalLocator.offset.isApprox(roundTripLocator.offset, 1e-5f));
  }

  // Verify collision geometry
  ASSERT_NE(roundTripCharacter.collision, nullptr);
  compareCollisionGeometry(testCharacter_.collision, roundTripCharacter.collision);
}

TEST_F(LegacyJsonIOTest, SkeletonOnlyConversion) {
  // Create a character with only skeleton data
  Character skeletonOnlyCharacter(
      testCharacter_.skeleton,
      testCharacter_.parameterTransform,
      testCharacter_.parameterLimits,
      LocatorList(),
      nullptr,
      nullptr,
      nullptr);

  // Convert to legacy JSON
  nlohmann::json legacyJson = characterToLegacyJson(skeletonOnlyCharacter);

  // Should only contain skeleton
  EXPECT_TRUE(legacyJson.contains("Skeleton"));
  EXPECT_FALSE(legacyJson.contains("SkinnedModel"));
  EXPECT_FALSE(legacyJson.contains("Collision"));
  EXPECT_FALSE(legacyJson.contains("Locators"));

  // Convert back
  Character roundTripCharacter = loadCharacterFromLegacyJsonString(legacyJson.dump());

  // Verify skeleton is preserved
  EXPECT_EQ(
      roundTripCharacter.skeleton.joints.size(), skeletonOnlyCharacter.skeleton.joints.size());
  EXPECT_EQ(roundTripCharacter.mesh, nullptr);
  EXPECT_EQ(roundTripCharacter.skinWeights, nullptr);
  EXPECT_EQ(roundTripCharacter.collision, nullptr);
  EXPECT_TRUE(roundTripCharacter.locators.empty());
}

TEST_F(LegacyJsonIOTest, InvalidJsonHandling) {
  // Test with invalid JSON
  EXPECT_THROW((void)loadCharacterFromLegacyJsonString("invalid json"), std::exception);

  // Test with JSON missing required fields
  nlohmann::json invalidJson;
  invalidJson["not_skeleton"] = "invalid";
  EXPECT_THROW((void)loadCharacterFromLegacyJsonString(invalidJson.dump()), std::runtime_error);
}

TEST_F(LegacyJsonIOTest, JsonObjectConversion) {
  const Character fromString =
      loadCharacterFromLegacyJsonString(characterToLegacyJsonString(testCharacter_));
  const Character fromObject = characterFromLegacyJson(characterToLegacyJson(testCharacter_));

  ASSERT_EQ(fromObject.skeleton.joints.size(), testCharacter_.skeleton.joints.size());
  for (size_t i = 0; i < testCharacter_.skeleton.joints.size(); ++i) {
    EXPECT_EQ(fromObject.skeleton.joints[i].name, testCharacter_.skeleton.joints[i].name);
  }
  ASSERT_NE(fromObject.mesh, nullptr);
  EXPECT_EQ(fromObject.mesh->vertices, fromString.mesh->vertices);
  EXPECT_EQ(fromObject.mesh->faces, fromString.mesh->faces);
  EXPECT_EQ(fromObject.skinWeights->weight, fromString.skinWeights->weight);
  EXPECT_EQ(fromObject.locators.size(), testCharacter_.locators.size());
}

TEST_F(LegacyJsonIOTest, StringConversion) {
  // Convert to string
  std::string jsonString = characterToLegacyJsonString(testCharacter_);

  // Verify it's valid JSON
  nlohmann::json parsedJson;
  EXPECT_NO_THROW(parsedJson = nlohmann::json::parse(jsonString));

  // Convert back from string
  Character roundTripCharacter = loadCharacterFromLegacyJsonString(jsonString);

  // Verify structure is preserved
  EXPECT_EQ(roundTripCharacter.skeleton.joints.size(), testCharacter_.skeleton.joints.size());
}

TEST_F(LegacyJsonIOTest, BufferOperations) {
  // Convert to string first
  std::string jsonString = characterToLegacyJsonString(testCharacter_);

  // Create buffer
  std::vector<std::byte> buffer(jsonString.size());
  std::memcpy(buffer.data(), jsonString.data(), jsonString.size());

  // Load from buffer
  Character loadedCharacter = loadCharacterFromLegacyJsonBuffer(std::span<const std::byte>(buffer));

  // Verify loaded character
  EXPECT_EQ(loadedCharacter.skeleton.joints.size(), testCharacter_.skeleton.joints.size());
}

TEST_F(LegacyJsonIOTest, LegacyLocatorFormat) {
  // Test legacy locator format with separate X, Y, Z fields
  nlohmann::json legacyJson;
  legacyJson["skeleton"]["Bones"] = nlohmann::json::array();

  // Add a simple bone
  nlohmann::json bone;
  bone["Name"] = "root";
  bone["Parent"] = SIZE_MAX;
  bone["PreRotation"] = nlohmann::json::array({0.0, 0.0, 0.0, 1.0}); // x, y, z, w
  bone["TranslationOffset"] = nlohmann::json::array({0.0, 0.0, 0.0});
  bone["RestState"] = nlohmann::json{
      {"Rot", nlohmann::json::array({0.0, 0.0, 0.0})},
      {"Trans", nlohmann::json::array({0.0, 0.0, 0.0})},
      {"Scale", 0.0}};
  bone["JointType"] = "Root";
  bone["RotationOrder"] = "XYZ";
  legacyJson["skeleton"]["Bones"].push_back(bone);

  // Add legacy format locator
  legacyJson["locators"] = nlohmann::json::array();
  nlohmann::json locator;
  locator["name"] = "legacy_locator";
  locator["parent"] = 0;
  locator["offsetX"] = 1.0f;
  locator["offsetY"] = 2.0f;
  locator["offsetZ"] = 3.0f;
  legacyJson["locators"].push_back(locator);

  // Load character
  Character character = loadCharacterFromLegacyJsonString(legacyJson.dump());

  // Verify locator was loaded correctly
  EXPECT_EQ(character.locators.size(), 1);
  const auto& loadedLocator = character.locators[0];
  EXPECT_EQ(loadedLocator.name, "legacy_locator");
  EXPECT_EQ(loadedLocator.parent, 0);
  EXPECT_FLOAT_EQ(loadedLocator.offset.x(), 1.0f);
  EXPECT_FLOAT_EQ(loadedLocator.offset.y(), 2.0f);
  EXPECT_FLOAT_EQ(loadedLocator.offset.z(), 3.0f);
}

namespace {

nlohmann::json toJsonArray(const Eigen::Vector3f& v) {
  return nlohmann::json::array({v.x(), v.y(), v.z()});
}

} // namespace

TEST(LegacyJsonImportTest, ReadsLocatorsStoredAsBones) {
  const Character character = momentum::createTestCharacter(5);
  ASSERT_FALSE(character.locators.empty());

  nlohmann::json json = characterToLegacyJson(character);
  json["Locators"] = nlohmann::json::array();
  for (const auto& locator : character.locators) {
    json["Locators"].push_back(
        {{"Name", locator.name},
         {"Parent", locator.parent},
         {"PreRotation", nlohmann::json::array({0.0, 0.0, 0.0, 1.0})},
         {"TranslationOffset", toJsonArray(locator.offset)},
         {"JointType", "Locator"}});
  }

  const Character loaded = loadCharacterFromLegacyJsonString(json.dump());
  ASSERT_EQ(loaded.locators.size(), character.locators.size());
  for (size_t i = 0; i < character.locators.size(); ++i) {
    EXPECT_EQ(loaded.locators[i].name, character.locators[i].name);
    EXPECT_EQ(loaded.locators[i].parent, character.locators[i].parent);
    EXPECT_TRUE(loaded.locators[i].offset.isApprox(character.locators[i].offset));
  }
}

TEST(LegacyJsonImportTest, MovesMeshBoundAtRestPoseToZeroPose) {
  const Character character = momentum::createTestCharacter(5);
  JointParameters restPose =
      JointParameters::Zero(character.skeleton.joints.size() * kParametersPerJoint);
  restPose.v[3] = 0.3f; // joint 0 rx
  restPose.v[kParametersPerJoint + 4] = -0.5f; // joint 1 ry
  restPose.v[2 * kParametersPerJoint + 0] = 1.5f; // joint 2 tx
  restPose.v[3 * kParametersPerJoint + 6] = 0.2f; // joint 3 scale

  // Bind each vertex to one joint, so that skinning it to the rest pose and back is exact.
  SkinWeights rigidSkin = *character.skinWeights;
  rigidSkin.index.rightCols(kMaxSkinJoints - 1).setZero();
  rigidSkin.weight.setZero();
  rigidSkin.weight.col(0).setOnes();

  // Store the mesh as it is skinned at the rest pose, and the rest pose on the bones.
  const std::vector<Eigen::Vector3f> restVertices = applySSD(
      character.inverseBindPose,
      rigidSkin,
      character.mesh->vertices,
      SkeletonState(restPose, character.skeleton));
  nlohmann::json json = characterToLegacyJson(character);
  auto& model = json["SkinnedModel"];
  model["SkinningWeights"] = nlohmann::json::array();
  model["SkinningOffsets"] = nlohmann::json::array({0});
  for (size_t i = 0; i < restVertices.size(); ++i) {
    model["RestPositions"][i] = toJsonArray(restVertices[i]);
    model["SkinningWeights"].push_back(nlohmann::json::array({rigidSkin.index(i, 0), 1.0}));
    model["SkinningOffsets"].push_back(i + 1);
  }
  auto& bones = json["Skeleton"]["Bones"];
  for (size_t i = 0; i < bones.size(); ++i) {
    const auto params = restPose.v.segment(i * kParametersPerJoint, kParametersPerJoint);
    bones[i]["RestState"] = {
        {"Trans", toJsonArray(params.head<3>())},
        {"Rot", toJsonArray(params.segment<3>(3))},
        {"Scale", params[6]}};
  }

  const Character loaded = loadCharacterFromLegacyJsonString(json.dump());
  ASSERT_EQ(loaded.mesh->vertices.size(), character.mesh->vertices.size());
  for (size_t i = 0; i < character.mesh->vertices.size(); ++i) {
    EXPECT_LE((loaded.mesh->vertices[i] - character.mesh->vertices[i]).norm(), 1e-4f) << i;
  }

  // Euler angles in another rotation order are not supported.
  bones[0]["RotationOrder"] = "ZYX";
  EXPECT_THROW((void)loadCharacterFromLegacyJsonString(json.dump()), std::runtime_error);
}

TEST(LegacyJsonImportTest, KeepsStrongestSkinWeightsAndUnitNormals) {
  const Character character = momentum::createTestCharacter(10);
  nlohmann::json json = characterToLegacyJson(character);
  auto& model = json["SkinnedModel"];

  // Vertex 0 gets ten influences, joint j with weight (j + 1) / 55, and vertex 1 ten influences
  // of weight 0; the others keep theirs.
  const auto oldWeights = model["SkinningWeights"];
  const auto oldOffsets = model["SkinningOffsets"];
  nlohmann::json weights = nlohmann::json::array();
  nlohmann::json offsets = nlohmann::json::array({0});
  for (uint32_t j = 0; j < 10; ++j) {
    weights.push_back(nlohmann::json::array({j, (j + 1) / 55.0f}));
  }
  offsets.push_back(weights.size());
  for (uint32_t j = 0; j < 10; ++j) {
    weights.push_back(nlohmann::json::array({j, 0.0f}));
  }
  offsets.push_back(weights.size());
  for (size_t v = 2; v + 1 < oldOffsets.size(); ++v) {
    for (size_t k = oldOffsets[v].get<size_t>(); k < oldOffsets[v + 1].get<size_t>(); ++k) {
      weights.push_back(oldWeights[k]);
    }
    offsets.push_back(weights.size());
  }
  model["SkinningWeights"] = weights;
  model["SkinningOffsets"] = offsets;

  model["RestVertexNormals"] = nlohmann::json::array();
  for (size_t v = 0; v < character.mesh->vertices.size(); ++v) {
    model["RestVertexNormals"].push_back(nlohmann::json::array({0.0, 0.0, 2.0}));
  }

  const Character loaded = loadCharacterFromLegacyJsonString(json.dump());

  // The eight strongest, joints 2 to 9, renormalized by their sum 52 / 55.
  std::map<uint32_t, float> expected;
  for (uint32_t j = 2; j < 10; ++j) {
    expected[j] = (j + 1) / 52.0f;
  }
  std::map<uint32_t, float> actual;
  for (int k = 0; k < kMaxSkinJoints; ++k) {
    actual[loaded.skinWeights->index(0, k)] = loaded.skinWeights->weight(0, k);
  }
  ASSERT_EQ(actual.size(), expected.size());
  for (const auto& [joint, weight] : expected) {
    EXPECT_NEAR(actual[joint], weight, 1e-6f) << joint;
  }
  EXPECT_TRUE(loaded.skinWeights->weight.row(1).isZero(0.0f));
  EXPECT_EQ(loaded.skinWeights->weight.row(2), character.skinWeights->weight.row(2));

  for (const auto& normal : loaded.mesh->normals) {
    EXPECT_EQ(normal, Eigen::Vector3f(0.0f, 0.0f, 1.0f));
  }
}
