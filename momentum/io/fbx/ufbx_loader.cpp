/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "momentum/io/fbx/ufbx_loader.h"

#include "momentum/character/blend_shape.h"
#include "momentum/character/character.h"
#include "momentum/character/collision_geometry_state.h"
#include "momentum/character/skeleton_state.h"
#include "momentum/character/skin_weights.h"
#include "momentum/character/types.h"
#include "momentum/common/exception.h"
#include "momentum/common/filesystem.h"
#include "momentum/common/log.h"
#include "momentum/io/common/json_utils.h"
#include "momentum/io/common/stable_sort_order.h"
#include "momentum/io/fbx/marker_property_names.h"
#include "momentum/io/fbx/polygon_data.h"
#include "momentum/io/skeleton/locator_io.h"
#include "momentum/io/skeleton/parameter_limits_io.h"
#include "momentum/io/skeleton/parameter_transform_io.h"
#include "momentum/io/skeleton/parameters_io.h"
#include "momentum/math/constants.h"
#include "momentum/math/mesh.h"
#include "momentum/math/utility.h"

#include <ufbx.h>
#include <gsl/span_ext>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>

namespace momentum {

namespace {

// FBX measures time in ticks of 1/46186158000 s.
constexpr int64_t kFbxTicksPerSecond = 46186158000;

double fbxTimeToSeconds(int64_t ticks) {
  return double(ticks) / kFbxTicksPerSecond;
}

int64_t secondsToFbxTime(double seconds) {
  return int64_t(seconds * kFbxTicksPerSecond);
}

std::string_view toView(const ufbx_string& s) {
  return {s.data, s.length};
}

Eigen::Vector3d toEigen(const ufbx_vec3& v) {
  return {v.x, v.y, v.z};
}

Eigen::Affine3d toEigen(const ufbx_matrix& mat) {
  Eigen::Affine3d result = Eigen::Affine3d::Identity();
  for (int c = 0; c < 4; ++c) {
    result.matrix().block<3, 1>(0, c) = toEigen(mat.cols[c]);
  }
  return result;
}

// A child element of an element of the file, or nullptr. ufbx keeps the elements of the file
// (retain_dom), so the loader reads raw data from them where it does not use ufbx's own.
const ufbx_dom_node* findChild(const ufbx_dom_node* element, const char* id) {
  return element == nullptr ? nullptr : ufbx_dom_find(element, id);
}

// The first property of an element, or nullptr.
const ufbx_dom_value* firstProperty(const ufbx_dom_node* element) {
  return element == nullptr || element->values.count == 0 ? nullptr : &element->values.data[0];
}

const char* propertyTypeStr(ufbx_dom_value_type type) {
  if (type == UFBX_DOM_VALUE_NUMBER) {
    return "NUMBER";
  }
  if (type == UFBX_DOM_VALUE_STRING) {
    return "STRING";
  }
  if (type == UFBX_DOM_VALUE_ARRAY_I32) {
    return "ARRAY_INT";
  }
  if (type == UFBX_DOM_VALUE_ARRAY_I64) {
    return "ARRAY_LONG";
  }
  if (type == UFBX_DOM_VALUE_ARRAY_F32) {
    return "ARRAY_FLOAT";
  }
  if (type == UFBX_DOM_VALUE_ARRAY_F64) {
    return "ARRAY_DOUBLE";
  }
  return "Unknown";
}

std::vector<int> extractPropertyArray(const ufbx_dom_node* element, const char* what) {
  const ufbx_dom_value* prop = firstProperty(element);
  MT_THROW_IF(prop == nullptr, "For element {} found no property.", what);
  MT_THROW_IF(
      prop->type != UFBX_DOM_VALUE_ARRAY_I32,
      "For property {}, expected ARRAY_INT but got {}.",
      what,
      propertyTypeStr(prop->type));
  const ufbx_int32_list values = ufbx_dom_as_int32_list(element);
  return {values.begin(), values.end()};
}

std::vector<double> extractPropertyFloatArray(const ufbx_dom_node* element, const char* what) {
  const ufbx_dom_value* prop = firstProperty(element);
  MT_THROW_IF(prop == nullptr, "For element {}, found no property.", what);
  if (prop->type == UFBX_DOM_VALUE_ARRAY_F64) {
    const ufbx_double_list values = ufbx_dom_as_double_list(element);
    return {values.begin(), values.end()};
  } else if (prop->type == UFBX_DOM_VALUE_ARRAY_F32) {
    const ufbx_float_list values = ufbx_dom_as_float_list(element);
    return {values.begin(), values.end()};
  } else {
    MT_THROW(
        "For property {}, expected float array but got {}.", what, propertyTypeStr(prop->type));
  }
}

template <typename VecArray>
VecArray extractPropertyVecArray(const ufbx_dom_node* element, const char* what) {
  using VecType = typename VecArray::value_type;
  using Scalar = typename VecType::Scalar;

  const std::vector<double> vals = extractPropertyFloatArray(element, what);
  const auto nScalar = vals.size();
  const auto vecLength = static_cast<size_t>(VecType::RowsAtCompileTime);
  const auto nVec = nScalar / vecLength;
  MT_THROW_IF(
      nVec * vecLength != nScalar,
      "For {}; expected to be divisible by {} but got {} as count",
      what,
      vecLength,
      nScalar);

  VecArray result;
  result.reserve(nVec);
  for (size_t iVec = 0; iVec < nVec; ++iVec) {
    VecType v;
    for (Eigen::Index k = 0; k < VecType::RowsAtCompileTime; ++k) {
      v[k] = static_cast<Scalar>(vals[iVec * vecLength + k]);
    }
    result.push_back(v);
  }
  return result;
}

// The rotation orders of FBX nodes, numbered as in the file.// The rotation orders of FBX nodes,
// numbered as in the file.
enum class RotationOrder : int64_t {
  EulerXyz,
  EulerXzy,
  EulerYzx,
  EulerYxz,
  EulerZxy,
  EulerZyx,
  SphericXyz,
};

Eigen::Vector3i getRotationOrder(RotationOrder order) {
  switch (order) {
    case RotationOrder::EulerXyz:
    case RotationOrder::SphericXyz:
      break;
    case RotationOrder::EulerXzy:
      return {0, 2, 1};
    case RotationOrder::EulerYzx:
      return {1, 2, 0};
    case RotationOrder::EulerYxz:
      return {1, 0, 2};
    case RotationOrder::EulerZxy:
      return {2, 0, 1};
    case RotationOrder::EulerZyx:
      return {2, 1, 0};
  }
  return {0, 1, 2};
}

const char* rotationOrderStr(RotationOrder order) {
  switch (order) {
    case RotationOrder::EulerXyz:
      return "EULER_XYZ";
    case RotationOrder::EulerXzy:
      return "EULER_XZY";
    case RotationOrder::EulerYzx:
      return "EULER_YZX";
    case RotationOrder::EulerYxz:
      return "EULER_YXZ";
    case RotationOrder::EulerZxy:
      return "EULER_ZXY";
    case RotationOrder::EulerZyx:
      return "EULER_ZYX";
    case RotationOrder::SphericXyz:
      return "SPHERIC_XYZ";
  }
  return "Unknown";
}

// The kinds of FBX model nodes, by the class of the model in the file: "LimbNode" and "Root" are
// limb nodes, "Mesh" meshes, and every other class null nodes. ufbx keeps the class only in the
// file's DOM; it types nodes by their attribute instead.
enum class NodeType { Null, Limb, Mesh };

NodeType nodeType(const ufbx_node& node) {
  if (const ufbx_dom_node* model = node.element.dom_node; model != nullptr) {
    // The values of a model: id, "name\x00\x01Model", "Class" (FBX 6: "Model::name", "Class").
    const ufbx_dom_value_list& values = model->values;
    const ufbx_dom_value* modelClass =
        values.count > 2 ? &values.data[2] : (values.count > 1 ? &values.data[1] : nullptr);
    if (modelClass != nullptr && modelClass->type == UFBX_DOM_VALUE_STRING) {
      const std::string_view name(
          static_cast<const char*>(modelClass->value_blob.data), modelClass->value_blob.size);
      if (name == "Mesh") {
        return NodeType::Mesh;
      }
      if (name == "LimbNode" || name == "Root") {
        return NodeType::Limb;
      }
      return NodeType::Null;
    }
  }
  // The root node that ufbx adds has no model in the file.
  return NodeType::Null;
}

// A property of the element itself, not of its property template, or nullptr.
const ufbx_prop* findOwnProperty(const ufbx_props& props, std::string_view name) {
  for (const ufbx_prop& prop : props.props) {
    if ((prop.flags & UFBX_PROP_FLAG_SYNTHETIC) == 0 && toView(prop.name) == name) {
      return &prop;
    }
  }
  return nullptr;
}

Eigen::Vector3d
vec3Property(const ufbx_node& node, std::string_view name, const Eigen::Vector3d& fallback) {
  const ufbx_prop* prop = findOwnProperty(node.props, name);
  return prop == nullptr ? fallback : toEigen(prop->value_vec3);
}

Eigen::Vector3d localTranslation(const ufbx_node& node) {
  return vec3Property(node, "Lcl Translation", Eigen::Vector3d::Zero());
}

Eigen::Vector3d localRotation(const ufbx_node& node) {
  return vec3Property(node, "Lcl Rotation", Eigen::Vector3d::Zero());
}

Eigen::Vector3d localScaling(const ufbx_node& node) {
  return vec3Property(node, "Lcl Scaling", Eigen::Vector3d::Ones());
}

Eigen::Vector3d preRotation(const ufbx_node& node) {
  return vec3Property(node, "PreRotation", Eigen::Vector3d::Zero());
}

Eigen::Vector3d postRotation(const ufbx_node& node) {
  return vec3Property(node, "PostRotation", Eigen::Vector3d::Zero());
}

RotationOrder rotationOrder(const ufbx_node& node) {
  const ufbx_prop* prop = findOwnProperty(node.props, "RotationOrder");
  return prop == nullptr ? RotationOrder::EulerXyz : static_cast<RotationOrder>(prop->value_int);
}

// The product of two transforms, with each element summed over k in order, so that the same
// transform always gives the same bits.
Eigen::Matrix4d multiply(const Eigen::Matrix4d& lhs, const Eigen::Matrix4d& rhs) {
  Eigen::Matrix4d result;
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 4; ++i) {
      double sum = 0;
      for (int k = 0; k < 4; ++k) {
        sum += lhs(i, k) * rhs(k, j);
      }
      result(i, j) = sum;
    }
  }
  return result;
}

Eigen::Matrix4d translation(const Eigen::Vector3d& t) {
  Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
  result.block<3, 1>(0, 3) = t;
  return result;
}

// The rotation matrix of FBX Euler angles in degrees.
Eigen::Matrix4d fbxRotationMatrix(const Eigen::Vector3d& euler, RotationOrder order) {
  const auto rotation = [](double degrees, int axis) {
    const double angle = degrees * toRad<double>();
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
    const int i = (axis + 1) % 3;
    const int j = (axis + 2) % 3;
    m(i, i) = c;
    m(j, j) = c;
    m(i, j) = -s;
    m(j, i) = s;
    return m;
  };
  const Eigen::Matrix4d rx = rotation(euler.x(), 0);
  const Eigen::Matrix4d ry = rotation(euler.y(), 1);
  const Eigen::Matrix4d rz = rotation(euler.z(), 2);
  switch (order) {
    case RotationOrder::EulerXyz:
      break;
    case RotationOrder::EulerXzy:
      return multiply(multiply(ry, rz), rx);
    case RotationOrder::EulerYxz:
      return multiply(multiply(rz, rx), ry);
    case RotationOrder::EulerYzx:
      return multiply(multiply(rx, rz), ry);
    case RotationOrder::EulerZxy:
      return multiply(multiply(ry, rx), rz);
    case RotationOrder::EulerZyx:
    case RotationOrder::SphericXyz:
      return multiply(multiply(rx, ry), rz);
  }
  return multiply(multiply(rz, ry), rx);
}

// The local transform of the node from its properties: the FBX transform formula with the pivots,
// offsets and pre- and post-rotation, without RotationActive or InheritType.
Eigen::Matrix4d localTransformMatrix(const ufbx_node& node) {
  const Eigen::Vector3d rotationPivot =
      vec3Property(node, "RotationPivot", Eigen::Vector3d::Zero());
  const Eigen::Vector3d scalingPivot = vec3Property(node, "ScalingPivot", Eigen::Vector3d::Zero());
  Eigen::Matrix4d scaling = Eigen::Matrix4d::Identity();
  scaling.diagonal().head<3>() = localScaling(node);
  // http://help.autodesk.com/view/FBX/2017/ENU/?guid=__files_GUID_10CDD63C_79C1_4F2D_BB28_AD2BE65A02ED_htm
  const std::array<Eigen::Matrix4d, 11> factors = {
      translation(localTranslation(node)),
      translation(vec3Property(node, "RotationOffset", Eigen::Vector3d::Zero())),
      translation(rotationPivot),
      fbxRotationMatrix(preRotation(node), RotationOrder::EulerXyz),
      fbxRotationMatrix(localRotation(node), rotationOrder(node)),
      fbxRotationMatrix(-postRotation(node), RotationOrder::EulerZyx),
      translation(-rotationPivot),
      translation(vec3Property(node, "ScalingOffset", Eigen::Vector3d::Zero())),
      translation(scalingPivot),
      scaling,
      translation(-scalingPivot)};
  Eigen::Matrix4d result = factors.front();
  for (size_t i = 1; i < factors.size(); ++i) {
    result = multiply(result, factors[i]);
  }
  return result;
}

Eigen::Affine3d localTransform(const ufbx_node& node) {
  return Eigen::Affine3d(localTransformMatrix(node));
}

// The transform of the node in the scene: the local transforms of the nodes from the top of the
// hierarchy down to it, multiplied in that order.
Eigen::Affine3d globalTransform(const ufbx_node& node) {
  std::vector<const ufbx_node*> path;
  for (const ufbx_node* cur = &node; cur != nullptr && !cur->is_root; cur = cur->parent) {
    path.push_back(cur);
  }
  Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
  for (auto it = path.rbegin(); it != path.rend(); ++it) {
    result = it == path.rbegin() ? localTransformMatrix(**it)
                                 : multiply(result, localTransformMatrix(**it));
  }
  return Eigen::Affine3d(result);
}

// The nodes that the file links below `node`, in the order of its connections and as often as they
// are linked. A node linked below several nodes counts below its ufbx parent only, which keeps the
// hierarchy free of cycles.
std::vector<const ufbx_node*> linkedNodes(const ufbx_node& node) {
  std::vector<const ufbx_node*> result;
  for (const ufbx_connection& connection : node.element.connections_dst) {
    const ufbx_node* child = ufbx_as_node(connection.src);
    if (child != nullptr && child->parent == &node && connection.src_prop.length == 0 &&
        connection.dst_prop.length == 0) {
      result.push_back(child);
    }
  }
  return result;
}

const ufbx_prop* resolveProperty(const ufbx_node& node, const char* name);
std::string resolveStringProperty(const ufbx_node& node, const char* name);

PhysicalProperties loadPhysicalPropertiesFromNodes(
    const Skeleton& skeleton,
    const std::vector<const ufbx_node*>& jointFbxNodes) {
  PhysicalProperties result;

  for (size_t jointIndex = 0; jointIndex < jointFbxNodes.size(); ++jointIndex) {
    const ufbx_node* jointNode = jointFbxNodes.at(jointIndex);
    if (jointNode == nullptr) {
      continue;
    }

    // Reading the FBX property itself can throw: resolveProperty/resolveStringProperty use MT_THROW
    // (std::runtime_error) when a node carries a malformed "physicalProperties" property, and
    // jointPhysicalPropertiesFromJsonString additionally skips entries whose JSON content is
    // malformed or invalid. Catch broadly so a single bad joint is skipped rather than aborting the
    // whole character load.
    try {
      if (resolveProperty(*jointNode, "physicalProperties") == nullptr) {
        continue;
      }

      if (auto jointProperties = jointPhysicalPropertiesFromJsonString(
              resolveStringProperty(*jointNode, "physicalProperties"),
              skeleton.joints.at(jointIndex).name,
              jointIndex)) {
        result.push_back(std::move(*jointProperties));
      }
    } catch (const std::exception& e) {
      MT_LOGW(
          "Skipping physical properties for FBX joint '{}': {}",
          skeleton.joints.at(jointIndex).name,
          e.what());
    }
  }

  return result;
}

template <typename T>
Eigen::Quaternion<T> computeEulerRotation(const Eigen::Vector3<T>& angles, RotationOrder order) {
  using VecType = Eigen::Vector3<T>;
  using QuaternionType = Eigen::Quaternion<T>;

  if (order == RotationOrder::SphericXyz) {
    // in the case of a ball-joint the 3 parameters are simply the xyz parameters of a quaternion
    return QuaternionType(
        std::sqrt(std::max(T(1) - angles.squaredNorm(), T(0))), angles.x(), angles.y(), angles.z());
  } else {
    const Eigen::Vector3i rotOrder = getRotationOrder(order);
    QuaternionType result = QuaternionType::Identity();
    for (uint32_t index = 0; index < 3; ++index) {
      const auto& rIndex = rotOrder(index);
      result = QuaternionType(Eigen::AngleAxis<T>(angles(rIndex), VecType::Unit(rIndex))) * result;
    }
    return result;
  }
}

Eigen::Quaterniond fbxEulerRotationToQuat(
    const Eigen::Vector3d& eulerAngles,
    const RotationOrder rotOrder) {
  const Eigen::Vector3d rotRadians = toRad<double>() * eulerAngles;
  return computeEulerRotation<double>(rotRadians, rotOrder);
}

bool equalsCaseInsensitive(std::string_view lhs, const char* rhs) {
  const char* c = rhs;
  auto it = lhs.begin();
  while (*c && it != lhs.end()) {
    if (tolower(static_cast<unsigned char>(*c)) != tolower(static_cast<unsigned char>(*it))) {
      return false;
    }
    ++c;
    ++it;
  }
  return it == lhs.end() && *c == '\0';
}

// The user properties of a node are those of its Properties70 block.
const ufbx_prop* resolveProperty(const ufbx_node& node, const char* name) {
  if (findChild(node.element.dom_node, "Properties70") == nullptr) {
    return nullptr;
  }
  for (const ufbx_prop& prop : node.props.props) {
    // The Autodesk SDK appears to be case-insensitive wrt names, so we'll mirror that
    // behavior here.
    if ((prop.flags & UFBX_PROP_FLAG_SYNTHETIC) == 0 &&
        equalsCaseInsensitive(toView(prop.name), name)) {
      return &prop;
    }
  }
  return nullptr;
}

double resolveDoubleProperty(const ufbx_node& node, const char* name) {
  const ufbx_prop* prop = resolveProperty(node, name);
  MT_THROW_IF(prop == nullptr, "Unable to find property {} in {}", name, node.name.data);
  // An animatable number can carry several values; the first one counts.
  constexpr uint32_t kNumbers = UFBX_PROP_FLAG_VALUE_REAL | UFBX_PROP_FLAG_VALUE_VEC2 |
      UFBX_PROP_FLAG_VALUE_VEC3 | UFBX_PROP_FLAG_VALUE_VEC4;
  MT_THROW_IF(
      (prop->flags & kNumbers) == 0,
      "For property {}, expected float/double but got no number.",
      name);
  return prop->value_real;
}

std::string resolveStringProperty(const ufbx_node& node, const char* name) {
  const ufbx_prop* prop = resolveProperty(node, name);
  MT_THROW_IF(prop == nullptr, "Unable to find property {} in {}", name, node.name.data);
  MT_THROW_IF(
      (prop->flags & UFBX_PROP_FLAG_VALUE_STR) == 0,
      "For property {}, expected string but got no string.",
      name);
  return std::string(toView(prop->value_str));
}

void stripNamespace(ufbx_element& element) {
  const auto lastColon = toView(element.name).rfind(':');
  if (lastColon != std::string_view::npos) {
    element.name.data += lastColon + 1;
    element.name.length -= lastColon + 1;
  }
}

void extractCollisionCapsule(const ufbx_node* node, size_t parent, CollisionGeometry& capsules) {
  const double length = resolveDoubleProperty(*node, "length");
  const double rad_a = resolveDoubleProperty(*node, "rad_a");
  const double rad_b = resolveDoubleProperty(*node, "rad_b");

  const auto xf = localTransform(*node);

  TaperedCapsule capsule;
  capsule.parent = parent;
  capsule.length = length;
  capsule.radius = {rad_a, rad_b};
  capsule.transformation = xf.cast<float>();
  capsules.emplace_back(capsule);
}

void extractCollisionEllipsoid(
    const ufbx_node* node,
    size_t parent,
    CollisionGeometry& collisionGeometry) {
  const double radiusX = resolveDoubleProperty(*node, "radii_x");
  const double radiusY = resolveDoubleProperty(*node, "radii_y");
  const double radiusZ = resolveDoubleProperty(*node, "radii_z");

  const auto xf = localTransform(*node);

  CollisionEllipsoid ellipsoid;
  ellipsoid.parent = parent;
  ellipsoid.radii = Eigen::Vector3f(
      static_cast<float>(radiusX), static_cast<float>(radiusY), static_cast<float>(radiusZ));
  ellipsoid.transformation = xf.cast<float>();
  collisionGeometry.emplace_back(ellipsoid);
}

void extractCollisionBox(
    const ufbx_node* node,
    size_t parent,
    CollisionGeometry& collisionGeometry) {
  const double halfExtentsX = resolveDoubleProperty(*node, "half_extents_x");
  const double halfExtentsY = resolveDoubleProperty(*node, "half_extents_y");
  const double halfExtentsZ = resolveDoubleProperty(*node, "half_extents_z");

  const auto xf = localTransform(*node);

  CollisionBox box;
  box.parent = parent;
  box.halfExtents = Eigen::Vector3f(
      static_cast<float>(halfExtentsX),
      static_cast<float>(halfExtentsY),
      static_cast<float>(halfExtentsZ));
  box.transformation = xf.cast<float>();
  collisionGeometry.emplace_back(box);
}

void extractCollisionPrimitive(
    const ufbx_node* node,
    size_t parent,
    CollisionGeometry& collisionGeometry) {
  const auto* shapeProperty = resolveProperty(*node, "col_shape");
  if (shapeProperty != nullptr) {
    const std::string shape = resolveStringProperty(*node, "col_shape");
    if (equalsCaseInsensitive(shape, "ellipsoid") ||
        equalsCaseInsensitive(shape, "collision_ellipsoid")) {
      extractCollisionEllipsoid(node, parent, collisionGeometry);
      return;
    }
    if (equalsCaseInsensitive(shape, "box") || equalsCaseInsensitive(shape, "collision_box")) {
      extractCollisionBox(node, parent, collisionGeometry);
      return;
    }
    if (equalsCaseInsensitive(shape, "tapered_capsule") ||
        equalsCaseInsensitive(shape, "capsule") ||
        equalsCaseInsensitive(shape, "collision_capsule")) {
      extractCollisionCapsule(node, parent, collisionGeometry);
      return;
    }

    MT_LOGW(
        "Unknown FBX collision shape '{}' on node '{}'; falling back to tapered capsule.",
        shape,
        node->name.data);
  }

  extractCollisionCapsule(node, parent, collisionGeometry);
}

void extractLocator(const ufbx_node* node, size_t parent, LocatorList& locators) {
  Locator locator;
  locator.name = node->name.data;
  locator.offset = localTranslation(*node).cast<float>();
  locator.parent = parent;
  locators.push_back(locator);
}

void validateAndLogRotation(
    const ufbx_node* node,
    const std::string& jointName,
    Permissive permissive) {
  auto order = rotationOrder(*node);
  if (order != RotationOrder::EulerXyz) {
    if (permissive == Permissive::Yes) {
      MT_LOGW(
          "momentum supports only XYZ rotation; joint {} has {} rotation order.",
          jointName,
          rotationOrderStr(order));
    } else {
      MT_THROW(
          "momentum supports only XYZ rotation; joint {} has {} rotation order.",
          jointName,
          rotationOrderStr(order));
    }
  }
}

Eigen::Quaterniond
computeLocalRotation(const ufbx_node* node, const std::string& jointName, Permissive permissive) {
  const Eigen::Vector3d euler = localRotation(*node);
  auto localRot = fbxEulerRotationToQuat(euler, rotationOrder(*node));
  if (Eigen::AngleAxisd(localRot).angle() > 1e-2) {
    if (permissive == Permissive::Yes) {
      MT_LOGW(
          "{}: Node {} has nonzero rest rotation ({}, {}, {}), which will be baked into the skeleton.",
          __func__,
          jointName,
          euler.x(),
          euler.y(),
          euler.z());
    } else {
      MT_LOGE(
          "{}: Node {} has nonzero rest rotation ({}, {}, {}) and it will be ignored",
          __func__,
          jointName,
          euler.x(),
          euler.y(),
          euler.z());
      localRot = Eigen::Quaterniond::Identity();
    }
  }
  return localRot;
}

// Create the joint for an FBX node; its static local transform becomes the joint's offset.
Joint createJoint(const ufbx_node& node, const size_t parent, Permissive permissive) {
  const std::string jointName = node.name.data;
  validateAndLogRotation(&node, jointName, permissive);
  const Eigen::Quaterniond localRot = computeLocalRotation(&node, jointName, permissive);

  const Eigen::Quaterniond preRotationQuat =
      fbxEulerRotationToQuat(preRotation(node), RotationOrder::EulerXyz) * localRot;

  MT_LOGE_IF(
      postRotation(node).norm() > 1e-8,
      "{}: Node {} has nonzero post-rotation; it will be ignored.",
      __func__,
      jointName);

  Joint joint;
  joint.name = jointName;
  joint.parent = parent;
  joint.preRotation = preRotationQuat.cast<float>();
  joint.translationOffset = localTranslation(node).cast<float>();
  return joint;
}

void parseSkeleton(
    const ufbx_node* curSkelNode,
    const size_t parent,
    Skeleton& skeleton,
    std::vector<const ufbx_node*>& fbxObjects,
    CollisionGeometry& capsules,
    LocatorList& locators,
    Permissive permissive) {
  MT_CHECK(curSkelNode, "Skeleton node for parent '{}' is null", parent);

  const auto type = nodeType(*curSkelNode);

  if (type == NodeType::Null) {
    const auto* res = resolveProperty(*curSkelNode, "col_type");
    if (res != nullptr) {
      extractCollisionPrimitive(curSkelNode, parent, capsules);
    } else if (parent != kInvalidIndex) {
      extractLocator(curSkelNode, parent, locators);
    } else {
      for (const ufbx_node* child : linkedNodes(*curSkelNode)) {
        parseSkeleton(child, kInvalidIndex, skeleton, fbxObjects, capsules, locators, permissive);
      }
    }
    return;
  }

  if (type != NodeType::Limb) {
    return;
  }

  const size_t jointIndex = skeleton.joints.size();
  skeleton.joints.push_back(createJoint(*curSkelNode, parent, permissive));
  fbxObjects.push_back(curSkelNode);

  for (const ufbx_node* child : linkedNodes(*curSkelNode)) {
    parseSkeleton(child, jointIndex, skeleton, fbxObjects, capsules, locators, permissive);
  }
}

std::tuple<Skeleton, std::vector<const ufbx_node*>, LocatorList, CollisionGeometry>
parseSkeleton(const ufbx_node* sceneRoot, const std::string& skelRoot, Permissive permissive) {
  MT_CHECK(sceneRoot, "Scene root with skel root '{}' is null", skelRoot);

  Skeleton skeleton;
  LocatorList locators;
  CollisionGeometry collision;
  std::vector<const ufbx_node*>
      jointFbxNodes; // Contains the mapping between FbxNode* and indices in the FbxSkeleton

  for (const ufbx_node* child : linkedNodes(*sceneRoot)) {
    if (!skelRoot.empty() && child->name.data != skelRoot) {
      continue;
    }
    parseSkeleton(child, kInvalidIndex, skeleton, jointFbxNodes, collision, locators, permissive);
  }

  return {skeleton, jointFbxNodes, locators, collision};
}

// Note: we intentionally omit reserve() here. This function is called once per sub-mesh in a loop,
// and reserve(size() + batchSize) defeats std::vector's geometric growth, causing O(K*N) copies
// instead of O(N) amortized. Letting the default 2x growth strategy handle it is more efficient.
void populatePolyFaceData(
    Mesh& mesh,
    const PolygonData& vertices,
    size_t vertexOffset,
    size_t textureCoordOffset) {
  for (const auto& idx : vertices.indices) {
    mesh.polyFaces.push_back(idx + static_cast<uint32_t>(vertexOffset));
  }
  for (size_t i = 0; i + 1 < vertices.offsets.size(); ++i) {
    mesh.polyFaceSizes.push_back(vertices.offsets[i + 1] - vertices.offsets[i]);
  }
  if (!vertices.textureIndices.empty()) {
    for (const auto& idx : vertices.textureIndices) {
      mesh.polyTexcoordFaces.push_back(idx + static_cast<uint32_t>(textureCoordOffset));
    }
  }
}

enum EMapping {
  MappingUnknown,
  MappingByPolyVertex,
  MappingByVertex,
};

enum EReference {
  RefUnknown,
  RefIndexToDirect,
  RefDirect,
};

std::vector<Eigen::Vector2f>
parseUVMapping(const ufbx_dom_node* geomElement, PolygonData& vertices, size_t nVerts) {
  std::vector<Eigen::Vector2f> textureCoords;
  const auto* layer_uv_element = findChild(geomElement, "LayerElementUV");
  if (layer_uv_element == nullptr) {
    return textureCoords;
  }

  const auto* uvs_element = findChild(layer_uv_element, "UV");
  if (uvs_element == nullptr || firstProperty(uvs_element) == nullptr) {
    MT_LOGE("No UVs found in mesh element.");
    return textureCoords;
  }

  EMapping mapping = MappingUnknown;
  const auto* mapping_element = findChild(layer_uv_element, "MappingInformationType");
  if (firstProperty(mapping_element) != nullptr) {
    const std::string_view view = toView(firstProperty(mapping_element)->value_str);
    if (view == "ByPolygonVertex") {
      mapping = MappingByPolyVertex;
    } else if (view == "ByVertex" || view == "ByVertice") {
      mapping = MappingByVertex;
    }
  }
  MT_THROW_IF(
      mapping == MappingUnknown,
      "Don't currently know how to deal with mapping type that is not 'ByPolygonVertex' or 'ByVertex'.");

  EReference reference = RefUnknown;
  const auto* reference_element = findChild(layer_uv_element, "ReferenceInformationType");
  if (firstProperty(reference_element) != nullptr) {
    const std::string_view view = toView(firstProperty(reference_element)->value_str);
    if (view == "IndexToDirect") {
      reference = RefIndexToDirect;
    } else if (view == "Direct") {
      reference = RefDirect;
    }
  }
  MT_THROW_IF(
      reference == RefUnknown,
      "Don't currently know how to deal with reference type that is not 'IndexToDirect' or 'Direct'.");

  textureCoords = extractPropertyVecArray<std::vector<Eigen::Vector2f>>(uvs_element, "UV");

  if (reference == RefIndexToDirect) {
    const auto* indices_element = findChild(layer_uv_element, "UVIndex");
    MT_THROW_IF(indices_element == nullptr, "Missing indices element.");
    const auto textureIndices = extractPropertyArray(indices_element, "PolygonVertexIndex");

    MT_THROW_IF(
        textureIndices.size() != vertices.indices.size(),
        "Mismatch between texture indices size {} and vertex indices size {}.",
        textureIndices.size(),
        vertices.indices.size());
    std::ranges::copy(textureIndices, std::back_inserter(vertices.textureIndices));
  } else if (reference == RefDirect) {
    if (mapping == MappingByPolyVertex) {
      MT_THROW_IF(
          textureCoords.size() != vertices.indices.size(),
          "Mismatch between 'Direct' texture coord array size {} and vertex indices size {}.",
          textureCoords.size(),
          vertices.indices.size());
      vertices.textureIndices.resize(vertices.indices.size());
    } else if (mapping == MappingByVertex) {
      MT_THROW_IF(
          textureCoords.size() != nVerts,
          "Mismatch between 'Direct' texture coord array size {} and vertex count {}.",
          textureCoords.size(),
          nVerts);
    }
    std::iota(vertices.textureIndices.begin(), vertices.textureIndices.end(), 0);
  } else {
    MT_THROW("UV reading code failed to handle a valid reference type. This is a bug.");
  }

  for (auto& tc : textureCoords) {
    tc.y() = 1.0f - tc.y();
  }

  return textureCoords;
}

// The shapes of a blend shape channel, in the order of the file's connections.
std::vector<const ufbx_blend_shape*> channelShapes(const ufbx_blend_channel& channel) {
  std::vector<const ufbx_blend_shape*> shapes;
  for (const ufbx_connection& connection : channel.element.connections_dst) {
    if (const ufbx_blend_shape* shape = ufbx_as_blend_shape(connection.src)) {
      shapes.push_back(shape);
    }
  }
  return shapes;
}

void parseBlendShapes(
    const ufbx_blend_deformer* blendshapes,
    const std::vector<Eigen::Vector3f>& vertexPositions,
    size_t vertexOffset,
    BlendShape_p& blendShape,
    const Mesh& mesh) {
  if (!blendShape) {
    blendShape = std::make_shared<BlendShape>();
  }

  std::vector<const ufbx_blend_shape*> fbxShapes;
  for (const ufbx_blend_channel* channel : blendshapes->channels) {
    const auto shapesOfChannel = channelShapes(*channel);
    fbxShapes.insert(fbxShapes.end(), shapesOfChannel.begin(), shapesOfChannel.end());
  }
  const int newShapes = static_cast<int>(fbxShapes.size());

  std::vector<std::string> shapeNames = blendShape->getShapeNames();
  MatrixXf shapes = blendShape->getShapeVectors();
  const int currentShapes = static_cast<int>(shapes.cols());
  // The new rows cover the vertices of this mesh and of the earlier meshes without blend shapes.
  const auto oldRows = shapes.rows();
  const auto newRows = static_cast<Eigen::Index>((vertexOffset + vertexPositions.size()) * 3);
  shapes.conservativeResize(newRows, shapes.cols() + newShapes);
  shapes.bottomRows(newRows - oldRows).setZero();
  shapes.rightCols(newShapes) = MatrixXf::Zero(shapes.rows(), newShapes);
  shapeNames.resize(shapeNames.size() + newShapes, "");

  int shapeIndex = 0;
  for (const ufbx_blend_shape* shape : fbxShapes) {
    const ufbx_dom_node* shapeElement = shape->element.dom_node;
    const auto shapeV = extractPropertyVecArray<std::vector<Eigen::Vector3f>>(
        findChild(shapeElement, "Vertices"), "Vertices");
    const auto indexV = extractPropertyArray(findChild(shapeElement, "Indexes"), "Indexes");
    MT_CHECK(indexV.size() == shapeV.size());
    for (size_t v = 0; v < shapeV.size(); ++v) {
      MT_THROW_IF(v >= indexV.size(), "Vertex index {} exceeds numIndices {}", v, indexV.size());
      const int index = indexV[v];
      MT_THROW_IF(
          index < 0 || static_cast<size_t>(index) >= vertexPositions.size(),
          "Blend shape {} moves vertex {} of a mesh with {} vertices.",
          shape->name.data,
          index,
          vertexPositions.size());
      shapes(vertexOffset * 3 + index * 3 + 0, currentShapes + shapeIndex) = shapeV[v].x();
      shapes(vertexOffset * 3 + index * 3 + 1, currentShapes + shapeIndex) = shapeV[v].y();
      shapes(vertexOffset * 3 + index * 3 + 2, currentShapes + shapeIndex) = shapeV[v].z();
    }
    MT_CHECK(
        static_cast<size_t>(currentShapes + shapeIndex) < shapeNames.size(),
        "Shape index {} out of bounds (shapeNames size: {})",
        currentShapes + shapeIndex,
        shapeNames.size());
    shapeNames[currentShapes + shapeIndex] = shape->name.data;
    shapeIndex++;
  }

  blendShape->setShapeVectors(shapes, shapeNames);
  blendShape->setBaseShape(mesh.vertices);
}

using VertexBoneWithWeight = std::tuple<size_t, size_t, double>;

// The inverse of the bind transform that a skin cluster gives its linked joint: its TransformLink
// matrix.
Eigen::Affine3f clusterInverseBind(const ufbx_skin_cluster& cluster) {
  const ufbx_double_list transformLink =
      ufbx_dom_as_double_list(findChild(cluster.element.dom_node, "TransformLink"));
  if (transformLink.count != 16) {
    return toEigen(cluster.bind_to_world).inverse().cast<float>();
  }
  return Eigen::Affine3d(Eigen::Map<const Eigen::Matrix4d>(transformLink.data))
      .inverse()
      .cast<float>();
}

void collectClusterWeights(
    const ufbx_skin_deformer* fbxskin,
    const std::unordered_map<const ufbx_node*, size_t>& boneMap,
    TransformationList& inverseBindPoseTransforms,
    std::vector<VertexBoneWithWeight>& weights,
    size_t nVerts,
    const char* meshName) {
  for (const ufbx_skin_cluster* cluster : fbxskin->clusters) {
    MT_CHECK(cluster != nullptr);

    const auto* bone = cluster->bone_node;
    MT_THROW_IF(
        bone == nullptr, "Cluster {} in mesh {} has no linked bone.", cluster->name.data, meshName);
    const auto fbxJointItr = boneMap.find(bone);
    MT_THROW_IF(
        fbxJointItr == boneMap.end(),
        "Cluster {} in mesh {} references bone {} outside the selected character skeleton.",
        cluster->name.data,
        meshName,
        bone->name.data);

    const size_t boneIndex = fbxJointItr->second;
    if (boneIndex < inverseBindPoseTransforms.size()) {
      inverseBindPoseTransforms[boneIndex] = clusterInverseBind(*cluster);
    }

    const auto* skinning_indices_element = findChild(cluster->element.dom_node, "Indexes");
    if (firstProperty(skinning_indices_element) == nullptr) {
      MT_LOGT(
          "Skipping as no skinning indices found in cluster element {} (mesh is {}).",
          cluster->name.data,
          meshName);
      continue;
    }

    const auto skinningIndices = extractPropertyArray(skinning_indices_element, "Indexes");

    const auto* skinning_weights_element = findChild(cluster->element.dom_node, "Weights");
    MT_THROW_IF(
        firstProperty(skinning_weights_element) == nullptr,
        "No skinning weights found in cluster element {} (mesh is {}).",
        cluster->name.data,
        meshName);
    const auto skinningWeights = extractPropertyFloatArray(skinning_weights_element, "Weights");

    MT_THROW_IF(
        skinningIndices.size() != skinningWeights.size(),
        "Mismatch between indices count ({}) and weight count ({}) in cluster {}",
        skinningIndices.size(),
        skinningWeights.size(),
        cluster->name.data);

    const auto numBoneVertexIndices = skinningIndices.size();
    for (size_t boneVIndex = 0; boneVIndex < numBoneVertexIndices; boneVIndex++) {
      const int boneVertexIndex = skinningIndices[boneVIndex];
      MT_THROW_IF(
          boneVertexIndex < 0 || static_cast<size_t>(boneVertexIndex) >= nVerts,
          "Invalid vertex index ({}) in cluster {}",
          boneVertexIndex,
          cluster->name.data);
      const auto boneWeight = skinningWeights[boneVIndex];
      if (boneWeight <= 0) {
        continue;
      }
      MT_LOGW_IF(
          boneWeight > 1.01,
          "{}: Bone weight of {} found; expected value between 0 and 1.",
          __func__,
          boneWeight);
      weights.emplace_back(boneVertexIndex, boneIndex, boneWeight);
    }
  }
}

void assignSkinWeights(
    std::vector<VertexBoneWithWeight>& weights,
    std::unique_ptr<SkinWeights>& skinWeights,
    size_t vertexOffset,
    size_t nVerts,
    const char* meshName) {
  if (!skinWeights) {
    skinWeights = std::make_unique<SkinWeights>();
  }
  // The new rows, also those of earlier meshes without skin weights, start at zero.
  const auto oldRows = skinWeights->index.rows();
  skinWeights->index.conservativeResize(vertexOffset + nVerts, Eigen::NoChange);
  skinWeights->weight.conservativeResize(vertexOffset + nVerts, Eigen::NoChange);
  skinWeights->index.bottomRows(vertexOffset + nVerts - oldRows).setZero();
  skinWeights->weight.bottomRows(vertexOffset + nVerts - oldRows).setZero();

  std::ranges::stable_sort(
      weights, [](const VertexBoneWithWeight& b1, const VertexBoneWithWeight& b2) {
        return std::get<0>(b1) < std::get<0>(b2);
      });
  auto weightItr = weights.begin();

  using BoneWeight = std::pair<size_t, double>;
  std::vector<BoneWeight> curBoneWeights;

  for (size_t iVertex = 0; iVertex < nVerts; ++iVertex) {
    curBoneWeights.clear();
    MT_THROW_IF(
        weightItr == weights.end() || std::get<0>(*weightItr) != iVertex,
        "No weights found for vertex {} in mesh {}",
        iVertex,
        meshName);

    auto vertWeightsBegin = weightItr;
    while (weightItr != weights.end() && std::get<0>(*weightItr) == iVertex) {
      ++weightItr;
    }
    auto vertWeightsEnd = weightItr;

    for (auto itr = vertWeightsBegin; itr != vertWeightsEnd; ++itr) {
      const auto boneIndex = std::get<1>(*itr);
      const auto boneWeight = std::clamp(std::get<2>(*itr), 0.0, 1.0);
      curBoneWeights.emplace_back(boneIndex, boneWeight);
    }

    std::ranges::stable_sort(curBoneWeights, [](const BoneWeight& b1, const BoneWeight& b2) {
      return b1.second > b2.second;
    });
    curBoneWeights.resize(std::min<size_t>(curBoneWeights.size(), kMaxSkinJoints));

    double weightSum = 0;
    for (const auto& [idx, weight] : curBoneWeights) {
      weightSum += weight;
    }

    MT_THROW_IF(
        weightSum <= 0, "Empty weight sum found for vertex {} in mesh {}", iVertex, meshName);

    for (int iPr = 0; iPr < curBoneWeights.size() && iPr < kMaxSkinJoints; ++iPr) {
      // NOLINTNEXTLINE(facebook-hte-LocalUncheckedArrayBounds)
      const auto [boneIdx, weight] = curBoneWeights[iPr];
      skinWeights->index(vertexOffset + iVertex, iPr) = static_cast<uint32_t>(boneIdx);
      skinWeights->weight(vertexOffset + iVertex, iPr) = weight / weightSum;
    }
  }
}

// Attach the unskinned mesh just appended at vertexOffset rigidly to `joint`, whose node is
// `jointNode` and whose inverse bind transform is `inverseBind`: weight its vertices fully on the
// joint, and move them from the mesh node's space to the joint's bind pose, where skinning expects
// them. The mesh keeps its place relative to the joint node in the scene.
void bindRigidMesh(
    const ufbx_node& meshRoot,
    const ufbx_node& jointNode,
    const Eigen::Affine3f& inverseBind,
    size_t vertexOffset,
    size_t joint,
    Mesh& mesh,
    std::unique_ptr<SkinWeights>& skinWeights) {
  MT_CHECK(
      vertexOffset <= mesh.vertices.size(),
      "Vertex offset {} past the {} mesh vertices",
      vertexOffset,
      mesh.vertices.size());
  const Eigen::Affine3f meshInJoint =
      (globalTransform(jointNode).inverse() * globalTransform(meshRoot)).cast<float>();
  const Eigen::Affine3f bindTransform = inverseBind.inverse() * meshInJoint;
  const auto vertices = std::span(mesh.vertices).subspan(vertexOffset);
  std::vector<VertexBoneWithWeight> weights;
  weights.reserve(vertices.size());
  size_t iVertex = 0;
  for (auto& vertex : vertices) {
    vertex = bindTransform * vertex;
    weights.emplace_back(iVertex++, joint, 1.0);
  }
  assignSkinWeights(weights, skinWeights, vertexOffset, vertices.size(), meshRoot.name.data);
}

// The joint that an unskinned mesh moves rigidly with, and the inverse bind transform to bind the
// mesh with.
struct RigidBinding {
  size_t joint = kInvalidIndex;
  Eigen::Affine3f inverseBind = Eigen::Affine3f::Identity();
};

// The skin or the blend shapes of a geometry: the last such deformer that it links, or nullptr.
template <typename List>
auto lastDeformer(const List& list) -> std::decay_t<decltype(list.data[0])> {
  return list.count > 0 ? list.data[list.count - 1] : nullptr;
}

// Append an FBX mesh to `mesh`. A mesh without a skin is bound with `rigid` when it is given.
void parseSkinnedModel(
    const ufbx_node* meshRoot,
    const std::vector<const ufbx_node*>& boneFbxNodes,
    Mesh& mesh,
    std::unique_ptr<SkinWeights>& skinWeights,
    TransformationList& inverseBindPoseTransforms,
    BlendShape_p& blendShape,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    const std::optional<RigidBinding>& rigid = std::nullopt) {
  const ufbx_mesh* geometry = meshRoot->mesh;
  const ufbx_dom_node* geomElement = geometry != nullptr ? geometry->element.dom_node : nullptr;

  const auto* vertices_element = findChild(geomElement, "Vertices");
  MT_THROW_IF(firstProperty(vertices_element) == nullptr, "No vertices found in mesh element.");
  const auto vertexPositions =
      extractPropertyVecArray<std::vector<Eigen::Vector3f>>(vertices_element, "Vertices");
  const auto nVerts = vertexPositions.size();

  const auto* polys_element = findChild(geomElement, "PolygonVertexIndex");
  MT_THROW_IF(firstProperty(polys_element) == nullptr, "No polygons found in mesh element.");
  const auto indices = extractPropertyArray(polys_element, "PolygonVertexIndex");

  PolygonData vertices;
  vertices.indices.reserve(indices.size());
  for (const auto& i : indices) {
    if (i < 0) {
      vertices.indices.push_back(-(i + 1));
      vertices.offsets.push_back((uint32_t)vertices.indices.size());
    } else {
      vertices.indices.push_back(i);
    }
  }

  std::vector<Eigen::Vector2f> textureCoords = parseUVMapping(geomElement, vertices, nVerts);

  auto errMsg = vertices.errorMessage(nVerts);
  MT_THROW_IF(!errMsg.empty(), "Error reading polygons from FBX file: {}", errMsg);
  errMsg = vertices.warnMessage(textureCoords.size());
  MT_LOGW_IF(!errMsg.empty(), "Error reading polygon data from FBX file: {}", errMsg);

  const size_t vertexOffset = mesh.vertices.size();
  std::ranges::copy(vertexPositions, std::back_inserter(mesh.vertices));
  for (const auto& t : triangulate(vertices.indices, vertices.offsets)) {
    mesh.faces.emplace_back(t + Eigen::Vector3i::Constant(static_cast<int>(vertexOffset)));
  }

  mesh.normals.resize(vertexOffset + nVerts, Vector3f::Zero());
  mesh.colors.resize(vertexOffset + nVerts, Vector3b::Constant(255));
  mesh.confidence.resize(vertexOffset + nVerts, 1);

  const size_t textureCoordOffset = mesh.texcoords.size();
  std::ranges::copy(textureCoords, std::back_inserter(mesh.texcoords));
  for (const auto& t : triangulate(vertices.textureIndices, vertices.offsets)) {
    mesh.texcoord_faces.emplace_back(
        t + Eigen::Vector3i::Constant(static_cast<int>(textureCoordOffset)));
  }

  // Populate polygon face data (preserves original topology)
  populatePolyFaceData(mesh, vertices, vertexOffset, textureCoordOffset);

  const auto* blendshapes = lastDeformer(geometry->blend_deformers);
  if (loadBlendShapes == LoadBlendShapes::Yes && blendshapes) {
    parseBlendShapes(blendshapes, vertexPositions, vertexOffset, blendShape, mesh);
  }

  const auto* fbxskin = lastDeformer(geometry->skin_deformers);
  if (!fbxskin && rigid.has_value()) {
    bindRigidMesh(
        *meshRoot,
        *boneFbxNodes.at(rigid->joint),
        rigid->inverseBind,
        vertexOffset,
        rigid->joint,
        mesh,
        skinWeights);
    return;
  }
  if (!fbxskin) {
    MT_THROW_IF(
        permissive == Permissive::No,
        "No skin found for geometry. Enable permissive mode to allow saving as a mesh-only character.");
    return;
  }

  std::unordered_map<const ufbx_node*, size_t> boneMap;
  for (size_t i = 0; i < boneFbxNodes.size(); ++i) {
    boneMap.insert(std::make_pair(boneFbxNodes[i], i));
  }

  std::vector<VertexBoneWithWeight> weights;
  weights.reserve(2 * nVerts);
  collectClusterWeights(
      fbxskin, boneMap, inverseBindPoseTransforms, weights, nVerts, meshRoot->name.data);
  assignSkinWeights(weights, skinWeights, vertexOffset, nVerts, meshRoot->name.data);
}

// One channel of a curve node: its curve with the key times in ticks, or its default value.
struct CurveChannel {
  float defaultValue = 0.0f;
  std::vector<int64_t> times;
  std::vector<float> values;
};

// The keys of an animation curve, as the file stores them.
void readCurveKeys(const ufbx_anim_curve& curve, CurveChannel& channel) {
  const ufbx_dom_node* element = curve.element.dom_node;
  const ufbx_int64_list times = ufbx_dom_as_int64_list(findChild(element, "KeyTime"));
  channel.times.assign(times.begin(), times.end());
  const ufbx_dom_node* values = findChild(element, "KeyValueFloat");
  channel.values.clear();
  for (const float value : ufbx_dom_as_float_list(values)) {
    channel.values.push_back(value);
  }
  for (const double value : ufbx_dom_as_double_list(values)) {
    channel.values.push_back(static_cast<float>(value));
  }
  MT_THROW_IF(
      channel.times.size() != channel.values.size(), "Invalid animation curve {}", curve.name.data);
}

// The value of a channel at a time: linear interpolation of the keys, held before the first key and
// after the last one. At a time that keys share, the first of them counts.
float evaluateChannel(const CurveChannel& channel, int64_t fbxTime) {
  const auto& times = channel.times;
  const auto& values = channel.values;
  if (times.empty()) {
    return channel.defaultValue;
  }
  if (fbxTime < times.front()) {
    fbxTime = times.front();
  }
  if (fbxTime > times.back()) {
    fbxTime = times.back();
  }
  // The loop below would divide zero by zero here.
  if (times.size() > 1 && times[1] == times[0] && fbxTime == times[0]) {
    return values[0];
  }
  for (size_t i = 1; i < times.size(); ++i) {
    if (times[i] >= fbxTime) {
      const auto t =
          static_cast<float>(double(fbxTime - times[i - 1]) / double(times[i] - times[i - 1]));
      return values[i - 1] * (1 - t) + values[i] * t;
    }
  }
  return values[0];
}

// An animation curve node: the node and the node property that it animates (the last node that it
// links to), the default values of its three channels and the curves that animate them.
struct CurveNode {
  const ufbx_node* bone = nullptr;
  std::string_view property;
  std::array<float, 3> defaultValues = {};
  std::array<const ufbx_anim_curve*, 3> curves = {};
};

// The three channels of a curve node, with the keys of their curves.
std::array<CurveChannel, 3> readChannels(const CurveNode& node) {
  std::array<CurveChannel, 3> channels;
  for (size_t i = 0; i < channels.size(); ++i) {
    channels[i].defaultValue = node.defaultValues[i];
    if (node.curves[i] != nullptr) {
      readCurveKeys(*node.curves[i], channels[i]);
    }
  }
  return channels;
}

Eigen::Vector3d evaluateChannels(const std::array<CurveChannel, 3>& channels, double seconds) {
  const int64_t fbxTime = secondsToFbxTime(seconds);
  Eigen::Vector3d result;
  for (int i = 0; i < 3; ++i) {
    result[i] = evaluateChannel(channels[i], fbxTime);
  }
  return result;
}

// The curve nodes of every layer of the animation stack.
std::vector<CurveNode> collectCurveNodes(const ufbx_anim_stack& stack) {
  static constexpr std::array<std::string_view, 3> kChannels = {"d|X", "d|Y", "d|Z"};
  std::vector<CurveNode> result;
  for (const ufbx_anim_layer* layer : stack.layers) {
    for (const ufbx_anim_value* value : layer->anim_values) {
      CurveNode& curveNode = result.emplace_back();
      for (const ufbx_connection& connection : value->element.connections_src) {
        const ufbx_node* node = ufbx_as_node(connection.dst);
        if (node != nullptr && connection.src_prop.length == 0) {
          curveNode.bone = node;
          curveNode.property = toView(connection.dst_prop);
        }
      }
      for (size_t i = 0; i < kChannels.size(); ++i) {
        if (const ufbx_prop* prop = findOwnProperty(value->props, kChannels[i])) {
          curveNode.defaultValues[i] = static_cast<float>(prop->value_real);
        }
      }
      for (const ufbx_connection& connection : value->element.connections_dst) {
        const ufbx_anim_curve* curve = ufbx_as_anim_curve(connection.src);
        if (curve == nullptr) {
          continue;
        }
        const std::string_view property = toView(connection.dst_prop);
        if (property == "d|X" || property == "d|DeformPercent") {
          curveNode.curves[0] = curve;
        } else if (property == "d|Y") {
          curveNode.curves[1] = curve;
        } else if (property == "d|Z") {
          curveNode.curves[2] = curve;
        }
      }
    }
  }
  return result;
}

double getMaxSeconds(const std::vector<CurveNode>& curves) {
  int64_t fbxTime = 0;
  for (const CurveNode& node : curves) {
    for (const ufbx_anim_curve* curve : node.curves) {
      if (curve == nullptr) {
        continue;
      }
      const ufbx_int64_list times =
          ufbx_dom_as_int64_list(findChild(curve->element.dom_node, "KeyTime"));
      if (times.count > 0 && times.data[times.count - 1] > fbxTime) {
        fbxTime = times.data[times.count - 1];
      }
    }
  }
  return fbxTimeToSeconds(fbxTime);
}

// Number of frames that cover `seconds` at `fps`. The keys of a motion at the file's frame rate sit
// on frames up to tick and float rounding, which must not add a frame.
size_t frameCount(const double seconds, const float fps) {
  const double frames = seconds * fps;
  const double nearest = std::round(frames);
  return static_cast<size_t>(std::abs(frames - nearest) < 0.01 ? nearest : std::ceil(frames)) + 1;
}

size_t findJointIndex(const ufbx_node* queryObj, const std::vector<const ufbx_node*>& fbxNodes) {
  size_t result = kInvalidIndex;
  for (size_t iNode = 0; iNode < fbxNodes.size(); ++iNode) {
    if (queryObj == fbxNodes[iNode]) {
      result = iNode;
      break;
    }
  }

  return result;
}

// The animation stacks of the scene. ufbx makes stacks of the takes of FBX 6 files, which the
// loader does not read.
std::span<ufbx_anim_stack* const> animStacks(const ufbx_scene& scene) {
  if (scene.metadata.version < 7000) {
    return {};
  }
  return {scene.anim_stacks.data, scene.anim_stacks.count};
}

MatrixXf parseAnimation(
    const ufbx_anim_stack* animStack,
    const std::vector<const ufbx_node*>& boneFbxNodes,
    const Skeleton& skeleton,
    const float fps,
    Permissive permissive) {
  // Return motion in numJointParameters X numFrames
  MatrixXf motion;
  std::vector<CurveNode> skeletonAnimCurves;

  // Collect animation curves only for skeleton joints (not markers)
  for (const CurveNode& curve : collectCurveNodes(*animStack)) {
    // Only collect curves that belong to skeleton joints
    const ufbx_node* bone = curve.bone;
    if (!bone) {
      continue;
    }

    for (const ufbx_node* jointNode : boneFbxNodes) {
      if (bone == jointNode) {
        skeletonAnimCurves.push_back(curve);
        break;
      }
    }
  }
  if (skeletonAnimCurves.empty()) {
    return {};
  }
  MT_THROW_IF(!(fps > 0.0f), "Unable to read the FBX animation: unknown scene frame rate {}", fps);

  const size_t numFrames = frameCount(getMaxSeconds(skeletonAnimCurves), fps);
  motion.setZero(skeleton.joints.size() * kParametersPerJoint, numFrames);

  MT_THROW_IF(
      boneFbxNodes.size() < skeleton.joints.size(),
      "boneFbxNodes size {} is less than skeleton joints size {}",
      boneFbxNodes.size(),
      skeleton.joints.size());
  for (size_t i = 0; i < skeleton.joints.size(); ++i) {
    // Load the rest pose into the animation; for channels that aren't animated, Maya
    // won't export a curve node and so this is the only way to get the rest pose set
    // up correctly.
    // Note that the rest translation is already baked into the translationOffset in
    // the skeleton so we don't want to set it here.
    if (permissive == Permissive::No) {
      // Local rotation is Euler angles:
      const Eigen::Vector3d localRot = localRotation(*boneFbxNodes[i]);
      motion.row(i * kParametersPerJoint + 3).setConstant(toRad(localRot.x()));
      motion.row(i * kParametersPerJoint + 4).setConstant(toRad(localRot.y()));
      motion.row(i * kParametersPerJoint + 5).setConstant(toRad(localRot.z()));
    }
    motion.row(i * kParametersPerJoint + 6)
        .setConstant(std::log2(localScaling(*boneFbxNodes[i]).x()));
  }

  std::vector<bool> writtenJoints(skeleton.joints.size() * kParametersPerJoint, false);

  // When several curve nodes animate one parameter, the last one read sets it (with a warning).
  for (const CurveNode& curveNode : skeletonAnimCurves) {
    // Find the skeleton joint
    const size_t jointIndex = findJointIndex(curveNode.bone, boneFbxNodes);
    if (jointIndex == kInvalidIndex) {
      continue;
    }
    // Find out which channels
    const std::string_view property = curveNode.property;
    int mode = -1;
    if (property == "Lcl Translation") {
      mode = 0;
    } else if (property == "Lcl Rotation") {
      mode = 1;
    } else if (property == "Lcl Scaling") {
      mode = 2;
    } else {
      continue;
    }
    // Find the indices to write to
    const size_t startIndex = jointIndex * kParametersPerJoint + mode * 3;
    const size_t endIndex = startIndex + ((mode == 2) ? 1 : 3);
    for (size_t i = startIndex; i < endIndex; ++i) {
      if (writtenJoints.at(i)) {
        MT_LOGW(
            "Multiple curves affecting the same parameter {} in {}",
            property,
            curveNode.bone->name.data);
      }

      writtenJoints.at(i) = true;
    }

    // Linear interpolation of the curve on timeline
    const auto channels = readChannels(curveNode);
    for (size_t iFrame = 0; iFrame < numFrames; ++iFrame) {
      const Eigen::Vector3d values = evaluateChannels(channels, static_cast<double>(iFrame) / fps);

      // Aggregate the motion
      if (mode == 0) {
        // FBX unit is default to centimeter - the same as Momentum unit
        if (jointIndex < skeleton.joints.size()) {
          motion.col(iFrame).template segment<3>(startIndex).noalias() =
              values.cast<float>() - skeleton.joints[jointIndex].translationOffset;
        }
      } else if (mode == 1) {
        // assume the correct rotation order
        motion.col(iFrame).template segment<3>(startIndex).noalias() =
            toRad() * values.cast<float>();
      } else if (mode == 2) {
        float scale = 1.0;
        // Warn and average if non-uniform scale
        const float kMaxScaleDiff = 1e-4;
        if (std::abs(values.x() - values.y()) > kMaxScaleDiff ||
            std::abs(values.x() - values.z()) > kMaxScaleDiff) {
          MT_LOGW(
              "Animation has non-uniform scale, which is not supported: ({}, {}, {})",
              values.x(),
              values.y(),
              values.z());
          scale = (values.x() + values.y() + values.z()) / 3.0;
        } else {
          scale = values.x();
        }
        // XXX not sure how to handle layers of scaling; we don't assume to support this case for
        // now.
        motion.col(iFrame)[startIndex] = std::log2(scale);
      }
    }
  }
  return motion;
}

std::vector<uint8_t> readFileToBuffer(const filesystem::path& path) {
  // The FBX SDK returns a confusing error if the file doesn't actually
  // exist, so we should trap that case and return a more helpful error instead.
  std::ifstream ifs(path.string(), std::ios::binary | std::ios::ate);
  MT_THROW_IF(!ifs.good(), "Error reading FBX file from {}", path.string());

  auto length = ifs.tellg();
  ifs.seekg(0, std::ifstream::beg);

  std::vector<uint8_t> buffer(length);
  ifs.read(reinterpret_cast<char*>(buffer.data()), length);
  MT_THROW_IF(!ifs.good(), "Error reading the entire FBX file from {}", path.string());

  return buffer;
}

// Parse marker sequence from FBX animation data
MarkerSequence
parseMarkerSequence(const ufbx_scene* scene, const ufbx_node* root, const float fps) {
  MarkerSequence result;
  result.fps = fps;

  if (!scene || animStacks(*scene).empty()) {
    return result;
  }

  // Find the "Markers" node in the scene hierarchy
  const ufbx_node* markersRoot = nullptr;
  std::function<const ufbx_node*(const ufbx_node*)> findMarkersRoot =
      [&](const ufbx_node* node) -> const ufbx_node* {
    if (!node) {
      return nullptr;
    }

    if (std::string(node->name.data) == "Markers") {
      // Check if this is a Momentum markers root by looking for the custom property
      const auto* markerRootProp = resolveProperty(*node, kMomentumMarkersRootProperty);
      if (markerRootProp) {
        return node;
      }
    }

    for (const ufbx_node* child : linkedNodes(*node)) {
      if (const auto* found = findMarkersRoot(child)) {
        return found;
      }
    }
    return nullptr;
  };

  markersRoot = findMarkersRoot(root);
  if (!markersRoot) {
    // Return empty sequence with no frames
    return result;
  }

  // Collect marker nodes (children of Markers root)
  // Only include nodes with the Momentum_Marker custom property
  std::vector<const ufbx_node*> markerNodes;
  std::vector<std::string> markerNames;
  for (const ufbx_node* child : linkedNodes(*markersRoot)) {
    // Check if this is a Momentum marker by looking for the custom property
    const auto* markerProp = resolveProperty(*child, kMomentumMarkerProperty);
    if (markerProp) {
      markerNodes.push_back(child);
      markerNames.emplace_back(child->name.data);
    }
  }

  if (markerNodes.empty()) {
    // Return empty sequence with no frames
    return result;
  }

  // Get animation data for all marker nodes
  const ufbx_anim_stack* animStack = animStacks(*scene).front();

  // Collect animation curves only for marker nodes
  std::vector<CurveNode> markerAnimCurves;
  for (const CurveNode& curve : collectCurveNodes(*animStack)) {
    // Only collect curves that belong to marker nodes
    const ufbx_node* bone = curve.bone;
    if (bone) {
      for (const ufbx_node* markerNode : markerNodes) {
        if (bone == markerNode) {
          markerAnimCurves.push_back(curve);
          break;
        }
      }
    }
  }

  if (markerAnimCurves.empty()) {
    // Return empty sequence with no frames
    return result;
  }

  MT_THROW_IF(!(fps > 0.0f), "Unable to read the FBX markers: unknown scene frame rate {}", fps);

  // Determine the total number of frames based on marker animation only
  const size_t numFrames = frameCount(getMaxSeconds(markerAnimCurves), fps);
  result.frames.resize(numFrames);

  // Parse animation curves for each marker
  for (size_t markerIndex = 0; markerIndex < markerNodes.size(); ++markerIndex) {
    const ufbx_node* markerNode = markerNodes.at(markerIndex);
    const std::string& markerName = markerNames.at(markerIndex);

    // Find animation curves for this marker's translation
    const CurveNode* translationCurve = nullptr;
    for (const CurveNode& curveNode : markerAnimCurves) {
      if (curveNode.bone == markerNode && curveNode.property == "Lcl Translation") {
        translationCurve = &curveNode;
        break;
      }
    }

    if (translationCurve) {
      const auto channels = readChannels(*translationCurve);

      // Collect all unique keyframe times from the X, Y and Z curves
      std::set<int64_t> keyframeTimes;
      for (const CurveChannel& channel : channels) {
        keyframeTimes.insert(channel.times.begin(), channel.times.end());
      }

      // Add markers only at frames where keyframes exist
      for (const int64_t fbxTime : keyframeTimes) {
        const double timeInSeconds = fbxTimeToSeconds(fbxTime);
        const size_t frameIndex = std::round(timeInSeconds * fps);

        // Skip if frame index is out of bounds
        if (frameIndex >= numFrames) {
          continue;
        }

        Marker marker;
        marker.name = markerName;
        // Evaluate position at this keyframe time
        marker.pos = evaluateChannels(channels, timeInSeconds);
        marker.occluded = false;

        result.frames[frameIndex].push_back(marker);
      }
    }
  }

  return result;
}

// Deleter for the ufbx scene so it can be owned by a std::unique_ptr with a nameable type.
struct UfbxSceneDeleter {
  void operator()(ufbx_scene* scene) const {
    ufbx_free_scene(scene);
  }
};

using UfbxScenePtr = std::unique_ptr<ufbx_scene, UfbxSceneDeleter>;

// Load a ufbx scene from a byte buffer with the load options every FBX loader uses, and
// optionally strip namespaces. Animations are ignored unless loadAnim is set. The result is never
// null; a scene that cannot be read throws.
UfbxScenePtr loadUfbxScene(
    const std::span<const std::byte> inputData,
    const bool loadAnim,
    const bool stripNamespaces) {
  ufbx_load_opts opts = {};
  opts.file_format = UFBX_FILE_FORMAT_FBX;
  // Read the data as the file stores it: no axis or unit conversion, no fixes for the quirks of
  // exporters, the nodes outside the hierarchy of the scene kept outside it, skin clusters without
  // a bone kept, and an index out of range given as no index, so that the loader's own checks of
  // the raw arrays decide.
  opts.disable_quirks = true;
  opts.connect_broken_elements = true;
  opts.allow_nodes_out_of_root = true;
  opts.index_error_handling = UFBX_INDEX_ERROR_HANDLING_NO_INDEX;
  // The loader reads the class of each model and the raw arrays of meshes, skins, blend shapes and
  // curves from the file's elements (see findChild()).
  opts.retain_dom = true;
  opts.ignore_embedded = true;
  opts.skip_skin_vertices = true;
  opts.skip_mesh_parts = true;
  opts.ignore_animation = !loadAnim;
  ufbx_error error;
  UfbxScenePtr scene(ufbx_load_memory(inputData.data(), inputData.size(), &opts, &error));
  if (scene == nullptr) {
    MT_THROW(
        "Error reading FBX scene data. Error: {}{}{}",
        toView(error.description),
        error.info_length > 0 ? ": " : "",
        std::string_view(error.info, error.info_length));
  }

  if (stripNamespaces) {
    // Strip all namespaces from all element names in the scene
    for (ufbx_element* element : scene->elements) {
      stripNamespace(*element);
    }
  }

  return scene;
}

// The frame rate of the time mode in the global settings at the top of the file, the custom frame
// rate for the custom time mode, or -1 without such settings or for an unknown time mode.
float sceneFrameRate(const ufbx_scene& scene) {
  // FBX 6 files keep their global settings under Objects, not at the top of the file.
  if (ufbx_dom_find(scene.dom_root, "GlobalSettings") == nullptr) {
    return -1.0f;
  }
  bool hasProperties = false;
  int64_t timeMode = 0;
  float customFrameRate = -1.0f;
  for (const ufbx_prop& prop : scene.settings.props.props) {
    if ((prop.flags & UFBX_PROP_FLAG_SYNTHETIC) != 0) {
      continue;
    }
    hasProperties = true;
    if (toView(prop.name) == "TimeMode") {
      timeMode = prop.value_int;
    } else if (toView(prop.name) == "CustomFrameRate") {
      customFrameRate = static_cast<float>(prop.value_real);
    }
  }
  if (!hasProperties) {
    return -1.0f;
  }
  switch (timeMode) {
    case 0:
      return 14.0f;
    case 1:
      return 120.0f;
    case 2:
      return 100.0f;
    case 3:
      return 60.0f;
    case 4:
      return 50.0f;
    case 5:
      return 48.0f;
    case 6:
    case 7:
      return 30.0f;
    case 8:
    case 9:
      return 29.9700262f;
    case 10:
      return 25.0f;
    case 11:
      return 24.0f;
    case 12:
      return 1000.0f;
    case 13:
      return 23.976f;
    case 14:
      return customFrameRate;
    case 15:
      return 96.0f;
    case 16:
      return 72.0f;
    case 17:
      return 60000.0f / 1001.0f;
    case 18:
      return 120000.0f / 1001.0f;
    default:
      return -1.0f;
  }
}

// The mesh nodes of the scene, the models of the class Mesh, in file order: ufbx orders the
// elements of the scene as the file does, but its node list by depth in the hierarchy.
std::vector<const ufbx_node*> collectMeshNodes(const ufbx_scene& scene) {
  std::vector<const ufbx_node*> meshes;
  for (const ufbx_element* element : scene.elements) {
    if (element->type != UFBX_ELEMENT_NODE) {
      continue;
    }
    const auto* node = reinterpret_cast<const ufbx_node*>(element);
    if (nodeType(*node) == NodeType::Mesh) {
      meshes.push_back(node);
    }
  }
  return meshes;
}

// Parse state for one loaded character: the skeleton and the meshes/skin/collision belonging to it.
// The multi-character loaders fill one of these per top-level skeleton or rigid object outside a
// skeleton; the singular loader fills a single one covering the whole scene, so both share the
// steps below.
struct FbxCharacterParse {
  Skeleton skeleton;
  std::vector<const ufbx_node*> jointFbxNodes;
  LocatorList locators;
  CollisionGeometry collision;
  Mesh mesh;
  std::unique_ptr<SkinWeights> skinWeights;
  BlendShape_p blendShape;
  TransformationList inverseBindPose;
  std::string name;
  std::string metadata;
  /// The rig as FbxBuilder stores it (see rigToJson()); empty when the file stores none.
  std::string rig;
};

// Recover the character's name, metadata and rig from its root joint node (see metadataFromFile()).
void fillNameAndMetadata(FbxCharacterParse& cp, bool fallbackToNodeName) {
  MT_CHECK(
      cp.jointFbxNodes.empty() || cp.jointFbxNodes.front() != nullptr,
      "FBX character has a null root joint node.");
  if (!cp.jointFbxNodes.empty()) {
    if (resolveProperty(*cp.jointFbxNodes.front(), "name") != nullptr) {
      cp.name = resolveStringProperty(*cp.jointFbxNodes.front(), "name");
    } else if (fallbackToNodeName) {
      cp.name = cp.jointFbxNodes.front()->name.data;
    }
    if (resolveProperty(*cp.jointFbxNodes.front(), "metadata") != nullptr) {
      cp.metadata =
          metadataFromFile(resolveStringProperty(*cp.jointFbxNodes.front(), "metadata"), "FBX");
    }
    if (resolveProperty(*cp.jointFbxNodes.front(), "rig") != nullptr) {
      cp.rig = resolveStringProperty(*cp.jointFbxNodes.front(), "rig");
    }
  }
}

// The multi-character loaders bind each joint at its rest pose, so that a reader that rebuilds the
// bind pose from the skeleton, such as the glTF loader, skins the character the same way. Joints
// that a skin cluster links to get the cluster's bind transform instead (see parseFbxCharacters).
void computeRestInverseBindPose(FbxCharacterParse& cp) {
  const SkeletonState restState(
      JointParameters::Zero(cp.skeleton.joints.size() * kParametersPerJoint),
      cp.skeleton,
      /*computeDeriv=*/false);
  cp.inverseBindPose.clear();
  cp.inverseBindPose.reserve(restState.jointState.size());
  for (const auto& jointState : restState.jointState) {
    cp.inverseBindPose.push_back(jointState.transform.toAffine3().inverse());
  }
}

void computeInverseBindPose(FbxCharacterParse& cp) {
  cp.inverseBindPose.reserve(cp.jointFbxNodes.size());
  for (const auto* jointNode : cp.jointFbxNodes) {
    Eigen::Affine3d mat = Eigen::Affine3d::Identity();
    if (jointNode != nullptr) {
      mat = globalTransform(*jointNode);
    }
    cp.inverseBindPose.push_back(mat.inverse().cast<float>());
  }
}

// Extract this character's joint-parameter motion from every animation stack of the scene, scoped
// to its own joints. An entry is empty when its stack animates none of this character's joints.
std::vector<MatrixXf> parseAnimationStacks(
    const ufbx_scene& scene,
    const FbxCharacterParse& cp,
    float frameRate,
    Permissive permissive) {
  std::vector<MatrixXf> motions;
  motions.reserve(animStacks(scene).size());
  for (const ufbx_anim_stack* stack : animStacks(scene)) {
    motions.emplace_back(
        parseAnimation(stack, cp.jointFbxNodes, cp.skeleton, frameRate, permissive));
  }
  return motions;
}

// Build a Character from a parsed character: updates the parse's mesh normals and moves its inverse
// bind pose out; the rest is copied. Shared by the singular and multi-character loaders. The
// character gets the rig stored in the file, or else `parameterTransform` without limits.
Character buildCharacterFromParse(
    FbxCharacterParse&& cp,
    KeepLocators keepLocators,
    const ParameterTransform& parameterTransform) {
  cp.mesh.updateNormals();
  // Order the locators and the collision geometry by parent joint, keeping the file order within a
  // joint, as the glTF loader does; parseSkeleton finds them in depth-first order, the locators of
  // a joint after those of its child joints. Collision shapes without a parent joint come first.
  std::vector<size_t> keys;
  keys.reserve(cp.locators.size());
  for (const Locator& locator : cp.locators) {
    keys.push_back(locator.parent);
  }
  applyOrder(cp.locators, stableSortOrder(keys));
  keys.clear();
  for (const CollisionPrimitive& shape : cp.collision) {
    keys.push_back(shape.parent == kInvalidIndex ? 0 : shape.parent + 1);
  }
  applyOrder(cp.collision, stableSortOrder(keys));
  Character character(
      cp.skeleton,
      parameterTransform,
      ParameterLimits(),
      keepLocators == KeepLocators::Yes ? cp.locators : LocatorList(),
      &cp.mesh,
      cp.skinWeights.get(),
      cp.collision.empty() ? nullptr : &cp.collision,
      nullptr,
      cp.blendShape,
      {}, // faceExpressionBlendShapes
      cp.name, // nameIn
      {}, // inverseBindPose
      {}, // skinnedLocators
      cp.metadata);
  if (!cp.rig.empty()) {
    // Files from other tools can have a property of this name for something else, so a rig that
    // momentum cannot read is not used, and the character keeps its parameter transform and limits.
    ParameterTransform parameterTransformBeforeRig = character.parameterTransform;
    ParameterLimits parameterLimitsBeforeRig = character.parameterLimits;
    try {
      rigFromJsonString(cp.rig, character);
    } catch (const std::exception& e) {
      MT_LOGW(
          "FBX character '{}' has a 'rig' property that momentum cannot read as a rig, so it is "
          "not used: {}",
          character.name,
          e.what());
      character.parameterTransform = std::move(parameterTransformBeforeRig);
      character.parameterLimits = std::move(parameterLimitsBeforeRig);
    }
  }
  character.resetJointMap();
  character.inverseBindPose = std::move(cp.inverseBindPose);
  character.physicalProperties =
      loadPhysicalPropertiesFromNodes(character.skeleton, cp.jointFbxNodes);
  return character;
}

std::tuple<Character, std::vector<MatrixXf>, float> loadUfbx(
    const std::span<const std::byte> inputData,
    KeepLocators keepLocators,
    bool loadAnim,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  const UfbxScenePtr scenePtr = loadUfbxScene(inputData, loadAnim, stripNamespaces);
  const ufbx_scene& scene = *scenePtr;

  // Singular load: every skeleton in the scene is merged into one character (unlike
  // parseFbxCharacters, which keeps each top-level skeleton and rigid object separate).
  FbxCharacterParse cp;
  std::tie(cp.skeleton, cp.jointFbxNodes, cp.locators, cp.collision) =
      parseSkeleton(scene.root_node, {}, permissive);
  fillNameAndMetadata(cp, /*fallbackToNodeName=*/false);
  // A stored rig belongs to the skeleton of one character, so a scene with several skeletons, which
  // this loader merges, gets none.
  if (std::ranges::count(cp.skeleton.joints, kInvalidIndex, &Joint::parent) != 1) {
    cp.rig.clear();
  }
  computeInverseBindPose(cp);

  // Likewise, every mesh in the scene belongs to that one character.
  for (const ufbx_node* mesh : collectMeshNodes(scene)) {
    parseSkinnedModel(
        mesh,
        cp.jointFbxNodes,
        cp.mesh,
        cp.skinWeights,
        cp.inverseBindPose,
        cp.blendShape,
        permissive,
        loadBlendShapes);
  }

  std::vector<MatrixXf> jointParamMotions;
  if (loadAnim) {
    jointParamMotions = parseAnimationStacks(scene, cp, sceneFrameRate(scene), permissive);
  }

  const auto parameterTransform =
      ParameterTransform::empty(cp.skeleton.joints.size() * kParametersPerJoint);
  return {
      buildCharacterFromParse(std::move(cp), keepLocators, parameterTransform),
      jointParamMotions,
      sceneFrameRate(scene)};
}

// The character, and the joint within it, of each parsed character's joint nodes.
struct JointOwner {
  size_t character = kInvalidIndex;
  size_t joint = kInvalidIndex;
};
using JointOwnerMap = std::unordered_map<const ufbx_node*, JointOwner>;

JointOwnerMap buildJointOwnerMap(std::span<const FbxCharacterParse> characters) {
  JointOwnerMap jointOwner;
  size_t iChar = 0;
  for (const auto& character : characters) {
    size_t iJoint = 0;
    for (const auto* jointNode : character.jointFbxNodes) {
      jointOwner.emplace(jointNode, JointOwner{.character = iChar, .joint = iJoint++});
    }
    ++iChar;
  }
  return jointOwner;
}

// The character a scene mesh belongs to. A skinned mesh belongs to the character that one of its
// skin clusters links to (joint is then kInvalidIndex); an unskinned mesh moves rigidly with the
// nearest joint at or above its node. Both fields are kInvalidIndex when there is no owner.
JointOwner findMeshOwner(const ufbx_node& meshNode, const JointOwnerMap& jointOwner) {
  const auto* skin = lastDeformer(meshNode.mesh->skin_deformers);
  if (skin != nullptr) {
    // The first cluster's link can be null or outside every character while a later one resolves.
    for (const ufbx_skin_cluster* cluster : skin->clusters) {
      const auto it = jointOwner.find(cluster->bone_node);
      if (it != jointOwner.end()) {
        return {.character = it->second.character, .joint = kInvalidIndex};
      }
    }
    return {};
  }

  for (const ufbx_node* node = &meshNode; node != nullptr; node = node->parent) {
    const auto it = jointOwner.find(node);
    if (it != jointOwner.end()) {
      return it->second;
    }
  }
  return {};
}

// Whether `node` is a mesh node without a skin, which moves rigidly with its node.
bool isRigidMesh(const ufbx_node& node) {
  if (nodeType(node) != NodeType::Mesh) {
    return false;
  }
  return node.mesh != nullptr && lastDeformer(node.mesh->skin_deformers) == nullptr;
}

// Collect the nodes that each root a character, descending through grouping null nodes: every
// limb node that roots a skeleton, and every unskinned mesh outside a skeleton, which is a rigid
// object such as one written by FbxBuilder::addAnimatedMesh.
void collectCharacterRootObjects(const ufbx_node& node, std::vector<const ufbx_node*>& roots) {
  for (const ufbx_node* child : linkedNodes(node)) {
    const auto type = nodeType(*child);
    if (type == NodeType::Limb || isRigidMesh(*child)) {
      roots.push_back(child);
    } else if (type == NodeType::Null) {
      collectCharacterRootObjects(*child, roots);
    }
  }
}

// Parse every character of the scene into its own FbxCharacterParse: one per skeleton root and one
// per rigid object (a one-joint skeleton on the mesh node). Each scene mesh goes to the character
// that owns it. The scene must outlive the result, which points into it.
std::vector<FbxCharacterParse> parseFbxCharacters(
    const ufbx_scene& scene,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes) {
  // Parsing each skeleton from its own root object, rather than by name, keeps two same-named roots
  // from merging into one skeleton.
  std::vector<const ufbx_node*> rootObjects;
  collectCharacterRootObjects(*scene.root_node, rootObjects);
  std::vector<FbxCharacterParse> characters;
  characters.reserve(rootObjects.size());
  for (const ufbx_node* root : rootObjects) {
    FbxCharacterParse cp;
    if (isRigidMesh(*root)) {
      cp.skeleton.joints.push_back(createJoint(*root, kInvalidIndex, permissive));
      cp.jointFbxNodes.push_back(root);
    } else {
      parseSkeleton(
          root,
          kInvalidIndex,
          cp.skeleton,
          cp.jointFbxNodes,
          cp.collision,
          cp.locators,
          permissive);
    }
    if (cp.jointFbxNodes.empty()) {
      continue;
    }

    fillNameAndMetadata(cp, /*fallbackToNodeName=*/true);
    computeRestInverseBindPose(cp);
    characters.push_back(std::move(cp));
  }

  const JointOwnerMap jointOwner = buildJointOwnerMap(characters);
  const std::vector<const ufbx_node*> meshes = collectMeshNodes(scene);
  // Set the bind transforms that skin clusters give their joints before any mesh is parsed: a rigid
  // mesh is bound with its joint's final bind transform, whatever the mesh order.
  for (const ufbx_node* mesh : meshes) {
    const ufbx_skin_deformer* skin =
        mesh->mesh != nullptr ? lastDeformer(mesh->mesh->skin_deformers) : nullptr;
    for (size_t c = 0; skin != nullptr && c < skin->clusters.count; ++c) {
      const ufbx_skin_cluster* cluster = skin->clusters.data[c];
      const auto it = jointOwner.find(cluster->bone_node);
      if (it != jointOwner.end()) {
        characters.at(it->second.character).inverseBindPose.at(it->second.joint) =
            clusterInverseBind(*cluster);
      }
    }
  }
  // collectClusterWeights writes these transforms again, mesh by mesh, and ends with the same
  // values. When two clusters give one joint different transforms, the value at a rigid mesh's
  // place in the mesh order is not the final one, so rigid meshes are bound with these values.
  std::vector<TransformationList> finalInverseBindPose;
  finalInverseBindPose.reserve(characters.size());
  for (const auto& cp : characters) {
    finalInverseBindPose.push_back(cp.inverseBindPose);
  }
  for (const ufbx_node* mesh : meshes) {
    if (mesh->mesh == nullptr) {
      continue;
    }
    const JointOwner owner = findMeshOwner(*mesh, jointOwner);
    if (owner.character == kInvalidIndex) {
      MT_THROW_IF(
          permissive == Permissive::No,
          "FBX mesh '{}' belongs to no character: its skin links to no joint, or no joint is above "
          "it. Load in permissive mode to skip it.",
          mesh->name.data);
      MT_LOGW(
          "Skipping FBX mesh '{}': unable to determine which character it belongs to.",
          mesh->name.data);
      continue;
    }
    auto& cp = characters.at(owner.character);
    std::optional<RigidBinding> rigid;
    if (owner.joint != kInvalidIndex) {
      rigid = RigidBinding{
          .joint = owner.joint,
          .inverseBind = finalInverseBindPose.at(owner.character).at(owner.joint)};
    }
    try {
      parseSkinnedModel(
          mesh,
          cp.jointFbxNodes,
          cp.mesh,
          cp.skinWeights,
          cp.inverseBindPose,
          cp.blendShape,
          permissive,
          loadBlendShapes,
          rigid);
    } catch (const std::exception& e) {
      MT_THROW(
          "Failed to parse FBX mesh '{}' for character '{}': {}",
          mesh->name.data,
          cp.name,
          e.what());
    }
  }

  return characters;
}

// The multi-character loaders give each character without a stored rig an identity parameter
// transform, so that its joint-parameter motion is also valid model-parameter motion.
Character buildMultiCharacterFromParse(FbxCharacterParse&& cp, KeepLocators keepLocators) {
  const auto parameterTransform = ParameterTransform::identity(cp.skeleton.getJointNames());
  return buildCharacterFromParse(std::move(cp), keepLocators, parameterTransform);
}

// Load every character of the scene. With loadAnim, each character also gets one joint-parameter
// motion per animation stack; without it, the animation curves are not loaded and every character
// gets no motion.
std::tuple<std::vector<std::pair<Character, std::vector<MatrixXf>>>, float> loadCharactersWithTakes(
    const std::span<const std::byte> inputData,
    KeepLocators keepLocators,
    bool loadAnim,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  const UfbxScenePtr scene = loadUfbxScene(inputData, loadAnim, stripNamespaces);
  std::vector<FbxCharacterParse> characters =
      parseFbxCharacters(*scene, permissive, loadBlendShapes);
  const float frameRate = sceneFrameRate(*scene);

  std::vector<std::pair<Character, std::vector<MatrixXf>>> result;
  result.reserve(characters.size());
  for (auto& cp : characters) {
    // The scene's characters share the stacks; each character reads the curves on its own joints.
    auto takes = loadAnim ? parseAnimationStacks(*scene, cp, frameRate, permissive)
                          : std::vector<MatrixXf>();
    result.emplace_back(
        buildMultiCharacterFromParse(std::move(cp), keepLocators), std::move(takes));
  }
  return {std::move(result), frameRate};
}

} // namespace

std::vector<Character> loadUfbxCharacters(
    const std::span<const std::byte> inputData,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  auto characters = std::get<0>(loadCharactersWithTakes(
      inputData, keepLocators, /*loadAnim=*/false, permissive, loadBlendShapes, stripNamespaces));
  std::vector<Character> result;
  result.reserve(characters.size());
  for (auto& entry : characters) {
    result.push_back(std::move(entry.first));
  }
  return result;
}

std::vector<Character> loadUfbxCharacters(
    const filesystem::path& inputPath,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  auto buffer = readFileToBuffer(inputPath);
  return loadUfbxCharacters(
      gsl::as_bytes(gsl::make_span(buffer)),
      keepLocators,
      permissive,
      loadBlendShapes,
      stripNamespaces);
}

std::tuple<std::vector<std::pair<Character, std::vector<MatrixXf>>>, float>
loadUfbxCharactersWithMotion(
    const std::span<const std::byte> inputData,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  return loadCharactersWithTakes(
      inputData, keepLocators, /*loadAnim=*/true, permissive, loadBlendShapes, stripNamespaces);
}

std::tuple<std::vector<std::pair<Character, std::vector<MatrixXf>>>, float>
loadUfbxCharactersWithMotion(
    const filesystem::path& inputPath,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  auto buffer = readFileToBuffer(inputPath);
  return loadUfbxCharactersWithMotion(
      gsl::as_bytes(gsl::make_span(buffer)),
      keepLocators,
      permissive,
      loadBlendShapes,
      stripNamespaces);
}

Character loadUfbxCharacter(
    const std::span<const std::byte> inputData,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  auto [character, motion, fps] =
      loadUfbx(inputData, keepLocators, false, permissive, loadBlendShapes, stripNamespaces);
  return character;
}

Character loadUfbxCharacter(
    const filesystem::path& path,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  auto buffer = readFileToBuffer(path);
  return loadUfbxCharacter(
      gsl::as_bytes(gsl::make_span(buffer)),
      keepLocators,
      permissive,
      loadBlendShapes,
      stripNamespaces);
}

std::tuple<Character, std::vector<MatrixXf>, float> loadUfbxCharacterWithMotion(
    std::span<const std::byte> inputData,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  return loadUfbx(inputData, keepLocators, true, permissive, loadBlendShapes, stripNamespaces);
}

std::tuple<Character, std::vector<MatrixXf>, float> loadUfbxCharacterWithMotion(
    const filesystem::path& inputPath,
    KeepLocators keepLocators,
    Permissive permissive,
    LoadBlendShapes loadBlendShapes,
    bool stripNamespaces) {
  auto buffer = readFileToBuffer(inputPath);
  return loadUfbxCharacterWithMotion(
      gsl::as_bytes(gsl::make_span(buffer)),
      keepLocators,
      permissive,
      loadBlendShapes,
      stripNamespaces);
}

MarkerSequence loadUfbxMarkerSequence(std::span<const std::byte> inputData, bool stripNamespaces) {
  // Markers need the animation curves, so load with animations enabled.
  const UfbxScenePtr scene = loadUfbxScene(inputData, /*loadAnim=*/true, stripNamespaces);
  return parseMarkerSequence(scene.get(), scene->root_node, sceneFrameRate(*scene));
}

MarkerSequence loadUfbxMarkerSequence(const filesystem::path& filename, bool stripNamespaces) {
  auto buffer = readFileToBuffer(filename);
  return loadUfbxMarkerSequence(gsl::as_bytes(gsl::make_span(buffer)), stripNamespaces);
}

} // namespace momentum
