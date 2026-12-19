/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "pymomentum/geometry/array_blend_shape.h"
#include "pymomentum/geometry/array_joint_parameters_to_positions.h"
#include "pymomentum/geometry/array_kd_tree.h"
#include "pymomentum/geometry/array_mppca.h"
#include "pymomentum/geometry/array_parameter_transform.h"
#include "pymomentum/geometry/array_skeleton_state.h"
#include "pymomentum/geometry/array_vertex_normals.h"
#include "pymomentum/geometry/character_pybind.h"
#include "pymomentum/geometry/fbx_builder_pybind.h"
#include "pymomentum/geometry/gltf_builder_pybind.h"
#include "pymomentum/geometry/limit_pybind.h"
#include "pymomentum/geometry/locators_pybind.h"
#include "pymomentum/geometry/logging_pybind.h"
#include "pymomentum/geometry/mesh_pybind.h"
#include "pymomentum/geometry/momentum_geometry.h"
#include "pymomentum/geometry/momentum_io.h"
#include "pymomentum/geometry/parameter_transform_pybind.h"
#include "pymomentum/geometry/sdf_collider_pybind.h"
#include "pymomentum/geometry/skeleton_pybind.h"
#include "pymomentum/geometry/skin_weights_pybind.h"
#include "pymomentum/geometry/support_contacts_pybind.h"
#include "pymomentum/geometry/texture_classification.h"
#include "pymomentum/python_utility/eigen_quaternion.h"

#include <momentum/character/blend_shape.h>
#include <momentum/character/character.h>
#include <momentum/character/character_utility.h>
#include <momentum/character/collision_geometry.h>
#include <momentum/character/fwd.h>
#include <momentum/character/inverse_parameter_transform.h>
#include <momentum/character/joint.h>
#include <momentum/character/locator.h>
#include <momentum/character/sdf_collision_geometry.h>
#include <momentum/character/skeleton.h>
#include <momentum/character/skeleton_state.h>
#include <momentum/character/skin_weights.h>
#include <momentum/io/fbx/fbx_io.h>
#include <momentum/io/file_save_options.h>
#include <momentum/io/gltf/gltf_io.h>
#include <momentum/io/legacy_json/legacy_json_io.h>
#include <momentum/io/marker/coordinate_system.h>
#include <momentum/io/obj/obj_io.h>
#include <momentum/io/shape/blend_shape_io.h>
#include <momentum/io/skeleton/locator_io.h>
#include <momentum/math/intersection.h>
#include <momentum/math/mesh.h>
#include <momentum/math/mppca.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <Eigen/Core>

#include <algorithm>
#include <limits>

#include <fmt/format.h>

namespace py = pybind11;
namespace mm = momentum;

using namespace pymomentum;

namespace {

using OptionalTransformArray =
    std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>>;

Eigen::Matrix4f collisionTransformFromPython(const OptionalTransformArray& transformation) {
  if (!transformation.has_value()) {
    return Eigen::Matrix4f::Identity();
  }

  const auto& array = transformation.value();
  MT_THROW_IF(
      array.ndim() != 2 || array.shape(0) != 4 || array.shape(1) != 4,
      "Expected collision primitive transformation to have shape (4, 4)");

  Eigen::Matrix4f matrix;
  const auto values = array.unchecked<2>();
  for (Eigen::Index row = 0; row < 4; ++row) {
    for (Eigen::Index col = 0; col < 4; ++col) {
      matrix(row, col) = values(row, col);
    }
  }
  return matrix;
}

int collisionParentToPython(size_t parent) {
  if (parent == mm::kInvalidIndex) {
    return -1;
  }
  MT_THROW_IF(
      parent > static_cast<size_t>(std::numeric_limits<int>::max()),
      "Collision primitive parent index {} cannot be represented as a Python int",
      parent);
  return static_cast<int>(parent);
}

} // namespace

PYBIND11_MODULE(geometry, m) {
  // TODO more explanation
  m.doc() = "Geometry and forward kinematics for momentum models.  ";
  m.attr("__name__") = "pymomentum.geometry";

  // Import the axel module so pybind11 can resolve axel types
  // (e.g. axel::SignedDistanceField<float> used by SDFCollider).
  py::module_::import("pymomentum.axel");

  m.attr("PARAMETERS_PER_JOINT") = mm::kParametersPerJoint;

  py::enum_<mm::FbxUpVector>(m, "FbxUpVector")
      .value("XAxis", mm::FbxUpVector::XAxis)
      .value("YAxis", mm::FbxUpVector::YAxis)
      .value("ZAxis", mm::FbxUpVector::ZAxis);

  py::enum_<mm::UpVector>(m, "UpVector")
      .value("X", mm::UpVector::X)
      .value("Y", mm::UpVector::Y)
      .value("Z", mm::UpVector::Z);

  py::enum_<mm::FbxFrontVector>(m, "FbxFrontVector")
      .value("ParityEven", mm::FbxFrontVector::ParityEven)
      .value("ParityOdd", mm::FbxFrontVector::ParityOdd);

  py::enum_<mm::FbxCoordSystem>(m, "FbxCoordSystem")
      .value("RightHanded", mm::FbxCoordSystem::RightHanded)
      .value("LeftHanded", mm::FbxCoordSystem::LeftHanded);

  py::enum_<mm::LocatorSpace>(
      m,
      "LocatorSpace",
      "Coordinate space used when writing locators to a .locators file. "
      "Global writes forward-kinematically-computed world-space positions "
      "(useful for authoring in Maya/Blender without parenting). "
      "Local writes raw joint-space offsets (useful for transferring locators between models).")
      .value("Global", mm::LocatorSpace::Global)
      .value("Local", mm::LocatorSpace::Local);

  // =====================================================
  // momentum::GltfFileFormat enum
  // Must be defined before FileSaveOptions since FileSaveOptions uses it
  // =====================================================
  py::enum_<mm::GltfFileFormat>(m, "GltfFileFormat")
      .value("Auto", mm::GltfFileFormat::Auto)
      .value("Binary", mm::GltfFileFormat::Binary)
      .value("Ascii", mm::GltfFileFormat::Ascii);

  // =====================================================
  // momentum::GltfAnimationInterpolation enum
  // Must be defined before FileSaveOptions since FileSaveOptions uses it
  // =====================================================
  py::enum_<mm::GltfAnimationInterpolation>(
      m,
      "GltfAnimationInterpolation",
      "How GLTF animation samplers interpolate between their keys (default: Step). The values "
      "at the keys are the same either way; Linear lets readers that evaluate between frames "
      "see the motion.")
      .value("Step", mm::GltfAnimationInterpolation::Step, "Hold each key until the next one.")
      .value(
          "Linear",
          mm::GltfAnimationInterpolation::Linear,
          "Interpolate between keys (slerp for rotations).");

  // We need to forward-declare classes so that if we refer to them they get
  // typed correctly; otherwise we end up with "momentum::Locator" in the
  // docstrings/type descriptors.
  auto characterClass = py::class_<mm::Character>(
      m, "Character", "A complete momentum character including its skeleton and mesh.");
  auto parameterTransformClass = py::class_<mm::ParameterTransform>(
      m,
      "ParameterTransform",
      "Maps reduced model parameters to full joint parameters for character animation. "
      "This class handles the transformation from a compact set of model parameters "
      "(typically ~50) used in optimization to the full 7*nJoints parameters needed "
      "for skeleton posing.");
  auto inverseParameterTransformClass = py::class_<mm::InverseParameterTransform>(
      m,
      "InverseParameterTransform",
      "Inverse parameter transform that maps from full joint parameters back to "
      "reduced model parameters. Used for fitting model parameters to existing "
      "joint parameter data.");
  auto meshClass = py::class_<mm::Mesh>(
      m,
      "Mesh",
      "A 3D mesh containing vertices, faces, normals, and optional texture coordinates. "
      "Supports triangular meshes with additional data like vertex colors, confidence values, "
      "and line segments for wireframe rendering.");
  auto jointClass = py::class_<mm::Joint>(
      m,
      "Joint",
      "A single joint in a character skeleton. Contains the joint's name, parent relationship, "
      "pre-rotation, and translation offset from its parent joint.");
  auto skeletonClass = py::class_<mm::Skeleton>(
      m,
      "Skeleton",
      "A hierarchical skeleton structure containing joints with parent-child relationships. "
      "Each joint has a name, parent index, pre-rotation, and translation offset. "
      "Used for character animation and forward kinematics.");
  auto skinWeightsClass = py::class_<mm::SkinWeights>(
      m,
      "SkinWeights",
      "Linear blend skinning weights that define how mesh vertices are influenced by skeleton joints. "
      "Contains weight values and joint indices for each vertex, enabling smooth deformation "
      "of the mesh during character animation.");
  auto locatorClass = py::class_<mm::Locator>(
      m,
      "Locator",
      "A 3D point attached to a skeleton joint used for inverse kinematics constraints. "
      "Locators define target positions that the character should reach during pose optimization, "
      "with configurable weights and axis locks for fine-grained control.");
  auto skinnedLocatorClass = py::class_<mm::SkinnedLocator>(
      m,
      "SkinnedLocator",
      "A locator whose position is skinned by a blend of several joints, like a mesh vertex. "
      "Unlike a :class:`Locator`, which is rigidly attached to a single joint, a skinned locator "
      "is defined in the character's rest pose and models e.g. a motion capture marker attached "
      "to the skin, where blending several joint transforms is more accurate.");
  auto blendShapeBaseClass = py::class_<mm::BlendShapeBase, std::shared_ptr<mm::BlendShapeBase>>(
      m,
      "BlendShapeBase",
      "A blend shape basis for facial expressions. "
      "Contains a set of shape vectors that can be linearly "
      "combined to create different facial expressions.");
  auto blendShapeClass =
      py::class_<mm::BlendShape, mm::BlendShapeBase, std::shared_ptr<mm::BlendShape>>(
          m,
          "BlendShape",
          "A blend shape basis for identity corrective shapes. "
          "Contains a base mesh and a set of shape vectors that can be linearly "
          "combined to create different body shape variations.");
  auto capsuleClass = py::class_<mm::TaperedCapsule>(
      m,
      "TaperedCapsule",
      "A tapered capsule primitive used for collision detection and physics simulation. "
      "Represents a capsule with potentially different radii at each end, attached to a skeleton joint.");
  auto ellipsoidClass = py::class_<mm::CollisionEllipsoid>(
      m,
      "Ellipsoid",
      "An ellipsoid primitive used for collision detection and physics simulation. "
      "Represents an oriented ellipsoid attached to a skeleton joint.");
  auto boxClass = py::class_<mm::CollisionBox>(
      m,
      "Box",
      "A box primitive used for collision detection and physics simulation. "
      "Represents an oriented box attached to a skeleton joint.");
  py::class_<mm::SDFColliderT<float>> sdfColliderClass = py::class_<mm::SDFColliderT<float>>(
      m,
      "SDFCollider",
      "An SDF collider attached to a skeleton joint for collision detection. "
      "Contains a signed distance field volume positioned relative to a parent joint, "
      "used for mesh-to-SDF collision detection during character solving.");
  auto markerClass = py::class_<mm::Marker>(
      m,
      "Marker",
      "A 3D marker used in motion capture systems. Contains position data and occlusion status "
      "for tracking points on subjects during motion capture recording.");
  auto markerSequenceClass = py::class_<mm::MarkerSequence>(
      m,
      "MarkerSequence",
      "A sequence of motion capture marker data over time. Contains marker positions "
      "and occlusion status for each frame, along with frame rate information.");
  auto fbxCoordSystemInfoClass = py::class_<mm::FbxCoordSystemInfo>(
      m,
      "FbxCoordSystemInfo",
      "FBX coordinate system information containing up vector, front vector, and handedness. "
      "Used when importing/exporting FBX files to ensure proper coordinate system conversion.");
  auto parameterLimitClass = py::class_<mm::ParameterLimit>(
      m,
      "ParameterLimit",
      "A constraint on model or joint parameters used to enforce realistic poses. "
      "Supports various limit types including min/max bounds, linear relationships, "
      "ellipsoid constraints, and half-plane constraints.");
  auto fileSaveOptionsClass = py::class_<mm::FileSaveOptions>(
      m,
      "FileSaveOptions",
      "Unified options for saving files in both FBX and GLTF formats. "
      "This struct consolidates save options that were previously scattered across "
      "multiple function parameters. Format-specific options (e.g., FBX coordinate "
      "system, GLTF extensions) are included but only used by their respective formats.");
  auto characterMassScaleClass = py::enum_<mm::CharacterMassScale>(
      m, "CharacterMassScale", "Physical mass scaling policy used when scaling a Character.");
  auto jointPhysicalPropertiesClass = py::class_<mm::JointPhysicalProperties>(
      m,
      "JointPhysicalProperties",
      "Physical mass properties for one skeleton joint. Length-valued fields use "
      "Momentum units: centimeters for offsets and kilogram-centimeters squared "
      "for inertia.");

  blendShapeBaseClass
      .def_property_readonly(
          "shape_vectors",
          [](const mm::BlendShapeBase& blendShape) -> py::array_t<float> {
            const Eigen::MatrixXf& shapeVectors = blendShape.getShapeVectors();
            const Eigen::Index nVerts = shapeVectors.rows() / 3;
            MT_THROW_IF(shapeVectors.rows() % 3 != 0, "Invalid blend shape basis.");
            py::array_t<float> result(std::vector<ptrdiff_t>{shapeVectors.cols(), nVerts, 3});
            py::buffer_info buf = result.request();
            memcpy(buf.ptr, shapeVectors.data(), result.nbytes());
            return result;
          },
          ":return: The shape vectors of the blend shape solver.")
      .def_property_readonly(
          "n_shapes",
          [](const mm::BlendShapeBase& blendShape) { return blendShape.shapeSize(); },
          "Number of shapes in the blend shape basis.")
      .def_property_readonly(
          "shape_names",
          [](const mm::BlendShapeBase& blendShape) { return blendShape.getShapeNames(); },
          "Names of the shapes in the blend shape basis.")
      .def_property_readonly(
          "n_vertices",
          [](const mm::BlendShapeBase& blendShape) { return blendShape.modelSize(); },
          "Number of vertices in the mesh.")
      .def_static(
          "from_bytes",
          &loadBlendShapeBaseFromBytes,
          R"(Load blend shape basis (shape vectors) from bytes in memory.

:param blend_shape_bytes: A chunk of bytes containing the blend shape vectors.
:param num_expected_shapes: Trim the shape basis if it contains more shapes than this.  Pass -1 (the default) to leave the shapes untouched.
:param num_expected_vertices: Trim the shape basis if it contains more vertices than this.  Pass -1 (the default) to leave the shapes untouched.
:return: a :class:`BlendShapeBase`.)",
          py::arg("blend_shape_bytes"),
          py::arg("num_expected_shapes") = -1,
          py::arg("num_expected_vertices") = -1)
      .def(
          "to_bytes",
          &saveBlendShapeBaseToBytes,
          R"(Save a blend shape basis (shape vectors) to bytes in memory.)")
      .def(
          "save",
          &saveBlendShapeBaseToFile,
          R"(Save a blend shape basis (shape vectors) to a file.)",
          py::arg("path"))
      .def_static(
          "from_tensors",
          &loadBlendShapeBaseFromTensors,
          R"(Create a blend shape basis (shape vectors) from numpy.ndarray.

:param shape_vectors: A [nShapes x nPts x 3] ndarray containing the blend shape basis.
:param shape_names: An optional list of shape names.
:return: a :class:`BlendShapeBase`.)",
          py::arg("shape_vectors"),
          py::arg("shape_names") = std::vector<std::string>())
      .def(
          "compute_shape",
          &computeBlendShapeArray,
          R"(Apply the blend shape coefficients to compute the rest shape.

The resulting shape is equal to a linear combination of the shape vectors (plus the base shape, if it is a BlendShape object).

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

:param coefficients: A numpy array of shape [..., n_shapes] containing blend shape coefficients.
:return: A [..., n_vertices, 3] numpy array containing the vertex positions.)",
          py::arg("coefficients"));

  blendShapeClass
      .def_property_readonly(
          "base_shape",
          [](const mm::BlendShape& blendShape) {
            return pymomentum::asArray(blendShape.getBaseShape());
          },
          ":return: The base shape of the blend shape solver.")
      .def_static(
          "load",
          &loadBlendShapeFromFile,
          R"(Load a blend shape basis from a file.

:param path: The path to a blend shape file.
:param num_expected_shapes: Trim the shape basis if it contains more shapes than this.  Pass -1 (the default) to leave the shapes untouched.
:param num_expected_vertices: Trim the shape basis if it contains more vertices than this.  Pass -1 (the default) to leave the shapes untouched.
:return: A :class:`BlendShape`.)",
          py::arg("path"),
          py::arg("num_expected_shapes") = -1,
          py::arg("num_expected_vertices") = -1)
      .def_static(
          "from_bytes",
          &loadBlendShapeFromBytes,
          R"(Load a blend shape basis from bytes in memory.

:param blend_shape_bytes: A chunk of bytes containing the blend shape basis.
:param num_expected_shapes: Trim the shape basis if it contains more shapes than this.  Pass -1 (the default) to leave the shapes untouched.
:param num_expected_vertices: Trim the shape basis if it contains more vertices than this.  Pass -1 (the default) to leave the shapes untouched.
:return: a :class:`BlendShape`.)",
          py::arg("blend_shape_bytes"),
          py::arg("num_expected_shapes") = -1,
          py::arg("num_expected_vertices") = -1)
      .def("to_bytes", &saveBlendShapeToBytes, R"(Save a blend shape basis to bytes in memory.)")
      .def("save", &saveBlendShapeToFile, R"(Save a blend shape basis to a file.)", py::arg("path"))
      .def_static(
          "from_tensors",
          &loadBlendShapeFromTensors,
          R"(Create a blend shape basis from numpy.ndarrays.

:param base_shape: A [nPts x 3] ndarray containing the base shape.
:param shape_vectors: A [nShapes x nPts x 3] ndarray containing the blend shape basis.
:param shape_names: An optional list of shape names.
:return: a :class:`BlendShape`.)",
          py::arg("base_shape"),
          py::arg("shape_vectors"),
          py::arg("shape_names") = std::vector<std::string>())
      .def("__repr__", [](const mm::BlendShape& bs) {
        return fmt::format("BlendShape(shapes={}, vertices={})", bs.shapeSize(), bs.modelSize());
      });

  // =====================================================
  // momentum::Mppca
  // - Mppca()
  // - Mppca(pi, mu, W, sigma2, names)
  // - numModels
  // - dimension
  // - names
  // - getModel(iModel)
  // =====================================================
  py::class_<mm::Mppca, std::shared_ptr<mm::Mppca>>(
      m,
      "Mppca",
      R"(Probability distribution over poses, used by the PosePriorErrorFunction.
Currently contains a mixture of probabilistic PCA models.

Each PPCA model is a Gaussian with mean mu and covariance (sigma^2*I + W*W^T).
)")
      .def(py::init())
      .def(
          py::init(&createMppcaModel),
          R"(Construct an Mppca model from numpy arrays.
:param pi: The (nModels) mixture weights
:param mu: The (nModels x dimension) mean vectors.
:param W: The (nModels x dimension x nParams) weight matrices.
:param sigma2: The (nModels) squared sigma uniform variance parameters.
:param names: The (nDimension) names of the affected parameters.
)",
          py::arg("pi"),
          py::arg("mu"),
          py::arg("W"),
          py::arg("sigma"),
          py::arg("names"))
      .def_readonly(
          "n_mixtures",
          &mm::Mppca::p,
          R"(The number of individual Gaussians in the mixture model.)")
      .def_readonly("n_dimension", &mm::Mppca::d, R"(The dimension of the parameter space.)")
      .def_readonly("names", &mm::Mppca::names, R"(The names of the parameters.)")
      .def(
          "to_arrays",
          &mppcaToArrays,
          R"(Return the parameters defining the mixture of probabilistic PCA models.

Each PPCA model a Gaussian N(mu, cov) where the covariance matrix is
(sigma*sigma*I + W * W^T).  pi is the mixture weight for this particular Gaussian.

Note that mu is a vector of length :meth:`dimension` and W is a matrix of dimension :meth:`dimension` x q
where q is the dimensionality of the PCA subspace.

The resulting arrays are as follows:

* pi: a [n]-dimensional array containing the mixture weights.  It sums to 1.
* mu: a [n x d]-dimensional array containing the mean pose for each mixture.
* weights: a [n x q x d]-dimensional array containing the q vectors spanning the PCA space.
* sigma: a [n]-dimensional array containing the uniform part of the covariance matrix.
* param_idx: a [d]-dimensional array containing the indices of the parameters.

:param parameter_transform: An optional parameter transform used to map the parameters; if not present, then the param_idx array will be empty.
:return: a tuple (pi, mean, weights, sigma, param_idx) for the Probabilistic PCA model.)",
          py::arg("parameter_transform") = std::optional<const mm::ParameterTransform*>())
      .def(
          "get_mixture",
          &getMppcaModel,
          R"(Return the parameters of a single PPCA model in the mixture.

The covariance of the returned Gaussian is ``sigma2 * I + W @ W.T``.

:param i_model: Index of the mixture component, in ``[0, n_mixtures)``.
:return: A tuple ``(pi, mu, W, sigma2)``: the mixture weight, the (dimension) mean, the (dimension x q) PCA basis and the *squared* uniform variance.)",
          py::arg("i_model"))
      .def_static(
          "load",
          &loadPosePriorFromFile,
          "Load a mixture PCA model (e.g. poseprior.mppca).",
          py::arg("mppca_filename"))
      .def_static(
          "save",
          &savePosePriorToFile,
          "Save a mixture PCA model to file (e.g. poseprior.mppca).",
          py::arg("mppca"),
          py::arg("mppca_filename"))
      .def_static(
          "from_bytes",
          &loadPosePriorFromBytes,
          "Load a mixture PCA model (e.g. poseprior.mppca).",
          py::arg("mppca_bytes"))
      .def("__repr__", [](const mm::Mppca& mppca) {
        return fmt::format("Mppca(mixtures={}, dimension={})", mppca.p, mppca.d);
      });

  // Class TaperedCapsule, defining the properties:
  //    transformation
  //    radius
  //    parent
  //    length
  capsuleClass
      .def(
          py::init<>([](int parent,
                        const OptionalTransformArray& transformation,
                        const std::optional<Eigen::Vector2f>& radius,
                        float length) {
            mm::TaperedCapsule capsule;
            capsule.transformation = collisionTransformFromPython(transformation);
            capsule.radius = radius.value_or(Eigen::Vector2f::Ones());
            capsule.parent = parent;
            capsule.length = length;
            return capsule;
          }),
          R"(Create a capsule using its transformation, radius, parent and length.

:param transformation: Transformation defining the orientation and starting point relative to the parent coordinate system.
:param radius: Start and end radius for the capsule.
:param parent: Parent joint to which the capsule is attached.
:param length: Length of the capsule in local space.)",
          py::arg("parent"),
          py::arg("transformation") = py::none(),
          py::arg("radius") = std::optional<Eigen::Vector2f>{},
          py::arg("length") = 1.0f)
      .def_property_readonly(
          "transformation",
          [](const mm::TaperedCapsule& capsule) -> Eigen::Matrix4f {
            return capsule.transformation.toMatrix();
          },
          "Transformation defining the orientation and starting point relative to the parent coordinate system")
      .def_property_readonly(
          "radius",
          [](const mm::TaperedCapsule& capsule) -> Eigen::Vector2f { return capsule.radius; },
          "Start and end radius for the capsule.")
      .def_property_readonly(
          "parent",
          [](const mm::TaperedCapsule& capsule) -> int {
            return collisionParentToPython(capsule.parent);
          },
          "Parent joint to which the capsule is attached.")
      .def_property_readonly(
          "length",
          [](const mm::TaperedCapsule& capsule) -> float { return capsule.length; },
          "Length of the capsule along the x-axis of its local transformation.")
      .def("__repr__", [](const mm::TaperedCapsule& tc) {
        return fmt::format(
            "TaperedCapsule(parent={}, length={}, radius=[{}, {}])",
            collisionParentToPython(tc.parent),
            tc.length,
            tc.radius[0],
            tc.radius[1]);
      });

  characterMassScaleClass.value("PreserveMass", mm::CharacterMassScale::PreserveMass)
      .value("PreserveDensity", mm::CharacterMassScale::PreserveDensity);

  jointPhysicalPropertiesClass
      .def(
          py::init<>(),
          "Creates physical properties with zero mass and inertia, not yet assigned to a joint.")
      .def_readwrite(
          "joint_name",
          &mm::JointPhysicalProperties::jointName,
          "Name of the skeleton joint that owns this physical body.")
      .def_readwrite(
          "joint_index",
          &mm::JointPhysicalProperties::jointIndex,
          "Index of the skeleton joint that owns this physical body.")
      .def_readwrite("mass", &mm::JointPhysicalProperties::mass, "Body mass in kilograms.")
      .def_readwrite(
          "center_of_mass_offset",
          &mm::JointPhysicalProperties::centerOfMassOffset,
          "Local center-of-mass offset from the joint frame, in centimeters.")
      .def_readwrite(
          "inertia",
          &mm::JointPhysicalProperties::inertia,
          "Inertia tensor expressed in the local inertia frame, in kilogram-centimeters squared.")
      .def_readwrite(
          "inertia_rotation",
          &mm::JointPhysicalProperties::inertiaRotation,
          "Rotation from the inertia frame to the joint frame.")
      .def("__repr__", [](const mm::JointPhysicalProperties& properties) {
        return fmt::format(
            "JointPhysicalProperties(joint_name='{}', joint_index={}, mass={})",
            properties.jointName,
            properties.jointIndex,
            properties.mass);
      });

  ellipsoidClass
      .def(
          py::init<>([](int parent,
                        const OptionalTransformArray& transformation,
                        const std::optional<Eigen::Vector3f>& radii) {
            mm::CollisionEllipsoid ellipsoid;
            ellipsoid.transformation = collisionTransformFromPython(transformation);
            ellipsoid.radii = radii.value_or(Eigen::Vector3f::Ones());
            ellipsoid.parent = parent;
            return ellipsoid;
          }),
          R"(Create an ellipsoid using its parent, transformation, and radii.

:param parent: Parent joint to which the ellipsoid is attached.
:param transformation: Transformation defining the center and orientation relative to the parent coordinate system.
:param radii: Radii along the local x, y, and z axes.)",
          py::arg("parent"),
          py::kw_only(),
          py::arg("transformation") = py::none(),
          py::arg("radii") = std::optional<Eigen::Vector3f>{})
      .def_property_readonly(
          "transformation",
          [](const mm::CollisionEllipsoid& ellipsoid) -> Eigen::Matrix4f {
            return ellipsoid.transformation.toMatrix();
          },
          "Transformation defining the center and orientation relative to the parent coordinate system")
      .def_property_readonly(
          "radii",
          [](const mm::CollisionEllipsoid& ellipsoid) -> Eigen::Vector3f {
            return ellipsoid.radii;
          },
          "Radii along the local x, y, and z axes.")
      .def_property_readonly(
          "parent",
          [](const mm::CollisionEllipsoid& ellipsoid) -> int {
            return collisionParentToPython(ellipsoid.parent);
          },
          "Parent joint to which the ellipsoid is attached.")
      .def("__repr__", [](const mm::CollisionEllipsoid& ellipsoid) {
        return fmt::format(
            "Ellipsoid(parent={}, radii=[{}, {}, {}])",
            collisionParentToPython(ellipsoid.parent),
            ellipsoid.radii[0],
            ellipsoid.radii[1],
            ellipsoid.radii[2]);
      });

  boxClass
      .def(
          py::init<>([](int parent,
                        const OptionalTransformArray& transformation,
                        const std::optional<Eigen::Vector3f>& halfExtents) {
            mm::CollisionBox box;
            box.transformation = collisionTransformFromPython(transformation);
            box.halfExtents = halfExtents.value_or(Eigen::Vector3f::Ones());
            box.parent = parent;
            return box;
          }),
          R"(Create a box using its parent, transformation, and half extents.

:param parent: Parent joint to which the box is attached.
:param transformation: Transformation defining the center and orientation relative to the parent coordinate system.
:param half_extents: Half extents along the local x, y, and z axes.)",
          py::arg("parent"),
          py::kw_only(),
          py::arg("transformation") = py::none(),
          py::arg("half_extents") = std::optional<Eigen::Vector3f>{})
      .def_property_readonly(
          "transformation",
          [](const mm::CollisionBox& box) -> Eigen::Matrix4f {
            return box.transformation.toMatrix();
          },
          "Transformation defining the center and orientation relative to the parent coordinate system")
      .def_property_readonly(
          "half_extents",
          [](const mm::CollisionBox& box) -> Eigen::Vector3f { return box.halfExtents; },
          "Half extents along the local x, y, and z axes.")
      .def_property_readonly(
          "parent",
          [](const mm::CollisionBox& box) -> int { return collisionParentToPython(box.parent); },
          "Parent joint to which the box is attached.")
      .def("__repr__", [](const mm::CollisionBox& box) {
        return fmt::format(
            "Box(parent={}, half_extents=[{}, {}, {}])",
            collisionParentToPython(box.parent),
            box.halfExtents[0],
            box.halfExtents[1],
            box.halfExtents[2]);
      });

  // Class Marker, defining the properties:
  //    name
  //    pos
  //    occluded
  //    confidence
  markerClass.def(py::init())
      .def(
          py::init<const std::string&, const Eigen::Vector3d&, const bool, const float>(),
          R"(Create a marker with the specified properties.

          :param name: The name of the marker
          :param pos: The 3D position of the marker
          :param occluded: Whether the marker is occluded with no position info
          :param confidence: How much to trust this observation, in [0, 1]
          )",
          py::arg("name") = "Undefined",
          py::arg("pos") = Eigen::Vector3d::Zero(),
          py::arg("occluded") = false,
          py::arg("confidence") = 1.0)
      .def_readwrite("name", &mm::Marker::name, "Name of the marker")
      .def_readwrite("pos", &mm::Marker::pos, "Marker 3d position")
      .def_readwrite(
          "occluded", &mm::Marker::occluded, "True if the marker is occluded with no position info")
      .def_readwrite("confidence", &mm::Marker::confidence, "How trusted is this marker")
      .def("__repr__", [](const mm::Marker& m) {
        return fmt::format(
            "Marker(name='{}', pos=[{} {} {}], occluded={}, confidence={})",
            m.name,
            m.pos.x(),
            m.pos.y(),
            m.pos.z(),
            m.occluded ? "True" : "False",
            m.confidence);
      });

  // Class MarkerSequence, defining the properties:
  //    name
  //    frames
  //    fps
  markerSequenceClass.def(py::init(), "Creates an empty marker sequence.")
      .def_readwrite("name", &mm::MarkerSequence::name, "Name of the subject")
      .def_readwrite("frames", &mm::MarkerSequence::frames, "Marker data in [nframes][nMarkers]")
      .def_readwrite("fps", &mm::MarkerSequence::fps, "Frame rate")
      .def("__repr__", [](const mm::MarkerSequence& ms) {
        return fmt::format(
            "MarkerSequence(name='{}', frames={}, fps={})", ms.name, ms.frames.size(), ms.fps);
      });

  // =====================================================
  // momentum::FbxCoordSystemInfo
  // - upVector
  // - frontVector
  // - coordSystem

  // =====================================================

  fbxCoordSystemInfoClass
      .def(
          py::init([](const momentum::FbxUpVector upVector,
                      const momentum::FbxFrontVector frontVector,
                      const momentum::FbxCoordSystem coordSystem) {
            return momentum::FbxCoordSystemInfo{upVector, frontVector, coordSystem};
          }),
          R"(Creates FBX coordinate system information.

:param up_vector: The axis that points up.
:param front_vector: The axis that points to the front, relative to the up vector.
:param coord_system: The handedness of the coordinate system.)",
          py::arg("up_vector"),
          py::arg("front_vector"),
          py::arg("coord_system"))
      .def_property_readonly(
          "up_vector",
          [](const mm::FbxCoordSystemInfo& coordSystemInfo) { return coordSystemInfo.upVector; },
          "Returns the up vector.")
      .def_property_readonly(
          "front_vector",
          [](const mm::FbxCoordSystemInfo& coordSystemInfo) { return coordSystemInfo.frontVector; },
          "Returns the front vector.")
      .def_property_readonly(
          "coord_system",
          [](const mm::FbxCoordSystemInfo& coordSystemInfo) { return coordSystemInfo.coordSystem; },
          "Returns the coordinate system.")
      .def("__repr__", [](const mm::FbxCoordSystemInfo& info) {
        std::string upVectorStr;
        switch (info.upVector) {
          case mm::FbxUpVector::XAxis:
            upVectorStr = "XAxis";
            break;
          case mm::FbxUpVector::YAxis:
            upVectorStr = "YAxis";
            break;
          case mm::FbxUpVector::ZAxis:
            upVectorStr = "ZAxis";
            break;
          default:
            upVectorStr = "Unknown";
            break;
        }

        std::string frontVectorStr;
        switch (info.frontVector) {
          case mm::FbxFrontVector::ParityEven:
            frontVectorStr = "ParityEven";
            break;
          case mm::FbxFrontVector::ParityOdd:
            frontVectorStr = "ParityOdd";
            break;
          default:
            frontVectorStr = "Unknown";
            break;
        }

        std::string coordSystemStr;
        switch (info.coordSystem) {
          case mm::FbxCoordSystem::RightHanded:
            coordSystemStr = "RightHanded";
            break;
          case mm::FbxCoordSystem::LeftHanded:
            coordSystemStr = "LeftHanded";
            break;
          default:
            coordSystemStr = "Unknown";
            break;
        }

        return fmt::format(
            "FbxCoordSystemInfo(upVector={}, frontVector={}, coordSystem={})",
            upVectorStr,
            frontVectorStr,
            coordSystemStr);
      });

  // =====================================================
  // momentum::FileSaveOptions
  // - Common options: mesh, locators, collisions, blendShapes, permissive
  // - FBX-specific: coordSystemInfo, fbxNamespace
  // - GLTF-specific: extensions, gltfFileFormat
  // =====================================================

  fileSaveOptionsClass
      .def(
          py::init([](bool mesh,
                      bool locators,
                      bool collisions,
                      bool blendShapes,
                      bool permissive,
                      mm::FbxCoordSystemInfo coordSystemInfo,
                      std::string_view fbxNamespace,
                      bool extensions,
                      mm::GltfFileFormat gltfFileFormat,
                      mm::GltfAnimationInterpolation gltfAnimationInterpolation) {
            mm::FileSaveOptions options;
            options.mesh = mesh;
            options.locators = locators;
            options.collisions = collisions;
            options.blendShapes = blendShapes;
            options.permissive = permissive ? mm::Permissive::Yes : mm::Permissive::No;
            options.coordSystemInfo = coordSystemInfo;
            options.fbxNamespace = fbxNamespace;
            options.extensions = extensions;
            options.gltfFileFormat = gltfFileFormat;
            options.gltfAnimationInterpolation = gltfAnimationInterpolation;
            return options;
          }),
          py::arg("mesh") = true,
          py::arg("locators") = true,
          py::arg("collisions") = true,
          py::arg("blend_shapes") = true,
          py::arg("permissive") = false,
          py::arg("coord_system_info") = mm::FbxCoordSystemInfo{},
          py::arg("fbx_namespace") = "",
          py::arg("extensions") = true,
          py::arg("gltf_file_format") = mm::GltfFileFormat::Auto,
          py::arg("gltf_animation_interpolation") = mm::GltfAnimationInterpolation::Step,
          R"(Create FileSaveOptions with custom settings.

:param mesh: Include mesh geometry in the output (default: True)
:param locators: Include locators in the output (default: True)
:param collisions: Include collision geometry in the output (default: True)
:param blend_shapes: Include blend shapes in the output (default: True)
:param permissive: Permissive mode - allow saving mesh-only characters without skin weights (default: False)
:param coord_system_info: FBX coordinate system configuration (default: Maya Y-up)
:param fbx_namespace: Optional namespace prefix for FBX node names (default: empty)
:param extensions: Enable GLTF extensions (default: True)
:param gltf_file_format: GLTF file format selection (default: Auto)
:param gltf_animation_interpolation: Interpolation of the joint and blend shape animation samplers, see :class:`GltfAnimationInterpolation` (default: Step))
          )")
      .def_readwrite(
          "mesh", &mm::FileSaveOptions::mesh, "Include mesh geometry in the output (default: true)")
      .def_readwrite(
          "locators",
          &mm::FileSaveOptions::locators,
          "Include locators in the output (default: true)")
      .def_readwrite(
          "collisions",
          &mm::FileSaveOptions::collisions,
          "Include collision geometry in the output (default: true)")
      .def_readwrite(
          "blend_shapes",
          &mm::FileSaveOptions::blendShapes,
          "Include blend shapes in the output (default: true)")
      .def_property(
          "permissive",
          [](const mm::FileSaveOptions& opts) { return opts.permissive == mm::Permissive::Yes; },
          [](mm::FileSaveOptions& opts, bool permissive) {
            opts.permissive = permissive ? mm::Permissive::Yes : mm::Permissive::No;
          },
          "Permissive mode: allow saving mesh-only characters without skin weights (default: false)")
      .def_readwrite(
          "coord_system_info",
          &mm::FileSaveOptions::coordSystemInfo,
          "FBX coordinate system configuration (default: Maya Y-up)")
      .def_readwrite(
          "fbx_namespace",
          &mm::FileSaveOptions::fbxNamespace,
          "Optional namespace prefix for FBX node names (e.g., 'ns' becomes 'ns:'), only used for FBX output (default: empty = no namespace)")
      .def_readwrite(
          "extensions",
          &mm::FileSaveOptions::extensions,
          "Enable GLTF extensions (default: true), only used for GLTF output")
      .def_readwrite(
          "gltf_file_format",
          &mm::FileSaveOptions::gltfFileFormat,
          "GLTF file format selection (default: Auto), only used for GLTF output")
      .def_readwrite(
          "gltf_animation_interpolation",
          &mm::FileSaveOptions::gltfAnimationInterpolation,
          "Interpolation of the joint and blend shape animation samplers (default: Step); marker "
          "animation always uses Step. Only used for GLTF output")
      .def("__repr__", [](const mm::FileSaveOptions& opts) {
        std::string gltfFormatStr;
        switch (opts.gltfFileFormat) {
          case mm::GltfFileFormat::Auto:
            gltfFormatStr = "Auto";
            break;
          case mm::GltfFileFormat::Binary:
            gltfFormatStr = "Binary";
            break;
          case mm::GltfFileFormat::Ascii:
            gltfFormatStr = "Ascii";
            break;
          default:
            gltfFormatStr = "Unknown";
            break;
        }

        // Format coord_system_info
        std::string upVectorStr;
        switch (opts.coordSystemInfo.upVector) {
          case mm::FbxUpVector::XAxis:
            upVectorStr = "XAxis";
            break;
          case mm::FbxUpVector::YAxis:
            upVectorStr = "YAxis";
            break;
          case mm::FbxUpVector::ZAxis:
            upVectorStr = "ZAxis";
            break;
          default:
            upVectorStr = "Unknown";
            break;
        }

        std::string frontVectorStr;
        switch (opts.coordSystemInfo.frontVector) {
          case mm::FbxFrontVector::ParityEven:
            frontVectorStr = "ParityEven";
            break;
          case mm::FbxFrontVector::ParityOdd:
            frontVectorStr = "ParityOdd";
            break;
          default:
            frontVectorStr = "Unknown";
            break;
        }

        std::string coordSystemStr;
        switch (opts.coordSystemInfo.coordSystem) {
          case mm::FbxCoordSystem::RightHanded:
            coordSystemStr = "RightHanded";
            break;
          case mm::FbxCoordSystem::LeftHanded:
            coordSystemStr = "LeftHanded";
            break;
          default:
            coordSystemStr = "Unknown";
            break;
        }

        std::string coordSystemInfoStr = fmt::format(
            "FbxCoordSystemInfo(upVector={}, frontVector={}, coordSystem={})",
            upVectorStr,
            frontVectorStr,
            coordSystemStr);

        return fmt::format(
            "FileSaveOptions(mesh={}, locators={}, collisions={}, blend_shapes={}, permissive={}, "
            "coord_system_info={}, fbx_namespace='{}', extensions={}, gltf_file_format={}, "
            "gltf_animation_interpolation={})",
            opts.mesh,
            opts.locators,
            opts.collisions,
            opts.blendShapes,
            (opts.permissive == mm::Permissive::Yes),
            coordSystemInfoStr,
            opts.fbxNamespace,
            opts.extensions,
            gltfFormatStr,
            opts.gltfAnimationInterpolation == mm::GltfAnimationInterpolation::Linear ? "Linear"
                                                                                      : "Step");
      });

  // loadMotion(gltfFilename)
  m.def(
      "load_motion",
      &loadMotion,
      R"(Load ONLY motion data (animation parameters) from a gltf file, without loading the character.

Use this function when you already have the character loaded separately and only need the motion data.
For loading both character and motion together, use :meth:`Character.load_gltf_with_motion`.

Unless you can guarantee that the parameters in the motion files match your existing character,
you will likely want to retarget the parameters using the :meth:`mapParameters` function.

:parameter gltf_filename: A .gltf file; e.g. character_s0.glb.
:return: a tuple [motionData, motionParameterNames, identityData, identityParameterNames]. Does NOT include the character or FPS.
      )",
      py::arg("gltf_filename"));

  m.def(
      "join_takes_on_shared_timeline",
      &joinFbxTakesOnSharedTimeline,
      py::call_guard<py::gil_scoped_release>(),
      R"(Join the takes of every character, as :meth:`Character.load_fbx_characters_with_motion`
returns them, into one motion per character on a timeline shared by all characters.

Take ``i`` starts at the same frame for every character. A character whose take is shorter, or
that the take does not animate, holds its last pose until the take ends; before its first animated
frame, that is its rest pose (zero joint parameters).

:param takes_per_character: For every character, its takes, index-aligned across characters; each
    take is a numpy array of shape ``(n_frames, n_joint_parameters)``, and a take without frames does
    not animate the character.
:return: One motion per character, a numpy array of shape ``(n_frames, n_joint_parameters)`` with
    the same frame count for every character, or ``None`` for a character that no take animates.
      )",
      py::arg("takes_per_character"));

  m.def(
      "load_obj",
      [](const std::string& path) { return mm::loadObj(path); },
      R"(Load a mesh from a Wavefront OBJ file.

Reads positions, texture coordinates and faces. Polygons are fan-triangulated, with the
original topology kept in the mesh's polygon arrays. Texture coordinates are kept only if
every face has them, since they must stay index-aligned with the triangulated faces.

Normals are recomputed from the geometry rather than read from the file, because a Mesh
stores one normal per vertex while OBJ indexes them per face corner.

:param path: Path to a .obj file.
:return: The loaded Mesh.
      )",
      py::arg("path"));

  // loadMarkersFromFile(path, mainSubjectOnly)
  // TODO(T138941756): Expose the loadMarker and loadMarkersForMainSubject
  // APIs separately from markerIO.h loadMarkersFromFile(path,
  // mainSubjectOnly)
  m.def(
      "load_markers",
      &loadMarkersFromFile,
      R"(Load 3d mocap marker data from file.

:param path: A marker data file: .c3d, .trc, .glb, .gltf or .fbx (the extension in any letter case).
:param main_subject_only: True to load only one subject's data.
:param up: The up vector to use for the coordinate system, default to Y.
:return: an array of MarkerSequence, one per subject in the file.
      )",
      py::arg("path"),
      py::arg("main_subject_only") = true,
      py::arg("up") = mm::UpVector::Y);

  m.def(
      "load_markers_from_bytes",
      &loadMarkersFromBytes,
      R"(Load 3d mocap marker data from an in-memory byte buffer.

Same semantics as load_markers, but takes the file contents as bytes plus an explicit
format hint (since bytes don't carry an extension). Useful for loading from cloud
storage without spilling to disk.

:param bytes: The marker file contents.
:param format: File extension including the leading dot (".c3d", ".trc", ".glb", ".fbx").
:param main_subject_only: True to load only one subject's data.
:param up: The up vector to use for the coordinate system, default to Y.
:return: an array of MarkerSequence, one per subject in the file.
      )",
      py::arg("bytes"),
      py::arg("format"),
      py::arg("main_subject_only") = true,
      py::arg("up") = mm::UpVector::Y);

  // mapModelParameters(motionData, sourceCharacter, targetCharacter)
  // Note: This overload is registered FIRST to ensure proper overload resolution.
  // When called with (array, Character, Character), pybind11 will match this first.
  m.def(
      "map_model_parameters",
      &mapModelParametersArray,
      R"(Remap model parameters from one character to another.

Supports arbitrary leading dimensions and both float32/float64 dtypes.

:param motion_data: The source motion data as a [..., nSourceParams] numpy array.
:param source_character: The source character.
:param target_character: The target character to remap onto.
:param verbose: If true, print out warnings about missing parameters.

:return: The motion with the parameters remapped to match the passed-in Character. The fields with no match are filled with zero.
      )",
      py::arg("motion_data"),
      py::arg("source_character"),
      py::arg("target_character"),
      py::arg("verbose") = true);

  // mapModelParameters_names(motionData, sourceParameterNames,
  // targetCharacter)
  m.def(
      "map_model_parameters",
      &mapModelParametersNamesArray,
      R"(Remap model parameters from one character to another.

Supports arbitrary leading dimensions and both float32/float64 dtypes.

:param motion_data: The source motion data as a [..., nSourceParams] numpy array.
:param source_parameter_names: The source parameter names as a list of strings (e.g. c.parameter_transform.name).
:param target_character: The target character to remap onto.
:param verbose: If true, print out warnings about missing parameters.

:return: The motion with the parameters remapped to match the passed-in Character. The fields with no match are filled with zero.
      )",
      py::arg("motion_data"),
      py::arg("source_parameter_names"),
      py::arg("target_character"),
      py::arg("verbose") = false);

  // mapJointParameters(motionData, sourceCharacter, targetCharacter)
  m.def(
      "map_joint_parameters",
      &mapJointParametersArray,
      R"(Remap joint parameters from one character to another.

Supports arbitrary leading dimensions and both float32/float64 dtypes.
Accepts both flat format [..., nJoints * 7] and structured format [..., nJoints, 7].
Output format matches input format.

:param motion_data: The source motion data as a numpy array.
:param source_character: The source character.
:param target_character: The target character to remap onto.

:return: The motion with the parameters remapped to match the passed-in Character. The fields with no match are filled with zero.
      )",
      py::arg("motion_data"),
      py::arg("source_character"),
      py::arg("target_character"));

  // uniformRandomToModelParameters(character, unifNoise)
  m.def(
      "uniform_random_to_model_parameters",
      &uniformRandomToModelParametersArray,
      R"(Convert a uniform noise vector into a valid body pose.

Maps uniform noise [0, 1] to appropriate ranges based on parameter type:
- Scale parameters: [-0.5, 0.5]
- Translation parameters: [-2.5, 2.5]
- Rotation parameters: [-pi/8, pi/8]

Supports arbitrary leading dimensions and float32 dtype.

:param character: The character to use.
:param unif_noise: Numpy array of uniform noise, with shape [..., numModelParams].
:return: Numpy array with shape [..., numModelParams].)",
      py::arg("character"),
      py::arg("unif_noise"));

  m.def(
      "apply_parameter_transform",
      [](const mm::Character& character, const py::buffer& modelParameters, bool flatten) {
        return applyParameterTransformArray(character.parameterTransform, modelParameters, flatten);
      },
      R"(Apply the parameter transform to model parameters.

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

Input shape: [..., numModelParams]
Output shape: [..., numJoints * 7] if flatten=True, [..., numJoints, 7] if flatten=False

:param character: A character.
:param model_parameters: Numpy array containing model parameters.
:param flatten: If True (default), return shape [..., numJoints * 7]. If False, return shape [..., numJoints, 7].

:return: Numpy array containing joint parameters.)",
      py::arg("character"),
      py::arg("model_parameters"),
      py::arg("flatten") = true);

  m.def(
      "model_parameters_to_blend_shape_coefficients",
      &modelParametersToBlendShapeCoefficientsArray,
      R"(Extract the model parameters that correspond to the blend shape coefficients, in the order
required to call `meth:BlendShape.compute_shape`.

:param character: A character.
:param model_parameters: A [..., nParams] numpy array of model parameters.

:return: A [..., nBlendShape] numpy array of blend shape coefficients.)",
      py::arg("character"),
      py::arg("model_parameters"));

  m.def(
      "model_parameters_to_face_expression_coefficients",
      &modelParametersToFaceExpressionCoefficientsArray,
      R"(Extract the model parameters that correspond to the face expression coefficients.

:param character: A character.
:param model_parameters: A [..., nParams] numpy array of model parameters.

:return: A [..., nFaceExpressionBlendShapes] numpy array of face expression blend shape coefficients.)",
      py::arg("character"),
      py::arg("model_parameters"));

  // modelParametersToPositions(character, modelParameters, parents, offsets)
  m.def(
      "model_parameters_to_positions",
      &modelParametersToPositionsArray,
      R"(Convert model parameters to 3D positions relative to skeleton joints using forward kinematics.  You can use this (for example) to
supervise a model to produce the correct 3D ground truth.

Working directly from modelParameters is preferable to mapping to jointParameters first because it does a better job exploiting the
sparsity in the model and therefore can be made somewhat faster.

:param character: Character to use.
:param model_parameters: Model parameters with shape (..., nModelParams).
:param parents: Joint parents, one for each target position, shape (nPoints,).
:param offsets: 3-d offset in each joint's local space, shape (nPoints, 3).
:return: Array of shape (..., nPoints, 3), representing the world-space position of each point.
)",
      py::arg("character"),
      py::arg("model_parameters"),
      py::arg("parents"),
      py::arg("offsets"));

  // jointParametersToPositions(character, jointParameters, parents, offsets)
  m.def(
      "joint_parameters_to_positions",
      &jointParametersToPositionsArray,
      R"(Convert joint parameters to 3D positions relative to skeleton joints using forward kinematics.  You can use this (for example) to
supervise a model to produce the correct 3D ground truth.

You should prefer :meth:`model_parameters_to_positions` when working from modelParameters because it is better able to exploit sparsity; this
function is provided as a convenience because motion read from external files generally uses jointParameters.

:param character: Character to use.
:param joint_parameters: Joint parameters with shape (..., nJoints * 7) or (..., nJoints, 7).
:param parents: Joint parents, one for each target position, shape (nPoints,).
:param offsets: 3-d offset in each joint's local space, shape (nPoints, 3).
:return: Array of shape (..., nPoints, 3), representing the world-space position of each point.
)",
      py::arg("character"),
      py::arg("joint_parameters"),
      py::arg("parents"),
      py::arg("offsets"));

  // modelParametersToSkeletonState(character, modelParameters)
  m.def(
      "model_parameters_to_skeleton_state",
      &modelParametersToSkeletonStateArray,
      R"(Map from the k modelParameters to the 8*nJoints global skeleton state.

The skeletonState is stored (tx, ty, tz; rx, ry, rz, rw; s) and each maps the transform from the joint's local space to worldspace.
Rotations are Quaternions in the ((x, y, z), w) format.  This is deliberately identical to the representation used in a legacy format.

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

:param character: Character to use.
:param model_parameters: Numpy array containing the model parameters.
  Shape: [..., numModelParams]

:return: Numpy array containing the skeleton state.
  Shape: [..., numJoints, 8])",
      py::arg("character"),
      py::arg("model_parameters"));

  // modelParametersToLocalSkeletonState(character, modelParameters)
  m.def(
      "model_parameters_to_local_skeleton_state",
      &modelParametersToLocalSkeletonStateArray,
      R"(Map from the k modelParameters to the 8*nJoints local skeleton state.

The skeletonState is stored (tx, ty, tz; rx, ry, rz, rw; s) and each maps the transform from the joint's local space to its parent joint space.
Rotations are Quaternions in the ((x, y, z), w) format.  This is deliberately identical to the representation used in a legacy format.

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

:param character: Character to use.
:param model_parameters: Numpy array containing the model parameters.
  Shape: [..., numModelParams]

:return: Numpy array containing the local skeleton state.
  Shape: [..., numJoints, 8])",
      py::arg("character"),
      py::arg("model_parameters"));

  // jointParametersToSkeletonState(character, jointParameters)
  m.def(
      "joint_parameters_to_skeleton_state",
      &jointParametersToSkeletonStateArray,
      R"(Map from the 7*nJoints jointParameters to the 8*nJoints global skeleton state.

The skeletonState is stored (tx, ty, tz; rx, ry, rz, rw; s) and each maps the transform from the joint's local space to worldspace.
Rotations are Quaternions in the ((x, y, z), w) format.  This is deliberately identical to the representation used in a legacy format.

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

:param character: Character to use.
:param joint_parameters: Numpy array containing the joint parameters.
  Shape: [..., numJointParams]

:return: Numpy array containing the skeleton state.
  Shape: [..., numJoints, 8])",
      py::arg("character"),
      py::arg("joint_parameters"));

  addSupportContactBindings(m);

  // jointParametersToLocalSkeletonState(character, jointParameters)
  m.def(
      "joint_parameters_to_local_skeleton_state",
      &jointParametersToLocalSkeletonStateArray,
      R"(Map from the 7*nJoints jointParameters (representing transforms to the parent joint) to the 8*nJoints local skeleton state.

The skeletonState is stored (tx, ty, tz; rx, ry, rz, rw; s) and each maps the transform from the joint's local space to its parent joint space.
Rotations are Quaternions in the ((x, y, z), w) format.  This is deliberately identical to the representation used in a legacy format.

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

:param character: Character to use.
:param joint_parameters: Numpy array containing the joint parameters.
  Shape: [..., numJointParams]

:return: Numpy array containing the local skeleton state.
  Shape: [..., numJoints, 8])",
      py::arg("character"),
      py::arg("joint_parameters"));

  // skeletonStateToJointParameters(character, skelState)
  m.def(
      "skeleton_state_to_joint_parameters",
      &skeletonStateToJointParametersArray,
      R"(Map from the 8*nJoints skeleton state (representing transforms to world-space) to the 7*nJoints jointParameters.  This performs the following operations:

* Removing the translation offset.
* Inverting out the pre-rotation.
* Converting to Euler angles.

The skeleton state is stored (tx, ty, tz; rx, ry, rz, rw; s) and transforms from the joint's local space to world-space.
The joint parameters are stored (tx, ty, tz; ry, rz, ry; s) where rotations are in Euler angles and are relative to the parent joint.

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

:param character: Character to use.
:param skel_state: Numpy array containing the skeleton state.
  Shape: [..., numJoints, 8]

:return: Numpy array containing the joint parameters.
  Shape: [..., numJointParams])",
      py::arg("character"),
      py::arg("skel_state"));

  // localSkeletonStateToJointParameters(character, localSkelState)
  m.def(
      "local_skeleton_state_to_joint_parameters",
      &localSkeletonStateToJointParametersArray,
      R"(Map from the 8*nJoints local skeleton state to the 7*nJoints jointParameters.  This performs the following operations:

* Removing the translation offset.
* Inverting out the pre-rotation.
* Converting to Euler angles.

The local skeleton state is stored (tx, ty, tz; rx, ry, rz, rw; s) and each maps the transform from the joint's local space to its parent joint space.
The joint parameters are stored (tx, ty, tz; ry, rz, ry; s) where rotations are in Euler angles and are relative to the parent joint.

Supports arbitrary leading dimensions with broadcasting and both float32/float64 dtypes.

:param character: Character to use.
:param local_skel_state: Numpy array containing the local skeleton state.
  Shape: [..., numJoints, 8]

:return: Numpy array containing the joint parameters.
  Shape: [..., numJointParams])",
      py::arg("character"),
      py::arg("local_skel_state"));

  // stripLowerBodyVertices(character)
  m.def(
      "strip_lower_body_vertices",
      &stripLowerBodyVertices,
      R"(Returns a character where all vertices below the waist have been stripped out (without modifying the skeleton).
This can be useful for visualization if you don't want the legs to distract.

:param character: Full-body character.
:return: A new character with only the upper body visible.)",
      py::arg("character"));

  m.def(
      "strip_joints",
      [](const momentum::Character& c, const std::vector<std::string>& joints_in) {
        std::vector<size_t> joints;
        for (const auto& j : joints_in) {
          const auto idx = c.skeleton.getJointIdByName(j);
          MT_THROW_IF(
              idx == momentum::kInvalidIndex,
              "Trying to remove nonexistent joint '{}' from skeleton.",
              j);
          joints.push_back(idx);
        }

        return momentum::removeJoints(c, joints);
      },
      R"(Returns a character where the passed-in joints and all joints parented underneath them have been removed.

:param character: Full-body character.
:param joint_names: Names of the joints to remove.
:return: A new character with only the upper body visible.)",
      py::arg("character"),
      py::arg("joint_names"));

  // replace_skeleton_recursive(character, activeParameters)
  m.def(
      "replace_skeleton_hierarchy",
      momentum::replaceSkeletonHierarchy,
      R"(Replaces the part of target_character's skeleton rooted at target_root with the part of
source_character's skeleton rooted at source_root.
This is used e.g. to swap one character's hand skeleton with another.

:param source_character: Source character.
:param target_character: Target character.
:param source_root: Root of the source skeleton hierarchy to be copied.
:param target_root: Root of the target skeleton hierarchy to be replaced.
:return: A new skeleton that is identical to tgt_skeleton except that everything under target_root
   has been replaced by the part of source_character rooted at source_root.
    )",
      py::arg("source_character"),
      py::arg("target_character"),
      py::arg("source_root"),
      py::arg("target_root"));

  // reduceMeshByVertices(character, activeVertices)
  m.def(
      "reduce_mesh_by_vertices",
      [](const momentum::Character& character, const py::array_t<bool>& activeVertices) {
        return momentum::reduceMeshByVertices(character, boolArrayToVector(activeVertices));
      },
      R"(Reduces the mesh to only include the specified vertices and associated faces.

Creates a new character with mesh reduced to the specified vertices. This function
handles all character components including mesh vertices/faces, skin weights,
blend shapes, pose shapes, and other mesh-related data.

:param character: Full-body character.
:param active_vertices: A boolean array marking which vertices should be retained.
:return: A new character whose mesh only includes the marked vertices and their associated data.)",
      py::arg("character"),
      py::arg("active_vertices"));

  // reduceMeshByFaces(character, activeFaces)
  m.def(
      "reduce_mesh_by_faces",
      [](const momentum::Character& character, const py::array_t<bool>& activeFaces) {
        return momentum::reduceMeshByFaces(character, boolArrayToVector(activeFaces));
      },
      R"(Reduces the mesh to only include the specified faces and associated vertices.

Creates a new character with mesh reduced to the specified faces. This function
handles all character components including mesh vertices/faces, skin weights,
blend shapes, pose shapes, and other mesh-related data.

:param character: Full-body character.
:param active_faces: A boolean array marking which faces should be retained.
:return: A new character whose mesh only includes the marked faces and their associated data.)",
      py::arg("character"),
      py::arg("active_faces"));

  // reduceMeshByVertices(mesh, activeVertices) — Mesh-level overload
  m.def(
      "reduce_mesh_by_vertices",
      [](const momentum::Mesh& mesh, const py::array_t<bool>& activeVertices) {
        return momentum::reduceMeshByVertices(mesh, boolArrayToVector(activeVertices));
      },
      R"(Reduces a standalone mesh to only include the specified vertices and associated faces.

This is the :class:`Mesh`-only version that works without a :class:`Character`. It handles
vertices, normals, colors, confidence, faces, lines, texcoords, texcoord_faces, and
texcoord_lines with proper index remapping and compaction.

:param mesh: The mesh to reduce.
:param active_vertices: A boolean array marking which vertices should be retained.
:return: A new :class:`Mesh` containing only the marked vertices and their associated faces.)",
      py::arg("mesh"),
      py::arg("active_vertices"));

  // reduceMeshByFaces(mesh, activeFaces) — Mesh-level overload
  m.def(
      "reduce_mesh_by_faces",
      [](const momentum::Mesh& mesh, const py::array_t<bool>& activeFaces) {
        return momentum::reduceMeshByFaces(mesh, boolArrayToVector(activeFaces));
      },
      R"(Reduces a standalone mesh to only include the specified faces and associated vertices.

This is the :class:`Mesh`-only version that works without a :class:`Character`. It handles
vertices, normals, colors, confidence, faces, lines, texcoords, texcoord_faces, and
texcoord_lines with proper index remapping and compaction.

:param mesh: The mesh to reduce.
:param active_faces: A boolean array marking which faces should be retained.
:return: A new :class:`Mesh` containing only the marked faces and their referenced vertices.)",
      py::arg("mesh"),
      py::arg("active_faces"));

  // reduceToSelectedModelParameters(character, activeParameters)
  m.def(
      "reduce_to_selected_model_parameters",
      [](const momentum::Character& character, const py::array_t<bool>& activeParameters) {
        return character.simplifyParameterTransform(
            arrayToParameterSet(character.parameterTransform, activeParameters));
      },
      R"(Strips out unused parameters from the parameter transform.

:param character: Full-body character.
:param activeParameters: A boolean numpy array marking which parameters should be retained.
:return: A new character whose parameter transform only includes the marked parameters.)",
      py::arg("character"),
      py::arg("active_parameters"));

  m.def(
      "find_closest_points",
      &findClosestPointsArray,
      R"(For each point in the points_source array, find the closest point in the points_target array.  This version of find_closest points supports both 2- and 3-dimensional point sets.

:param points_source: [..., nSrcPoints, dim] array of source points (dim must be 2 or 3).
:param points_target: [..., nTgtPoints, dim] array of target points (dim must be 2 or 3).
:param max_dist: Maximum distance to search, can be used to speed up the method by allowing the search to return early.  Defaults to FLT_MAX.
:return: A tuple of three arrays.  The first is [..., nSrcPoints, dim] and contains the closest point for each point in the target set.
         The second is [..., nSrcPoints] and contains the index of each closest point in the target set (or -1 if none).
         The third is [..., nSrcPoints] and is a boolean array indicating whether a valid closest point was found for each source point.
      )",
      py::arg("points_source"),
      py::arg("points_target"),
      py::arg("max_dist") = std::numeric_limits<float>::max());

  m.def(
      "find_closest_points",
      &findClosestPointsWithNormalsArray,
      R"(For each point in the points_source array, find the closest point in the points_target array whose normal is compatible (n_source . n_target > max_normal_dot).
Using the normal is a good way to avoid certain kinds of bad matches, such as matching the front of the body against depth values from the back of the body.

:param points_source: [..., nSrcPoints, 3] array of source points.
:param normals_source: [..., nSrcPoints, 3] array of source normals (must be normalized).
:param points_target: [..., nTgtPoints, 3] array of target points.
:param normals_target: [..., nTgtPoints, 3] array of target normals (must be normalized).
:param max_dist: Maximum distance to search, can be used to speed up the method by allowing the search to return early.  Defaults to FLT_MAX.
:param max_normal_dot: Maximum dot product allowed between the source and target normal.  Defaults to 0.
:return: A tuple of three arrays.  The first is [..., nSrcPoints, dim] and contains the closest point for each point in the target set.
         The second is [..., nSrcPoints] and contains the index of each closest point in the target set (or -1 if none).
         The third is [..., nSrcPoints] and is a boolean array indicating whether a valid closest point was found for each source point.
      )",
      py::arg("points_source"),
      py::arg("normals_source"),
      py::arg("points_target"),
      py::arg("normals_target"),
      py::arg("max_dist") = std::numeric_limits<float>::max(),
      py::arg("max_normal_dot") = 0.0f);

  m.def(
      "find_closest_points_on_mesh",
      &findClosestPointsOnMeshArray,
      R"(For each point in the points_source array, find the closest point in the target mesh.

  :param points_source: [..., nSrcPoints, 3] array of source points.
  :param vertices_target: [..., nVertices, 3] array of target vertices.
  :param faces_target: [nFaces, 3] array of target faces.
  :return: A tuple of four arrays, (valid, points, face_index, bary).  The first is [..., nSrcPoints] and specifies if the closest point result is valid.
           The second is [..., nSrcPoints, 3] and contains the actual closest point (or 0, 0, 0 if invalid).
           The third is [..., nSrcPoints] and contains the index of the closest face (or -1 if invalid).
           The fourth is [..., nSrcPoints, 3] and contains the barycentric coordinates of the closest point on the face (or 0, 0, 0 if invalid).
        )",
      py::arg("points_source"),
      py::arg("vertices_target"),
      py::arg("faces_target"));

  m.def(
      "replace_rest_mesh",
      &replaceRestMesh,
      R"(Return a new :class:`Character` with the rest mesh positions replaced by the passed-in positions.
        Can be used to e.g. bake the blend shapes into the character's mesh.  Does not allow changing the topology.

:param rest_vertex_positions: nVert x 3 numpy array of vertex positions.
        )",
      py::arg("character"),
      py::arg("rest_vertex_positions"));

  m.def(
      "compute_vertex_normals",
      &computeVertexNormalsArray,
      R"(
Computes smooth vertex normals for a triangle mesh given its positions.

For each vertex, the normal is computed as the normalized sum of the face
normals of all triangles that share that vertex.

Supports arbitrary leading dimensions and both float32/float64 dtypes.

:param vertex_positions: [..., nVertices, 3] numpy array of vertex positions.
:param triangles: [nTriangles, 3] numpy array of triangle indices (int32).
:return: [..., nVertices, 3] numpy array of smooth per-vertex normals.
    )",
      py::arg("vertex_positions"),
      py::arg("triangles"));

  // isFbxsdkAvailable()
  m.def(
      "is_fbxsdk_available",
      &isFbxsdkAvailable,
      R"(When FBXSDK is available, you can save fbx files as output.)");

  registerMeshBindings(meshClass);
  registerJointBindings(jointClass);
  registerSkeletonBindings(skeletonClass);

  registerSkinWeightsBindings(skinWeightsClass);

  registerLocatorBindings(locatorClass, skinnedLocatorClass);

  registerParameterTransformBindings(parameterTransformClass);
  registerInverseParameterTransformBindings(inverseParameterTransformClass);

  registerLimits(m, parameterLimitClass);

  registerSDFColliderBindings(sdfColliderClass);

  registerCharacterBindings(characterClass);

  // classify_triangles_by_texture(mesh, texture, region_colors, threshold, num_samples)
  m.def(
      "classify_triangles_by_texture",
      &classifyTrianglesByTexture,
      R"(Classify mesh triangles into regions based on texture colors.

This function samples texture colors at multiple points within each triangle
and assigns triangles to regions based on the sampled colors. Uses parallel
processing for high performance on large meshes (~100-500x faster than Python).

The sampling strategy is deterministic and uses barycentric coordinates.

:param mesh: The :class:`Mesh` containing texture coordinates and texture coordinate faces.
             Must have non-empty texcoords and texcoord_faces.
:param texture: RGB texture image as a numpy array with shape [height, width, 3] and dtype uint8.
:param region_colors: RGB colors for each region as a numpy array with shape [n_regions, 3]
                      and dtype uint8. The array index corresponds to the region index.
:param threshold: Fraction of samples that must match for a triangle to be assigned
                  to a region. 0.0 means >= 1 sample must match (backward compatible),
                  0.5 means >= 50% must match, 1.0 means all samples must match.
:param num_samples: Number of sample points per triangle. Valid values:
                    - 1: Centroid only
                    - 3: 3 vertices (backward compatible with Python implementation)
                    - 4: Centroid + 3 vertices
                    - 6: 3 vertices + 3 edge midpoints
                    - 7: Centroid + 3 vertices + 3 edge midpoints
                    - 10: 7 + 3 interior points
:return: List of sorted triangle index lists, one per region. The outer list index
         corresponds to the region index in region_colors.
)",
      py::arg("mesh"),
      py::arg("texture"),
      py::arg("region_colors"),
      py::arg("threshold") = 0.0f,
      py::arg("num_samples") = 3);

  // split_mesh_by_texture_region(mesh, texture, region_colors, num_binary_search_steps)
  m.def(
      "split_mesh_by_texture_region",
      &splitMeshByTextureRegion,
      R"(Split mesh triangles along texture region boundaries via binary search.

For each face in the mesh, this function classifies its texcoord vertices by sampling
the texture at their UV positions. Faces fully inside the region are kept unchanged.
Faces fully outside are discarded. Boundary faces (with mixed inside/outside vertices)
are split by finding the crossing point along each edge via binary search in UV space,
creating new vertices and sub-triangles. The result is compacted to remove unused
vertices and texcoords.

This is useful for extracting a clean sub-mesh corresponding to a painted texture region,
with the boundary triangles cut precisely along the region boundary rather than being
included or excluded whole.

:param mesh: The :class:`Mesh` containing vertices, faces, texcoords, and texcoord_faces.
             Must have non-empty texcoords and texcoord_faces.
:param texture: RGB texture image as a numpy array with shape ``[height, width, 3]``
                and dtype ``uint8``.
:param region_colors: RGB colors defining the "inside" region as a numpy array with shape
                      ``[n_colors, 3]`` and dtype ``uint8``. A texcoord vertex is considered
                      "inside" if the texture color at its UV matches any of these colors.
:param num_binary_search_steps: Number of binary search iterations for finding edge crossing
                                points. Higher values give more accurate boundaries. 8 iterations
                                gives 1/256 sub-pixel accuracy. Defaults to 8.
:return: A new :class:`Mesh` containing only the inside portion of the original mesh, with
         boundary triangles split along the texture region boundary.
)",
      py::arg("mesh"),
      py::arg("texture"),
      py::arg("region_colors"),
      py::arg("num_binary_search_steps") = 8);

  // Register builder bindings
  registerFbxBuilderBindings(m);
  registerGltfBuilderBindings(m);

  // Register logging bindings
  registerLoggingBindings(m);
}
