/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <momentum/character/character.h>
#include <momentum/character/sdf_collision_geometry.h>
#include <momentum/character/skeleton.h>
#include <momentum/character/skeleton_state.h>
#include <momentum/character_sequence_solver/acceleration_sequence_error_function.h>
#include <momentum/character_sequence_solver/jerk_sequence_error_function.h>
#include <momentum/character_sequence_solver/joint_to_joint_sequence_error_function.h>
#include <momentum/character_sequence_solver/model_parameters_sequence_error_function.h>
#include <momentum/character_sequence_solver/sdf_collision_sequence_error_function.h>
#include <momentum/character_sequence_solver/sequence_solver.h>
#include <momentum/character_sequence_solver/state_sequence_error_function.h>
#include <momentum/character_sequence_solver/velocity_magnitude_sequence_error_function.h>
#include <momentum/character_sequence_solver/vertex_sequence_error_function.h>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <Eigen/Core>

#include <pymomentum/python_utility/eigen_quaternion.h>
#include <pymomentum/solver2/solver2_sequence_error_functions.h>
#include <pymomentum/solver2/solver2_utility.h>

namespace py = pybind11;
namespace mm = momentum;

namespace pymomentum {

void addSequenceErrorFunctions(pybind11::module_& m) {
  py::class_<
      mm::AccelerationSequenceErrorFunction,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::AccelerationSequenceErrorFunction>>(
      m,
      "AccelerationSequenceErrorFunction",
      R"(A sequence error function that penalizes deviation of joint accelerations from a target acceleration (zero by default), computed over three consecutive frames.)")
      .def(
          py::init<>([](const mm::Character& character,
                        float weight,
                        const std::optional<Eigen::VectorXf>& jointWeights,
                        const std::optional<Eigen::Vector3f>& targetAcceleration) {
            validateWeight(weight, "weight");
            validateWeights(jointWeights, "joint_weights");

            auto result = std::make_shared<mm::AccelerationSequenceErrorFunction>(character);
            result->setWeight(weight);

            const auto nJoints = character.skeleton.joints.size();
            if (jointWeights.has_value()) {
              MT_THROW_IF(
                  static_cast<size_t>(jointWeights->size()) != nJoints,
                  "Invalid joint_weights; expected {} values but got {}",
                  nJoints,
                  jointWeights->size());
              result->setTargetWeights(jointWeights.value());
            }

            if (targetAcceleration.has_value()) {
              result->setTargetAcceleration(targetAcceleration.value());
            }

            return result;
          }),
          R"(A sequence error function that penalizes acceleration of joint positions.

This error function uses a finite difference stencil [-1, 2, -1] over three consecutive
frames to compute acceleration: pos[t+1] - 2*pos[t] + pos[t-1]. It penalizes deviations
from a target acceleration, which is useful for:
- Smoothness: set target_acceleration to (0, 0, 0) to penalize any acceleration
- Ballistic motion: set target_acceleration to gravity vector (0, -9.8*dt^2, 0)
- Other physical constraints on joint motion

:param character: The character to use.
:param weight: The weight of the error function. Defaults to 1.0.
:param joint_weights: Per-joint weights for the acceleration penalty. Defaults to all 1s.
:param target_acceleration: The target acceleration for all joints. Defaults to (0, 0, 0).)",
          py::arg("character"),
          py::kw_only(),
          py::arg("weight") = 1.0f,
          py::arg("joint_weights") = std::optional<Eigen::VectorXf>{},
          py::arg("target_acceleration") = std::optional<Eigen::Vector3f>{})
      .def(
          "set_target_acceleration",
          &mm::AccelerationSequenceErrorFunction::setTargetAcceleration,
          R"(Sets the target acceleration for all joints.

:param acceleration: The target acceleration vector (applied to all joints).)",
          py::arg("acceleration"))
      .def(
          "set_target_accelerations",
          &mm::AccelerationSequenceErrorFunction::setTargetAccelerations,
          R"(Sets per-joint target accelerations.

:param accelerations: A list of 3D acceleration vectors, one per joint.)",
          py::arg("accelerations"))
      .def(
          "set_target_weights",
          &mm::AccelerationSequenceErrorFunction::setTargetWeights,
          R"(Sets per-joint weights for the acceleration penalty.

:param weights: A vector of weights, one per joint.)",
          py::arg("weights"))
      .def(
          "reset",
          &mm::AccelerationSequenceErrorFunction::reset,
          "Resets target weights to 1.0 and target accelerations to zero for all joints.");

  py::class_<
      mm::JerkSequenceErrorFunction,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::JerkSequenceErrorFunction>>(
      m,
      "JerkSequenceErrorFunction",
      R"(A sequence error function that penalizes deviation of joint jerk (third derivative of position) from a target jerk (zero by default), computed over four consecutive frames.)")
      .def(
          py::init<>([](const mm::Character& character,
                        float weight,
                        const std::optional<Eigen::VectorXf>& jointWeights,
                        const std::optional<Eigen::Vector3f>& targetJerk) {
            validateWeight(weight, "weight");
            validateWeights(jointWeights, "joint_weights");

            auto result = std::make_shared<mm::JerkSequenceErrorFunction>(character);
            result->setWeight(weight);

            const auto nJoints = character.skeleton.joints.size();
            if (jointWeights.has_value()) {
              MT_THROW_IF(
                  static_cast<size_t>(jointWeights->size()) != nJoints,
                  "Invalid joint_weights; expected {} values but got {}",
                  nJoints,
                  jointWeights->size());
              result->setTargetWeights(jointWeights.value());
            }

            if (targetJerk.has_value()) {
              result->setTargetJerk(targetJerk.value());
            }

            return result;
          }),
          R"(A sequence error function that penalizes jerk (third derivative) of joint positions.

This error function uses a finite difference stencil [1, -3, 3, -1] over four consecutive
frames to compute jerk: pos[t-1] - 3*pos[t] + 3*pos[t+1] - pos[t+2]. It penalizes deviations
from a target jerk, which is useful for:
- Smoothness: set target_jerk to (0, 0, 0) to penalize any jerk (smooth acceleration changes)
- Natural motion: minimizing jerk produces more natural-looking motion
- Physics-based animation: controlling the rate of acceleration change

:param character: The character to use.
:param weight: The weight of the error function. Defaults to 1.0.
:param joint_weights: Per-joint weights for the jerk penalty. Defaults to all 1s.
:param target_jerk: The target jerk for all joints. Defaults to (0, 0, 0).)",
          py::arg("character"),
          py::kw_only(),
          py::arg("weight") = 1.0f,
          py::arg("joint_weights") = std::optional<Eigen::VectorXf>{},
          py::arg("target_jerk") = std::optional<Eigen::Vector3f>{})
      .def(
          "set_target_jerk",
          &mm::JerkSequenceErrorFunction::setTargetJerk,
          R"(Sets the target jerk for all joints.

:param jerk: The target jerk vector (applied to all joints).)",
          py::arg("jerk"))
      .def(
          "set_target_jerks",
          &mm::JerkSequenceErrorFunction::setTargetJerks,
          R"(Sets per-joint target jerks.

:param jerks: A list of 3D jerk vectors, one per joint.)",
          py::arg("jerks"))
      .def(
          "set_target_weights",
          &mm::JerkSequenceErrorFunction::setTargetWeights,
          R"(Sets per-joint weights for the jerk penalty.

:param weights: A vector of weights, one per joint.)",
          py::arg("weights"))
      .def(
          "reset",
          &mm::JerkSequenceErrorFunction::reset,
          "Resets target weights to 1.0 and target jerks to zero for all joints.");

  py::class_<
      mm::VelocityMagnitudeSequenceErrorFunction,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::VelocityMagnitudeSequenceErrorFunction>>(
      m,
      "VelocityMagnitudeSequenceErrorFunction",
      R"(A sequence error function that penalizes deviation of per-joint speed between consecutive frames from a target speed.)")
      .def(
          py::init<>([](const mm::Character& character,
                        float weight,
                        const std::optional<Eigen::VectorXf>& jointWeights,
                        const std::optional<float>& targetSpeed) {
            validateWeight(weight, "weight");
            validateWeights(jointWeights, "joint_weights");

            auto result = std::make_shared<mm::VelocityMagnitudeSequenceErrorFunction>(character);
            result->setWeight(weight);

            const auto nJoints = character.skeleton.joints.size();
            if (jointWeights.has_value()) {
              MT_THROW_IF(
                  static_cast<size_t>(jointWeights->size()) != nJoints,
                  "Invalid joint_weights; expected {} values but got {}",
                  nJoints,
                  jointWeights->size());
              result->setTargetWeights(jointWeights.value());
            }

            if (targetSpeed.has_value()) {
              result->setTargetSpeed(targetSpeed.value());
            }

            return result;
          }),
          R"(A sequence error function that penalizes the deviation of per-joint velocity magnitude from a target speed.

This error function computes the velocity between two consecutive frames as:
velocity = pos[t+1] - pos[t]

The residual for each joint is the difference between the velocity magnitude (speed) and a target speed:
residual = ||velocity|| - targetSpeed

This is useful for:
- Constant speed constraints: set target_speed to the desired movement speed
- Stationary constraints: set target_speed to 0 to penalize any movement
- Per-joint speed profiles: use set_target_speeds() for different speeds per joint

Note: The gradient is undefined when velocity is exactly zero. In such cases,
the gradient contribution is set to zero.

:param character: The character to use.
:param weight: The weight of the error function. Defaults to 1.0.
:param joint_weights: Per-joint weights for the velocity magnitude penalty. Defaults to all 1s.
:param target_speed: The target speed (velocity magnitude) for all joints. Defaults to 0.)",
          py::arg("character"),
          py::kw_only(),
          py::arg("weight") = 1.0f,
          py::arg("joint_weights") = std::optional<Eigen::VectorXf>{},
          py::arg("target_speed") = std::optional<float>{})
      .def(
          "set_target_speed",
          &mm::VelocityMagnitudeSequenceErrorFunction::setTargetSpeed,
          R"(Sets the target speed for all joints.

:param speed: The target speed (velocity magnitude) for all joints.)",
          py::arg("speed"))
      .def(
          "set_target_speeds",
          &mm::VelocityMagnitudeSequenceErrorFunction::setTargetSpeeds,
          R"(Sets per-joint target speeds.

:param speeds: A vector of target speeds, one per joint.)",
          py::arg("speeds"))
      .def(
          "set_target_weights",
          &mm::VelocityMagnitudeSequenceErrorFunction::setTargetWeights,
          R"(Sets per-joint weights for the velocity magnitude penalty.

:param weights: A vector of weights, one per joint.)",
          py::arg("weights"))
      .def(
          "reset",
          &mm::VelocityMagnitudeSequenceErrorFunction::reset,
          "Resets target weights to 1.0 and target speeds to zero for all joints.")
      .def_property_readonly(
          "target_weights",
          &mm::VelocityMagnitudeSequenceErrorFunction::getTargetWeights,
          "Returns the per-joint weights for the velocity magnitude penalty.")
      .def_property_readonly(
          "target_speeds",
          &mm::VelocityMagnitudeSequenceErrorFunction::getTargetSpeeds,
          "Returns the per-joint target speeds.");

  py::class_<
      mm::JointToJointSequenceErrorFunction,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::JointToJointSequenceErrorFunction>>(
      m,
      "JointToJointSequenceErrorFunction",
      R"(A sequence error function that penalizes frame-to-frame changes in the relative position and orientation between pairs of joints.)")
      .def(
          py::init<>([](const mm::Character& character,
                        float weight,
                        float positionWeight,
                        float orientationWeight) {
            validateWeight(weight, "weight");
            validateWeight(positionWeight, "position_weight");
            validateWeight(orientationWeight, "orientation_weight");

            auto result = std::make_shared<mm::JointToJointSequenceErrorFunction>(character);
            result->setWeight(weight);
            result->setPositionWeight(positionWeight);
            result->setOrientationWeight(orientationWeight);

            return result;
          }),
          R"(A sequence error function that penalizes frame-to-frame changes in the relative
transform between two joints.

For each constraint with source joint A and reference joint B, this function computes
the relative transform at two consecutive frames and penalizes any change between them:

- Position error: ``relPos_{i+1} - relPos_i``
- Orientation error: ``relRot_{i+1} - relRot_i``

This keeps the relative transform (e.g. a hand's grip on an object) stable from frame
to frame.

:param character: The character to use.
:param weight: The weight of the error function. Defaults to 1.0.
:param position_weight: The weight of the position error. Defaults to 1.0.
:param orientation_weight: The weight of the orientation error. Defaults to 1.0.)",
          py::arg("character"),
          py::kw_only(),
          py::arg("weight") = 1.0f,
          py::arg("position_weight") = 1.0f,
          py::arg("orientation_weight") = 1.0f)
      .def(
          "add_constraint",
          [](mm::JointToJointSequenceErrorFunction& self,
             size_t sourceJoint,
             size_t referenceJoint,
             float constraintWeight,
             const std::string& name) {
            self.addConstraint(sourceJoint, referenceJoint, constraintWeight, name);
          },
          R"(Add a constraint between two joints.

:param source_joint: Index of the source joint (the joint whose relative pose is tracked).
:param reference_joint: Index of the reference joint (the frame of reference).
:param weight: Weight for this constraint. Defaults to 1.0.
:param name: Name for debugging. Defaults to empty string.)",
          py::arg("source_joint"),
          py::arg("reference_joint"),
          py::kw_only(),
          py::arg("weight") = 1.0f,
          py::arg("name") = "")
      .def(
          "clear_constraints",
          &mm::JointToJointSequenceErrorFunction::clearConstraints,
          "Clears all constraints from the error function.")
      .def_property_readonly(
          "num_constraints",
          &mm::JointToJointSequenceErrorFunction::getNumConstraints,
          "Returns the number of constraints.")
      .def_property(
          "weight",
          &mm::JointToJointSequenceErrorFunction::getWeight,
          &mm::JointToJointSequenceErrorFunction::setWeight,
          "The weight applied to the error function.")
      .def_property(
          "position_weight",
          &mm::JointToJointSequenceErrorFunction::getPositionWeight,
          &mm::JointToJointSequenceErrorFunction::setPositionWeight,
          "The weight of the position error.")
      .def_property(
          "orientation_weight",
          &mm::JointToJointSequenceErrorFunction::getOrientationWeight,
          &mm::JointToJointSequenceErrorFunction::setOrientationWeight,
          "The weight of the orientation error.");

  py::class_<
      mm::StateSequenceErrorFunction,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::StateSequenceErrorFunction>>(
      m,
      "StateSequenceErrorFunction",
      R"(A sequence error function that penalizes frame-to-frame changes in global joint positions and rotations, optionally relative to a target per-joint offset (see :meth:`set_target_state`).)")
      .def(
          py::init<>([](const mm::Character& character,
                        float weight,
                        float positionWeight,
                        float rotationWeight,
                        const std::optional<py::array_t<float>>& jointPositionWeights,
                        const std::optional<py::array_t<float>>& jointRotationWeights,
                        mm::RotationErrorType rotationErrorType) {
            validateWeight(weight, "weight");
            validateWeight(positionWeight, "position_weight");
            validateWeight(rotationWeight, "rotation_weight");
            validateWeights(jointPositionWeights, "joint_position_weights");
            validateWeights(jointRotationWeights, "joint_rotation_weights");

            auto result =
                std::make_shared<mm::StateSequenceErrorFunction>(character, rotationErrorType);
            result->setWeight(weight);
            result->setWeights(positionWeight, rotationWeight);

            const auto nJoints = character.skeleton.joints.size();
            if (jointPositionWeights.has_value()) {
              result->setPositionTargetWeights(
                  arrayToVec(jointPositionWeights, nJoints, 1.0f, "joint_position_weights"));
            }

            if (jointRotationWeights.has_value()) {
              result->setRotationTargetWeights(
                  arrayToVec(jointRotationWeights, nJoints, 1.0f, "joint_rotation_weights"));
            }

            return result;
          }),
          R"(A sequence error function that penalizes changes in global position and rotation.

:param character: The character to use.
:param weight: The weight of the error function.
:param position_weight: The weight of the position error.  Defaults to 1.0.
:param rotation_weight: The weight of the rotation error.  Defaults to 1.0.
:param joint_position_weights: The weights of the position error for each joint.  Defaults to all 1s.
:param joint_rotation_weights: The weights of the rotation error for each joint.  Defaults to all 1s.
:param rotation_error_type: The type of rotation error to use. Defaults to RotationMatrixDifference.)",
          py::arg("character"),
          py::kw_only(),
          py::arg("weight") = 1.0f,
          py::arg("position_weight") = 1.0f,
          py::arg("rotation_weight") = 1.0f,
          py::arg("joint_position_weights") = std::optional<Eigen::VectorXf>{},
          py::arg("joint_rotation_weights") = std::optional<Eigen::VectorXf>{},
          py::arg("rotation_error_type") = mm::RotationErrorType::RotationMatrixDifference)
      .def(
          "set_target_state",
          [](mm::StateSequenceErrorFunction& self, const py::array_t<float>& targetStateArray) {
            if (targetStateArray.ndim() != 2 || targetStateArray.shape(1) != 8) {
              throw std::runtime_error("Expected target state array of shape (njoints, 8)");
            }

            const auto targetTransforms = toTransformList(targetStateArray);
            if (targetTransforms.size() != self.getSkeleton().joints.size()) {
              throw std::runtime_error(
                  fmt::format(
                      "Expected target state array of shape (njoints, 8) where nJoints={} but got {}.",
                      self.getSkeleton().joints.size(),
                      getDimStr(targetStateArray)));
            }

            self.setTargetState(targetTransforms);
          },
          R"(Sets the target skeleton state for the error function.

  :param target_state: A numpy array of shape (njoints, 8) where each row contains
                       3D position, 4D quaternion (rotation), and 1D scale for each joint.)",
          py::arg("target_state"));

  py::class_<
      mm::ModelParametersSequenceErrorFunction,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::ModelParametersSequenceErrorFunction>>(
      m,
      "ModelParametersSequenceErrorFunction",
      R"(A sequence error function that penalizes frame-to-frame changes in model parameters.)")
      .def(
          py::init<>([](const mm::Character& character,
                        float weight,
                        const std::optional<Eigen::VectorXf>& targetWeights) {
            validateWeight(weight, "weight");
            validateWeights(targetWeights, "target_weights");

            auto result = std::make_shared<mm::ModelParametersSequenceErrorFunction>(character);
            result->setWeight(weight);

            if (targetWeights.has_value()) {
              MT_THROW_IF(
                  targetWeights->size() != character.parameterTransform.numAllModelParameters(),
                  "Invalid target weights; expected {} values but got {}",
                  character.parameterTransform.numAllModelParameters(),
                  targetWeights->size());
              result->setTargetWeights(targetWeights.value());
            }

            return result;
          }),
          R"(A sequence error function that penalizes changes in model parameters.

:param character: The character to use.
:param weight: The weight of the error function.
:param target_weights: The weights for each model parameter.  Defaults to all 1s.)",
          py::arg("character"),
          py::kw_only(),
          py::arg("weight") = 1.0f,
          py::arg("target_weights") = std::optional<Eigen::VectorXf>{});

  py::class_<mm::VertexVelocityConstraintT<float>>(
      m,
      "VertexVelocityConstraint",
      R"(A single vertex velocity constraint: a mesh vertex and its target frame-to-frame velocity.

Instances are read-only and are returned by the ``constraints`` property of :class:`VertexSequenceErrorFunction`.)")
      .def(
          "__repr__",
          [](const mm::VertexVelocityConstraintT<float>& self) {
            return fmt::format(
                "VertexVelocityConstraint(vertex_index={}, weight={}, target_velocity=[{:.3f}, {:.3f}, {:.3f}])",
                self.vertexIndex,
                self.weight,
                self.targetVelocity.x(),
                self.targetVelocity.y(),
                self.targetVelocity.z());
          })
      .def_readonly(
          "vertex_index",
          &mm::VertexVelocityConstraintT<float>::vertexIndex,
          "The index of the vertex to constrain.")
      .def_readonly(
          "weight", &mm::VertexVelocityConstraintT<float>::weight, "The weight of the constraint.")
      .def_readonly(
          "target_velocity",
          &mm::VertexVelocityConstraintT<float>::targetVelocity,
          "The target velocity for the vertex.");

  py::class_<
      mm::VertexSequenceErrorFunctionT<float>,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::VertexSequenceErrorFunctionT<float>>>(
      m,
      "VertexSequenceErrorFunction",
      R"(A sequence error function that penalizes deviation of mesh vertex velocities between consecutive frames from target velocities.)")
      .def(
          "__repr__",
          [](const mm::VertexSequenceErrorFunctionT<float>& self) {
            return fmt::format(
                "VertexSequenceErrorFunction(weight={}, num_constraints={})",
                self.getWeight(),
                self.getNumConstraints());
          })
      .def(
          py::init<>([](const mm::Character& character, float weight) {
            validateWeight(weight, "weight");
            auto result = std::make_shared<mm::VertexSequenceErrorFunctionT<float>>(character);
            result->setWeight(weight);
            return result;
          }),
          R"(A sequence error function that penalizes differences in vertex velocity between consecutive frames.

This function computes vertex velocities by taking the difference between consecutive frames
and penalizes deviations from target vertex velocities. It's useful for controlling vertex
motion in animations, cloth simulation, or any scenario where smooth vertex movement is desired.

:param character: The character to use.
:param weight: The weight applied to the error function.)",
          py::keep_alive<1, 2>(),
          py::arg("character"),
          py::kw_only(),
          py::arg("weight") = 1.0f)
      .def(
          "add_constraint",
          [](mm::VertexSequenceErrorFunctionT<float>& self,
             int vertexIndex,
             float weight,
             const Eigen::Vector3f& targetVelocity) {
            validateVertexIndex(vertexIndex, "vertex_index", self.getCharacter());
            validateWeight(weight, "weight");
            self.addConstraint(vertexIndex, weight, targetVelocity);
          },
          R"(Adds a vertex velocity constraint to the error function.

:param vertex_index: The index of the vertex to constrain.
:param weight: The weight of the constraint.
:param target_velocity: The target velocity for the vertex (difference between consecutive frames).)",
          py::arg("vertex_index"),
          py::arg("weight"),
          py::arg("target_velocity"))
      .def(
          "add_constraints",
          [](mm::VertexSequenceErrorFunctionT<float>& self,
             const py::array_t<int>& vertexIndex,
             const py::array_t<float>& weight,
             const py::array_t<float>& targetVelocity) {
            ArrayShapeValidator validator;
            const int nConsIdx = -1;
            validator.validate(vertexIndex, "vertex_index", {nConsIdx}, {"n_cons"});
            validateVertexIndex(vertexIndex, "vertex_index", self.getCharacter());
            validator.validate(weight, "weight", {nConsIdx}, {"n_cons"});
            validator.validate(targetVelocity, "target_velocity", {nConsIdx, 3}, {"n_cons", "xyz"});

            auto vertexIndexAcc = vertexIndex.unchecked<1>();
            auto weightAcc = weight.unchecked<1>();
            auto targetVelocityAcc = targetVelocity.unchecked<2>();

            py::gil_scoped_release release;

            for (py::ssize_t i = 0; i < vertexIndex.shape(0); ++i) {
              self.addConstraint(
                  vertexIndexAcc(i),
                  weightAcc(i),
                  Eigen::Vector3f(
                      targetVelocityAcc(i, 0), targetVelocityAcc(i, 1), targetVelocityAcc(i, 2)));
            }
          },
          R"(Adds multiple vertex velocity constraints to the error function.

:param vertex_index: A numpy array of size n for the indices of the vertices to constrain.
:param weight: A numpy array of size n for the weights of the constraints.
:param target_velocity: A numpy array of shape (n, 3) for the target velocities of the vertices.)",
          py::arg("vertex_index"),
          py::arg("weight"),
          py::arg("target_velocity"))
      .def(
          "clear_constraints",
          &mm::VertexSequenceErrorFunctionT<float>::clearConstraints,
          "Clears all vertex velocity constraints from the error function.")
      .def_property_readonly(
          "constraints",
          [](const mm::VertexSequenceErrorFunctionT<float>& self) { return self.getConstraints(); },
          "Returns the list of vertex velocity constraints.")
      .def_property_readonly(
          "num_constraints",
          &mm::VertexSequenceErrorFunctionT<float>::getNumConstraints,
          "Returns the number of vertex velocity constraints.")
      .def_property_readonly(
          "character",
          &mm::VertexSequenceErrorFunctionT<float>::getCharacter,
          "Returns the character used by this error function.",
          py::return_value_policy::reference_internal)
      .def_property(
          "weight",
          &mm::VertexSequenceErrorFunctionT<float>::getWeight,
          &mm::VertexSequenceErrorFunctionT<float>::setWeight,
          "The weight applied to the error function.");

  py::class_<
      mm::SDFCollisionSequenceErrorFunctionT<float>,
      mm::SequenceErrorFunction,
      std::shared_ptr<mm::SDFCollisionSequenceErrorFunctionT<float>>>(
      m,
      "SDFCollisionSequenceErrorFunction",
      R"(A sequence error function that penalizes mesh vertices sweeping through SDF colliders between consecutive frames, which a per-frame collision check can miss.)")
      .def(
          "__repr__",
          [](const mm::SDFCollisionSequenceErrorFunctionT<float>& self) {
            return fmt::format("SDFCollisionSequenceErrorFunction(weight={})", self.getWeight());
          })
      .def(
          py::init<>([](const mm::Character& character,
                        std::vector<mm::SDFColliderT<float>> sdfColliders,
                        const std::vector<int>& participatingVertices,
                        const std::vector<float>& vertexWeights,
                        float weight) {
            validateWeight(weight, "weight");
            auto result = std::make_shared<mm::SDFCollisionSequenceErrorFunctionT<float>>(
                character, sdfColliders, participatingVertices, vertexWeights);
            result->setWeight(weight);
            return result;
          }),
          R"(A sequence error function that penalizes a mesh vertex sweeping through an SDF collider between two consecutive frames.

The single-frame :class:`SDFCollisionErrorFunction` only sees penetration at each sampled pose, so a vertex moving fast enough to pass entirely through a thin collider (e.g. a finger) in one timestep is never penalized -- it "tunnels". This function closes that gap by sweeping the straight segment connecting a vertex's positions at consecutive frames and penalizing the deepest penetration that segment reaches inside a collider. It spans two frames and is added to a :class:`SequenceSolverFunction` with :meth:`SequenceSolverFunction.add_sequence_error_function`.

:param character: The character containing skeleton, mesh, and skin weights.
:param sdf_colliders: List of :class:`pymomentum.geometry.SDFCollider` objects to sweep against.
:param participating_vertices: Vertex indices to include in collision testing (empty = all vertices).
:param vertex_weights: Per-vertex collision weights (empty = uniform weight of 1.0).
:param weight: The weight applied to the error function.)",
          py::keep_alive<1, 2>(),
          py::arg("character"),
          py::arg("sdf_colliders"),
          py::arg("participating_vertices") = std::vector<int>{},
          py::arg("vertex_weights") = std::vector<float>{},
          py::kw_only(),
          py::arg("weight") = 1.0f)
      .def_property(
          "weight",
          &mm::SDFCollisionSequenceErrorFunctionT<float>::getWeight,
          &mm::SDFCollisionSequenceErrorFunctionT<float>::setWeight,
          "The weight applied to the error function.")
      .def_property_readonly(
          "character",
          &mm::SDFCollisionSequenceErrorFunctionT<float>::getCharacter,
          "Returns the character used by this error function.",
          py::return_value_policy::reference_internal);
}

} // namespace pymomentum
