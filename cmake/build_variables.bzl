# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

def fix_path(prefix, list_with_prefix):
    return [elem.replace(prefix, "") for elem in list_with_prefix]

common_public_headers = [
    "common/aligned.h",
    "common/checks.h",
    "common/exception.h",
    "common/filesystem.h",
    "common/fwd.h",
    "common/log_channel.h",
    "common/log.h",
    "common/maybe_atomic.h",
    "common/memory.h",
    "common/profile.h",
    "common/string.h",
]

common_sources = [
    "common/log.cpp",
    "common/string.cpp",
]

common_test_sources = [
    "test/common/aligned_allocator_test.cpp",
    "test/common/exception_test.cpp",
    "test/common/log_test.cpp",
    "test/common/string_test.cpp",
]

parallel_public_headers = [
    "common/parallel.h",
]

parallel_test_sources = [
    "test/common/maybe_atomic_test.cpp",
    "test/common/parallel_test.cpp",
]

progress_bar_public_headers = [
    "common/progress_bar.h",
]

progress_bar_sources = [
    "common/progress_bar.cpp",
]

progress_bar_test_sources = [
    "test/common/progress_bar_test.cpp",
]

simd_public_headers = [
    "simd/simd.h",
]

simd_test_sources = [
    "test/simd/simd_test.cpp",
]

camera_public_headers = [
    "camera/camera.h",
    "camera/fwd.h",
    "camera/projection_utils.h",
]

camera_sources = [
    "camera/camera.cpp",
    "camera/projection_utils.cpp",
]

camera_test_sources = [
    "test/camera/test_camera.cpp",
    "test/camera/test_projection_utils.cpp",
]

fmt_eigen_public_headers = [
    "math/fmt_eigen.h",
]

online_qr_public_headers = [
    "math/online_householder_qr.h",
    "math/scratch_matrix.h",
    "math/span_compat.h",
    "math/sparse_online_householder_qr.h",
]

online_qr_sources = [
    "math/online_householder_qr.cpp",
    "math/sparse_online_householder_qr.cpp",
]

online_qr_test_sources = [
    "test/math/online_qr_test.cpp",
    "test/math/sparse_online_qr_test.cpp",
]

math_public_headers = [
    "math/constants.h",
    "math/covariance_matrix.h",
    "math/fwd.h",
    "math/generalized_loss.h",
    "math/intersection.h",
    "math/mesh.h",
    "math/mppca.h",
    "math/random-inl.h",
    "math/random.h",
    "math/support_polygon.h",
    "math/transform.h",
    "math/types.h",
    "math/utility.h",
]

math_sources = [
    "math/covariance_matrix.cpp",
    "math/generalized_loss.cpp",
    "math/intersection.cpp",
    "math/mesh.cpp",
    "math/mppca.cpp",
    "math/support_polygon.cpp",
    "math/transform.cpp",
    "math/utility.cpp",
]

math_test_sources = [
    "test/math/covariance_matrix_test.cpp",
    "test/math/generalized_loss_test.cpp",
    "test/math/intersection_test.cpp",
    "test/math/mesh_test.cpp",
    "test/math/mppca_test.cpp",
    "test/math/random_test.cpp",
    "test/math/rotation_fitting_test.cpp",
    "test/math/support_polygon_test.cpp",
    "test/math/transform_test.cpp",
    "test/math/utility_test.cpp",
]

coordinate_system_public_headers = [
    "math/coordinate_system.h",
]

coordinate_system_sources = [
    "math/coordinate_system.cpp",
]

coordinate_system_test_sources = [
    "test/math/coordinate_system_test.cpp",
]

simd_generalized_loss_public_headers = [
    "math/simd_generalized_loss.h",
]

simd_generalized_loss_sources = [
    "math/simd_generalized_loss.cpp",
]

simd_generalized_loss_test_sources = [
    "test/math/simd_generalized_loss_test.cpp",
]

solver_public_headers = [
    "solver/fwd.h",
    "solver/gauss_newton_solver.h",
    "solver/gauss_newton_solver_sparse.h",
    "solver/jtj_accumulator.h",
    "solver/solver_function.h",
    "solver/solver.h",
    "solver/subset_gauss_newton_solver.h",
    "solver/gradient_descent_solver.h",
    "solver/gauss_newton_solver_qr.h",
    "solver/online_qr_accumulation.h",
    "solver/trust_region_qr.h",
]

solver_sources = [
    "solver/gauss_newton_solver.cpp",
    "solver/gauss_newton_solver_sparse.cpp",
    "solver/jtj_accumulator.cpp",
    "solver/solver_function.cpp",
    "solver/solver.cpp",
    "solver/subset_gauss_newton_solver.cpp",
    "solver/gradient_descent_solver.cpp",
    "solver/gauss_newton_solver_qr.cpp",
    "solver/online_qr_accumulation.cpp",
    "solver/trust_region_qr.cpp",
]

solver_test_sources = [
    "test/solver/gauss_newton_solver_test.cpp",
    "test/solver/gradient_descent_solver_test.cpp",
    "test/solver/jtj_accumulator_test.cpp",
    "test/solver/online_qr_accumulation_test.cpp",
    "test/solver/solver_function_test.cpp",
    "test/solver/solver_test.cpp",
    "test/solver/subset_gauss_newton_solver_test.cpp",
    "test/solver/trust_region_qr_test.cpp",
]

# Built as its own CMake test; see the solver_test TODO in CMakeLists.txt.
gauss_newton_solver_test_sources = [
    "test/solver/gauss_newton_solver_test.cpp",
    "test/solver/jtj_accumulator_test.cpp",
]

# Built as its own CMake test; see the solver_test TODO in CMakeLists.txt.
trust_region_qr_test_sources = [
    "test/solver/online_qr_accumulation_test.cpp",
    "test/solver/trust_region_qr_test.cpp",
]

skeleton_public_headers = [
    "character/fwd.h",
    "character/joint_state.h",
    "character/joint.h",
    "character/parameter_limits.h",
    "character/parameter_transform.h",
    "character/skeleton_state.h",
    "character/skeleton.h",
    "character/skeleton_utility.h",
    "character/types.h",
]

skeleton_sources = [
    "character/joint_state.cpp",
    "character/parameter_limits.cpp",
    "character/parameter_transform.cpp",
    "character/skeleton_state.cpp",
    "character/skeleton.cpp",
    "character/skeleton_utility.cpp",
]

character_public_headers = [
    "character/blend_shape_base.h",
    "character/blend_shape_skinning.h",
    "character/blend_shape.h",
    "character/character_state.h",
    "character/character_utility.h",
    "character/character.h",
    "character/collision_geometry_state.h",
    "character/collision_geometry.h",
    "character/inverse_parameter_transform.h",
    "character/linear_skinning.h",
    "character/locator_state.h",
    "character/locator.h",
    "character/marker.h",
    "character/mesh_state.h",
    "character/pose_shape.h",
    "character/sdf_collision_geometry.h",
    "character/skinned_locator.h",
    "character/skin_weights.h",
    "character/texture_classification.h",
]

character_sources = [
    "character/blend_shape_base.cpp",
    "character/blend_shape_skinning.cpp",
    "character/blend_shape.cpp",
    "character/character_state.cpp",
    "character/character_utility.cpp",
    "character/character.cpp",
    "character/collision_geometry_state.cpp",
    "character/inverse_parameter_transform.cpp",
    "character/linear_skinning.cpp",
    "character/locator_state.cpp",
    "character/marker.cpp",
    "character/mesh_state.cpp",
    "character/pose_shape.cpp",
    "character/skin_weights.cpp",
    "character/texture_classification.cpp",
]

character_test_sources = [
    "test/character/blend_shape_skinning_test.cpp",
    "test/character/blend_shape_test.cpp",
    "test/character/character_blend_shape_test.cpp",
    "test/character/character_mesh_test.cpp",
    "test/character/character_state_test.cpp",
    "test/character/character_test.cpp",
    "test/character/character_utility_test.cpp",
    "test/character/collision_geometry_state_test.cpp",
    "test/character/collision_geometry_test.cpp",
    "test/character/forward_kinematics_test.cpp",
    "test/character/joint_test.cpp",
    "test/character/joint_state_test.cpp",
    "test/character/linear_skinning_test.cpp",
    "test/character/locator_test.cpp",
    "test/character/locator_state_test.cpp",
    "test/character/marker_test.cpp",
    "test/character/mesh_reduction_test.cpp",
    "test/character/parameter_limits_test.cpp",
    "test/character/parameter_transform_test.cpp",
    "test/character/pose_shape_test.cpp",
    "test/character/simplify_test.cpp",
    "test/character/skeleton_bake_test.cpp",
    "test/character/skeleton_state_test.cpp",
    "test/character/skeleton_test.cpp",
    "test/character/skeleton_utility_test.cpp",
    "test/character/skin_weights_test.cpp",
]

character_solver_public_headers = [
    "character_solver/aim_error_function.h",
    "character_solver/camera_intrinsics_parameters.h",
    "character_solver/camera_projection_error_function.h",
    "character_solver/camera_vertex_projection_error_function.h",
    "character_solver/center_of_mass_error_function.h",
    "character_solver/collision_error_function.h",
    "character_solver/collision_error_function_stateless.h",
    "character_solver/distance_error_function.h",
    "character_solver/error_function_types.h",
    "character_solver/error_function_utils.h",
    "character_solver/fixed_axis_error_function.h",
    "character_solver/floor_error_function.h",
    "character_solver/fwd.h",
    "character_solver/height_error_function.h",
    "character_solver/joint_error_function-inl.h",
    "character_solver/joint_error_function.h",
    "character_solver/joint_to_joint_distance_error_function.h",
    "character_solver/joint_to_joint_orientation_error_function.h",
    "character_solver/joint_to_joint_position_error_function.h",
    "character_solver/limit_error_function.h",
    "character_solver/model_parameters_error_function.h",
    "character_solver/normal_error_function.h",
    "character_solver/orientation_error_function.h",
    "character_solver/plane_collision_error_function.h",
    "character_solver/plane_collision_query.h",
    "character_solver/plane_error_function.h",
    "character_solver/point_triangle_vertex_error_function.h",
    "character_solver/pose_prior_error_function.h",
    "character_solver/position_error_function.h",
    "character_solver/projection_error_function.h",
    "character_solver/sdf_collision_error_function.h",
    "character_solver/sdf_collision_utility.h",
    "character_solver/skeleton_derivative.h",
    "character_solver/skeleton_error_function.h",
    "character_solver/skeleton_solver_function.h",
    "character_solver/skinned_locator_error_function.h",
    "character_solver/skinned_locator_triangle_error_function.h",
    "character_solver/skinning_weight_iterator.h",
    "character_solver/state_error_function.h",
    "character_solver/support_contacts.h",
    "character_solver/transform_pose.h",
    "character_solver/vertex_error_function.h",
    "character_solver/vertex_normal_error_function.h",
    "character_solver/vertex_plane_error_function.h",
    "character_solver/vertex_position_error_function.h",
    "character_solver/vertex_projection_error_function.h",
    "character_solver/vertex_sdf_error_function.h",
    "character_solver/vertex_vertex_distance_error_function.h",
]

character_solver_sources = [
    "character_solver/aim_error_function.cpp",
    "character_solver/camera_intrinsics_parameters.cpp",
    "character_solver/camera_projection_error_function.cpp",
    "character_solver/camera_vertex_projection_error_function.cpp",
    "character_solver/center_of_mass_error_function.cpp",
    "character_solver/collision_error_function.cpp",
    "character_solver/collision_error_function_stateless.cpp",
    "character_solver/distance_error_function.cpp",
    "character_solver/error_function_types.cpp",
    "character_solver/fixed_axis_error_function.cpp",
    "character_solver/floor_error_function.cpp",
    "character_solver/height_error_function.cpp",
    "character_solver/joint_to_joint_distance_error_function.cpp",
    "character_solver/joint_to_joint_orientation_error_function.cpp",
    "character_solver/joint_to_joint_position_error_function.cpp",
    "character_solver/limit_error_function.cpp",
    "character_solver/model_parameters_error_function.cpp",
    "character_solver/normal_error_function.cpp",
    "character_solver/orientation_error_function.cpp",
    "character_solver/plane_collision_error_function.cpp",
    "character_solver/plane_collision_query.cpp",
    "character_solver/plane_error_function.cpp",
    "character_solver/point_triangle_vertex_error_function.cpp",
    "character_solver/pose_prior_error_function.cpp",
    "character_solver/position_error_function.cpp",
    "character_solver/projection_error_function.cpp",
    "character_solver/sdf_collision_error_function.cpp",
    "character_solver/skeleton_derivative.cpp",
    "character_solver/skeleton_solver_function.cpp",
    "character_solver/skinned_locator_error_function.cpp",
    "character_solver/skinned_locator_triangle_error_function.cpp",
    "character_solver/skinning_weight_iterator.cpp",
    "character_solver/state_error_function.cpp",
    "character_solver/support_contacts.cpp",
    "character_solver/transform_pose.cpp",
    "character_solver/vertex_error_function.cpp",
    "character_solver/vertex_normal_error_function.cpp",
    "character_solver/vertex_plane_error_function.cpp",
    "character_solver/vertex_position_error_function.cpp",
    "character_solver/vertex_projection_error_function.cpp",
    "character_solver/vertex_sdf_error_function.cpp",
    "character_solver/vertex_vertex_distance_error_function.cpp",
]

character_solver_test_sources = [
    "test/character_solver/aim_error_function_test.cpp",
    "test/character_solver/blend_shape_test.cpp",
    "test/character_solver/camera_projection_error_function_test.cpp",
    "test/character_solver/camera_vertex_projection_error_function_test.cpp",
    "test/character_solver/center_of_mass_error_function_test.cpp",
    "test/character_solver/collision_error_function_test.cpp",
    "test/character_solver/distance_error_function_test.cpp",
    "test/character_solver/fixed_axis_error_function_test.cpp",
    "test/character_solver/floor_error_function_test.cpp",
    "test/character_solver/height_error_function_test.cpp",
    "test/character_solver/inverse_kinematics_test.cpp",
    "test/character_solver/joint_to_joint_distance_error_function_test.cpp",
    "test/character_solver/joint_to_joint_orientation_error_function_test.cpp",
    "test/character_solver/joint_to_joint_position_error_function_test.cpp",
    "test/character_solver/limit_error_function_loss_test.cpp",
    "test/character_solver/limit_error_function_test.cpp",
    "test/character_solver/normal_error_function_test.cpp",
    "test/character_solver/orientation_error_function_test.cpp",
    "test/character_solver/plane_collision_error_function_test.cpp",
    "test/character_solver/plane_error_function_test.cpp",
    "test/character_solver/point_triangle_vertex_error_function_test.cpp",
    "test/character_solver/position_error_function_test.cpp",
    "test/character_solver/projection_error_function_test.cpp",
    "test/character_solver/skeleton_derivative_test.cpp",
    "test/character_solver/skinned_locator_error_function_test.cpp",
    "test/character_solver/solver_test.cpp",
    "test/character_solver/state_error_function_test.cpp",
    "test/character_solver/support_contacts_test.cpp",
    "test/character_solver/vertex_normal_error_function_test.cpp",
    "test/character_solver/vertex_plane_error_function_test.cpp",
    "test/character_solver/vertex_position_error_function_test.cpp",
    "test/character_solver/vertex_projection_error_function_test.cpp",
    "test/character_solver/vertex_sdf_error_function_test.cpp",
    "test/character_solver/vertex_vertex_distance_error_function_test.cpp",
]

character_solver_simd_public_headers = [
    "character_solver_simd/fwd.h",
    "character_solver_simd/simd_aim_error_function.h",
    "character_solver_simd/simd_constraints_base.h",
    "character_solver_simd/simd_distance_error_function.h",
    "character_solver_simd/simd_fixed_axis_error_function.h",
    "character_solver_simd/simd_helpers.h",
    "character_solver_simd/simd_joint_to_joint_distance_error_function.h",
    "character_solver_simd/simd_normal_error_function.h",
    "character_solver_simd/simd_orientation_error_function.h",
    "character_solver_simd/simd_plane_error_function.h",
    "character_solver_simd/simd_position_error_function.h",
    "character_solver_simd/simd_projection_error_function.h",
    "character_solver_simd/simd_state_error_function.h",
]

character_solver_simd_sources = [
    "character_solver_simd/simd_aim_error_function.cpp",
    "character_solver_simd/simd_distance_error_function.cpp",
    "character_solver_simd/simd_fixed_axis_error_function.cpp",
    "character_solver_simd/simd_joint_to_joint_distance_error_function.cpp",
    "character_solver_simd/simd_normal_error_function.cpp",
    "character_solver_simd/simd_orientation_error_function.cpp",
    "character_solver_simd/simd_plane_error_function.cpp",
    "character_solver_simd/simd_position_error_function.cpp",
    "character_solver_simd/simd_projection_error_function.cpp",
    "character_solver_simd/simd_state_error_function.cpp",
]

character_solver_simd_test_sources = [
    "test/character_solver_simd/simd_aim_error_function_test.cpp",
    "test/character_solver_simd/simd_distance_error_function_test.cpp",
    "test/character_solver_simd/simd_fixed_axis_error_function_test.cpp",
    "test/character_solver_simd/simd_joint_to_joint_distance_error_function_test.cpp",
    "test/character_solver_simd/simd_normal_error_function_test.cpp",
    "test/character_solver_simd/simd_orientation_error_function_test.cpp",
    "test/character_solver_simd/simd_plane_error_function_test.cpp",
    "test/character_solver_simd/simd_position_error_function_test.cpp",
    "test/character_solver_simd/simd_projection_error_function_test.cpp",
    "test/character_solver_simd/simd_state_error_function_test.cpp",
]

character_sequence_solver_public_headers = [
    "character_sequence_solver/acceleration_sequence_error_function.h",
    "character_sequence_solver/finite_difference_sequence_error_function.h",
    "character_sequence_solver/fwd.h",
    "character_sequence_solver/jerk_sequence_error_function.h",
    "character_sequence_solver/joint_to_joint_sequence_error_function.h",
    "character_sequence_solver/model_parameters_difference_sequence_error_function.h",
    "character_sequence_solver/model_parameters_sequence_error_function.h",
    "character_sequence_solver/multipose_solver_function.h",
    "character_sequence_solver/multipose_solver.h",
    "character_sequence_solver/position_sequence_error_function.h",
    "character_sequence_solver/sdf_collision_sequence_error_function.h",
    "character_sequence_solver/sequence_error_function.h",
    "character_sequence_solver/sequence_cholesky_solver.h",
    "character_sequence_solver/sequence_solver_base.h",
    "character_sequence_solver/sequence_solver_function.h",
    "character_sequence_solver/sequence_solver.h",
    "character_sequence_solver/state_sequence_error_function.h",
    "character_sequence_solver/velocity_magnitude_sequence_error_function.h",
    "character_sequence_solver/vertex_sequence_error_function.h",
]

character_sequence_solver_sources = [
    "character_sequence_solver/acceleration_sequence_error_function.cpp",
    "character_sequence_solver/finite_difference_sequence_error_function.cpp",
    "character_sequence_solver/jerk_sequence_error_function.cpp",
    "character_sequence_solver/joint_to_joint_sequence_error_function.cpp",
    "character_sequence_solver/model_parameters_difference_sequence_error_function.cpp",
    "character_sequence_solver/model_parameters_sequence_error_function.cpp",
    "character_sequence_solver/multipose_solver_function.cpp",
    "character_sequence_solver/multipose_solver.cpp",
    "character_sequence_solver/position_sequence_error_function.cpp",
    "character_sequence_solver/sdf_collision_sequence_error_function.cpp",
    "character_sequence_solver/sequence_cholesky_solver.cpp",
    "character_sequence_solver/sequence_solver_function.cpp",
    "character_sequence_solver/sequence_solver.cpp",
    "character_sequence_solver/state_sequence_error_function.cpp",
    "character_sequence_solver/velocity_magnitude_sequence_error_function.cpp",
    "character_sequence_solver/vertex_sequence_error_function.cpp",
]

character_sequence_solver_test_sources = [
    "test/character_sequence_solver/sequence_test.cpp",
    "test/character_sequence_solver/solver_test.cpp",
]

diff_ik_public_headers = [
    "diff_ik/ceres_utility.h",
    "diff_ik/fully_differentiable_body_ik.h",
    "diff_ik/fully_differentiable_distance_error_function.h",
    "diff_ik/fully_differentiable_motion_error_function.h",
    "diff_ik/fully_differentiable_orientation_error_function.h",
    "diff_ik/fully_differentiable_pose_prior_error_function.h",
    "diff_ik/fully_differentiable_position_error_function.h",
    "diff_ik/fully_differentiable_projection_error_function.h",
    "diff_ik/fully_differentiable_skeleton_error_function.h",
    "diff_ik/fully_differentiable_state_error_function.h",
    "diff_ik/fwd.h",
    "diff_ik/union_error_function.h",
]

diff_ik_sources = [
    "diff_ik/fully_differentiable_body_ik.cpp",
    "diff_ik/fully_differentiable_distance_error_function.cpp",
    "diff_ik/fully_differentiable_motion_error_function.cpp",
    "diff_ik/fully_differentiable_orientation_error_function.cpp",
    "diff_ik/fully_differentiable_pose_prior_error_function.cpp",
    "diff_ik/fully_differentiable_position_error_function.cpp",
    "diff_ik/fully_differentiable_projection_error_function.cpp",
    "diff_ik/fully_differentiable_skeleton_error_function.cpp",
    "diff_ik/fully_differentiable_state_error_function.cpp",
    "diff_ik/union_error_function.cpp",
]

diff_ik_test_headers = [
    "test/diff_ik/test_util.h",
]

diff_ik_test_sources = [
    "test/diff_ik/test_differentiable_ik.cpp",
    "test/diff_ik/test_error_functions.cpp",
    "test/diff_ik/test_util.cpp",
]

io_common_public_headers = [
    "io/common/gsl_utils.h",
    "io/common/name_utils.h",
    "io/common/stable_sort_order.h",
    "io/common/stream_utils.h",
]

io_common_sources = [
    "io/common/stable_sort_order.cpp",
    "io/common/stream_utils.cpp",
]

io_json_utils_public_headers = [
    "io/common/json_utils.h",
]

io_json_utils_sources = [
    "io/common/json_utils.cpp",
]

io_common_test_sources = [
    "test/io/common/json_utils_test.cpp",
    "test/io/common/name_utils_test.cpp",
    "test/io/common/stable_sort_order_test.cpp",
    "test/io/common/stream_utils_test.cpp",
]

io_file_save_options_public_headers = [
    "io/file_save_options.h",
]

io_skeleton_public_headers = [
    "io/skeleton/locator_io.h",
    "io/skeleton/mppca_io.h",
    "io/skeleton/parameter_limits_io.h",
    "io/skeleton/parameter_transform_io.h",
    "io/skeleton/parameters_io.h",
    "io/skeleton/utility.h",
]

io_skeleton_sources = [
    "io/skeleton/locator_io.cpp",
    "io/skeleton/mppca_io.cpp",
    "io/skeleton/parameter_limits_io.cpp",
    "io/skeleton/parameter_transform_io.cpp",
    "io/skeleton/parameters_io.cpp",
    "io/skeleton/utility.cpp",
]

io_skeleton_test_sources = [
    "test/io/io_model_parser_test.cpp",
    "test/io/io_locators_test.cpp",
    "test/io/io_parameter_limits_test.cpp",
]

io_shape_public_headers = [
    "io/shape/blend_shape_io.h",
    "io/shape/pose_shape_io.h",
]

io_shape_sources = [
    "io/shape/blend_shape_io.cpp",
    "io/shape/pose_shape_io.cpp",
]

io_shape_test_sources = [
    "test/io/blend_shape_io_test.cpp",
    "test/io/pose_shape_io_test.cpp",
]

io_fbx_public_headers = [
    "io/fbx/fbx_builder.h",
    "io/fbx/fbx_io.h",
]

io_fbx_private_headers = [
    "io/fbx/fbx_io_internal.h",
    "io/fbx/fbx_memory_stream.h",
    "io/fbx/marker_property_names.h",
    "io/fbx/openfbx_loader.h",
    "io/fbx/polygon_data.h",
]

io_fbx_sources = [
    "io/fbx/fbx_builder.cpp",
    "io/fbx/fbx_io.cpp",
    "io/fbx/fbx_memory_stream.cpp",
    "io/fbx/openfbx_loader.cpp",
    "io/fbx/polygon_data.cpp",
]

io_fbx_test_sources = [
    "test/io/io_fbx_builder_test.cpp",
    "test/io/io_fbx_test.cpp",
]

io_gltf_public_headers = [
    "io/gltf/gltf_builder.h",
    "io/gltf/gltf_io.h",
]

io_gltf_private_headers = [
    "io/gltf/gltf_animation_io.h",
    "io/gltf/gltf_io_internal.h",
    "io/gltf/gltf_mesh_io.h",
    "io/gltf/gltf_skeleton_io.h",
    "io/gltf/utils/accessor_utils.h",
    "io/gltf/utils/coordinate_utils.h",
    "io/gltf/utils/momentum_extension.h",
]

io_gltf_sources = [
    "io/gltf/gltf_animation_io.cpp",
    "io/gltf/gltf_builder.cpp",
    "io/gltf/gltf_io.cpp",
    "io/gltf/gltf_mesh_io.cpp",
    "io/gltf/gltf_skeleton_io.cpp",
]

io_gltf_test_sources = [
    "test/io/io_gltf_test.cpp",
]

io_gltf_mesh_test_sources = [
    "test/io/io_gltf_mesh_test.cpp",
]

io_usd_public_headers = [
    "io/usd/usd_io.h",
]

io_usd_private_headers = [
    "io/usd/usd_animation_io.h",
    "io/usd/usd_mesh_io.h",
    "io/usd/usd_skeleton_io.h",
    "io/usd/usd_utils.h",
]

io_usd_sources = [
    "io/usd/usd_animation_io.cpp",
    "io/usd/usd_io.cpp",
    "io/usd/usd_mesh_io.cpp",
    "io/usd/usd_skeleton_io.cpp",
    "io/usd/usd_utils.cpp",
]

io_usd_test_sources = [
    "test/io/io_usd_test.cpp",
]

io_usd_gltf_roundtrip_test_sources = [
    "test/io/io_usd_gltf_roundtrip_test.cpp",
]

io_urdf_public_headers = [
    "io/urdf/urdf_io.h",
    "io/urdf/urdf_mesh_io.h",
]

io_urdf_private_headers = [
    "io/urdf/urdf_headers.h",
]

io_urdf_sources = [
    "io/urdf/urdf_io.cpp",
    "io/urdf/urdf_mesh_io.cpp",
]

io_urdf_test_sources = [
    "test/io/io_urdf_test.cpp",
]

io_legacy_json_public_headers = [
    "io/legacy_json/legacy_json_io.h",
]

io_legacy_json_sources = [
    "io/legacy_json/legacy_json_io.cpp",
]

io_legacy_json_test_sources = [
    "test/io/io_legacy_json_test.cpp",
]

io_obj_public_headers = [
    "io/obj/obj_io.h",
]

io_obj_sources = [
    "io/obj/obj_io.cpp",
]

io_obj_test_sources = [
    "test/io/io_obj_test.cpp",
]

io_bvh_public_headers = [
    "io/bvh/bvh_io.h",
]

io_bvh_sources = [
    "io/bvh/bvh_io.cpp",
]

io_bvh_test_sources = [
    "test/io/io_bvh_test.cpp",
]

io_motion_public_headers = [
    "io/motion/mmo_io.h",
]

io_motion_sources = [
    "io/motion/mmo_io.cpp",
]

io_motion_test_sources = [
    "test/io/mmo_io_test.cpp",
]

io_marker_public_headers = [
    "io/marker/c3d_io.h",
    "io/marker/conversions.h",
    "io/marker/coordinate_system.h",
    "io/marker/marker_io.h",
    "io/marker/trc_io.h",
]

io_marker_sources = [
    "io/marker/c3d_io.cpp",
    "io/marker/conversions.cpp",
    "io/marker/marker_io.cpp",
    "io/marker/trc_io.cpp",
]

io_marker_test_sources = [
    "test/io/io_marker_test.cpp",
]

io_public_headers = [
    "io/character_io.h",
]

io_sources = [
    "io/character_io.cpp",
]

test_helpers_public_headers = [
    "test/helpers/expect_throw.h",
    "test/helpers/unique_temporary_directory.h",
    "test/helpers/unique_temporary_file.h",
]

test_helpers_sources = [
    "test/helpers/unique_temporary_directory.cpp",
    "test/helpers/unique_temporary_file.cpp",
]

character_test_helpers_public_headers = [
    "test/character/character_helpers.h",
]

character_test_helpers_sources = [
    "test/character/character_helpers.cpp",
]

character_test_helpers_gtest_public_headers = [
    "test/character/character_helpers_gtest.h",
]

character_test_helpers_gtest_sources = [
    "test/character/character_helpers_gtest.cpp",
]

solver_test_helper_public_headers = [
    "test/solver/solver_test_helpers.h",
]

error_function_helper_public_headers = [
    "test/character_solver/error_function_helpers.h",
]

error_function_helper_sources = [
    "test/character_solver/error_function_helpers.cpp",
]

io_test_helper_public_headers = [
    "test/io/io_helpers.h",
]

io_test_helper_sources_android = [
    "test/io/io_helpers_linux.cpp",
    "test/io/io_helpers.cpp",
]

io_test_helper_sources_iphoneos = [
    "test/io/io_helpers_iphoneos.cpp",
    "test/io/io_helpers.cpp",
]

io_test_helper_sources_linux = io_test_helper_sources_android

io_test_helper_sources_macos = [
    "test/io/io_helpers_macos.mm",
    "test/io/io_helpers.cpp",
]

io_test_helper_sources_windows = [
    "test/io/io_helpers_win32.cpp",
    "test/io/io_helpers.cpp",
]

marker_tracker_public_headers = [
    "marker_tracking/glove_utils.h",
    "marker_tracking/marker_gap_fill.h",
    "marker_tracking/tracker_utils.h",
    "marker_tracking/marker_tracker.h",
]

marker_tracker_sources = [
    "marker_tracking/glove_utils.cpp",
    "marker_tracking/marker_gap_fill.cpp",
    "marker_tracking/marker_tracker.cpp",
    "marker_tracking/tracker_utils.cpp",
]

marker_gap_fill_test_sources = [
    "test/marker_tracking/marker_gap_fill_test.cpp",
]

glove_utils_test_sources = [
    "test/marker_tracking/glove_utils_test.cpp",
]

app_utils_public_headers = [
    "marker_tracking/app_utils.h",
]

app_utils_sources = [
    "marker_tracking/app_utils.cpp",
]

process_markers_public_headers = [
    "marker_tracking/process_markers.h",
]

process_markers_sources = [
    "marker_tracking/process_markers.cpp",
]

process_markers_test_sources = [
    "test/process_markers/process_markers_test.cpp",
]

rerun_eigen_adapters_public_headers = [
    "gui/rerun/eigen_adapters.h",
]

rerun_public_headers = [
    "gui/rerun/logger.h",
    "gui/rerun/logging_redirect.h",
    "gui/rerun/rerun_compat.h",
]

rerun_sources = [
    "gui/rerun/logger.cpp",
    "gui/rerun/logging_redirect.cpp",
]

rerun_sink_public_headers = [
    "gui/rerun/rerun_sink.h",
]

rerun_sink_sources = [
    "gui/rerun/rerun_sink.cpp",
]

rerun_test_sources = [
    "test/gui/rerun/eigen_adapters_test.cpp",
    "test/gui/rerun/logger_test.cpp",
    "test/gui/rerun/rerun_compat_test.cpp",
]

rerun_sink_test_sources = [
    "test/gui/rerun/rerun_sink_test.cpp",
]

#==========
# Examples
#==========

hello_world_sources = [
    "examples/hello_world/main.cpp",
]

convert_model_sources = [
    "examples/convert_model/convert_model.cpp",
]

convert_model_helpers_sources = [
    "examples/convert_model/convert_model_helpers.cpp",
]

convert_model_headers = [
    "examples/convert_model/convert_model_helpers.h",
]

export_rig_sources = [
    "examples/convert_model/export_rig.cpp",
]

apply_motion_sources = [
    "examples/convert_model/apply_motion.cpp",
]

split_characters_sources = [
    "examples/convert_model/split_characters.cpp",
]

combine_characters_sources = [
    "examples/convert_model/combine_characters.cpp",
]

convert_model_test_headers = [
    "examples/convert_model/convert_model_test_helpers.h",
]

convert_model_test_sources = [
    "examples/convert_model/convert_model_test.cpp",
]

convert_model_integration_test_sources = [
    "examples/convert_model/convert_model_integration_test.cpp",
]

print_fps_sources = [
    "examples/print_fps/print_fps.cpp",
]

glb_viewer_sources = [
    "examples/glb_viewer/glb_viewer.cpp",
]

fbx_viewer_sources = [
    "examples/fbx_viewer/fbx_viewer.cpp",
]

urdf_viewer_sources = [
    "examples/urdf_viewer/urdf_viewer.cpp",
]

usd_viewer_sources = [
    "examples/usd_viewer/usd_viewer.cpp",
]

bvh_viewer_sources = [
    "examples/bvh_viewer/bvh_viewer.cpp",
]

c3d_viewer_sources = [
    "examples/c3d_viewer/c3d_viewer.cpp",
]

animate_shapes_sources = [
    "examples/animate_shapes/animate_shapes.cpp",
]

export_objs_sources = [
    "examples/export_objs/export_objs.cpp",
]

process_markers_app_sources = [
    "examples/process_markers_app/process_markers_app.cpp",
]

refine_motion_sources = [
    "examples/refine_motion/refine_motion.cpp",
]

rasterizer_cuda_private_headers = [
    "rasterizer/cuda_rasterizer_kernels.cuh",
]

rasterizer_cuda_public_headers = [
    "rasterizer/cuda_rasterizer.h",
]

rasterizer_cuda_sources = [
    "rasterizer/cuda_rasterizer.cpp",
    "rasterizer/cuda_rasterizer.cu",
]

rasterizer_cuda_test_sources = [
    "test/rasterizer/test_cuda_rasterizer.cpp",
]

rasterizer_public_headers = [
    "rasterizer/geometry.h",
    "rasterizer/fwd.h",
    "rasterizer/image.h",
    "rasterizer/rasterizer.h",
    "rasterizer/rasterizer_internal.h",
    "rasterizer/tensor.h",
    "rasterizer/text_rasterizer.h",
    "rasterizer/utility.h",
]

rasterizer_sources = [
    "rasterizer/geometry.cpp",
    "rasterizer/rasterizer.cpp",
    "rasterizer/rasterizer_2d.cpp",
    "rasterizer/rasterizer_triangles.cpp",
    "rasterizer/image.cpp",
    "rasterizer/text_rasterizer.cpp",
]

rasterizer_test_sources = [
    "test/rasterizer/test_geometry.cpp",
    "test/rasterizer/test_software_rasterizer.cpp",
    "test/rasterizer/test_text_rasterizer.cpp",
]

#===========
# Tutorials
#===========

forward_kinematics_sources = [
    "tutorials/forward_kinematics/forward_kinematics.cpp",
]

generate_test_data_sources = [
    "examples/convert_model/generate_test_data.cpp",
]
