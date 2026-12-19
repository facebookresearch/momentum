# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Optional, Tuple

import pymomentum.geometry as pym_geometry  # @manual=:geometry
import pymomentum.quaternion as pym_quaternion
import pymomentum.skel_state as pym_skel_state
import pymomentum.trs as pym_trs
import torch
from pymomentum.backend import (
    skel_state_backend,
    triton_fk,
    triton_skel_state,
    triton_skinning,
    trs_backend,
    utils as backend_utils,
)
from pymomentum.backend.selection import resolve_backend, resolve_fk_backend
from pymomentum.torch.parameter_limits import ParameterLimits
from pymomentum.torch.utility import _unsqueeze_joint_params


def _use_full_precision_linear(model_parameters: torch.Tensor) -> bool:
    """Whether a float32 linear on these model parameters could run at reduced
    precision: TF32 on CUDA (`torch.set_float32_matmul_precision("high")`) or a
    bf16/fp16 autocast region. Traced and exported graphs keep the plain linear
    so on-device graphs contain no float64."""
    if torch.jit.is_tracing() or torch.compiler.is_exporting():
        return False
    if model_parameters.dtype == torch.float64:
        return False
    device_type = model_parameters.device.type
    if device_type == "cuda":
        return True
    return device_type == "cpu" and torch.is_autocast_enabled(device_type)


def _full_precision_linear(
    model_parameters: torch.Tensor, parameter_transform: torch.Tensor
) -> torch.Tensor:
    """`linear(model_parameters, parameter_transform)` evaluated in float64.

    Model parameters carry root translations (~100 cm), so TF32's 10-bit mantissa
    shifts every joint by ~0.5 mm and bf16 autocast by several mm. Float64 never
    runs in TF32 and autocast leaves it alone, and the transform is small enough
    that the cost is negligible."""
    out_dtype = torch.promote_types(model_parameters.dtype, parameter_transform.dtype)
    return torch.nn.functional.linear(
        model_parameters.double(), parameter_transform.double()
    ).to(out_dtype)


class Skeleton(torch.nn.Module):
    """Differentiable forward kinematics for a character's skeleton.

    Stores the skeleton's joint offsets, pre-rotations and hierarchy as buffers and converts
    between joint parameters, local skeleton states and global skeleton states.  Joint parameters
    have 7 values per joint (tx, ty, tz, rx, ry, rz, log2 scale) and can be passed either as
    ``(..., n_joints, 7)`` or flattened as ``(..., n_joints * 7)``.  Skeleton states have 8 values
    per joint (tx, ty, tz, qx, qy, qz, qw, s); see :mod:`pymomentum.skel_state`.

    Calling the module is equivalent to :meth:`joint_parameters_to_skeleton_state` with the torch
    backend.
    """

    def __init__(
        self,
        character: pym_geometry.Character,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create the module from a character.

        :param character: The character whose skeleton to use.
        :param dtype: Floating point dtype of the stored buffers.
        """
        super().__init__()

        self.register_buffer(
            "joint_translation_offsets",
            torch.tensor(character.skeleton.offsets, dtype=dtype).clone().detach(),
        )
        self.register_buffer(
            "joint_prerotations",
            torch.tensor(character.skeleton.pre_rotations, dtype=dtype)
            .clone()
            .detach(),
        )

        prefix_multiplication_indices = (
            backend_utils.calc_fk_prefix_multiplication_indices(
                joint_parents=torch.tensor(
                    character.skeleton.joint_parents, dtype=torch.int32
                )
            )
        )

        self.register_buffer("pmi", torch.concat(prefix_multiplication_indices, dim=1))
        self._pmi_buffer_sizes: list[int] = [
            t.shape[1] for t in prefix_multiplication_indices
        ]

        self.joint_names: list[str] = character.skeleton.joint_names
        self.register_buffer(
            "joint_parents",
            torch.tensor(character.skeleton.joint_parents, dtype=torch.int32),
        )

    def joint_parameters_to_local_skeleton_state(
        self, joint_parameters: torch.Tensor, backend: str = "torch"
    ) -> torch.Tensor:
        """Convert joint parameters to local skeleton states, each relative to its parent joint.

        :param joint_parameters: Joint parameters, shape ``(..., n_joints, 7)`` or ``(..., n_joints * 7)``.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Local skeleton states, shape ``(..., n_joints, 8)``.
        """
        if not hasattr(self, "joint_prerotations"):
            raise RuntimeError("Character has no skeleton")

        joint_parameters = _unsqueeze_joint_params(joint_parameters)

        # Triton FK is not scriptable, and this method is reached from forward()
        # so it gets compiled under torch.jit.script. Gate the backend resolution
        # behind is_scripting() so the scripting compiler prunes the whole block
        # (is_scripting() is compile-time True) and only the torch path is
        # compiled. is_scripting() is False under eager and torch.jit.trace, where
        # the backend resolves normally.
        if not torch.jit.is_scripting():
            resolved = resolve_fk_backend(backend, joint_parameters)
            if resolved == "triton":
                return triton_fk.joint_parameters_to_local_skeleton_state(
                    joint_parameters,
                    self.joint_translation_offsets,
                    self.joint_prerotations,
                )
            if resolved != "torch":
                raise ValueError(f"Unsupported FK backend: {resolved}")

        joint_translation_offsets = self.joint_translation_offsets
        while joint_translation_offsets.ndim < joint_parameters.ndim:
            joint_translation_offsets = joint_translation_offsets.unsqueeze(0)

        joint_prerotations = self.joint_prerotations
        while joint_prerotations.ndim < joint_parameters.ndim:
            joint_prerotations = joint_prerotations.unsqueeze(0)

        local_state_t = (
            joint_parameters[..., :3] + self.joint_translation_offsets[None, :]
        )
        local_state_q = pym_quaternion.euler_xyz_to_quaternion(
            joint_parameters[..., 3:6]
        )
        local_state_q = pym_quaternion.multiply_assume_normalized(
            self.joint_prerotations[None],
            local_state_q,
        )
        # exp2 is not supported by all of our export formats, so we have to implement
        # it using exp and natural log instead. The constant here is ln(2.0)
        local_state_s = torch.exp(0.6931471824645996 * joint_parameters[..., 6:])
        return torch.cat([local_state_t, local_state_q, local_state_s], dim=-1)

    @torch.jit.unused
    def joint_parameters_to_local_trs(
        self, joint_parameters: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert joint parameters to local TRS (Translation-Rotation-Scale) state.

        This function takes joint parameters and converts them to the TRS representation
        as a tuple, consistent with the pymomentum.trs module interface.
        The TRS format is useful for applications that need explicit access to individual
        transformation components and can be more efficient than the skeleton state format.

        :param joint_parameters: Joint parameters tensor of shape (batch_size, num_joints * 7)
            or (batch_size, num_joints, 7). Each joint has 7 parameters:

            - [0:3] translation offset
            - [3:6] euler xyz rotation angles
            - [6] log2 scale factor

        :return: TRS transform tuple (translation, rotation_matrix, scale) where:

            - translation: Local joint translations, shape (batch_size, num_joints, 3)
            - rotation_matrix: Local joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
            - scale: Local joint scales, shape (batch_size, num_joints, 1)

        :raises RuntimeError: If the character has no skeleton

        .. note::

            This function is equivalent to joint_parameters_to_local_skeleton_state() but
            returns the TRS format instead of the 8-parameter skeleton state format.
            It uses the TRS backend for efficient computation.
        """
        if not hasattr(self, "joint_prerotations"):
            raise RuntimeError("Character has no skeleton")

        joint_parameters = _unsqueeze_joint_params(joint_parameters)

        # Convert joint_prerotations from quaternions to rotation matrices
        joint_rotation_matrices = pym_quaternion.to_rotation_matrix(
            self.joint_prerotations
        )

        # Use the TRS backend for efficient conversion
        return trs_backend.get_local_state_from_joint_params(
            joint_params=joint_parameters,
            joint_offset=self.joint_translation_offsets,
            joint_rotation=joint_rotation_matrices,
        )

    @torch.jit.unused
    def joint_parameters_to_trs(
        self, joint_parameters: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert joint parameters directly to global TRS (Translation-Rotation-Scale) state.

        This function performs the full forward kinematics pipeline using the TRS backend,
        converting joint parameters to local TRS state and then to global TRS state in
        a single call. This is more efficient than calling the two-step process separately.

        :param joint_parameters: Joint parameters tensor of shape (batch_size, num_joints * 7)
            or (batch_size, num_joints, 7). Each joint has 7 parameters:

            - [0:3] translation offset
            - [3:6] euler xyz rotation angles
            - [6] log2 scale factor

        :return: TRS transform tuple (translation, rotation_matrix, scale) where:

            - translation: Global joint translations, shape (batch_size, num_joints, 3)
            - rotation_matrix: Global joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
            - scale: Global joint scales, shape (batch_size, num_joints, 1)

        :raises RuntimeError: If the character has no skeleton

        .. note::

            This is equivalent to calling joint_parameters_to_local_trs() followed by
            local_trs_to_global_trs(), but more efficient as it avoids intermediate steps.
        """
        # Get local TRS state from joint parameters
        local_trs = self.joint_parameters_to_local_trs(joint_parameters)
        local_state_t, local_state_r, local_state_s = local_trs

        # Convert local TRS to global TRS using forward kinematics
        return trs_backend.global_trs_state_from_local_trs_state(
            local_state_t=local_state_t,
            local_state_r=local_state_r,
            local_state_s=local_state_s,
            prefix_mul_indices=list(
                self.pmi.split(
                    split_size=self._pmi_buffer_sizes,
                    dim=1,
                )
            ),
        )

    @torch.jit.unused
    def local_trs_to_global_trs(
        self,
        local_trs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert local TRS state to global TRS state using forward kinematics.

        This function performs forward kinematics on the local TRS transformations
        to compute the global joint transformations. This is useful when you have
        local TRS states from other sources and need to convert them to global states.

        :param local_trs: Local TRS transform tuple (translation, rotation_matrix, scale) where:

            - translation: Local joint translations, shape (batch_size, num_joints, 3)
            - rotation_matrix: Local joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
            - scale: Local joint scales, shape (batch_size, num_joints, 1)

        :return: TRS transform tuple (translation, rotation_matrix, scale) where:

            - translation: Global joint translations, shape (batch_size, num_joints, 3)
            - rotation_matrix: Global joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
            - scale: Global joint scales, shape (batch_size, num_joints, 1)

        .. note::

            This function uses the TRS backend for efficient forward kinematics computation.
        """
        local_state_t, local_state_r, local_state_s = local_trs
        return trs_backend.global_trs_state_from_local_trs_state(
            local_state_t=local_state_t,
            local_state_r=local_state_r,
            local_state_s=local_state_s,
            prefix_mul_indices=list(
                self.pmi.split(
                    split_size=self._pmi_buffer_sizes,
                    dim=1,
                )
            ),
        )

    @torch.jit.unused
    def global_trs_to_local_trs(
        self,
        global_trs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert global TRS state to local TRS state.

        This function computes local joint transformations from global TRS transformations
        by multiplying each joint's global transform by the inverse of its parent's global
        transform. This is the TRS equivalent of skeleton_state_to_local_skeleton_state().

        The computation is fully vectorized and parallel across all joints, making it
        efficient for GPU execution.

        :param global_trs: Global TRS transform tuple (translation, rotation_matrix, scale) where:

            - translation: Global joint translations, shape (batch_size, num_joints, 3)
            - rotation_matrix: Global joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
            - scale: Global joint scales, shape (batch_size, num_joints, 1)

        :return: TRS transform tuple (translation, rotation_matrix, scale) where:

            - translation: Local joint translations, shape (batch_size, num_joints, 3)
            - rotation_matrix: Local joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
            - scale: Local joint scales, shape (batch_size, num_joints, 1)

        .. note::

            For root joints (parent index == -1), the global transform is returned as-is
            since they have no parent. This is the inverse operation of local_trs_to_global_trs().
        """
        joint_parents = self.joint_parents

        # Get parent TRS states (clamp to handle root joints with parent=-1)
        parent_indices = torch.clamp(joint_parents, min=0)
        parent_trs = pym_trs.index_select(global_trs, -2, parent_indices)

        # local = parent^(-1) * global
        local_trs = pym_trs.multiply(pym_trs.inverse(parent_trs), global_trs)

        # Expand joint_parents for broadcasting
        jp = joint_parents
        while jp.ndim + 1 < global_trs[0].ndim:
            jp = jp[None, ...]

        # For root joints (parent == -1), keep the global state
        return pym_trs.where(jp >= 0, local_trs, global_trs)

    def local_skeleton_state_to_skeleton_state(
        self,
        local_skel_state: torch.Tensor,
        use_double_precision: bool = True,
    ) -> torch.Tensor:
        """Compose local skeleton states down the hierarchy to get global skeleton states.

        :param local_skel_state: Local skeleton states, shape ``(batch_size, n_joints, 8)``.
        :param use_double_precision: Whether to accumulate the transforms in float64.

        :return: Global skeleton states, shape ``(batch_size, n_joints, 8)``.
        """
        prefix_mul_indices = list(
            self.pmi.split(
                split_size=self._pmi_buffer_sizes,
                dim=1,
            )
        )
        return skel_state_backend.global_skel_state_from_local_skel_state(
            local_skel_state=local_skel_state,
            prefix_mul_indices=prefix_mul_indices,
            use_double_precision=use_double_precision,
        )

    def skeleton_state_to_local_skeleton_state(
        self, skel_state: torch.Tensor
    ) -> torch.Tensor:
        """Convert global skeleton states to local skeleton states, each relative to its parent joint.

        This is the inverse of :meth:`local_skeleton_state_to_skeleton_state`.  Root joints keep
        their global state.

        :param skel_state: Global skeleton states, shape ``(..., n_joints, 8)``.

        :return: Local skeleton states, shape ``(..., n_joints, 8)``.
        """
        joint_parents = self.joint_parents
        parent_skel_states = skel_state.index_select(
            -2, torch.clamp(joint_parents, min=0)
        )
        # global = parent * local
        local_skel_states = pym_skel_state.multiply(
            pym_skel_state.inverse(parent_skel_states), skel_state
        )
        while joint_parents.ndim + 1 < local_skel_states.ndim:
            joint_parents = joint_parents[None, ...]

        local_skel_states = torch.where(
            (joint_parents >= 0)[..., None], local_skel_states, skel_state
        )

        return local_skel_states

    def local_skeleton_state_to_joint_parameters(
        self,
        local_skel_state: torch.Tensor,
    ) -> torch.Tensor:
        """Convert local skeleton states to joint parameters.

        This is the inverse of :meth:`joint_parameters_to_local_skeleton_state`.  Rotations are
        converted to XYZ Euler angles, so the result is only unique up to the usual Euler angle
        ambiguities.

        :param local_skel_state: Local skeleton states, shape ``(..., n_joints, 8)``.

        :return: Flattened joint parameters, shape ``(..., n_joints * 7)``.
        """
        joint_translation_offsets = self.joint_translation_offsets
        joint_prerotations = self.joint_prerotations

        # Compute translation joint parameters
        translation_params = local_skel_state[..., :3] - joint_translation_offsets[None]

        # Invert out the pre-rotations:
        local_rotations = local_skel_state[..., 3:7]
        adjusted_rotations = pym_quaternion.multiply(
            pym_quaternion.inverse(joint_prerotations[None]),
            local_rotations,
        )

        # Use the pymomentum.quaternion implementation instead of real_lbs_quaternion's implementation
        # because it's more numerically stable. This is important for backpropagating through this
        # function.
        rotation_joint_params = pym_quaternion.quaternion_to_xyz_euler(
            adjusted_rotations, eps=1e-6
        )

        # Compute scale joint parameters
        scale_joint_params = torch.log2(local_skel_state[..., 7:8])

        return torch.cat(
            [translation_params, rotation_joint_params, scale_joint_params], dim=-1
        ).flatten(-2, -1)

    def skeleton_state_to_joint_parameters(
        self,
        skel_state: torch.Tensor,
        backend: str = "torch",
    ) -> torch.Tensor:
        """Convert global skeleton states to joint parameters.

        This is the inverse of :meth:`joint_parameters_to_skeleton_state`.

        :param skel_state: Global skeleton states, shape ``(..., n_joints, 8)``.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Flattened joint parameters, shape ``(..., n_joints * 7)``.
        """
        resolved = resolve_backend(backend, skel_state.float())
        if resolved == "triton":
            with torch.amp.autocast("cuda", enabled=False):
                return triton_skel_state.skeleton_state_to_joint_parameters(
                    skel_state.float(),
                    self.joint_translation_offsets,
                    self.joint_prerotations,
                    self.joint_parents,
                )
        if resolved != "torch":
            raise ValueError(f"Unsupported skeleton-state backend: {resolved}")
        return self.local_skeleton_state_to_joint_parameters(
            self.skeleton_state_to_local_skeleton_state(skel_state)
        )

    def joint_parameters_to_skeleton_state(
        self,
        joint_parameters: torch.Tensor,
        use_double_precision: bool = True,
        backend: str = "torch",
    ) -> torch.Tensor:
        """Run forward kinematics: convert joint parameters to global skeleton states.

        :param joint_parameters: Joint parameters, shape ``(..., n_joints, 7)`` or ``(..., n_joints * 7)``.
        :param use_double_precision: Whether to accumulate the transforms in float64.  Not supported by
            the Triton backend.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Global skeleton states, shape ``(..., n_joints, 8)``.
        """
        return self._joint_parameters_to_skeleton_state(
            joint_parameters,
            use_double_precision=use_double_precision,
            backend=backend,
        )

    def _joint_parameters_to_skeleton_state(
        self,
        joint_parameters: torch.Tensor,
        use_double_precision: bool = True,
        backend: str = "torch",
        active_joints: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        joint_parameters = _unsqueeze_joint_params(joint_parameters)
        resolved = resolve_fk_backend(
            backend,
            joint_parameters,
            use_double_precision,
        )
        if resolved == "triton":
            return triton_fk.joint_parameters_to_skeleton_state(
                joint_parameters,
                self.joint_translation_offsets,
                self.joint_prerotations,
                self.joint_parents,
                active_joints,
            )
        if resolved != "torch":
            raise ValueError(f"Unsupported FK backend: {resolved}")
        return self.local_skeleton_state_to_skeleton_state(
            self.joint_parameters_to_local_skeleton_state(joint_parameters),
            use_double_precision=use_double_precision,
        )

    def forward(
        self,
        joint_parameters: torch.Tensor,
        use_double_precision: bool = True,
    ) -> torch.Tensor:
        """Run forward kinematics with the torch backend.

        :param joint_parameters: Joint parameters, shape ``(batch_size, n_joints * 7)``,
            ``(batch_size, n_joints, 7)``, or unbatched ``(n_joints * 7,)``.
        :param use_double_precision: Whether to accumulate the transforms in float64.

        :return: Global skeleton states, shape ``(batch_size, n_joints, 8)``.
        """
        if joint_parameters.ndim == 1:
            joint_parameters = joint_parameters[None, :]
        return self.local_skeleton_state_to_skeleton_state(
            self.joint_parameters_to_local_skeleton_state(joint_parameters),
            use_double_precision=use_double_precision,
        )


class LinearBlendSkinning(torch.nn.Module):
    """Differentiable linear blend skinning for a character's mesh.

    Stores the character's skin weights and inverse bind pose as buffers.  Calling the module
    skins rest-pose vertex positions with a set of global skeleton states.
    """

    def __init__(
        self,
        character: pym_geometry.Character,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create the module from a character.

        :param character: The character whose skin weights and inverse bind pose to use.  Must have
            skin weights.
        :param dtype: Floating point dtype of the stored buffers.
        """
        super().__init__()

        self.register_buffer(
            "inverse_bind_pose",
            self._normalize_skel_state_quaternion(
                pym_skel_state.from_matrix(
                    torch.tensor(character.inverse_bind_pose, dtype=dtype)
                )
            ).detach(),
        )

        self.num_vertices: int = character.skin_weights.index.shape[0]
        self.register_buffer(
            "skin_indices",
            torch.tensor(character.skin_weights.index, dtype=torch.int32)
            .detach()
            .clone(),
        )
        self.register_buffer(
            "skin_weights",
            torch.tensor(character.skin_weights.weight, dtype=dtype).detach().clone(),
        )

        (
            skin_indices_flattened,
            skin_weights_flattened,
            vert_indices_flattened,
        ) = backend_utils.flatten_skinning_weights_and_indices(
            skin_weights=self.skin_weights,
            skin_indices=self.skin_indices,
        )

        self.register_buffer(
            "skin_indices_flattened", skin_indices_flattened.detach().clone()
        )
        self.register_buffer(
            "skin_weights_flattened", skin_weights_flattened.detach().clone()
        )
        self.register_buffer(
            "vert_indices_flattened", vert_indices_flattened.detach().clone()
        )

    @staticmethod
    def _normalize_skel_state_quaternion(skel_state: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                skel_state[..., :3],
                pym_quaternion.normalize(skel_state[..., 3:7]),
                skel_state[..., 7:],
            ],
            dim=-1,
        )

    def forward(
        self,
        skel_state: torch.Tensor,
        rest_vertex_positions: torch.Tensor,
        backend: str = "torch",
    ) -> torch.Tensor:
        """Skin rest-pose vertex positions with global skeleton states.

        :param skel_state: Global skeleton states, shape ``(..., n_joints, 8)``.
        :param rest_vertex_positions: Rest-pose vertex positions, shape ``(..., n_vertices, 3)``.
            Broadcast against the batch dimensions of ``skel_state``.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Skinned vertex positions, shape ``(..., n_vertices, 3)``.
        """
        assert rest_vertex_positions.shape[-1] == 3
        assert rest_vertex_positions.shape[-2] == self.num_vertices

        inverse_bind_pose = self.inverse_bind_pose
        while inverse_bind_pose.ndim < skel_state.ndim:
            inverse_bind_pose = inverse_bind_pose.unsqueeze(0)

        skel_state = self._normalize_skel_state_quaternion(skel_state)

        resolved = resolve_backend(backend, skel_state.float())
        if resolved == "triton":
            with torch.amp.autocast("cuda", enabled=False):
                return triton_skinning.skin_points_from_skel_state(
                    template=rest_vertex_positions.float(),
                    global_skel_state=skel_state.float(),
                    binded_skel_state_inv=inverse_bind_pose.float(),
                    skin_indices=self.skin_indices,
                    skin_weights=self.skin_weights.float(),
                    skin_indices_flattened=self.skin_indices_flattened,
                    skin_weights_flattened=self.skin_weights_flattened,
                    vert_indices_flattened=self.vert_indices_flattened,
                )
        if resolved != "torch":
            raise ValueError(f"Unsupported skinning backend: {resolved}")
        return skel_state_backend.skin_points_from_skel_state_assume_normalized(
            template=rest_vertex_positions,
            global_skel_state=skel_state,
            binded_skel_state_inv=inverse_bind_pose,
            skin_indices_flattened=self.skin_indices_flattened,
            skin_weights_flattened=self.skin_weights_flattened,
            vert_indices_flattened=self.vert_indices_flattened,
        )

    def skin_with_trs(
        self,
        global_trs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        rest_vertex_positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply skinning using global TRS state (Translation-Rotation-Scale).

        This method takes global TRS state as a tuple and applies linear blend skinning
        using the TRS backend. This is useful when working directly with TRS representations
        or when you want to avoid conversions to skeleton state format.

        :param global_trs: Global TRS transform tuple (translation, rotation_matrix, scale) where:

            - translation: Global joint translations, shape (batch_size, num_joints, 3)
            - rotation_matrix: Global joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
            - scale: Global joint scales, shape (batch_size, num_joints, 1)
        :param rest_vertex_positions: Rest vertex positions, shape (batch_size, num_vertices, 3)
            or (num_vertices, 3) which will be expanded to batch size

        :return: Skinned vertex positions, shape (batch_size, num_vertices, 3)

        .. note::

            This method uses the TRS backend skinning function for efficient computation.
        """
        global_state_t, global_state_r, global_state_s = global_trs

        inv_bind_pose_rot: torch.Tensor = pym_quaternion.to_rotation_matrix(
            self.inverse_bind_pose[..., 3:7]
        )
        inv_bind_pose_trans: torch.Tensor = self.inverse_bind_pose[..., 0:3]

        return trs_backend.skinning(
            template=rest_vertex_positions,
            t=global_state_t,
            r=global_state_r,
            s=global_state_s,
            t0=inv_bind_pose_trans,
            r0=inv_bind_pose_rot,
            skin_indices_flattened=self.skin_indices_flattened,
            skin_weights_flattened=self.skin_weights_flattened,
            vert_indices_flattened=self.vert_indices_flattened,
        )

    def skin_with_transforms(
        self,
        global_state_t: torch.Tensor,
        global_state_r: torch.Tensor,
        global_state_s: torch.Tensor,
        rest_vertex_positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply skinning using individual global TRS tensors (legacy interface).

        This method provides backward compatibility for code that passes individual
        tensors instead of the TRS tuple format. Internally, it creates a tuple
        and delegates to skin_with_trs().

        :param global_state_t: Global joint translations, shape (batch_size, num_joints, 3)
        :param global_state_r: Global joint rotations as 3x3 matrices, shape (batch_size, num_joints, 3, 3)
        :param global_state_s: Global joint scales, shape (batch_size, num_joints, 1)
        :param rest_vertex_positions: Rest vertex positions, shape (batch_size, num_vertices, 3) or (num_vertices, 3) which will be expanded to batch size

        :return: Skinned vertex positions, shape (batch_size, num_vertices, 3)

        .. note::

            This method is provided for backward compatibility. New code should use
            skin_with_trs() with the TRS tuple interface.
        """
        global_trs = (global_state_t, global_state_r, global_state_s)
        return self.skin_with_trs(global_trs, rest_vertex_positions)

    def unpose(
        self, global_joint_state: torch.Tensor, verts: torch.Tensor
    ) -> torch.Tensor:
        """Invert linear blend skinning: recover rest-pose vertex positions from posed positions.

        :param global_joint_state: Global skeleton states that produced the posed vertices, shape
            ``(batch_size, n_joints, 8)``.
        :param verts: Posed vertex positions, shape ``(batch_size, n_vertices, 3)``.

        :return: Rest-pose vertex positions, shape ``(batch_size, n_vertices, 3)``.
        """
        return skel_state_backend.unpose_from_momentum_global_joint_state(
            verts,
            global_joint_state,
            self.inverse_bind_pose,
            self.skin_indices_flattened,
            self.skin_weights_flattened,
            self.vert_indices_flattened,
            with_high_precision=True,
        )


class Mesh(torch.nn.Module):
    """The character's rest mesh, stored as buffers.

    :ivar rest_vertices: Rest-pose vertex positions, shape ``(n_vertices, 3)``.
    :ivar faces: Triangle vertex indices, shape ``(n_faces, 3)``.
    :ivar texcoords: Texture coordinates, shape ``(n_texcoords, 2)``.
    :ivar texcoord_faces: Texture coordinate indices for each triangle, shape ``(n_faces, 3)``.
    """

    def __init__(
        self,
        character: pym_geometry.Character,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create the module from a character.

        :param character: The character whose mesh to use.  Must have a mesh.
        :param dtype: Floating point dtype of the vertex and texture coordinate buffers.
        """
        super().__init__()

        self.register_buffer(
            "rest_vertices",
            torch.tensor(character.mesh.vertices, dtype=dtype).clone().detach(),
        )

        self.register_buffer(
            "faces",
            torch.tensor(character.mesh.faces, dtype=torch.int32).clone().detach(),
        )

        self.register_buffer(
            "texcoords",
            torch.tensor(character.mesh.texcoords, dtype=dtype).clone().detach(),
        )

        self.register_buffer(
            "texcoord_faces",
            torch.tensor(character.mesh.texcoord_faces, dtype=torch.int32)
            .clone()
            .detach(),
        )


class BlendShapeBase(torch.nn.Module):
    """A linear blend shape basis, e.g. for facial expressions.

    Calling the module returns the linear combination of the shape vectors; it does not include a
    base shape.  See :class:`BlendShape` for a basis with a base shape.
    """

    def __init__(
        self,
        shape_vectors: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create the module from a set of shape vectors.

        :param shape_vectors: Shape vectors, shape ``(n_shapes, n_vertices, 3)``.
        :param dtype: Floating point dtype of the stored buffer.
        """
        super().__init__()

        self.register_buffer(
            "shape_vectors",
            shape_vectors.to(dtype=dtype).clone().detach(),
        )

    def forward(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Compute the vertex offsets for the given blend shape coefficients.

        :param coeffs: Blend shape coefficients, shape ``(..., n_shapes)``.

        :return: Vertex offsets, shape ``(..., n_vertices, 3)``.
        """
        return torch.einsum("nvd, ...n -> ...vd", self.shape_vectors, coeffs)


class BlendShape(BlendShapeBase):
    """A character's identity blend shapes: a base shape plus a linear blend shape basis."""

    def __init__(
        self,
        character: pym_geometry.Character,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create the module from a character's identity blend shapes.

        :param character: The character; must have a blend shape (``character.blend_shape``).
        :param dtype: Floating point dtype of the stored buffers.
        """
        assert character.blend_shape is not None
        super().__init__(torch.tensor(character.blend_shape.shape_vectors), dtype=dtype)

        assert character.blend_shape is not None
        self.register_buffer(
            "base_shape",
            torch.tensor(character.blend_shape.base_shape, dtype=dtype)
            .clone()
            .detach(),
        )

    def forward(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Compute vertex positions for the given blend shape coefficients.

        :param coeffs: Blend shape coefficients, shape ``(..., n_shapes)``.

        :return: Vertex positions, ``base_shape`` plus the weighted shape vectors, shape ``(..., n_vertices, 3)``.
        """
        if not hasattr(self, "base_shape"):
            raise RuntimeError("Character has no blendshapes")
        return super().forward(coeffs) + self.base_shape


class ParameterTransform(torch.nn.Module):
    """The character's parameter transform: a linear map from model parameters to joint parameters.

    Calling the module maps model parameters to joint parameters.

    :ivar parameter_transform: The ``(n_joints * 7, n_model_params)`` transform matrix.
    :ivar pose_parameters: Boolean mask of the pose parameters.
    :ivar rigid_parameters: Boolean mask of the rigid (root) parameters.
    :ivar scaling_parameters: Boolean mask of the scaling parameters.
    :ivar active_joints: Boolean mask of the joints affected by any model parameter.
    :ivar blend_shape_parameter_indices: Index of the model parameter that drives each blend
        shape, or -1 if a blend shape is not driven by any parameter.
    :ivar parameter_names: Names of the model parameters.
    """

    def __init__(
        self,
        character: pym_geometry.Character,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create the module from a character.

        :param character: The character whose parameter transform to use.
        :param dtype: Floating point dtype of the transform matrix.
        """
        super().__init__()

        self.register_buffer(
            "parameter_transform",
            torch.tensor(
                character.parameter_transform.transform,
                dtype=dtype,
                requires_grad=False,
            ),
        )

        self.register_buffer(
            "pose_parameters",
            torch.tensor(
                character.parameter_transform.pose_parameters, requires_grad=False
            ),
        )

        self.register_buffer(
            "rigid_parameters",
            torch.tensor(
                character.parameter_transform.rigid_parameters, requires_grad=False
            ),
        )

        self.register_buffer(
            "scaling_parameters",
            torch.tensor(
                character.parameter_transform.scaling_parameters, requires_grad=False
            ),
        )
        self.register_buffer(
            "active_joints",
            self.parameter_transform.ne(0).any(dim=1).reshape(-1, 7).any(dim=1),
        )
        self.register_buffer(
            "blend_shape_parameter_indices",
            torch.tensor(
                character.parameter_transform.blend_shape_parameter_indices,
                dtype=torch.int64,
            ),
            persistent=False,
        )

        self.parameter_names: list[str] = character.parameter_transform.names

    def forward(self, model_parameters: torch.Tensor) -> torch.Tensor:
        """Map model parameters to joint parameters.

        :param model_parameters: Model parameters, shape ``(..., n_model_params)``.

        :return: Flattened joint parameters, shape ``(..., n_joints * 7)``.
        """
        if not hasattr(self, "parameter_transform"):
            raise RuntimeError("Character has no parameter transform")
        # Equivalent to einsum("dn,...n->...d", parameter_transform, model_parameters).
        # Spelled as a linear so torch.export does not decompose it into a pair of
        # permutes over the [d, n] buffer, which on an exported graph are re-executed
        # every frame rather than folded away.
        #
        # Keep is_scripting() as a standalone early return so the scripting
        # compiler prunes the full-precision branch below.
        if torch.jit.is_scripting():
            return torch.nn.functional.linear(
                model_parameters, self.parameter_transform
            )
        if _use_full_precision_linear(model_parameters):
            return _full_precision_linear(model_parameters, self.parameter_transform)
        return torch.nn.functional.linear(model_parameters, self.parameter_transform)


class InverseParameterTransform(torch.nn.Module):
    """The least-squares inverse of a :class:`ParameterTransform`.

    Uses a precomputed truncated SVD (pseudoinverse) of the transform matrix, so it works on the
    GPU and for parameter transforms that are not injective.
    """

    def __init__(
        self, parameter_transform: ParameterTransform, rcond: float = 1e-5
    ) -> None:
        """Create the inverse of a parameter transform.

        :param parameter_transform: The parameter transform to invert.
        :param rcond: Singular values below this threshold are treated as zero.
        """
        super().__init__()
        self.rcond: float = rcond

        # We tried using torch.linalg.lstsq, but the fully-pivoting and SVD-based
        # versions don't run on the GPU while the non-pivoting version gives bad
        # results for non-unique parameter transforms.  Therefore let's precompute
        # the full SVD, this is maybe overkill but we only have to do it once.

        # Full SVD for general case
        U, S_inv, V = self._compute_svd(parameter_transform.parameter_transform)
        self.register_buffer("svd_U", U)
        self.register_buffer("svd_S_inv", S_inv)
        self.register_buffer("svd_V", V)

    def _compute_svd(
        self,
        matrix: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the Singular Value Decomposition (SVD) of a matrix and return the components needed for pseudoinverse.

        This function performs SVD on the input matrix and returns the components U, S_inv, and V,
        where S_inv contains the reciprocals of singular values above the threshold defined by self.rcond,
        and zeros for singular values below the threshold to avoid numerical instability.

        Parameters
        ----------
        matrix : torch.Tensor
            The input matrix to decompose using SVD.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A tuple containing:
            - U: Left singular vectors (detached from computation graph)
            - S_inv: Reciprocal of singular values with thresholding (detached from computation graph)
            - V: Right singular vectors (detached from computation graph)
        """
        U, S, V = torch.linalg.svd(matrix, full_matrices=False)
        # Avoid divide-by-zero
        S_inv = torch.where(S < self.rcond, 0.0, torch.reciprocal(S))
        return U.detach(), S_inv.detach(), V.detach()

    def _solve_via_svd(
        self, U: torch.Tensor, S_inv: torch.Tensor, V: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        # U * S * V^T * model_params = y
        # model_params = V * S^-1 * U^T * y

        # First multiply by U^T:
        Ut_y = torch.einsum("jm,...j->...m", U, y)
        while S_inv.ndim < Ut_y.ndim:
            S_inv = S_inv.unsqueeze(0)
        # Next divide by S (a diagonal matrix):
        tmp = Ut_y * S_inv
        # Finally multiply by V^T:
        return torch.einsum("ij,...i->...j", V, tmp)

    def joint_parameters_to_model_parameters(
        self, joint_parameters: torch.Tensor
    ) -> torch.Tensor:
        """Compute the model parameters that best reproduce the given joint parameters, in a least-squares sense.

        :param joint_parameters: Flattened joint parameters, shape ``(..., n_joints * 7)``.

        :return: Model parameters, shape ``(..., n_model_params)``.
        """
        return self._solve_via_svd(
            self.svd_U, self.svd_S_inv, self.svd_V, joint_parameters
        )


class AdvancedInverseParameterTransform(InverseParameterTransform):
    """
    This is a more advanced version of InverseParameterTransform that can handle
    the case where pose and scale are mutually exclusive (i.e. no joint parameter
    is affected by both pose and scale).  In this case, we can compute a pose-only
    SVD and use that to compute the inverse parameter transform.
    """

    def __init__(
        self, parameter_transform: ParameterTransform, rcond: float = 1e-5
    ) -> None:
        """Create the inverse of a parameter transform.

        :param parameter_transform: The parameter transform to invert.
        :param rcond: Singular values below this threshold are treated as zero.
        """
        super().__init__(parameter_transform, rcond)
        self.parameter_transform: ParameterTransform = parameter_transform

        # Pose-only SVD (for partial inverse when scales are known)
        pose_scale_are_mutually_exclusive, affected_by_pose_mask = (
            self.check_if_pose_scale_are_mutually_exclusive()
        )
        self.pose_scale_are_mutually_exclusive: bool = pose_scale_are_mutually_exclusive
        self.register_buffer("affected_by_pose_mask", affected_by_pose_mask)
        if pose_scale_are_mutually_exclusive:
            # If pose and scale are mutually exclusive, we can compute a pose-only SVD
            pose_matrix = parameter_transform.parameter_transform[
                affected_by_pose_mask
            ][:, parameter_transform.pose_parameters]
            U_p, S_inv_p, V_p = self._compute_svd(pose_matrix)

            self.register_buffer("svd_U_poses", U_p)
            self.register_buffer("svd_S_poses_inv", S_inv_p)
            self.register_buffer("svd_V_poses", V_p)
            self.register_buffer("scale_only_parameter_transform", torch.tensor([]))

        else:
            pose_matrix = parameter_transform.parameter_transform[
                ..., parameter_transform.pose_parameters
            ]
            scale_matrix = parameter_transform.parameter_transform[
                ..., parameter_transform.scaling_parameters
            ]
            U_p, S_inv_p, V_p = self._compute_svd(pose_matrix)

            self.register_buffer(
                "scale_only_parameter_transform", scale_matrix.detach()
            )
            self.register_buffer("svd_U_poses", U_p)
            self.register_buffer("svd_S_poses_inv", S_inv_p)
            self.register_buffer("svd_V_poses", V_p)

    def check_if_pose_scale_are_mutually_exclusive(self) -> Tuple[bool, torch.Tensor]:
        """Check whether any joint parameter is affected by both pose and scaling parameters.

        :return: A tuple ``(mutually_exclusive, affected_by_pose_mask)``: whether no joint parameter is
            affected by both, and a boolean mask of the joint parameters affected by pose parameters.
        """
        # Check if pose and scale are mutually exclusive (i.e. no joint parameter is affected
        # by both pose and scale)
        pt = self.parameter_transform
        transform = pt.parameter_transform
        scale_mask = pt.scaling_parameters
        pose_mask = pt.pose_parameters

        # Compute which joint params are affected by scale vs pose
        affected_by_scale_mask = (transform[:, scale_mask] != 0).any(dim=1)
        affected_by_pose_mask = (transform[:, pose_mask] != 0).any(dim=1)

        # Mutually exclusive if no joint is affected by both
        return (
            not torch.any(affected_by_scale_mask & affected_by_pose_mask)
        ), affected_by_pose_mask

    def joint_parameters_to_model_parameters_with_known_scales(
        self, joint_parameters: torch.Tensor, scale_parameters: torch.Tensor
    ) -> torch.Tensor:
        """Solve for the pose parameters given joint parameters and known scaling parameters.

        :param joint_parameters: Flattened joint parameters, shape ``(..., n_joints * 7)``.
        :param scale_parameters: Values of the scaling parameters, shape ``(..., n_scaling_params)``.

        :return: Model parameters, shape ``(..., n_model_params)``, with the scaling parameters set to
            ``scale_parameters`` and the pose parameters solved for in a least-squares sense.
        """
        if self.pose_scale_are_mutually_exclusive:
            adjusted_joint_parameters = joint_parameters[
                ..., self.affected_by_pose_mask
            ]
        else:
            # y_adjusted = y - M_fixed @ x_fixed
            adjusted_joint_parameters = joint_parameters - torch.einsum(
                "dn,...n->...d", self.scale_only_parameter_transform, scale_parameters
            )
        poses = self._solve_via_svd(
            self.svd_U_poses,
            self.svd_S_poses_inv,
            self.svd_V_poses,
            adjusted_joint_parameters,
        )

        result = torch.zeros(
            *poses.shape[:-1],
            self.parameter_transform.parameter_transform.shape[-1],
            device=poses.device,
            dtype=poses.dtype,
        )
        result[..., self.parameter_transform.pose_parameters] = poses
        result[..., self.parameter_transform.scaling_parameters] = scale_parameters
        return result


class Character(torch.nn.Module):
    """A differentiable PyTorch version of :class:`pymomentum.geometry.Character`.

    Bundles the character's :class:`Skeleton`, :class:`Mesh`, :class:`ParameterTransform`,
    :class:`LinearBlendSkinning`, :class:`~pymomentum.torch.parameter_limits.ParameterLimits` and
    blend shapes as submodules, so a full model-parameters-to-mesh pipeline can be run, batched and
    differentiated on any device.  Each component is optional; methods that need a missing
    component raise a ``RuntimeError``.
    """

    def __init__(
        self,
        character: pym_geometry.Character,
        *,
        has_parameter_transform: bool = True,
        has_skeleton: bool = True,
        has_rest_mesh: bool = True,
        has_skinning: bool = True,
        has_limits: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create the module from a character.

        :param character: The character to convert.
        :param has_parameter_transform: Whether to include the parameter transform.
        :param has_skeleton: Whether to include the skeleton.
        :param has_rest_mesh: Whether to include the rest mesh and blend shapes.
        :param has_skinning: Whether to include the skin weights.
        :param has_limits: Whether to include the parameter limits.
        :param dtype: Floating point dtype of the stored buffers.
        """
        super().__init__()

        if has_skeleton:
            self.skeleton: Skeleton = Skeleton(character, dtype=dtype)

        if has_rest_mesh:
            self.mesh: Mesh = Mesh(character, dtype=dtype)

        if has_parameter_transform:
            self.parameter_transform: ParameterTransform = ParameterTransform(
                character, dtype=dtype
            )

        if has_skinning:
            self.linear_blend_skinning: LinearBlendSkinning = LinearBlendSkinning(
                character, dtype=dtype
            )

        if has_limits:
            self.parameter_limits: ParameterLimits = ParameterLimits(
                character.parameter_limits, dtype=dtype
            )

        if has_rest_mesh and character.blend_shape is not None:
            self.blend_shape: BlendShape = BlendShape(character, dtype=dtype)
        if has_rest_mesh and character.face_expression_blend_shape is not None:
            self.face_expression_blend_shape: BlendShapeBase = BlendShapeBase(
                torch.tensor(character.face_expression_blend_shape.shape_vectors),
                dtype=dtype,
            )

    def joint_parameters_to_local_skeleton_state(
        self, joint_parameters: torch.Tensor, backend: str = "torch"
    ) -> torch.Tensor:
        """Convert joint parameters to local skeleton states; see :meth:`Skeleton.joint_parameters_to_local_skeleton_state`.

        :param joint_parameters: Joint parameters, shape ``(..., n_joints, 7)`` or ``(..., n_joints * 7)``.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Local skeleton states, shape ``(..., n_joints, 8)``.
        """
        if not hasattr(self, "skeleton"):
            raise RuntimeError("Character has no skeleton, please provide one")
        return self.skeleton.joint_parameters_to_local_skeleton_state(
            joint_parameters, backend=backend
        )

    def model_parameters_to_local_skeleton_state(
        self, model_parameters: torch.Tensor, backend: str = "torch"
    ) -> torch.Tensor:
        """Convert model parameters to local skeleton states.

        :param model_parameters: Model parameters, shape ``(..., n_model_params)``.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Local skeleton states, shape ``(..., n_joints, 8)``.
        """
        if not hasattr(self, "skeleton"):
            raise RuntimeError("Character has no skeleton, please provide one")
        return self.joint_parameters_to_local_skeleton_state(
            self.model_parameters_to_joint_parameters(model_parameters),
            backend=backend,
        )

    def local_skeleton_state_to_skeleton_state(
        self,
        local_skel_state: torch.Tensor,
        use_double_precision: bool = True,
    ) -> torch.Tensor:
        """Convert local skeleton states to global skeleton states; see :meth:`Skeleton.local_skeleton_state_to_skeleton_state`.

        :param local_skel_state: Local skeleton states, shape ``(batch_size, n_joints, 8)``.
        :param use_double_precision: Whether to accumulate the transforms in float64.

        :return: Global skeleton states, shape ``(batch_size, n_joints, 8)``.
        """
        if not hasattr(self, "skeleton"):
            raise RuntimeError("Character has no skeleton, please provide one")
        return self.skeleton.local_skeleton_state_to_skeleton_state(
            local_skel_state, use_double_precision=use_double_precision
        )

    def model_parameters_to_joint_parameters(
        self, model_parameters: torch.Tensor
    ) -> torch.Tensor:
        """Map model parameters to joint parameters with the parameter transform.

        :param model_parameters: Model parameters, shape ``(..., n_model_params)``.

        :return: Flattened joint parameters, shape ``(..., n_joints * 7)``.
        """
        if not hasattr(self, "parameter_transform"):
            raise RuntimeError(
                "Character has no parameter transform, please provide one"
            )
        return self.parameter_transform.forward(model_parameters)

    def joint_parameters_to_skeleton_state(
        self,
        joint_parameters: torch.Tensor,
        use_double_precision: bool = True,
        backend: str = "torch",
    ) -> torch.Tensor:
        """Run forward kinematics: convert joint parameters to global skeleton states.

        :param joint_parameters: Joint parameters, shape ``(..., n_joints, 7)`` or ``(..., n_joints * 7)``.
        :param use_double_precision: Whether to accumulate the transforms in float64.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Global skeleton states, shape ``(..., n_joints, 8)``.
        """
        if not hasattr(self, "skeleton"):
            raise RuntimeError("Character has no skeleton, please provide one")
        return self.skeleton.joint_parameters_to_skeleton_state(
            joint_parameters,
            use_double_precision=use_double_precision,
            backend=backend,
        )

    def model_parameters_to_skeleton_state(
        self,
        model_parameters: torch.Tensor,
        use_double_precision: bool = True,
        backend: str = "torch",
    ) -> torch.Tensor:
        """Convert model parameters to global skeleton states.

        :param model_parameters: Model parameters, shape ``(..., n_model_params)``.
        :param use_double_precision: Whether to accumulate the transforms in float64.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Global skeleton states, shape ``(..., n_joints, 8)``.
        """
        if not hasattr(self, "parameter_transform"):
            raise RuntimeError(
                "Character has no parameter transform, please provide one"
            )
        active_joints = self.parameter_transform.active_joints
        if not hasattr(self, "skeleton"):
            raise RuntimeError("Character has no skeleton, please provide one")
        return self.skeleton._joint_parameters_to_skeleton_state(
            self.model_parameters_to_joint_parameters(model_parameters),
            use_double_precision=use_double_precision,
            backend=backend,
            active_joints=active_joints,
        )

    def model_parameters_to_blendshape_coefficients(
        self, model_parameters: torch.Tensor
    ) -> torch.Tensor:
        """Extract the blend shape coefficients from model parameters.

        This is the PyTorch counterpart of
        :func:`pymomentum.geometry.model_parameters_to_blend_shape_coefficients`: the
        coefficients are returned in blend shape order, ready to pass to :attr:`blend_shape`, and
        blend shapes not driven by any model parameter get a coefficient of zero.

        :param model_parameters: Model parameters, shape ``(..., n_model_params)``.

        :return: Blend shape coefficients, shape ``(..., n_blend_shapes)``.
        """
        if not hasattr(self, "parameter_transform"):
            raise RuntimeError(
                "Character has no parameter transform, please provide one"
            )
        indices = self.parameter_transform.blend_shape_parameter_indices
        coefficients = model_parameters.index_select(-1, indices.clamp(min=0))
        return torch.where(indices >= 0, coefficients, torch.zeros_like(coefficients))

    def bind_pose(self) -> torch.Tensor:
        """Compute the global skeleton states of the bind pose (all joint parameters zero).

        :return: Global skeleton states, shape ``(1, n_joints, 8)``.
        """
        return self.joint_parameters_to_skeleton_state(
            torch.zeros((1, len(self.skeleton.joint_names), 7))
        )

    def skin_points(
        self,
        skel_state: torch.Tensor,
        rest_vertex_positions: Optional[torch.Tensor] = None,
        backend: str = "torch",
    ) -> torch.Tensor:
        """Skin vertex positions with global skeleton states.

        :param skel_state: Global skeleton states, shape ``(..., n_joints, 8)``.
        :param rest_vertex_positions: Rest-pose vertex positions, shape ``(..., n_vertices, 3)``.
            Defaults to the character's rest mesh.
        :param backend: Compute backend: ``"torch"`` (default), ``"triton"``, or ``"auto"``
            (Triton for float32 CUDA tensors when available, otherwise torch).

        :return: Skinned vertex positions, shape ``(..., n_vertices, 3)``.
        """
        if rest_vertex_positions is None:
            if not hasattr(self, "mesh"):
                raise RuntimeError("Character has no rest mesh, please provide one")
            rest_vertex_positions = self.mesh.rest_vertices

        if not hasattr(self, "linear_blend_skinning"):
            raise RuntimeError("Character has no skinning information")

        return self.linear_blend_skinning.forward(
            skel_state,
            rest_vertex_positions,
            backend=backend,
        )

    def unpose(
        self, skel_state: torch.Tensor, vertex_positions: torch.Tensor
    ) -> torch.Tensor:
        """Invert skinning: recover rest-pose vertex positions from posed positions.

        :param skel_state: Global skeleton states that produced the posed vertices, shape
            ``(batch_size, n_joints, 8)``.
        :param vertex_positions: Posed vertex positions, shape ``(batch_size, n_vertices, 3)``.

        :return: Rest-pose vertex positions, shape ``(batch_size, n_vertices, 3)``.
        """
        if not hasattr(self, "linear_blend_skinning"):
            raise RuntimeError("Character has no skinning information")

        return self.linear_blend_skinning.unpose(skel_state, vertex_positions)
