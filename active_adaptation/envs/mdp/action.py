import re as _re
import torch
import numpy as np
from typing import Dict, Tuple, Union, TYPE_CHECKING
from tensordict import TensorDictBase
import isaaclab.utils.string as string_utils
import active_adaptation.utils.symmetry as symmetry_utils


def _resolve_matching_names_values(data, names, strict=True):
    """Wrapper around resolve_matching_names_values that adds strict=False support.

    Isaac Lab's resolve_matching_names_values always raises on unmatched patterns.
    When strict=False, patterns with no matches are silently dropped before the call.
    """
    if not strict:
        data = {k: v for k, v in data.items() if any(_re.fullmatch(k, n) for n in names)}
        if not data:
            return [], [], []
    return string_utils.resolve_matching_names_values(data, names)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from active_adaptation.envs.base import _Env


class ActionManager:

    action_dim: int

    def __init__(self, env):
        self.env: _Env = env
        self.asset: Articulation = self.env.scene["robot"]
        self.action_buf: torch.Tensor

    def reset(self, env_ids: torch.Tensor):
        pass

    def debug_draw(self):
        pass

    @property
    def num_envs(self):
        return self.env.num_envs

    @property
    def device(self):
        return self.env.device


class JointPosition(ActionManager):
    def __init__(
        self,
        env,
        action_scaling: float | Dict[str, float] = 0.5,
        min_delay: int = 0,
        max_delay: int = 0,
        alpha: float | Tuple[float, float] = 0.5,
        joint_target_clamp: bool = False,
        joint_target_rate_limit: float | Dict[str, float] | None = None,
        reset_residual_blend_steps: int = 0,
        strict: bool = True,
        require_all_joints: bool = False,
        **kwargs,
    ):
        super().__init__(env)
        self.joint_ids, self.joint_names, self.action_scaling = (
            _resolve_matching_names_values(
                dict(action_scaling), self.asset.joint_names, strict=strict
            )
        )
        if require_all_joints and set(self.joint_names) != set(self.asset.joint_names):
            missing_joint_names = sorted(set(self.asset.joint_names) - set(self.joint_names))
            raise ValueError(
                "Action scaling does not cover all robot joints. "
                f"Missing joints: {missing_joint_names}"
            )
        self.action_scaling = torch.tensor(self.action_scaling, device=self.device)
        self.action_dim = len(self.joint_ids)

        self.joint_target_clamp = joint_target_clamp
        self.reset_residual_blend_steps = int(reset_residual_blend_steps)
        if self.reset_residual_blend_steps < 0:
            raise ValueError("reset_residual_blend_steps must be non-negative")

        self.joint_target_rate_limit = torch.full(
            (self.action_dim,), torch.inf, device=self.device
        )
        if joint_target_rate_limit is not None:
            if isinstance(joint_target_rate_limit, (int, float)):
                self.joint_target_rate_limit.fill_(float(joint_target_rate_limit))
            else:
                rate_ids, _, rate_values = _resolve_matching_names_values(
                    dict(joint_target_rate_limit), self.joint_names, strict=False
                )
                self.joint_target_rate_limit[rate_ids] = torch.tensor(
                    rate_values, device=self.device
                )
            if (self.joint_target_rate_limit <= 0.0).any():
                raise ValueError("joint_target_rate_limit values must be positive")
        self._target_protection_enabled = bool(
            self.joint_target_clamp
            or torch.isfinite(self.joint_target_rate_limit).any().item()
        )

        self.min_delay = min_delay if min_delay is not None else 0
        self.max_delay = max_delay if max_delay is not None else 0

        import omegaconf
        if isinstance(alpha, float):
            self.alpha_range = (alpha, alpha)
        elif isinstance(alpha, omegaconf.listconfig.ListConfig):
            self.alpha_range = tuple(alpha)
        else:
            raise ValueError(f"Invalid alpha type: {type(alpha)}")

        self.default_joint_pos = self.asset.data.default_joint_pos.clone()
        self.offset = torch.zeros_like(self.default_joint_pos)

        with torch.device(self.device):
            action_buf_hist = max((self.max_delay - 1) // self.env.decimation + 1, 3)
            self.action_buf = torch.zeros(
                self.num_envs, self.action_dim, action_buf_hist
            )  # at least 3 for action_rate_2_l2 reward
            self.applied_action = torch.zeros(self.num_envs, self.action_dim)
            self.alpha = torch.ones(self.num_envs, 1)
            self.delay = torch.zeros(self.num_envs, 1, dtype=int)
            self.reset_steps = torch.zeros(self.num_envs, 1, dtype=torch.long)
            self.applied_joint_target = self.default_joint_pos[:, self.joint_ids].clone()

    def resolve(self, spec):
        return string_utils.resolve_matching_names_values(dict(spec), self.asset.joint_names)

    def symmetry_transforms(self):
        transform = symmetry_utils.joint_space_symmetry(self.asset, self.joint_names)
        return transform

    def _get_reference_action(self, env_ids: torch.Tensor | None = None):
        command = getattr(self.env, "command_manager", None)
        ref_motion = getattr(command, "current_ref_motion", None)
        asset_joint_idx_motion = getattr(command, "asset_joint_idx_motion", None)
        if ref_motion is None or asset_joint_idx_motion is None:
            return None

        motion_indices = torch.as_tensor(
            asset_joint_idx_motion, device=self.device, dtype=torch.long
        )[self.joint_ids]
        ref_joint_pos = ref_motion.joint_pos[..., motion_indices]
        default_joint_pos = self.default_joint_pos[:, self.joint_ids]
        if env_ids is not None:
            ref_joint_pos = ref_joint_pos[env_ids]
            default_joint_pos = default_joint_pos[env_ids]
        return (ref_joint_pos - default_joint_pos) / self.action_scaling

    def _clamp_joint_target(self, target: torch.Tensor, env_ids=None):
        if not self.joint_target_clamp:
            return target
        limits = self.asset.data.soft_joint_pos_limits[
            ..., self.joint_ids, :
        ]
        if env_ids is not None:
            limits = limits[env_ids]
        return target.clamp(limits[..., 0], limits[..., 1])

    def reset(self, env_ids: torch.Tensor):
        self.action_buf[env_ids] = 0
        self.applied_action[env_ids] = 0
        self.reset_steps[env_ids] = 0

        # The robot is reset directly to the motion frame.  Seed the delayed-action history
        # with that frame so the delay filter cannot briefly command the default pose.
        ref_action = self._get_reference_action(env_ids)
        if ref_action is not None:
            self.action_buf[env_ids] = ref_action.unsqueeze(-1)
            self.applied_action[env_ids] = ref_action

        joint_target = (
            self.default_joint_pos[env_ids][:, self.joint_ids]
            + self.offset[env_ids][:, self.joint_ids]
            + self.applied_action[env_ids] * self.action_scaling
        )
        joint_target = self._clamp_joint_target(joint_target, env_ids)
        self.applied_joint_target[env_ids] = joint_target
        if self.joint_target_clamp:
            self.applied_action[env_ids] = (
                joint_target
                - self.default_joint_pos[env_ids][:, self.joint_ids]
                - self.offset[env_ids][:, self.joint_ids]
            ) / self.action_scaling
            self.action_buf[env_ids] = self.applied_action[env_ids].unsqueeze(-1)

        delay = torch.randint(self.min_delay, self.max_delay + 1, (len(env_ids), 1), device=self.device)
        self.delay[env_ids] = delay
        alpha = torch.empty(len(env_ids), 1, device=self.device).uniform_(
            *self.alpha_range
        )
        self.alpha[env_ids] = alpha

    def __call__(self, action: torch.Tensor, substep: int):
        if substep == 0:
            if isinstance(action, TensorDictBase):
                action = action["action"]
            if self.reset_residual_blend_steps:
                ref_action = self._get_reference_action()
                if ref_action is not None:
                    blend = (
                        self.reset_steps / self.reset_residual_blend_steps
                    ).clamp(max=1.0)
                    action = ref_action + (action - ref_action) * blend
                self.reset_steps.add_(1)
            self.action_buf[:, :, 1:] = self.action_buf[:, :, :-1]
            self.action_buf[:, :, 0] = action
        # if delay = 1
        #     substep = 0, action_dim: 1
        #     substep = 1, action_dim: 0
        #     substep = 2, action_dim: 0
        #     substep = 3, action_dim: 0
        # if delay = 2
        #     substep = 0, action_dim: 1
        #     substep = 1, action_dim: 1
        #     substep = 2, action_dim: 0
        #     substep = 3, action_dim: 0
        action_dim = (self.delay - substep + self.env.decimation - 1) // self.env.decimation
        action = self.action_buf.take_along_dim(action_dim.unsqueeze(1), dim=-1)
        self.applied_action.lerp_(action.squeeze(-1), self.alpha)

        pos_target = self.default_joint_pos + self.offset
        action_joint_target = (
            pos_target[:, self.joint_ids]
            + self.applied_action * self.action_scaling
        )
        if self._target_protection_enabled:
            action_joint_target = self._clamp_joint_target(action_joint_target)
            max_delta = self.joint_target_rate_limit * self.env.physics_dt
            action_joint_target = torch.maximum(
                torch.minimum(action_joint_target, self.applied_joint_target + max_delta),
                self.applied_joint_target - max_delta,
            )
            action_joint_target = self._clamp_joint_target(action_joint_target)
            self.applied_action.copy_(
                (
                    action_joint_target
                    - self.default_joint_pos[:, self.joint_ids]
                    - self.offset[:, self.joint_ids]
                )
                / self.action_scaling
            )
        self.applied_joint_target.copy_(action_joint_target)
        pos_target[:, self.joint_ids] = action_joint_target
        self.asset.set_joint_position_target(pos_target)
        
