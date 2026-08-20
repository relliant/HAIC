import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

import active_adaptation
from isaaclab.app import AppLauncher


@hydra.main(config_path="../cfg", config_name="play", version_base=None)
def main(cfg):
    """Run a deterministic rollout and summarize policy outputs per joint."""
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)

    app_launcher = AppLauncher(cfg.app)
    simulation_app = app_launcher.app

    from helpers import make_env_policy
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    env, policy, _ = make_env_policy(cfg)
    rollout_policy = policy.get_rollout_policy("eval")
    base_env = env.base_env
    base_env.eval()
    env.eval()

    action_manager = base_env.action_manager
    joint_ids = action_manager.joint_ids
    joint_names = action_manager.joint_names
    default_steps = int(base_env.command_manager.dataset.lengths[0].item())
    steps = int(cfg.get("diagnostic_steps", default_steps))

    records = {
        "action": [],
        "reference_action": [],
        "residual_action": [],
        "applied_action": [],
        "applied_residual_action": [],
        "joint_target": [],
        "joint_position": [],
        "soft_limit_low": [],
        "soft_limit_high": [],
        "episode_length": [],
        "motion_frame": [],
        "motion_length": [],
        "object_contact": [],
        "root_quaternion": [],
        "reference_root_quaternion": [],
        "root_linear_velocity": [],
    }

    td = env.reset()
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        for _ in range(steps):
            reference_action = td["ref_joint_pos_"][0].clone()
            td = rollout_policy(td)
            action = td["action"][0].clone()
            residual_action = action - reference_action

            _, td = env.step_and_maybe_reset(td)

            applied_action = action_manager.applied_action[0].clone()
            applied_residual_action = applied_action - reference_action
            joint_target = action_manager.applied_joint_target[0].clone()
            joint_position = base_env.robot.data.joint_pos[0, joint_ids].clone()
            limits = base_env.robot.data.soft_joint_pos_limits[0, joint_ids]

            values = (
                action,
                reference_action,
                residual_action,
                applied_action,
                applied_residual_action,
                joint_target,
                joint_position,
                limits[:, 0],
                limits[:, 1],
                base_env.episode_length_buf[0].clone(),
                base_env.command_manager.t[0].clone(),
                base_env.command_manager.motion_len[0].clone(),
                base_env.command_manager.ref_object_contact[0].clone(),
                base_env.robot.data.root_link_quat_w[0].clone(),
                base_env.command_manager.ref_root_quat_w[0].clone(),
                base_env.robot.data.root_link_vel_w[0, :3].clone(),
            )
            for key, value in zip(records, values):
                records[key].append(value.cpu())

    data = {key: torch.stack(value) for key, value in records.items()}
    target_delta = torch.diff(data["joint_target"], dim=0)
    position_delta = torch.diff(data["joint_position"], dim=0)
    valid_transition = torch.diff(data["episode_length"]) == 1
    valid_target_delta = target_delta[valid_transition]
    valid_position_delta = position_delta[valid_transition]
    tracking_error = data["joint_position"] - data["joint_target"]
    limit_violation = (
        (data["joint_target"] < data["soft_limit_low"])
        | (data["joint_target"] > data["soft_limit_high"])
    )

    def quaternion_pitch(quaternion):
        w, x, y, z = quaternion.unbind(dim=-1)
        return torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))

    root_pitch = quaternion_pitch(data["root_quaternion"])
    reference_root_pitch = quaternion_pitch(data["reference_root_quaternion"])
    pitch_error = root_pitch - reference_root_pitch

    print("\nPolicy action diagnostics (deterministic mode)")
    print(f"steps={steps}, joints={len(joint_names)}")
    print(
        "joint,raw_residual_rms,applied_residual_rms,target_step_rms,"
        "target_speed_abs_max,actual_speed_abs_max,tracking_rms,limit_violation_pct"
    )
    for index, name in enumerate(joint_names):
        residual = data["residual_action"][:, index]
        applied_residual = data["applied_residual_action"][:, index]
        delta = valid_target_delta[:, index]
        position_delta_joint = valid_position_delta[:, index]
        error = tracking_error[:, index]
        print(
            f"{name},{residual.square().mean().sqrt():.5f},"
            f"{applied_residual.square().mean().sqrt():.5f},"
            f"{delta.square().mean().sqrt():.5f},"
            f"{delta.abs().max() / base_env.step_dt:.5f},"
            f"{position_delta_joint.abs().max() / base_env.step_dt:.5f},"
            f"{error.square().mean().sqrt():.5f},"
            f"{100.0 * limit_violation[:, index].float().mean():.3f}"
        )

    print("\nGlobal")
    print(f"action_abs_max={data['action'].abs().max():.5f}")
    print(f"residual_rms={data['residual_action'].square().mean().sqrt():.5f}")
    print(f"residual_abs_max={data['residual_action'].abs().max():.5f}")
    print(f"valid_transitions={int(valid_transition.sum())}/{len(valid_transition)}")
    print(f"target_speed_abs_max_rad_s={valid_target_delta.abs().max() / base_env.step_dt:.5f}")
    print(f"joint_speed_abs_max_rad_s={valid_position_delta.abs().max() / base_env.step_dt:.5f}")
    print(f"target_limit_violation_pct={100.0 * limit_violation.float().mean():.5f}")
    print(f"root_pitch_abs_max_deg={torch.rad2deg(root_pitch.abs().max()):.5f}")

    terminal_frames = int(cfg.get("diagnostic_terminal_frames", 50))
    terminal_mask = data["motion_frame"] >= data["motion_length"] - terminal_frames
    if terminal_mask.any():
        terminal_pitch = root_pitch[terminal_mask]
        terminal_pitch_error = pitch_error[terminal_mask]
        terminal_root_speed = data["root_linear_velocity"][terminal_mask].norm(dim=-1)
        print("\nTerminal reference window")
        print(f"samples={int(terminal_mask.sum())}")
        print(f"root_pitch_mean_deg={torch.rad2deg(terminal_pitch.mean()):.5f}")
        print(f"root_pitch_abs_max_deg={torch.rad2deg(terminal_pitch.abs().max()):.5f}")
        print(
            "root_pitch_tracking_rms_deg="
            f"{torch.rad2deg(terminal_pitch_error.square().mean().sqrt()):.5f}"
        )
        print(f"root_linear_speed_abs_max_m_s={terminal_root_speed.max():.5f}")

    output_path = cfg.get("diagnostic_output", None)
    if output_path:
        np.savez_compressed(
            output_path,
            **{key: value.numpy() for key, value in data.items()},
            joint_names=np.asarray(joint_names),
            step_dt=np.asarray(base_env.step_dt),
        )
        print(f"saved={output_path}")

    # Isaac Sim shutdown can take a while; make sure diagnostics are visible first.
    import sys
    sys.stdout.flush()
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
