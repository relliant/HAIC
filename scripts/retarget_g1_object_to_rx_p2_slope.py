"""Retarget a HAIC G1 slope/stair motion to rx_p2_27dof with terrain-aware box scaling.

Design goals (slope-specific):
  1. Terrain (stairslope) stays G1-native — position and geometry both un-scaled.
  2. rx_p2 feet stand on the un-scaled G1 terrain — root z via FK matches G1 foot z.
  3. rx_p2 root xy = G1 pelvis xy (no scaling) so the robot reaches G1 goal
     positions (ramp top, drop-off). Minor foot slip accepted.
  4. Box is scaled (position + geometry) so rx_p2's shorter arms can reach it.
     Box lift is applied *relative to the terrain surface at the box's xy* to
     avoid box→terrain penetration.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter


DEFAULT_MJCF = Path(
    "/home/sia_luo/Project/mondo-ai/md_assets/rx_p2_27dof_0721/rx_p2_27dof_0721.xml"
)

RX_P2_BODY_NAMES = [
    "base_link",
    "waist_yaw_link",
    "waist_roll_link",
    "waist_pitch_link",
    "r_hip_pitch_link",
    "r_hip_roll_link",
    "r_hip_yaw_link",
    "r_knee_link",
    "r_ankle_pitch_link",
    "r_ankle_roll_link",
    "l_hip_pitch_link",
    "l_hip_roll_link",
    "l_hip_yaw_link",
    "l_knee_link",
    "l_ankle_pitch_link",
    "l_ankle_roll_link",
    "r_shoulder_pitch_link",
    "r_shoulder_roll_link",
    "r_shoulder_yaw_link",
    "r_elbow_link",
    "r_wrist_roll_link",
    "r_wrist_pitch_link",
    "l_shoulder_pitch_link",
    "l_shoulder_roll_link",
    "l_shoulder_yaw_link",
    "l_elbow_link",
    "l_wrist_roll_link",
    "l_wrist_pitch_link",
]

RX_P2_JOINT_NAMES = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_shoulder_yaw_joint",
    "r_elbow_joint",
    "r_wrist_roll_joint",
    "r_wrist_pitch_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_shoulder_yaw_joint",
    "l_elbow_joint",
    "l_wrist_roll_joint",
    "l_wrist_pitch_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_hip_yaw_joint",
    "r_knee_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_hip_yaw_joint",
    "l_knee_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
]

# G1 uses left_/right_ prefix; rx_p2 uses l_/r_ prefix.
# Waist joints share the same names between G1 and rx_p2.
G1_TO_RX_P2_JOINT = {
    "waist_yaw_joint": "waist_yaw_joint",
    "waist_roll_joint": "waist_roll_joint",
    "waist_pitch_joint": "waist_pitch_joint",
    "left_hip_roll_joint": "l_hip_roll_joint",
    "right_hip_roll_joint": "r_hip_roll_joint",
    "left_hip_pitch_joint": "l_hip_pitch_joint",
    "right_hip_pitch_joint": "r_hip_pitch_joint",
    "left_hip_yaw_joint": "l_hip_yaw_joint",
    "right_hip_yaw_joint": "r_hip_yaw_joint",
    "left_knee_joint": "l_knee_joint",
    "right_knee_joint": "r_knee_joint",
    "left_ankle_pitch_joint": "l_ankle_pitch_joint",
    "right_ankle_pitch_joint": "r_ankle_pitch_joint",
    "left_ankle_roll_joint": "l_ankle_roll_joint",
    "right_ankle_roll_joint": "r_ankle_roll_joint",
    "left_shoulder_pitch_joint": "l_shoulder_pitch_joint",
    "right_shoulder_pitch_joint": "r_shoulder_pitch_joint",
    "left_shoulder_roll_joint": "l_shoulder_roll_joint",
    "right_shoulder_roll_joint": "r_shoulder_roll_joint",
    "left_shoulder_yaw_joint": "l_shoulder_yaw_joint",
    "right_shoulder_yaw_joint": "r_shoulder_yaw_joint",
    "left_elbow_joint": "l_elbow_joint",
    "right_elbow_joint": "r_elbow_joint",
    # wrist chain differs (G1 wrist_yaw→wrist_roll→wrist_pitch vs rx_p2 wrist_roll→wrist_pitch);
    # seed the closest joint — IK will refine the rest.
    "left_wrist_roll_joint": "l_wrist_roll_joint",
    "right_wrist_roll_joint": "r_wrist_roll_joint",
}

# (G1 source body, rx_p2 target body, IK weight)
BODY_TARGETS = [
    ("pelvis", "base_link", 1.0),
    ("left_hip_yaw_link", "l_hip_yaw_link", 0.5),
    ("right_hip_yaw_link", "r_hip_yaw_link", 0.5),
    ("left_knee_link", "l_knee_link", 1.0),
    ("right_knee_link", "r_knee_link", 1.0),
    ("left_ankle_roll_link", "l_ankle_roll_link", 3.0),
    ("right_ankle_roll_link", "r_ankle_roll_link", 3.0),
    ("left_shoulder_pitch_link", "l_shoulder_pitch_link", 0.7),
    ("right_shoulder_pitch_link", "r_shoulder_pitch_link", 0.7),
    ("left_elbow_link", "l_elbow_link", 1.5),
    ("right_elbow_link", "r_elbow_link", 1.5),
    ("left_wrist_yaw_link", "l_wrist_pitch_link", 4.0),
    ("right_wrist_yaw_link", "r_wrist_pitch_link", 4.0),
]

LEGACY_G1_CONTACT_BODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
]

SOURCE_CONTACT_BODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]

SOURCE_HAND_BODY_NAMES = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
# Offset from G1 wrist_yaw_link origin to the palm contact centre (G1-local frame).
SOURCE_EEF_OFFSET = np.array([0.05, 0.0, 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Math utilities
# ---------------------------------------------------------------------------

def normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    output = np.asarray(quaternions, dtype=np.float64).copy()
    output /= np.linalg.norm(output, axis=-1, keepdims=True).clip(min=1e-8)
    for index in range(1, len(output)):
        if np.dot(output[index - 1], output[index]) < 0.0:
            output[index] *= -1.0
    return output


def quaternion_apply(quaternions: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    quaternions = np.asarray(quaternions)
    vectors = np.asarray(vectors)
    xyz = quaternions[..., 1:]
    cross = np.cross(xyz, vectors)
    return vectors + 2.0 * (quaternions[..., :1] * cross + np.cross(xyz, cross))


def quaternion_apply_inverse(quaternions: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    inverse = np.asarray(quaternions).copy()
    inverse[..., 1:] *= -1.0
    return quaternion_apply(inverse, vectors)


def contact_blend_weights(contact: np.ndarray, blend_frames: int) -> np.ndarray:
    contact = np.asarray(contact, dtype=bool).reshape(-1)
    weights = contact.astype(np.float64)
    contact_frames = np.flatnonzero(contact)
    if blend_frames <= 0 or not len(contact_frames):
        return weights
    frame_ids = np.arange(len(contact))
    distance = np.min(np.abs(frame_ids[:, None] - contact_frames[None, :]), axis=1)
    transition = np.clip(1.0 - distance / (blend_frames + 1.0), 0.0, 1.0)
    transition = transition * transition * (3.0 - 2.0 * transition)
    return np.maximum(weights, transition)


def smooth_object_pose(
    positions: np.ndarray,
    quaternions: np.ndarray,
    contact_weights: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(positions, dtype=np.float64)
    quaternions = normalize_quaternions(quaternions)
    if window <= 2 or len(positions) < 3:
        return positions, quaternions
    window = min(window, len(positions) if len(positions) % 2 else len(positions) - 1)
    if window < 3:
        return positions, quaternions
    if window % 2 == 0:
        window -= 1
    smoothed_positions = savgol_filter(positions, window, 2, axis=0, mode="interp")
    smoothed_quaternions = savgol_filter(quaternions, window, 2, axis=0, mode="interp")
    smoothed_quaternions = normalize_quaternions(smoothed_quaternions)
    weight = np.asarray(contact_weights, dtype=np.float64)[:, None]
    output_positions = positions + weight * (smoothed_positions - positions)
    aligned_smoothed = np.where(
        np.sum(quaternions * smoothed_quaternions, axis=-1, keepdims=True) < 0.0,
        -smoothed_quaternions,
        smoothed_quaternions,
    )
    output_quaternions = normalize_quaternions(
        quaternions + weight * (aligned_smoothed - quaternions)
    )
    return output_positions, output_quaternions


def smooth_trajectory(values: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if window <= 2 or len(values) < 3:
        return values.copy()
    window = min(window, len(values) if len(values) % 2 else len(values) - 1)
    if window < 3:
        return values.copy()
    if window % 2 == 0:
        window -= 1
    polyorder = min(polyorder, window - 1)
    return savgol_filter(values, window, polyorder, axis=0, mode="interp")


def smooth_rx_p2_qpos(
    qpos: np.ndarray,
    joint_qpos_indices: np.ndarray,
    window: int,
) -> np.ndarray:
    output = np.asarray(qpos, dtype=np.float64).copy()
    if window <= 2:
        return output
    output[:, :3] = smooth_trajectory(output[:, :3], window)
    output[:, 3:7] = normalize_quaternions(smooth_trajectory(output[:, 3:7], window))
    output[:, joint_qpos_indices] = smooth_trajectory(output[:, joint_qpos_indices], window)
    return output


def interpolate_qpos(qpos: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
    sample_times = np.asarray(sample_times, dtype=np.float64)
    lower = np.floor(sample_times).astype(np.int64)
    upper = np.minimum(lower + 1, len(qpos) - 1)
    alpha = (sample_times - lower)[:, None]
    output = qpos[lower] + alpha * (qpos[upper] - qpos[lower])
    quat_lower = qpos[lower, 3:7]
    quat_upper = qpos[upper, 3:7]
    quat_upper = np.where(
        np.sum(quat_lower * quat_upper, axis=-1, keepdims=True) < 0.0,
        -quat_upper,
        quat_upper,
    )
    output[:, 3:7] = normalize_quaternions(quat_lower + alpha * (quat_upper - quat_lower))
    return output


def stabilize_post_release_motion(
    qpos: np.ndarray,
    object_positions: np.ndarray,
    object_quaternions: np.ndarray,
    object_contact: np.ndarray,
    time_scale: float,
    hold_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    contact = np.asarray(object_contact).reshape(len(qpos), -1).any(axis=1)
    release_frames = np.flatnonzero(contact[:-1] & ~contact[1:]) + 1
    if not len(release_frames):
        return (
            qpos,
            object_positions,
            object_quaternions,
            np.arange(len(qpos), dtype=np.int64),
            {"enabled": False, "reason": "no_contact_release"},
        )
    release_frame = int(release_frames[-1])
    source_duration = len(qpos) - 1 - release_frame
    if source_duration <= 0:
        return (
            qpos,
            object_positions,
            object_quaternions,
            np.arange(len(qpos), dtype=np.int64),
            {"enabled": False, "reason": "release_at_final_frame"},
        )
    recovery_frames = max(source_duration, int(round(source_duration * time_scale)))
    recovery_step = np.arange(recovery_frames + 1, dtype=np.float64)
    phase = recovery_step / recovery_frames
    h10 = phase**3 - 2.0 * phase**2 + phase
    h01 = -2.0 * phase**3 + 3.0 * phase**2
    source_offsets = h10 * recovery_frames + h01 * source_duration
    source_times = release_frame + source_offsets
    recovery_qpos = interpolate_qpos(qpos, source_times)
    qpos_output = np.concatenate([qpos[:release_frame], recovery_qpos], axis=0)
    object_indices = np.minimum(
        release_frame + np.arange(recovery_frames + 1), len(qpos) - 1
    )
    source_frame_indices = np.concatenate(
        [np.arange(release_frame, dtype=np.int64), object_indices]
    )
    object_positions_output = object_positions[source_frame_indices]
    object_quaternions_output = object_quaternions[source_frame_indices]
    if hold_frames:
        qpos_output = np.concatenate(
            [qpos_output, np.repeat(qpos_output[-1:], hold_frames, axis=0)], axis=0
        )
        object_positions_output = np.concatenate(
            [object_positions_output, np.repeat(object_positions_output[-1:], hold_frames, axis=0)],
            axis=0,
        )
        object_quaternions_output = np.concatenate(
            [
                object_quaternions_output,
                np.repeat(object_quaternions_output[-1:], hold_frames, axis=0),
            ],
            axis=0,
        )
        source_frame_indices = np.concatenate(
            [source_frame_indices, np.full(hold_frames, len(qpos) - 1, dtype=np.int64)]
        )
    metadata = {
        "enabled": True,
        "release_frame": release_frame,
        "source_recovery_frames": source_duration,
        "output_recovery_frames": recovery_frames,
        "time_scale": time_scale,
        "hold_frames": hold_frames,
        "output_frames": len(qpos_output),
    }
    return (
        qpos_output,
        object_positions_output,
        object_quaternions_output,
        source_frame_indices,
        metadata,
    )


def infer_feet_contact(
    body_pos: np.ndarray,
    body_lin_vel: np.ndarray,
    body_names: list[str],
    feet_body_names: tuple[str, str],
    enter_height_margin: float,
    exit_height_margin: float,
    enter_velocity: float,
    exit_velocity: float,
    max_double_air_frames: int,
) -> tuple[np.ndarray, dict]:
    if exit_height_margin <= enter_height_margin:
        raise ValueError("exit height margin must be greater than enter height margin")
    if exit_velocity < enter_velocity:
        raise ValueError("exit velocity must be at least the enter velocity")
    feet_indices = [body_names.index(name) for name in feet_body_names]
    foot_z = np.asarray(body_pos[:, feet_indices, 2], dtype=np.float64)
    foot_vz = np.abs(np.asarray(body_lin_vel[:, feet_indices, 2], dtype=np.float64))
    ground_heights = np.percentile(foot_z, 10.0, axis=0)
    enter_heights = ground_heights + enter_height_margin
    exit_heights = ground_heights + exit_height_margin
    contact = np.zeros_like(foot_z, dtype=bool)
    for frame in range(len(foot_z)):
        for foot in range(len(feet_indices)):
            if frame == 0 or not contact[frame - 1, foot]:
                contact[frame, foot] = (
                    foot_z[frame, foot] <= enter_heights[foot]
                    and foot_vz[frame, foot] <= enter_velocity
                )
            else:
                contact[frame, foot] = not (
                    foot_z[frame, foot] >= exit_heights[foot]
                    or foot_vz[frame, foot] >= exit_velocity
                )
    double_air = ~contact.any(axis=1)
    frame = 0
    repaired_double_air = 0
    while frame < len(contact):
        if not double_air[frame]:
            frame += 1
            continue
        start = frame
        while frame + 1 < len(contact) and double_air[frame + 1]:
            frame += 1
        end = frame
        if end - start + 1 > max_double_air_frames:
            contact[start : end + 1, np.argmin(foot_z[start : end + 1], axis=1)] = True
            repaired_double_air += end - start + 1
        frame += 1
    metadata = {
        "feet_body_names": list(feet_body_names),
        "ground_height_estimate": ground_heights.tolist(),
        "enter_height": enter_heights.tolist(),
        "exit_height": exit_heights.tolist(),
        "enter_velocity": enter_velocity,
        "exit_velocity": exit_velocity,
        "max_double_air_frames": max_double_air_frames,
        "repaired_double_air_frames": repaired_double_air,
        "double_air_frames_after_repair": int((~contact.any(axis=1)).sum()),
        "contact_frame_count": contact.sum(axis=0).astype(int).tolist(),
    }
    return contact.astype(np.float32), metadata


def project_to_object_surface(point: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    projected = np.clip(point, lower, upper)
    face_distances = np.concatenate([np.abs(point - lower), np.abs(upper - point)])
    face_index = int(np.argmin(face_distances))
    axis = face_index % 3
    is_upper = face_index >= 3
    projected[axis] = upper[axis] if is_upper else lower[axis]
    normal = np.zeros(3, dtype=np.float64)
    normal[axis] = 1.0 if is_upper else -1.0
    return projected, normal


def infer_hand_contact_anchors(
    source: dict,
    source_body_index: dict[str, int],
    object_positions: np.ndarray,
    object_quaternions: np.ndarray,
    contact_mask: np.ndarray,
    hand_contact_clearance: float,
    unscaled_object_positions: np.ndarray = None,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute contact anchors in the rx_p2-scaled box local frame.

    G1 hand positions and G1 object positions are BOTH unscaled world coords —
    we compute the hand relative to the G1 (unscaled) box, then scale that
    local coord by `scale` to produce anchors in the rx_p2 (scaled) box frame.
    """
    points = np.asarray(source["object_points"], dtype=np.float64)
    if points.ndim == 3:
        points = points[0]
    points = points.reshape(-1, 3)
    # source["object_points"] are UNSCALED (G1 box size). Scale to rx_p2 frame
    # so bounds align with local_contact_points (which are also scaled by `scale`).
    points = points * scale
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    contact_frames = np.flatnonzero(contact_mask)
    if not len(contact_frames):
        raise ValueError("Cannot infer object contact anchors: object_contact has no active frames")
    # For consistency, use unscaled object positions (G1 world) for local frame math.
    if unscaled_object_positions is None:
        unscaled_object_positions = object_positions
    surface_anchors = []
    hand_center_anchors = []
    for hand_name in SOURCE_HAND_BODY_NAMES:
        hand_index = source_body_index[hand_name]
        hand_positions = source["body_pos_w"][contact_frames, hand_index].astype(np.float64)
        hand_quaternions = normalize_quaternions(
            source["body_quat_w"][contact_frames, hand_index]
        )
        source_contact_points = hand_positions + quaternion_apply(
            hand_quaternions, np.broadcast_to(SOURCE_EEF_OFFSET, hand_positions.shape)
        )
        # Compute hand-relative-to-box in G1 local frame (both unscaled world → local)
        local_contact_points_g1 = quaternion_apply_inverse(
            object_quaternions[contact_frames],
            source_contact_points - unscaled_object_positions[contact_frames],
        )
        # Scale local coord to rx_p2 box-local frame (box is smaller by `scale`)
        local_contact_points = local_contact_points_g1 * scale
        representative_point = np.median(local_contact_points, axis=0)
        surface_anchor, outward_normal = project_to_object_surface(
            representative_point, lower, upper
        )
        surface_anchors.append(surface_anchor)
        hand_center_anchors.append(surface_anchor + hand_contact_clearance * outward_normal)
    return np.asarray(surface_anchors), np.asarray(hand_center_anchors)


def infer_target_eef_offsets(
    body_positions: np.ndarray,
    body_quaternions: np.ndarray,
    object_positions: np.ndarray,
    object_quaternions: np.ndarray,
    surface_anchors: np.ndarray,
    contact_mask: np.ndarray,
    hand_contact_clearance: float,
) -> np.ndarray:
    contact_frames = np.flatnonzero(contact_mask)
    offsets = []
    for hand_name, surface_anchor in zip(
        ("l_wrist_pitch_link", "r_wrist_pitch_link"), surface_anchors
    ):
        hand_index = RX_P2_BODY_NAMES.index(hand_name)
        surface_positions = object_positions[contact_frames] + quaternion_apply(
            object_quaternions[contact_frames],
            np.broadcast_to(surface_anchor, (len(contact_frames), 3)),
        )
        local_offsets = quaternion_apply_inverse(
            body_quaternions[contact_frames, hand_index],
            surface_positions - body_positions[contact_frames, hand_index],
        )
        offset = np.median(local_offsets, axis=0)
        norm = np.linalg.norm(offset)
        if norm > 1e-8:
            offset *= hand_contact_clearance / norm
        offsets.append(offset)
    return np.asarray(offsets)


def finite_difference(values: np.ndarray, fps: float) -> np.ndarray:
    edge_order = 2 if len(values) > 2 else 1
    return np.gradient(values, 1.0 / fps, axis=0, edge_order=edge_order).astype(np.float32)


def quaternion_angular_velocity(quaternions: np.ndarray, fps: float) -> np.ndarray:
    output = np.zeros(quaternions.shape[:-1] + (3,), dtype=np.float32)
    for index in range(1, len(quaternions)):
        q_prev = quaternions[index - 1]
        q_next = quaternions[index]
        dot = np.sum(q_prev * q_next, axis=-1, keepdims=True)
        q_next = np.where(dot < 0.0, -q_next, q_next)
        w1, x1, y1, z1 = np.moveaxis(q_prev, -1, 0)
        w2, x2, y2, z2 = np.moveaxis(q_next, -1, 0)
        delta = np.stack(
            [
                w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2,
                w1 * x2 - x1 * w2 - y1 * z2 + z1 * y2,
                w1 * y2 + x1 * z2 - y1 * w2 - z1 * x2,
                w1 * z2 - x1 * y2 + y1 * x2 - z1 * w2,
            ],
            axis=-1,
        )
        delta /= np.linalg.norm(delta, axis=-1, keepdims=True).clip(min=1e-8)
        angle = 2.0 * np.arctan2(np.linalg.norm(delta[..., 1:], axis=-1), delta[..., 0])
        axis = delta[..., 1:] / np.linalg.norm(delta[..., 1:], axis=-1, keepdims=True).clip(min=1e-8)
        output[index] = axis * angle[..., None] * fps
    if len(output) > 1:
        output[0] = output[1]
    return output


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="G1 motion directory")
    parser.add_argument("--output", type=Path, required=True, help="rx_p2 motion output directory")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--object-name", default="mybox")
    parser.add_argument(
        "--extra-objects",
        nargs="*",
        default=[],
        help=(
            "Names of additional static/environment objects in the source motion "
            "(e.g. 'stairslope'). Terrain positions are copied G1-native."
        ),
    )
    parser.add_argument(
        "--stairslope-z-offset",
        type=float,
        default=0.0,
        help=(
            "Additional z shift applied to stairslope (and other extra_objects) "
            "positions when writing motion data. Use to correct sim visual float / "
            "sink. Positive lifts terrain up; negative pushes it down. "
            "Also shifts robot root z and box z by the same amount so relative "
            "positions are preserved."
        ),
    )
    parser.add_argument(
        "--height-scale",
        type=float,
        default=None,
        help=(
            "Scale factor applied to the root (base_link) z-height of the source motion. "
            "Compensates for the height difference between G1 (~0.76 m pelvis) and "
            "rx_p2 (~0.524 m base_link). Default: auto-computed from source data 90th-percentile "
            "pelvis height vs rx_p2 MJCF default pose."
        ),
    )
    parser.add_argument(
        "--box-scale",
        type=float,
        default=None,
        help=(
            "Uniform scale applied to the box: object positions are multiplied by this factor "
            "and object_points are scaled uniformly. "
            "Should match the scale_range used in the task YAML. Default: same as --height-scale."
        ),
    )
    parser.add_argument(
        "--box-x-offset",
        type=float,
        default=0.0,
        help=(
            "Additional x offset (metres) added to the box positions after scaling. "
            "Use a positive value to push the box further from the robot along x. "
            "Default: 0.0 (no offset)."
        ),
    )
    parser.add_argument(
        "--box-y-scale",
        type=float,
        default=1.0,
        help=(
            "Additional y-axis scale applied on top of --box-scale. "
            "Values < 1.0 make the box narrower in the y dimension. "
            "Default: 1.0 (no extra y scaling)."
        ),
    )
    parser.add_argument(
        "--contact-z-offset",
        type=float,
        default=0.0,
        help=(
            "Z offset (metres) added to the IK hand targets. "
            "Negative values lower the contact point on the box. "
            "Default: 0.0 (no offset)."
        ),
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-nfev", type=int, default=30)
    parser.add_argument("--hand-collider-radius", type=float, default=0.03)
    parser.add_argument("--hand-contact-clearance", type=float, default=0.015)
    parser.add_argument("--object-smoothing-window", type=int, default=11)
    parser.add_argument("--contact-blend-frames", type=int, default=10)
    parser.add_argument("--motion-smoothing-window", type=int, default=21)
    parser.add_argument("--joint-limit-factor", type=float, default=0.9)
    parser.add_argument("--joint-limit-margin", type=float, default=0.05)
    parser.add_argument("--post-release-time-scale", type=float, default=2.0)
    parser.add_argument("--post-release-hold-frames", type=int, default=50)
    parser.add_argument("--feet-contact-enter-height-margin", type=float, default=0.025)
    parser.add_argument("--feet-contact-exit-height-margin", type=float, default=0.05)
    parser.add_argument("--feet-contact-enter-velocity", type=float, default=0.35)
    parser.add_argument("--feet-contact-exit-velocity", type=float, default=0.75)
    parser.add_argument("--max-double-air-frames", type=int, default=0)
    parser.add_argument(
        "--copy-object-motion",
        action="store_true",
        help="Compatibility mode: copy the source object pose without contact retargeting",
    )
    args = parser.parse_args()

    if args.hand_collider_radius < 0.0:
        parser.error("--hand-collider-radius must be non-negative")
    if not 0.0 <= args.hand_contact_clearance <= args.hand_collider_radius:
        parser.error("--hand-contact-clearance must be between zero and --hand-collider-radius")
    if not 0.0 < args.joint_limit_factor <= 1.0:
        parser.error("--joint-limit-factor must be in (0, 1]")
    if args.joint_limit_margin < 0.0:
        parser.error("--joint-limit-margin must be non-negative")
    if not 1.0 <= args.post_release_time_scale <= 2.0:
        parser.error("--post-release-time-scale must be in [1, 2]")
    if args.feet_contact_exit_height_margin <= args.feet_contact_enter_height_margin:
        parser.error("feet contact exit height margin must exceed enter height margin")
    if args.feet_contact_exit_velocity < args.feet_contact_enter_velocity:
        parser.error("feet contact exit velocity must be at least enter velocity")

    source_npz = args.source / "motion.npz"
    source_meta_path = args.source / "meta.json"
    if not source_npz.is_file() or not source_meta_path.is_file():
        raise FileNotFoundError(f"Expected motion.npz and meta.json under {args.source}")
    if not args.mjcf.is_file():
        raise FileNotFoundError(args.mjcf)

    source = dict(np.load(source_npz, allow_pickle=True))
    source_meta = json.loads(source_meta_path.read_text())
    frame_count = source["joint_pos"].shape[0]
    if args.max_frames is not None:
        frame_count = min(frame_count, args.max_frames)
        source = {
            key: value[:frame_count] if value.shape[:1] == (source["joint_pos"].shape[0],) else value
            for key, value in source.items()
        }

    model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    data = mujoco.MjData(model)
    # rx_p2: 27 named joints + 7 freejoint DOF = 34 total qpos
    if model.nq != 34:
        raise ValueError(f"Expected rx_p2 nq=34, got {model.nq}")

    source_body_index = {name: i for i, name in enumerate(source_meta["body_names"])}
    source_joint_index = {name: i for i, name in enumerate(source_meta["joint_names"])}
    if args.object_name not in source_body_index:
        raise ValueError(
            f"Object {args.object_name!r} is absent from source body_names. "
            "Pass --object-name with the object body recorded in meta.json."
        )
    missing_hands = [name for name in SOURCE_HAND_BODY_NAMES if name not in source_body_index]
    if missing_hands and not args.copy_object_motion:
        raise ValueError(f"Source motion does not contain required hand bodies: {missing_hands}")

    # --- Position-only scale strategy ---
    # rx_p2 has ~74% of G1's leg length, so its natural step size is ~74% of G1's.
    # If we let rx_p2 root xy = G1 pelvis xy directly, its joint angles say "step
    # 0.44 m" but root xy moves 0.6 m/step → visible foot slippage. To fix:
    #   • Robot root xy = G1 pelvis xy × LEG_SCALE   (step-rate matches joints)
    #   • Object xy      = G1 object xy × LEG_SCALE   (box stays with robot)
    #   • Terrain (extra_object) xy × LEG_SCALE       (rx_p2 reaches ramp start)
    # But GEOMETRY stays G1-native: box_scale=1.0 for object_points, terrain
    # geometry not scaled. So rx_p2 physically encounters a G1-sized box and
    # G1-sized ramp, just positioned closer to compensate for its short strides.
    def _rx_dist(a, b):
        return float(np.linalg.norm(
            data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, a)] -
            data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)]
        ))
    def _src_dist(a, b):
        return float(np.linalg.norm(
            source["body_pos_w"][0, source_body_index[a]] -
            source["body_pos_w"][0, source_body_index[b]]
        ))
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    _rx_leg = _rx_dist("l_hip_pitch_link","l_knee_link") + _rx_dist("l_knee_link","l_ankle_roll_link")
    _g1_leg = _src_dist("left_hip_pitch_link","left_knee_link") + _src_dist("left_knee_link","left_ankle_roll_link")
    LEG_SCALE_POS = _rx_leg / _g1_leg   # applied to xy positions only

    height_scale = 1.0
    box_scale = 1.0     # geometry: box_points keep G1 size
    if args.height_scale is not None:
        print(f"WARN: --height-scale={args.height_scale} ignored")
    if args.box_scale is not None:
        print(f"WARN: --box-scale={args.box_scale} ignored")
    print(f"Position-only scale: LEG_SCALE_POS={LEG_SCALE_POS:.4f} (robot/object xy). Geometry: G1-native.")

    # Floor offset will be computed after IK+FK (feet can go below z=0 after scaling).
    floor_offset = 0.0

    # --- Slope-specific: terrain-aware box scaling ---
    # rx_p2's arms are ~19% shorter than G1's, so keeping the box at G1 heights
    # makes it unreachable. Solution: scale the box's lift-above-terrain by
    # BOX_SCALE (defaults to LEG_SCALE_POS ≈ 0.74). Terrain surface z varies
    # per frame (flat outside the ramp, sloped inside), so we compute the
    # terrain height at each box xy before scaling.
    #
    # xy stays G1-native so the box always sits where rx_p2 walks to it.
    BOX_SCALE = float(args.box_scale) if args.box_scale is not None else LEG_SCALE_POS

    object_source_index = source_body_index[args.object_name]
    unscaled_object_positions = source["body_pos_w"][:frame_count, object_source_index].astype(np.float64).copy()
    source_object_positions = unscaled_object_positions.copy()

    # rx_p2 arms are ~0.66× G1 length. If box xy stays G1-native the box sits
    # beyond arm reach when robot squats. Scale box xy relative to pelvis so
    # box↔robot distance shrinks with LEG_SCALE_POS, while keeping box near
    # its terrain landmark (pelvis moves to the same landmark).
    pelvis_source_index_early = source_body_index["pelvis"]
    _pelvis_xy = source["body_pos_w"][:frame_count, pelvis_source_index_early, :2].astype(np.float64)
    _box_rel_xy = source_object_positions[:, :2] - _pelvis_xy
    source_object_positions[:, :2] = _pelvis_xy + _box_rel_xy * LEG_SCALE_POS
    print(f"Box xy: scaled relative to pelvis by LEG_SCALE_POS={LEG_SCALE_POS:.4f}")

    # Build a terrain-height function from the extra_object (e.g. stairslope) geometry.
    def _build_terrain_fn():
        if not args.extra_objects:
            return lambda x, y: 0.0
        # Use the first extra object as the ramp/terrain (typical HAIC convention).
        name = args.extra_objects[0]
        pts = source["object_points"][1].astype(np.float64)   # (128, 3), object-local
        ss_idx = source_body_index[name]
        ss_xyz = source["body_pos_w"][0, ss_idx].astype(np.float64)   # static
        # World bounding box of the ramp
        world_x = ss_xyz[0] + pts[:, 0]
        world_y = ss_xyz[1] + pts[:, 1]
        world_z = ss_xyz[2] + pts[:, 2]
        x_lo, x_hi = float(world_x.min()), float(world_x.max())
        y_lo, y_hi = float(world_y.min()), float(world_y.max())
        z_lo, z_hi = float(world_z.min()), float(world_z.max())
        def terrain_z(x, y):
            if not (x_lo <= x <= x_hi) or not (y_lo <= y <= y_hi):
                return 0.0     # flat ground outside the ramp
            frac = (x - x_lo) / max(x_hi - x_lo, 1e-6)
            return z_lo + frac * (z_hi - z_lo)
        return terrain_z
    terrain_fn = _build_terrain_fn()

    # Optional simple x/y offsets and y-narrowing
    source_object_positions[:, 1] *= args.box_y_scale
    source_object_positions[:, 0] += args.box_x_offset

    # Terrain-aware z: keep lift-above-terrain scaled by BOX_SCALE so:
    #   - When box rests on terrain (lift ≈ half-height), it still rests on it.
    #   - When box is held high, its height above terrain is reduced.
    for f in range(frame_count):
        t_z = terrain_fn(source_object_positions[f, 0], source_object_positions[f, 1])
        lift = unscaled_object_positions[f, 2] - t_z
        source_object_positions[f, 2] = t_z + lift * BOX_SCALE + floor_offset
    print(f"Box: xy G1-native; z-lift × BOX_SCALE ({BOX_SCALE:.3f}) relative to terrain surface")
    source_object_quaternions = normalize_quaternions(
        source["body_quat_w"][:frame_count, object_source_index]
    )
    object_contact_mask = source["object_contact"][:frame_count, 0].astype(bool)
    object_contact_weights = contact_blend_weights(object_contact_mask, args.contact_blend_frames)

    if args.copy_object_motion:
        object_positions = source_object_positions
        object_quaternions = source_object_quaternions
        surface_anchors = None
        hand_center_anchors = None
    else:
        object_positions, object_quaternions = smooth_object_pose(
            source_object_positions,
            source_object_quaternions,
            object_contact_weights,
            args.object_smoothing_window,
        )
        if object_contact_mask.any():
            surface_anchors, hand_center_anchors = infer_hand_contact_anchors(
                source,
                source_body_index,
                object_positions,
                object_quaternions,
                object_contact_mask,
                args.hand_contact_clearance,
                unscaled_object_positions=unscaled_object_positions,
                scale=BOX_SCALE,   # slope: box geometry is scaled
            )
            print("Object-aware contact anchors (object-local xyz):")
            for side, surface, center in zip(("left", "right"), surface_anchors, hand_center_anchors):
                print(
                    f"  {side}: surface={np.round(surface, 5).tolist()} "
                    f"hand_center={np.round(center, 5).tolist()}"
                )
        else:
            surface_anchors = None
            hand_center_anchors = None
            print("No object-contact frames in the selected range; skipping contact-aware hand targets")

    target_body_id = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in RX_P2_BODY_NAMES
    }
    target_joint_qpos = {
        name: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in RX_P2_JOINT_NAMES
    }

    # ------------------------------------------------------------------
    # Retargeting strategy (revised):
    #   1. Directly copy G1 joint angles to rx_p2 (preserves motion semantics)
    #   2. Root x/y = G1 pelvis xy * LEG_SCALE (step length shrinks with leg length)
    #   3. Root z: per-frame FK adjustment so lowest foot sits at ANKLE_CLEARANCE
    #   4. Hand IK: only optimize arm joints during contact frames to reach box
    # ------------------------------------------------------------------

    ANKLE_CLEARANCE = 0.035
    pelvis_source_index = source_body_index["pelvis"]

    # Compute per-segment scales from actual body measurements
    def rx_dist(a, b):
        data.qpos[:] = model.qpos0
        mujoco.mj_forward(model, data)
        return float(np.linalg.norm(
            data.xpos[target_body_id[a]] - data.xpos[target_body_id[b]]
        ))
    def src_dist(a, b, frame=0):
        return float(np.linalg.norm(
            source["body_pos_w"][frame, source_body_index[a]] -
            source["body_pos_w"][frame, source_body_index[b]]
        ))

    rx_leg = rx_dist("l_hip_pitch_link", "l_knee_link") + rx_dist("l_knee_link", "l_ankle_roll_link")
    g1_leg = src_dist("left_hip_pitch_link", "left_knee_link") + src_dist("left_knee_link", "left_ankle_roll_link")
    LEG_SCALE = rx_leg / g1_leg
    rx_arm = rx_dist("l_shoulder_pitch_link", "l_elbow_link") + rx_dist("l_elbow_link", "l_wrist_pitch_link")
    g1_arm = src_dist("left_shoulder_pitch_link", "left_elbow_link") + src_dist("left_elbow_link", "left_wrist_yaw_link")
    ARM_SCALE = rx_arm / g1_arm
    print(f"Auto per-segment scales: LEG={LEG_SCALE:.4f}  ARM={ARM_SCALE:.4f}")

    # ------------------------------------------------------------------
    # Extra static/environment objects (e.g. stairslope).
    # In no-world-scale mode, terrain positions are copied verbatim from G1.
    # ------------------------------------------------------------------
    extra_object_names = list(args.extra_objects)
    extra_object_positions_raw = {}
    extra_object_quaternions_raw = {}
    for name in extra_object_names:
        if name not in source_body_index:
            raise ValueError(f"Extra object {name!r} not in source body_names")
        idx = source_body_index[name]
        pos = source["body_pos_w"][:frame_count, idx].astype(np.float64).copy()
        pos[:, 2] += args.stairslope_z_offset   # user-tunable shift for visual alignment
        extra_object_positions_raw[name] = pos
        extra_object_quaternions_raw[name] = normalize_quaternions(
            source["body_quat_w"][:frame_count, idx]
        )
    if extra_object_names:
        print(f"Extra objects: G1-native + stairslope_z_offset={args.stairslope_z_offset:+.3f}: {extra_object_names}")

    # Slope mode: root xy un-scaled so rx_p2 walks to the same world positions
    # as G1 (needed to actually reach the un-scaled terrain). Minor foot slip
    # is accepted — the goal is to complete the same task, not perfect gait.
    qpos = np.tile(model.qpos0, (frame_count, 1))
    source_pelvis_pos = source["body_pos_w"][:frame_count, pelvis_source_index].astype(np.float64).copy()
    qpos[:, 0] = source_pelvis_pos[:, 0]
    qpos[:, 1] = source_pelvis_pos[:, 1]
    qpos[:, 3:7] = source["body_quat_w"][:frame_count, pelvis_source_index]
    for source_name, target_name in G1_TO_RX_P2_JOINT.items():
        if source_name in source_joint_index and target_name in target_joint_qpos:
            qpos[:, target_joint_qpos[target_name]] = source["joint_pos"][
                :frame_count, source_joint_index[source_name]
            ]

    joint_qpos_indices = np.array([target_joint_qpos[name] for name in RX_P2_JOINT_NAMES])
    joint_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in RX_P2_JOINT_NAMES]
    )
    joint_lower = model.jnt_range[joint_ids, 0]
    joint_upper = model.jnt_range[joint_ids, 1]

    # Clamp all directly-mapped joint angles to rx_p2 joint limits (G1 may exceed)
    for i, idx in enumerate(joint_qpos_indices):
        qpos[:, idx] = np.clip(qpos[:, idx], joint_lower[i], joint_upper[i])

    # --- Stage 1: FK-based root z adjustment (contact-aware) ---
    # Use G1's feet_contact labels to pick the STANCE foot each frame (the one
    # actually touching terrain). When both feet are airborne (double-flight
    # during walking), we hold the previous frame's terrain baseline so the
    # robot doesn't "float up" following G1's transient step-through.
    l_ankle_id = target_body_id["l_ankle_roll_link"]
    r_ankle_id = target_body_id["r_ankle_roll_link"]
    g1_l_ankle_idx = source_body_index["left_ankle_roll_link"]
    g1_r_ankle_idx = source_body_index["right_ankle_roll_link"]
    g1_l_foot_z = source["body_pos_w"][:frame_count, g1_l_ankle_idx, 2].astype(np.float64)
    g1_r_foot_z = source["body_pos_w"][:frame_count, g1_r_ankle_idx, 2].astype(np.float64)
    g1_feet_contact = source["feet_contact"][:frame_count].astype(bool)  # (T, 2): [left, right]

    G1_FLAT_ANKLE = 0.04
    ANKLE_OFFSET_DELTA = ANKLE_CLEARANCE - G1_FLAT_ANKLE   # -0.005

    # Precompute per-frame terrain baseline (z where the stance foot sits) from G1 contact.
    terrain_baseline_z = np.zeros(frame_count, dtype=np.float64)
    last_terrain = float(min(g1_l_foot_z[0], g1_r_foot_z[0]))   # init to first frame's lower foot
    for frame in range(frame_count):
        contact_l = bool(g1_feet_contact[frame, 0])
        contact_r = bool(g1_feet_contact[frame, 1])
        if contact_l and contact_r:
            last_terrain = 0.5 * (g1_l_foot_z[frame] + g1_r_foot_z[frame])
        elif contact_l:
            last_terrain = float(g1_l_foot_z[frame])
        elif contact_r:
            last_terrain = float(g1_r_foot_z[frame])
        # else: both airborne — carry over `last_terrain`
        terrain_baseline_z[frame] = last_terrain
    # Backfill: initial frames may lack contact; use closest forward-contact value.
    first_contact = np.flatnonzero(g1_feet_contact.any(axis=1))
    if len(first_contact):
        f0 = int(first_contact[0])
        terrain_baseline_z[:f0] = terrain_baseline_z[f0]

    for frame in range(frame_count):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(model, data)
        rx_min_ankle_z = min(data.xpos[l_ankle_id][2], data.xpos[r_ankle_id][2])
        # Apply stairslope_z_offset so robot rises/falls with the terrain shift.
        target_ankle_z = terrain_baseline_z[frame] + ANKLE_OFFSET_DELTA + args.stairslope_z_offset
        qpos[frame, 2] += (target_ankle_z - rx_min_ankle_z)
    # Also shift box z by same amount so it stays in the same relative height above terrain.
    source_object_positions[:, 2] += args.stairslope_z_offset
    print(f"Stage 1: root z contact-aware; robot+box shifted by stairslope_z_offset={args.stairslope_z_offset:+.3f}")

    # --- Stage 2: Per-frame hand IK (optimize only arm joints during contact) ---
    arm_joint_names_all = [
        "r_shoulder_pitch_joint", "r_shoulder_roll_joint", "r_shoulder_yaw_joint",
        "r_elbow_joint", "r_wrist_roll_joint", "r_wrist_pitch_joint",
        "l_shoulder_pitch_joint", "l_shoulder_roll_joint", "l_shoulder_yaw_joint",
        "l_elbow_joint", "l_wrist_roll_joint", "l_wrist_pitch_joint",
    ]
    arm_qpos_indices = np.array([target_joint_qpos[n] for n in arm_joint_names_all])
    arm_joint_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_joint_names_all]
    )
    arm_lower = model.jnt_range[arm_joint_ids, 0]
    arm_upper = model.jnt_range[arm_joint_ids, 1]
    joint_center_arm = 0.5 * (arm_lower + arm_upper)
    arm_half_range = 0.5 * (arm_upper - arm_lower) * args.joint_limit_factor
    ik_arm_lower = joint_center_arm - arm_half_range + args.joint_limit_margin
    ik_arm_upper = joint_center_arm + arm_half_range - args.joint_limit_margin

    l_wrist_id = target_body_id["l_wrist_pitch_link"]
    r_wrist_id = target_body_id["r_wrist_pitch_link"]

    previous_arm = qpos[0, arm_qpos_indices].copy()
    hand_ik_frames = 0
    for frame in range(frame_count):
        if hand_center_anchors is None or object_contact_weights[frame] <= 0.0:
            continue    # keep arms as directly-mapped from G1
        # Object-aware target: hand centers at object frame + object-local anchor
        hand_targets = object_positions[frame] + quaternion_apply(
            np.broadcast_to(object_quaternions[frame], (2, 4)), hand_center_anchors
        )
        if args.contact_z_offset != 0.0:
            hand_targets[:, 2] += args.contact_z_offset   # negative → contact lower on box
        blend = float(object_contact_weights[frame])
        initial_arm = np.clip(qpos[frame, arm_qpos_indices], ik_arm_lower, ik_arm_upper)
        # Warm start with previous frame for smoothness
        seed_arm = 0.7 * previous_arm + 0.3 * initial_arm
        seed_arm = np.clip(seed_arm, ik_arm_lower, ik_arm_upper)

        def arm_residual(arm_angles):
            data.qpos[:] = qpos[frame]
            data.qpos[arm_qpos_indices] = arm_angles
            mujoco.mj_forward(model, data)
            # hand_targets is [2, 3]: [left, right]. hand_center_anchors uses [left, right] convention.
            # In rx_p2 body names: l_wrist_pitch is left, r_wrist_pitch is right.
            l_err = (data.xpos[l_wrist_id] - hand_targets[0]) * blend
            r_err = (data.xpos[r_wrist_id] - hand_targets[1]) * blend
            pose_reg  = (arm_angles - initial_arm) * 0.10   # stay near G1-mapped pose
            temporal_reg = (arm_angles - previous_arm) * (0.05 if frame else 0.0)
            return np.concatenate([l_err, r_err, pose_reg, temporal_reg])

        result = least_squares(
            arm_residual, seed_arm,
            bounds=(ik_arm_lower, ik_arm_upper),
            max_nfev=args.max_nfev, ftol=1e-5, xtol=1e-5, gtol=1e-5,
        )
        qpos[frame, arm_qpos_indices] = result.x
        previous_arm = result.x
        hand_ik_frames += 1

        if frame % 50 == 0 or frame == frame_count - 1:
            r = arm_residual(result.x)
            hand_rms = float(np.sqrt(np.mean(r[:6] ** 2)))
            print(f"frame={frame:04d}/{frame_count} hand_rms={hand_rms:.4f} nfev={result.nfev}")
    print(f"Stage 2: hand IK applied to {hand_ik_frames} contact frames")

    qpos = smooth_rx_p2_qpos(qpos, joint_qpos_indices, args.motion_smoothing_window)
    # Clamp to hard joint limits (not IK-scaled range — those were only for IK regularization)
    for i, idx in enumerate(joint_qpos_indices):
        qpos[:, idx] = np.clip(qpos[:, idx], joint_lower[i], joint_upper[i])

    # Re-run contact-aware root z adjustment after smoothing.
    for frame in range(len(qpos)):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(model, data)
        rx_min_ankle_z = min(data.xpos[l_ankle_id][2], data.xpos[r_ankle_id][2])
        target_ankle_z = terrain_baseline_z[frame] + ANKLE_OFFSET_DELTA + args.stairslope_z_offset
        qpos[frame, 2] += (target_ankle_z - rx_min_ankle_z)
    print(f"Applied rx_p2 reference smoothing: window={args.motion_smoothing_window}")

    (
        qpos,
        object_positions,
        object_quaternions,
        source_frame_indices,
        post_release_metadata,
    ) = stabilize_post_release_motion(
        qpos,
        object_positions,
        object_quaternions,
        source["object_contact"][:frame_count],
        args.post_release_time_scale,
        args.post_release_hold_frames,
    )
    frame_count = len(qpos)
    object_contact_mask = source["object_contact"][source_frame_indices, 0].astype(bool)
    print(f"Post-release stabilization: {post_release_metadata}")

    body_pos = np.empty((frame_count, len(RX_P2_BODY_NAMES), 3), dtype=np.float32)
    body_quat = np.empty((frame_count, len(RX_P2_BODY_NAMES), 4), dtype=np.float32)
    for frame in range(frame_count):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(model, data)
        for body_index, body_name in enumerate(RX_P2_BODY_NAMES):
            body_id = target_body_id[body_name]
            body_pos[frame, body_index] = data.xpos[body_id]
            body_quat[frame, body_index] = data.xquat[body_id]

    # Auto floor offset: correct any residual FK error so feet stay >= ANKLE_CLEARANCE.
    # Applied only to the robot (body_pos, qpos) — NOT to object_positions (box stays on ground).
    foot_indices = [RX_P2_BODY_NAMES.index(n) for n in ("l_ankle_roll_link", "r_ankle_roll_link")]
    min_foot_z = body_pos[:, foot_indices, 2].min()
    if min_foot_z < ANKLE_CLEARANCE:
        floor_offset = float(ANKLE_CLEARANCE - min_foot_z)
        body_pos[:, :, 2] += floor_offset
        qpos[:, 2] += floor_offset
        # object_positions intentionally NOT shifted: box sits on the real ground plane
        print(f"Auto floor offset (robot only): +{floor_offset:.4f} m  (min ankle z was {min_foot_z:.4f} m)")

    body_lin_vel = finite_difference(body_pos, fps=float(source_meta["fps"]))
    feet_contact, feet_contact_metadata = infer_feet_contact(
        body_pos,
        body_lin_vel,
        RX_P2_BODY_NAMES,
        ("l_ankle_roll_link", "r_ankle_roll_link"),
        args.feet_contact_enter_height_margin,
        args.feet_contact_exit_height_margin,
        args.feet_contact_enter_velocity,
        args.feet_contact_exit_velocity,
        args.max_double_air_frames,
    )
    print(
        "Inferred rx_p2 feet contact: "
        f"left={int(feet_contact[:, 0].sum())} frames, "
        f"right={int(feet_contact[:, 1].sum())} frames, "
        f"double_air_after_repair={feet_contact_metadata['double_air_frames_after_repair']}"
    )

    if surface_anchors is not None:
        target_eef_offsets = infer_target_eef_offsets(
            body_pos,
            body_quat,
            object_positions,
            object_quaternions,
            surface_anchors,
            object_contact_mask,
            args.hand_contact_clearance,
        )
        print("rx_p2 contact offsets (wrist_pitch_link-local xyz):")
        for side, offset in zip(("left", "right"), target_eef_offsets):
            print(f"  {side}: {np.round(offset, 5).tolist()}")
    else:
        target_eef_offsets = None

    object_name = args.object_name
    body_lin_vel = np.concatenate(
        [
            body_lin_vel,
            finite_difference(object_positions, float(source_meta["fps"]))[:, None, :],
        ],
        axis=1,
    )
    body_pos = np.concatenate([body_pos, object_positions[:, None, :]], axis=1)
    body_quat = np.concatenate([body_quat, object_quaternions[:, None, :]], axis=1)

    # Append extra objects (static environment items) after the main object.
    # These follow source_frame_indices to keep temporal alignment with the robot.
    for name in extra_object_names:
        extra_pos = extra_object_positions_raw[name][source_frame_indices]
        extra_quat = extra_object_quaternions_raw[name][source_frame_indices]
        body_pos = np.concatenate([body_pos, extra_pos[:, None, :]], axis=1)
        body_quat = np.concatenate([body_quat, extra_quat[:, None, :]], axis=1)
        body_lin_vel = np.concatenate(
            [body_lin_vel, finite_difference(extra_pos, float(source_meta["fps"]))[:, None, :]],
            axis=1,
        )

    fps = float(source_meta["fps"])
    source_contact_body_names = source_meta.get("contact_body_names", LEGACY_G1_CONTACT_BODY_NAMES)
    missing_contact_bodies = [
        name for name in SOURCE_CONTACT_BODY_NAMES if name not in source_contact_body_names
    ]
    if missing_contact_bodies:
        raise ValueError(
            "Source contact metadata does not contain required bodies: "
            f"{missing_contact_bodies}"
        )
    if source["body_contact"].shape[-1] != len(source_contact_body_names):
        raise ValueError(
            "body_contact columns do not match contact_body_names: "
            f"{source['body_contact'].shape[-1]} != {len(source_contact_body_names)}"
        )
    source_contact_indices = [
        source_contact_body_names.index(name) for name in SOURCE_CONTACT_BODY_NAMES
    ]
    body_contact = source["body_contact"][source_frame_indices, :][
        :, source_contact_indices
    ].astype(np.float32)
    # Columns 0-1 are feet (ankle_roll), 2-3 are hands (wrist_yaw → wrist_pitch).
    body_contact[:, :2] = feet_contact

    # object_points shape: (1+n_extras, 128, 3). Row 0 = main object, rows 1+ = extras.
    # In no-world-scale mode both are copied verbatim from G1 (box_scale=1.0).
    # Slope-specific: main box geometry scales with BOX_SCALE so sim box size
    # matches the (scaled) motion positions; terrain geometry stays G1-native.
    src_pts = source["object_points"].astype(np.float32)
    main_scale = np.array([BOX_SCALE, BOX_SCALE * args.box_y_scale, BOX_SCALE], dtype=np.float32)
    scaled_pts_list = [src_pts[0:1] * main_scale]
    for i, name in enumerate(extra_object_names, start=1):
        if i < src_pts.shape[0]:
            scaled_pts_list.append(src_pts[i:i+1])   # un-scaled: terrain keeps G1 size
    scaled_pts = np.concatenate(scaled_pts_list, axis=0)

    output = {
        "body_pos_w": body_pos.astype(np.float32),
        "body_lin_vel_w": body_lin_vel,
        "body_quat_w": body_quat.astype(np.float32),
        "body_ang_vel_w": quaternion_angular_velocity(body_quat, fps),
        "joint_pos": qpos[:, joint_qpos_indices].astype(np.float32),
        "joint_vel": finite_difference(qpos[:, joint_qpos_indices], fps),
        "object_contact": source["object_contact"][source_frame_indices].astype(np.float32),
        "body_contact": body_contact,
        "feet_contact": feet_contact,
        "object_points": scaled_pts,
    }
    meta = {
        "body_names": RX_P2_BODY_NAMES + [object_name] + list(extra_object_names),
        "joint_names": RX_P2_JOINT_NAMES,
        "contact_body_names": [
            "l_ankle_roll_link",
            "r_ankle_roll_link",
            "l_wrist_pitch_link",
            "r_wrist_pitch_link",
        ],
        "fps": fps,
        "retarget_source": str(args.source),
        "object_retarget": {
            "mode": "copy" if args.copy_object_motion else "hand_contact",
            "smoothing_window": 0 if args.copy_object_motion else args.object_smoothing_window,
            "contact_blend_frames": 0 if args.copy_object_motion else args.contact_blend_frames,
            "motion_smoothing_window": args.motion_smoothing_window,
            "joint_limit_factor": args.joint_limit_factor,
            "joint_limit_margin": args.joint_limit_margin,
            "post_release_stabilization": post_release_metadata,
            "feet_contact_inference": feet_contact_metadata,
            "hand_collider_radius": args.hand_collider_radius,
            "hand_contact_clearance": args.hand_contact_clearance,
            "hand_collider_penetration": (
                args.hand_collider_radius - args.hand_contact_clearance
            ),
            "surface_contact_anchors": (
                None if surface_anchors is None else surface_anchors.tolist()
            ),
            "hand_center_contact_anchors": (
                None if hand_center_anchors is None else hand_center_anchors.tolist()
            ),
            "contact_eef_offsets": (
                None if target_eef_offsets is None else target_eef_offsets.tolist()
            ),
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "motion.npz", **output)
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {frame_count} frames to {args.output}")


if __name__ == "__main__":
    main()
