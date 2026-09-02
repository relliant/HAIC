"""Retarget a HAIC G1 object motion to TienKung with MuJoCo kinematics."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter


DEFAULT_MJCF = Path(
    "/mnt/data/Project/Teleoperation/WBC-SONIC/gear_sonic/data/assets/"
    "robot_description/mjcf/tienkung.xml"
)

TIENKUNG_BODY_NAMES = [
    "pelvis",
    "head",
    "hip_roll_l_link",
    "hip_roll_r_link",
    "shoulder_pitch_l_link",
    "shoulder_pitch_r_link",
    "hip_pitch_l_link",
    "hip_pitch_r_link",
    "shoulder_roll_l_link",
    "shoulder_roll_r_link",
    "hip_yaw_l_link",
    "hip_yaw_r_link",
    "shoulder_yaw_l_link",
    "shoulder_yaw_r_link",
    "knee_pitch_l_link",
    "knee_pitch_r_link",
    "elbow_pitch_l_link",
    "elbow_pitch_r_link",
    "ankle_pitch_l_link",
    "ankle_pitch_r_link",
    "left_hand",
    "right_hand",
    "ankle_roll_l_link",
    "ankle_roll_r_link",
]

TIENKUNG_JOINT_NAMES = [
    "hip_roll_l_joint",
    "hip_roll_r_joint",
    "shoulder_pitch_l_joint",
    "shoulder_pitch_r_joint",
    "hip_pitch_l_joint",
    "hip_pitch_r_joint",
    "shoulder_roll_l_joint",
    "shoulder_roll_r_joint",
    "hip_yaw_l_joint",
    "hip_yaw_r_joint",
    "shoulder_yaw_l_joint",
    "shoulder_yaw_r_joint",
    "knee_pitch_l_joint",
    "knee_pitch_r_joint",
    "elbow_pitch_l_joint",
    "elbow_pitch_r_joint",
    "ankle_pitch_l_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_l_joint",
    "ankle_roll_r_joint",
]

G1_TO_TIENKUNG_JOINT = {
    "left_hip_roll_joint": "hip_roll_l_joint",
    "right_hip_roll_joint": "hip_roll_r_joint",
    "left_shoulder_pitch_joint": "shoulder_pitch_l_joint",
    "right_shoulder_pitch_joint": "shoulder_pitch_r_joint",
    "left_hip_pitch_joint": "hip_pitch_l_joint",
    "right_hip_pitch_joint": "hip_pitch_r_joint",
    "left_shoulder_roll_joint": "shoulder_roll_l_joint",
    "right_shoulder_roll_joint": "shoulder_roll_r_joint",
    "left_hip_yaw_joint": "hip_yaw_l_joint",
    "right_hip_yaw_joint": "hip_yaw_r_joint",
    "left_shoulder_yaw_joint": "shoulder_yaw_l_joint",
    "right_shoulder_yaw_joint": "shoulder_yaw_r_joint",
    "left_knee_joint": "knee_pitch_l_joint",
    "right_knee_joint": "knee_pitch_r_joint",
    "left_elbow_joint": "elbow_pitch_l_joint",
    "right_elbow_joint": "elbow_pitch_r_joint",
    "left_ankle_pitch_joint": "ankle_pitch_l_joint",
    "right_ankle_pitch_joint": "ankle_pitch_r_joint",
    "left_ankle_roll_joint": "ankle_roll_l_joint",
    "right_ankle_roll_joint": "ankle_roll_r_joint",
}

BODY_TARGETS = [
    ("pelvis", "pelvis", 1.0),
    ("left_hip_yaw_link", "hip_yaw_l_link", 0.5),
    ("right_hip_yaw_link", "hip_yaw_r_link", 0.5),
    ("left_knee_link", "knee_pitch_l_link", 1.0),
    ("right_knee_link", "knee_pitch_r_link", 1.0),
    ("left_ankle_roll_link", "ankle_roll_l_link", 3.0),
    ("right_ankle_roll_link", "ankle_roll_r_link", 3.0),
    ("left_shoulder_pitch_link", "shoulder_pitch_l_link", 0.7),
    ("right_shoulder_pitch_link", "shoulder_pitch_r_link", 0.7),
    ("left_elbow_link", "elbow_pitch_l_link", 1.5),
    ("right_elbow_link", "elbow_pitch_r_link", 1.5),
    ("left_wrist_yaw_link", "left_hand", 4.0),
    ("right_wrist_yaw_link", "right_hand", 4.0),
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
SOURCE_EEF_OFFSET = np.array([0.05, 0.0, 0.0], dtype=np.float64)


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
    """Smooth a time-major trajectory while preserving its shape and endpoints."""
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


def smooth_tienkung_qpos(
    qpos: np.ndarray,
    joint_qpos_indices: np.ndarray,
    window: int,
) -> np.ndarray:
    """Smooth root and joints before FK so body and joint references stay consistent."""
    output = np.asarray(qpos, dtype=np.float64).copy()
    if window <= 2:
        return output
    output[:, :3] = smooth_trajectory(output[:, :3], window)
    output[:, 3:7] = normalize_quaternions(
        smooth_trajectory(output[:, 3:7], window)
    )
    output[:, joint_qpos_indices] = smooth_trajectory(
        output[:, joint_qpos_indices], window
    )
    return output


def interpolate_qpos(qpos: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
    """Interpolate free-root qpos while preserving quaternion normalization."""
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
    output[:, 3:7] = normalize_quaternions(
        quat_lower + alpha * (quat_upper - quat_lower)
    )
    return output


def stabilize_post_release_motion(
    qpos: np.ndarray,
    object_positions: np.ndarray,
    object_quaternions: np.ndarray,
    object_contact: np.ndarray,
    time_scale: float,
    hold_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Slow the recovery after object release and finish with a static reference.

    The Hermite time map starts with the source trajectory's original speed and
    reaches zero speed at its final pose. The object continues at its original
    rate so it can settle naturally while the robot recovers more slowly.
    """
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

    recovery_frames = max(
        source_duration, int(round(source_duration * time_scale))
    )
    recovery_step = np.arange(recovery_frames + 1, dtype=np.float64)
    phase = recovery_step / recovery_frames
    h10 = phase**3 - 2.0 * phase**2 + phase
    h01 = -2.0 * phase**3 + 3.0 * phase**2
    source_offsets = h10 * recovery_frames + h01 * source_duration
    source_times = release_frame + source_offsets

    recovery_qpos = interpolate_qpos(qpos, source_times)
    qpos_output = np.concatenate([qpos[:release_frame], recovery_qpos], axis=0)

    # The released object follows the source trajectory at normal speed, then stays settled.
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
            [
                object_positions_output,
                np.repeat(object_positions_output[-1:], hold_frames, axis=0),
            ],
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
            [
                source_frame_indices,
                np.full(hold_frames, len(qpos) - 1, dtype=np.int64),
            ]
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
    """Infer foot contact from height/vertical velocity with hysteresis.

    Height margins are measured above each foot's robust low-height estimate. A
    final pass prevents short unsupported double-air intervals in walking data.
    """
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

    # Walking while carrying the object should retain at least one support foot.
    # Fill short double-air gaps with the lower foot; with the default zero this
    # also removes isolated annotation glitches without changing normal gait.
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
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(source["object_points"], dtype=np.float64)
    if points.ndim == 3:
        points = points[0]
    points = points.reshape(-1, 3)
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    contact_frames = np.flatnonzero(contact_mask)
    if not len(contact_frames):
        raise ValueError("Cannot infer object contact anchors: object_contact has no active frames")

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
        local_contact_points = quaternion_apply_inverse(
            object_quaternions[contact_frames],
            source_contact_points - object_positions[contact_frames],
        )
        representative_point = np.median(local_contact_points, axis=0)
        surface_anchor, outward_normal = project_to_object_surface(
            representative_point, lower, upper
        )
        surface_anchors.append(surface_anchor)
        hand_center_anchors.append(
            surface_anchor + hand_contact_clearance * outward_normal
        )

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
        ("left_hand", "right_hand"), surface_anchors
    ):
        hand_index = TIENKUNG_BODY_NAMES.index(hand_name)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="G1 motion directory")
    parser.add_argument("--output", type=Path, required=True, help="TienKung motion directory")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument(
        "--object-name",
        default="mybox",
        help="Object body name in the source motion metadata (default: mybox)",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-nfev", type=int, default=30)
    parser.add_argument(
        "--hand-collider-radius",
        type=float,
        default=0.05,
        help="Physical radius of the spherical TienKung hand collider",
    )
    parser.add_argument(
        "--hand-contact-clearance",
        type=float,
        default=0.03,
        help=(
            "Reference distance from each hand center to the object surface; "
            "values below the collider radius intentionally allow penetration"
        ),
    )
    parser.add_argument(
        "--object-smoothing-window",
        type=int,
        default=11,
        help="Odd Savitzky-Golay window for the object pose during contact (<=2 disables)",
    )
    parser.add_argument(
        "--contact-blend-frames",
        type=int,
        default=10,
        help="Frames used to blend object-aware hand targets at contact transitions",
    )
    parser.add_argument(
        "--motion-smoothing-window",
        type=int,
        default=21,
        help="Odd Savitzky-Golay window for root/joint/foot reference trajectories (<=2 disables)",
    )
    parser.add_argument(
        "--joint-limit-factor",
        type=float,
        default=0.9,  # 恢复 0.9，让 knee 有足够 flex 空间；B 项已经防内撞
        help=(
            "Fraction of each MuJoCo joint range available to IK, centered on the "
            "hard limits (default: 0.9, matching Isaac articulation soft limits)"
        ),
    )
    parser.add_argument(
        "--hip-ryaw-reg",
        type=float,
        default=1.0,
        help=(
            "L2 regularization weight on hip_roll/hip_yaw joints (both sides) in IK "
            "residual. Pushes these joints toward 0 (upright squat) unless target "
            "position constraints override. Default: 1.0; use 0 to disable."
        ),
    )
    parser.add_argument(
        "--arm-symmetry-reg",
        type=float,
        default=0.5,
        help=(
            "L2 regularization weight enforcing L/R arm-joint symmetry: "
            "L_elbow=R_elbow, L_shoulder_yaw=R_shoulder_yaw, L_shoulder_roll=-R_shoulder_roll. "
            "Prevents IK from finding asymmetric arm poses (one straight, one bent) "
            "when G1 source has symmetric arm joints. Default: 0.5; use 0 to disable."
        ),
    )
    parser.add_argument(
        "--joint-limit-margin",
        type=float,
        default=0.05,
        help="Additional reference margin inside the scaled joint limits in radians",
    )
    parser.add_argument(
        "--post-release-time-scale",
        type=float,
        default=2.0,
        help=(
            "Duration multiplier for the robot recovery after releasing the object "
            "(range: [1, 2])"
        ),
    )
    parser.add_argument(
        "--post-release-hold-frames",
        type=int,
        default=50,
        help="Static standing frames appended after the post-release recovery",
    )
    parser.add_argument(
        "--feet-contact-enter-height-margin",
        type=float,
        default=0.025,
        help="Foot height margin above the low-height baseline to enter contact (m)",
    )
    parser.add_argument(
        "--feet-contact-exit-height-margin",
        type=float,
        default=0.05,
        help="Foot height margin above the low-height baseline to leave contact (m)",
    )
    parser.add_argument(
        "--feet-contact-enter-velocity",
        type=float,
        default=0.35,
        help="Maximum absolute vertical foot velocity to enter contact (m/s)",
    )
    parser.add_argument(
        "--feet-contact-exit-velocity",
        type=float,
        default=0.75,
        help="Vertical foot velocity that forces contact release (m/s)",
    )
    parser.add_argument(
        "--max-double-air-frames",
        type=int,
        default=0,
        help="Maximum consecutive frames with neither foot inferred in contact",
    )
    parser.add_argument(
        "--copy-object-motion",
        action="store_true",
        help="Compatibility mode: copy the source object pose and use source wrist targets",
    )
    args = parser.parse_args()

    if args.hand_collider_radius < 0.0:
        parser.error("--hand-collider-radius must be non-negative")
    if not 0.0 <= args.hand_contact_clearance <= args.hand_collider_radius:
        parser.error(
            "--hand-contact-clearance must be between zero and "
            "--hand-collider-radius"
        )
    if args.contact_blend_frames < 0:
        parser.error("--contact-blend-frames must be non-negative")
    if args.motion_smoothing_window < 0:
        parser.error("--motion-smoothing-window must be non-negative")
    if not 0.0 < args.joint_limit_factor <= 1.0:
        parser.error("--joint-limit-factor must be in (0, 1]")
    if args.joint_limit_margin < 0.0:
        parser.error("--joint-limit-margin must be non-negative")
    if not 1.0 <= args.post_release_time_scale <= 2.0:
        parser.error("--post-release-time-scale must be in [1, 2]")
    if args.post_release_hold_frames < 0:
        parser.error("--post-release-hold-frames must be non-negative")
    if args.feet_contact_enter_height_margin < 0.0:
        parser.error("--feet-contact-enter-height-margin must be non-negative")
    if args.feet_contact_exit_height_margin <= args.feet_contact_enter_height_margin:
        parser.error("feet contact exit height margin must exceed enter height margin")
    if args.feet_contact_enter_velocity < 0.0:
        parser.error("--feet-contact-enter-velocity must be non-negative")
    if args.feet_contact_exit_velocity < args.feet_contact_enter_velocity:
        parser.error("feet contact exit velocity must be at least enter velocity")
    if args.max_double_air_frames < 0:
        parser.error("--max-double-air-frames must be non-negative")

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
    if model.nq != 27:
        raise ValueError(f"Expected TienKung nq=27, got {model.nq}")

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

    object_source_index = source_body_index[args.object_name]
    source_object_positions = source["body_pos_w"][
        :frame_count, object_source_index
    ].astype(np.float64)
    source_object_quaternions = normalize_quaternions(
        source["body_quat_w"][:frame_count, object_source_index]
    )
    object_contact_mask = source["object_contact"][:frame_count, 0].astype(bool)
    object_contact_weights = contact_blend_weights(
        object_contact_mask, args.contact_blend_frames
    )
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
            )
            print("Object-aware contact anchors (object-local xyz):")
            for side, surface, center in zip(
                ("left", "right"), surface_anchors, hand_center_anchors
            ):
                print(
                    f"  {side}: surface={np.round(surface, 5).tolist()} "
                    f"hand_center={np.round(center, 5).tolist()}"
                )
        else:
            surface_anchors = None
            hand_center_anchors = None
            print(
                "No object-contact frames in the selected range; "
                "skipping contact-aware hand targets"
            )
    target_body_id = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in TIENKUNG_BODY_NAMES
    }
    target_joint_qpos = {
        name: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in TIENKUNG_JOINT_NAMES
    }

    qpos = np.tile(model.qpos0, (frame_count, 1))
    qpos[:, :3] = source["body_pos_w"][:frame_count, source_body_index["pelvis"]]
    qpos[:, 3:7] = source["body_quat_w"][:frame_count, source_body_index["pelvis"]]
    for source_name, target_name in G1_TO_TIENKUNG_JOINT.items():
        qpos[:, target_joint_qpos[target_name]] = source["joint_pos"][
            :frame_count, source_joint_index[source_name]
        ]

    joint_qpos_indices = np.array([target_joint_qpos[name] for name in TIENKUNG_JOINT_NAMES])
    joint_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in TIENKUNG_JOINT_NAMES]
    )
    joint_lower = model.jnt_range[joint_ids, 0]
    joint_upper = model.jnt_range[joint_ids, 1]
    joint_center = 0.5 * (joint_lower + joint_upper)
    joint_half_range = 0.5 * (joint_upper - joint_lower) * args.joint_limit_factor

    # B: hip_roll/hip_yaw 正则 —— 局部 index 在 TIENKUNG_JOINT_NAMES 顺序里
    _hip_ryaw_names = ["hip_roll_l_joint", "hip_roll_r_joint",
                       "hip_yaw_l_joint",  "hip_yaw_r_joint"]
    hip_ryaw_indices = np.array([TIENKUNG_JOINT_NAMES.index(n) for n in _hip_ryaw_names])
    hip_ryaw_weight = args.hip_ryaw_reg

    # A: 手臂对称正则 —— IK 逐帧独立求解容易陷"一直一弯"的非对称 local optimum。
    # G1 源动作 elbow 是 L≈R（都弯 ~72°），shoulder_yaw 也 L≈R，shoulder_roll 是 L=-R（镜像）
    arm_sym_l_elbow = TIENKUNG_JOINT_NAMES.index("elbow_pitch_l_joint")
    arm_sym_r_elbow = TIENKUNG_JOINT_NAMES.index("elbow_pitch_r_joint")
    arm_sym_l_shy   = TIENKUNG_JOINT_NAMES.index("shoulder_yaw_l_joint")
    arm_sym_r_shy   = TIENKUNG_JOINT_NAMES.index("shoulder_yaw_r_joint")
    arm_sym_l_shr   = TIENKUNG_JOINT_NAMES.index("shoulder_roll_l_joint")
    arm_sym_r_shr   = TIENKUNG_JOINT_NAMES.index("shoulder_roll_r_joint")
    arm_sym_weight  = args.arm_symmetry_reg
    if np.any(joint_half_range <= args.joint_limit_margin):
        raise ValueError("joint-limit-margin leaves an empty IK range")
    ik_joint_lower = joint_center - joint_half_range + args.joint_limit_margin
    ik_joint_upper = joint_center + joint_half_range - args.joint_limit_margin
    source_target_indices = np.array(
        [source_body_index[source_name] for source_name, _, _ in BODY_TARGETS]
    )
    target_ids = np.array([target_body_id[target_name] for _, target_name, _ in BODY_TARGETS])
    base_weights = np.array([weight for _, _, weight in BODY_TARGETS], dtype=np.float64)

    previous_joints = np.clip(
        qpos[0, joint_qpos_indices], ik_joint_lower, ik_joint_upper
    )
    pelvis_source_index = source_body_index["pelvis"]

    # 计算 TienKung 与 G1 的"pelvis-ankle 站立距离"比：TienKung 更长 → 目标 z
    # 需要按比例拉伸，否则 IK 会把脚踝压到地面下方以满足 G1 pelvis_z 目标。
    # 用 MJCF 的 pelvis-ankle 站立距离作为 TienKung 值；G1 用 source motion 站立帧的
    # pelvis-ankle 差。这样比取 hip_pitch_link 更准确（避开 hip 偏移差异）。
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    tk_pelvis_z_stand = data.xpos[target_body_id["pelvis"]][2]
    tk_ankle_z_stand = data.xpos[target_body_id["ankle_roll_l_link"]][2]
    tk_leg = tk_pelvis_z_stand - tk_ankle_z_stand
    g1_stand_frame = int(np.argmax(source["body_pos_w"][:frame_count, pelvis_source_index, 2]))
    g1_ankle_idx = source_body_index.get("left_ankle_roll_link", None)
    if g1_ankle_idx is not None:
        g1_pelvis_stand = float(source["body_pos_w"][g1_stand_frame, pelvis_source_index, 2])
        g1_ankle_stand = float(source["body_pos_w"][g1_stand_frame, g1_ankle_idx, 2])
        g1_leg = g1_pelvis_stand - g1_ankle_stand
        ground_z = g1_ankle_stand
    else:
        g1_leg = tk_leg / 1.13
        ground_z = 0.02
    leg_ratio = float(tk_leg / g1_leg) if g1_leg > 1e-3 else 1.0
    print(f"Leg-ratio z-scaling: TienKung pelvis-ankle={tk_leg:.3f}, G1 pelvis-ankle={g1_leg:.3f}, "
          f"ratio={leg_ratio:.3f}, ground_z={ground_z:.3f}")

    for frame in range(frame_count):
        root_target = source["body_pos_w"][frame, pelvis_source_index].astype(np.float64)
        # 只 scale root_target 的 z：保持 xy 不变，让 pelvis 高度按腿长比拉伸
        root_target[2] = ground_z + (root_target[2] - ground_z) * leg_ratio
        position_targets = source["body_pos_w"][frame, source_target_indices].astype(np.float64)
        # 一起 scale 所有 body target 的 z（相对 ground_z），避免 ankle 高权重把脚拉到地下
        position_targets[:, 2] = ground_z + (position_targets[:, 2] - ground_z) * leg_ratio
        weights = base_weights.copy()
        if "object_contact" in source and bool(source["object_contact"][frame, 0]):
            weights[-2:] = 8.0
        if hand_center_anchors is not None and object_contact_weights[frame] > 0.0:
            object_aware_hand_targets = object_positions[frame] + quaternion_apply(
                np.broadcast_to(object_quaternions[frame], (2, 4)), hand_center_anchors
            )
            blend = object_contact_weights[frame]
            position_targets[-2:] += blend * (
                object_aware_hand_targets - position_targets[-2:]
            )

        initial_joints = np.clip(
            qpos[frame, joint_qpos_indices], ik_joint_lower, ik_joint_upper
        )
        if frame > 0:
            initial_joints = 0.8 * previous_joints + 0.2 * initial_joints
        initial = np.concatenate([qpos[frame, :3], initial_joints])
        lower = np.concatenate([root_target - 0.5, ik_joint_lower])
        upper = np.concatenate([root_target + 0.5, ik_joint_upper])

        def residual(parameters):
            data.qpos[:] = qpos[frame]
            data.qpos[:3] = parameters[:3]
            data.qpos[joint_qpos_indices] = parameters[3:]
            mujoco.mj_forward(model, data)
            position_error = (data.xpos[target_ids] - position_targets) * weights[:, None]
            root_regularization = (parameters[:3] - root_target) * 1.5
            pose_regularization = (parameters[3:] - initial_joints) * 0.05
            temporal_regularization = (parameters[3:] - previous_joints) * (0.1 if frame else 0.0)
            # B: 逼 hip_roll/hip_yaw 靠近 0，抑制 IK 用它们抵消位置误差
            hip_ryaw_regularization = parameters[3:][hip_ryaw_indices] * hip_ryaw_weight
            # A: 手臂对称约束 —— L/R 尽量对称（elbow/shoulder_yaw 同号相等，shoulder_roll 镜像）
            joints_after_root = parameters[3:]
            arm_symmetry_residual = np.array([
                joints_after_root[arm_sym_l_elbow] - joints_after_root[arm_sym_r_elbow],
                joints_after_root[arm_sym_l_shy]   - joints_after_root[arm_sym_r_shy],
                joints_after_root[arm_sym_l_shr]   + joints_after_root[arm_sym_r_shr],
            ]) * arm_sym_weight
            return np.concatenate(
                [
                    position_error.reshape(-1),
                    root_regularization,
                    pose_regularization,
                    temporal_regularization,
                    hip_ryaw_regularization,
                    arm_symmetry_residual,
                ]
            )

        result = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            max_nfev=args.max_nfev,
            ftol=1e-5,
            xtol=1e-5,
            gtol=1e-5,
        )
        qpos[frame, :3] = result.x[:3]
        qpos[frame, joint_qpos_indices] = result.x[3:]
        previous_joints = result.x[3:]
        if frame % 50 == 0 or frame == frame_count - 1:
            rms = float(np.sqrt(np.mean(residual(result.x)[: len(BODY_TARGETS) * 3] ** 2)))
            print(f"frame={frame:04d}/{frame_count} target_rms={rms:.4f} nfev={result.nfev}")

    qpos = smooth_tienkung_qpos(qpos, joint_qpos_indices, args.motion_smoothing_window)
    qpos[:, joint_qpos_indices] = np.clip(
        qpos[:, joint_qpos_indices], ik_joint_lower, ik_joint_upper
    )
    print(
        "Applied TienKung reference smoothing: "
        f"window={args.motion_smoothing_window}"
    )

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
    object_contact_mask = source["object_contact"][
        source_frame_indices, 0
    ].astype(bool)
    print(f"Post-release stabilization: {post_release_metadata}")

    body_pos = np.empty((frame_count, len(TIENKUNG_BODY_NAMES), 3), dtype=np.float32)
    body_quat = np.empty((frame_count, len(TIENKUNG_BODY_NAMES), 4), dtype=np.float32)
    for frame in range(frame_count):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(model, data)
        for body_index, body_name in enumerate(TIENKUNG_BODY_NAMES):
            body_id = target_body_id[body_name]
            body_pos[frame, body_index] = data.xpos[body_id]
            body_quat[frame, body_index] = data.xquat[body_id]

    # 补一层小的 floor offset：z-scaling 后仍可能残留 mm 级 penetration
    ANKLE_CLEARANCE = 0.035
    foot_indices = [TIENKUNG_BODY_NAMES.index(n) for n in ("ankle_roll_l_link", "ankle_roll_r_link")]
    min_foot_z = float(body_pos[:, foot_indices, 2].min())
    if min_foot_z < ANKLE_CLEARANCE:
        floor_offset = ANKLE_CLEARANCE - min_foot_z
        body_pos[:, :, 2] += floor_offset
        qpos[:, 2] += floor_offset
        # object 不 shift：box 留在地面上
        print(f"Residual floor offset (robot only): +{floor_offset:.4f} m  (min ankle z was {min_foot_z:.4f} m)")

    body_lin_vel = finite_difference(body_pos, fps=float(source_meta["fps"]))
    feet_contact, feet_contact_metadata = infer_feet_contact(
        body_pos,
        body_lin_vel,
        TIENKUNG_BODY_NAMES,
        ("ankle_roll_l_link", "ankle_roll_r_link"),
        args.feet_contact_enter_height_margin,
        args.feet_contact_exit_height_margin,
        args.feet_contact_enter_velocity,
        args.feet_contact_exit_velocity,
        args.max_double_air_frames,
    )
    print(
        "Inferred TienKung feet contact: "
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
        print("TienKung contact offsets (hand-local xyz):")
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

    fps = float(source_meta["fps"])
    source_contact_body_names = source_meta.get(
        "contact_body_names", LEGACY_G1_CONTACT_BODY_NAMES
    )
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
    body_contact = source["body_contact"][
        source_frame_indices, :
    ][
        :, source_contact_indices
    ].astype(np.float32)
    body_contact[:, :2] = feet_contact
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
        "object_points": source["object_points"].astype(np.float32),
    }
    meta = {
        "body_names": TIENKUNG_BODY_NAMES + [object_name],
        "joint_names": TIENKUNG_JOINT_NAMES,
        "contact_body_names": [
            "ankle_roll_l_link",
            "ankle_roll_r_link",
            "left_hand",
            "right_hand",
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
