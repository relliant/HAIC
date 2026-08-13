"""Retarget a HAIC G1 object motion to TienKung with MuJoCo kinematics."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares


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
    args = parser.parse_args()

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
    source_target_indices = np.array([source_body_index[source_name] for source_name, _, _ in BODY_TARGETS])
    target_ids = np.array([target_body_id[target_name] for _, target_name, _ in BODY_TARGETS])
    base_weights = np.array([weight for _, _, weight in BODY_TARGETS], dtype=np.float64)

    previous_joints = np.clip(qpos[0, joint_qpos_indices], joint_lower, joint_upper)
    pelvis_source_index = source_body_index["pelvis"]
    for frame in range(frame_count):
        root_target = source["body_pos_w"][frame, pelvis_source_index].astype(np.float64)
        position_targets = source["body_pos_w"][frame, source_target_indices].astype(np.float64)
        weights = base_weights.copy()
        if "object_contact" in source and bool(source["object_contact"][frame, 0]):
            weights[-2:] = 8.0

        initial_joints = np.clip(qpos[frame, joint_qpos_indices], joint_lower, joint_upper)
        if frame > 0:
            initial_joints = 0.8 * previous_joints + 0.2 * initial_joints
        initial = np.concatenate([qpos[frame, :3], initial_joints])
        lower = np.concatenate([root_target - 0.5, joint_lower])
        upper = np.concatenate([root_target + 0.5, joint_upper])

        def residual(parameters):
            data.qpos[:] = qpos[frame]
            data.qpos[:3] = parameters[:3]
            data.qpos[joint_qpos_indices] = parameters[3:]
            mujoco.mj_forward(model, data)
            position_error = (data.xpos[target_ids] - position_targets) * weights[:, None]
            root_regularization = (parameters[:3] - root_target) * 1.5
            pose_regularization = (parameters[3:] - initial_joints) * 0.05
            temporal_regularization = (parameters[3:] - previous_joints) * (0.1 if frame else 0.0)
            return np.concatenate(
                [
                    position_error.reshape(-1),
                    root_regularization,
                    pose_regularization,
                    temporal_regularization,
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

    body_pos = np.empty((frame_count, len(TIENKUNG_BODY_NAMES), 3), dtype=np.float32)
    body_quat = np.empty((frame_count, len(TIENKUNG_BODY_NAMES), 4), dtype=np.float32)
    for frame in range(frame_count):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(model, data)
        for body_index, body_name in enumerate(TIENKUNG_BODY_NAMES):
            body_id = target_body_id[body_name]
            body_pos[frame, body_index] = data.xpos[body_id]
            body_quat[frame, body_index] = data.xquat[body_id]

    object_name = args.object_name
    object_source_index = source_body_index[object_name]
    body_pos = np.concatenate(
        [body_pos, source["body_pos_w"][:frame_count, object_source_index : object_source_index + 1]], axis=1
    )
    body_quat = np.concatenate(
        [body_quat, source["body_quat_w"][:frame_count, object_source_index : object_source_index + 1]], axis=1
    )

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
        :frame_count, source_contact_indices
    ].astype(np.float32)
    output = {
        "body_pos_w": body_pos.astype(np.float32),
        "body_lin_vel_w": finite_difference(body_pos, fps),
        "body_quat_w": body_quat.astype(np.float32),
        "body_ang_vel_w": quaternion_angular_velocity(body_quat, fps),
        "joint_pos": qpos[:, joint_qpos_indices].astype(np.float32),
        "joint_vel": finite_difference(qpos[:, joint_qpos_indices], fps),
        "object_contact": source["object_contact"][:frame_count].astype(np.float32),
        "body_contact": body_contact,
        "feet_contact": source["feet_contact"][:frame_count].astype(np.float32),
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
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "motion.npz", **output)
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {frame_count} frames to {args.output}")


if __name__ == "__main__":
    main()
