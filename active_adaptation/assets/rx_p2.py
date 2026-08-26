import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg


RX_P2_URDF = os.environ.get(
    "RX_P2_URDF",
    "/home/sia_luo/Project/mondo-ai/md_assets/rx_p2_27dof_0721/rx_p2_27dof_0721.urdf",
)

# Actuator gains derived from URDF effort/velocity limits, scaled from TienKung's
# validated setup by the effort ratio (rx_p2 total mass: 19.475 kg).
RX_P2_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=False,
        asset_path=RX_P2_URDF,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0,
                damping=0.0,
            )
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # base_link z=0.524 at qpos=0 (straight legs); spawn higher to allow settling.
        pos=(0.0, 0.0, 0.65),
        joint_pos={
            "r_hip_pitch_joint": -0.3,
            "r_knee_joint": 0.6,
            "r_ankle_pitch_joint": -0.3,
            "l_hip_pitch_joint": -0.3,
            "l_knee_joint": 0.6,
            "l_ankle_pitch_joint": -0.3,
            "r_shoulder_roll_joint": -0.1,
            "l_shoulder_roll_joint": 0.1,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                "[rl]_hip_pitch_joint",
                "[rl]_hip_roll_joint",
                "[rl]_knee_joint",
            ],
            effort_limit_sim={
                "[rl]_hip_pitch_joint": 40.6,
                "[rl]_hip_roll_joint": 40.6,
                "[rl]_knee_joint": 40.6,
            },
            velocity_limit_sim={
                "[rl]_hip_pitch_joint": 10.0,
                "[rl]_hip_roll_joint": 10.0,
                "[rl]_knee_joint": 10.0,
            },
            stiffness={
                "[rl]_hip_pitch_joint": 100.0,
                "[rl]_hip_roll_joint": 100.0,
                "[rl]_knee_joint": 100.0,
            },
            damping={
                "[rl]_hip_pitch_joint": 2.0,
                "[rl]_hip_roll_joint": 2.0,
                "[rl]_knee_joint": 2.0,
            },
            armature={
                "[rl]_hip_pitch_joint": 0.003,
                "[rl]_hip_roll_joint": 0.003,
                "[rl]_knee_joint": 0.003,
            },
        ),
        "hip_yaw": ImplicitActuatorCfg(
            joint_names_expr=["[rl]_hip_yaw_joint"],
            effort_limit_sim=18.4,
            velocity_limit_sim=13.7,
            stiffness=50.0,
            damping=1.0,
            armature=0.002,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=["[rl]_ankle_pitch_joint", "[rl]_ankle_roll_joint"],
            effort_limit_sim=36.8,
            velocity_limit_sim=13.7,
            stiffness={
                "[rl]_ankle_pitch_joint": 20.0,
                "[rl]_ankle_roll_joint": 20.0,
            },
            damping={
                "[rl]_ankle_pitch_joint": 1.5,
                "[rl]_ankle_roll_joint": 1.5,
            },
            armature={
                "[rl]_ankle_pitch_joint": 0.002,
                "[rl]_ankle_roll_joint": 0.002,
            },
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            effort_limit_sim=36.8,
            velocity_limit_sim=13.7,
            stiffness=100.0,   # was 40; matches hardware official (see config.yaml)
            damping=2.5,       # was 1.5
            armature=0.003,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint"],
            effort_limit_sim=40.6,
            velocity_limit_sim=10.0,
            stiffness=100.0,   # was 50; matches hardware official
            damping=3.0,       # was 2.0
            armature=0.003,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                "[rl]_shoulder_pitch_joint",
                "[rl]_shoulder_roll_joint",
                "[rl]_shoulder_yaw_joint",
                "[rl]_elbow_joint",
            ],
            effort_limit_sim={
                "[rl]_shoulder_pitch_joint": 40.6,
                "[rl]_shoulder_roll_joint": 18.4,
                "[rl]_shoulder_yaw_joint": 18.4,
                "[rl]_elbow_joint": 18.4,
            },
            velocity_limit_sim={
                "[rl]_shoulder_pitch_joint": 10.0,
                "[rl]_shoulder_roll_joint": 13.7,
                "[rl]_shoulder_yaw_joint": 13.7,
                "[rl]_elbow_joint": 13.7,
            },
            # Hardware official recommendation (from md_assets/.../config.yaml):
            # stiffness=100.0, damping=1.0. Values below are within the safe
            # hardware envelope and picked to give enough authority for
            # bimanual box lifting (shoulder_roll grips, elbow lifts).
            stiffness={
                "[rl]_shoulder_pitch_joint": 100.0,
                "[rl]_shoulder_roll_joint":  100.0,
                "[rl]_shoulder_yaw_joint":    60.0,
                "[rl]_elbow_joint":           80.0,
            },
            damping={
                "[rl]_shoulder_pitch_joint": 3.0,
                "[rl]_shoulder_roll_joint":  3.0,
                "[rl]_shoulder_yaw_joint":   2.0,
                "[rl]_elbow_joint":          2.5,
            },
            armature={
                "[rl]_shoulder_pitch_joint": 0.002,
                "[rl]_shoulder_roll_joint": 0.002,
                "[rl]_shoulder_yaw_joint": 0.002,
                "[rl]_elbow_joint": 0.002,
            },
        ),
        "wrists": ImplicitActuatorCfg(
            joint_names_expr=["[rl]_wrist_roll_joint", "[rl]_wrist_pitch_joint"],
            effort_limit_sim=18.4,
            velocity_limit_sim=13.7,
            stiffness={
                # Was 8: too soft — hand slipped when grasping box. Now 50 within
                # hardware envelope; won't dominate arm chain dynamics.
                "[rl]_wrist_roll_joint": 50.0,
                "[rl]_wrist_pitch_joint": 50.0,
            },
            damping={
                "[rl]_wrist_roll_joint": 1.5,
                "[rl]_wrist_pitch_joint": 1.5,
            },
            armature={
                "[rl]_wrist_roll_joint": 0.002,
                "[rl]_wrist_pitch_joint": 0.002,
            },
        ),
    },
)
