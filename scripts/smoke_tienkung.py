import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Smoke-test the TienKung asset in Isaac Lab.")
parser.add_argument("--steps", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def main():
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.terrains import TerrainImporterCfg
    from isaaclab.utils import configclass

    from active_adaptation.assets import TIENKUNG_CFG

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
        )
        robot = TIENKUNG_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        left_hand_collision = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Robot/left_hand/haic_collision",
            spawn=sim_utils.SphereCfg(
                radius=0.05,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
        )
        right_hand_collision = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Robot/right_hand/haic_collision",
            spawn=sim_utils.SphereCfg(
                radius=0.05,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
        )
        contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/(ankle_roll_[lr]_link|left_hand|right_hand)",
            history_length=3,
            track_air_time=True,
        )

    print("TIENKUNG_SMOKE_STAGE creating_sim", flush=True)
    sim = SimulationContext(SimulationCfg(dt=0.005, device=args_cli.device))
    print("TIENKUNG_SMOKE_STAGE creating_scene", flush=True)
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.0))
    print("TIENKUNG_SMOKE_STAGE resetting_sim", flush=True)
    sim.reset()
    print("TIENKUNG_SMOKE_STAGE sim_ready", flush=True)

    robot = scene["robot"]
    print("TIENKUNG_SMOKE_STAGE validating_metadata", flush=True)
    expected_joints = 20
    if robot.num_joints != expected_joints:
        raise RuntimeError(
            f"Expected {expected_joints} TienKung joints, got {robot.num_joints}: "
            f"{robot.joint_names}"
        )

    required_bodies = {
        "pelvis",
        "left_hand",
        "right_hand",
        "ankle_roll_l_link",
        "ankle_roll_r_link",
    }
    missing_bodies = required_bodies.difference(robot.body_names)
    if missing_bodies:
        raise RuntimeError(f"Missing required TienKung bodies: {sorted(missing_bodies)}")

    print(
        f"TIENKUNG_SMOKE_METADATA joints={robot.num_joints} bodies={robot.num_bodies}",
        flush=True,
    )
    print(f"joint_names={robot.joint_names}", flush=True)
    print(f"contact_bodies={scene['contact_forces'].body_names}", flush=True)

    print("TIENKUNG_SMOKE_STAGE stepping", flush=True)
    for _ in range(args_cli.steps):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim.get_physics_dt())
    print("TIENKUNG_SMOKE_STAGE validating_state", flush=True)

    if args_cli.steps > 0 and not torch.isfinite(robot.data.root_state_w).all():
        raise RuntimeError("TienKung root state contains non-finite values")

    print(
        f"TIENKUNG_SMOKE_OK joints={robot.num_joints} bodies={robot.num_bodies}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"TIENKUNG_SMOKE_FAILED {type(error).__name__}: {error}", flush=True)
        raise
    finally:
        simulation_app.close()
