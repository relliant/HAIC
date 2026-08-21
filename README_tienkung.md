# HAIC 多机器人适配与 TienKung 使用说明

本文记录 HAIC 从默认 G1 扩展到 TienKung 时涉及的代码、配置和 motion 数据变化，并给出 TienKung `move_mybox` 任务的完整使用流程。

当前支持状态：

| 机器人 | 资产格式 | 已接入任务 | 状态 |
| --- | --- | --- | --- |
| G1 | USD | `cfg/task/G1/haic/` 下的 box、cart、wheelchair、skateboard 等任务 | 仓库原生支持 |
| TienKung | URDF | `TienKung/haic/move_mybox` | 已完成回放和训练验证 |

TienKung 当前只适配了 `move_mybox`。G1 的 cart、wheelchair、skateboard 等任务不能只替换 `robot.name` 后直接用于 TienKung，它们还需要独立的任务 YAML、motion retarget、接触位置调整，以及 articulated object 的关节数据转换。

## 环境要求

基础环境与主 [README.md](README.md) 一致：

- Python 3.11
- Isaac Sim 5.1.0
- Isaac Lab v2.3.2
- 可用的 NVIDIA GPU 和驱动
- 已执行 `pip install -e .`

TienKung motion 转换脚本还使用 MuJoCo、NumPy 和 SciPy。以下命令均假设当前目录是 HAIC 仓库根目录。

## G1 与 TienKung 的主要差异

| 项目 | G1 | TienKung |
| --- | --- | --- |
| 资产入口 | `active_adaptation/assets/g1.py` | `active_adaptation/assets/tienkung.py` |
| 资产文件 | 仓库内 USD | WBC-SONIC 目录下的 URDF |
| 配置注册名 | `g1` | `tienkung` |
| Isaac 关节数 | 29 | 20 |
| 策略动作 | 默认不控制 wrist joints | 要求覆盖全部 20 个关节 |
| 腰部关节 | 3 DoF | 无腰部关节 |
| 手腕关节 | 每侧 3 DoF | 无手腕关节，手端为固定 tracking frame |
| 足端名称 | `left/right_ankle_roll_link` | `ankle_roll_l/r_link` |
| 手端名称 | `left/right_wrist_yaw_link` | `left_hand`、`right_hand` |
| 初始 root 高度 | 0.76 m | 0.89 m |
| 手端碰撞体 | 资产自带 | 运行时添加半径 0.05 m 的球形 collider |
| object motion | 原始数据 | 需要 retarget 为 TienKung body/joint 顺序 |

这些命名差异会影响 action、tracking keypoints、reward、termination、randomization、contact sensor 和 camera mesh 配置，因此集中覆盖在：

- `cfg/task/base/hdmi-tienkung-base.yaml`
- `cfg/task/TienKung/haic/move_mybox.yaml`

## 代码结构变化

### 机器人资产

`active_adaptation/assets/tienkung.py` 定义了：

- URDF 导入配置；
- 初始站立姿态；
- 20 个关节的刚度、阻尼、armature、力矩和速度限制；
- TienKung 的 root、关节和 body 配置。

机器人通过 `active_adaptation/assets/__init__.py` 注册：

```python
ROBOTS = {
    "g1": G1_CYLINDER_CFG,
    "tienkung": TIENKUNG_CFG,
}
```

默认 URDF 路径为：

```text
/mnt/data/Project/Teleoperation/WBC-SONIC/gear_sonic/data/assets/robot_description/urdf/tienkung/tienkung2_lite.urdf
```

如果资产移动到其他位置，通过环境变量覆盖，不需要修改源码：

```bash
export TIENKUNG_URDF=/absolute/path/to/tienkung2_lite.urdf
```

retarget 脚本默认使用同一资产目录中的 MuJoCo 模型：

```text
/mnt/data/Project/Teleoperation/WBC-SONIC/gear_sonic/data/assets/robot_description/mjcf/tienkung.xml
```

也可以通过转换命令的 `--mjcf` 参数覆盖。

### 通用环境

`active_adaptation/envs/locomotion.py` 已支持：

- 从机器人配置加载 USD 的 `usd_path` 或 URDF 的 `asset_path`；
- 为缺少碰撞几何的 end effector 动态添加 collider；
- 为不同机器人配置 contact sensor、camera mount 和 camera mesh；
- 复制机器人配置后再修改，避免多环境或多任务之间污染全局资产配置。

`active_adaptation/envs/mdp/action.py` 为多机器人动作空间增加了以下配置项：

- `strict: false`：允许继承的 G1 action regex 在 TienKung 上没有匹配项；
- `require_all_joints: true`：如果任一 TienKung 关节未进入动作空间，初始化时直接报错。
- `joint_target_clamp: true`：最终 PD target 裁剪到资产 soft joint limits；
- `joint_target_rate_limit`：按关节限制 PD target 的变化速度，单位为 `rad/s`；
- `reset_residual_blend_steps`：reset 后从 reference action 渐变到 teacher residual，避免首帧跳变。

TienKung 还将 ankle pitch/roll action scale 从原来的 `0.44` 分别降低到 `0.25/0.20`。target rate limit 为 hips/knees `10 rad/s`、ankle pitch `8 rad/s`、ankle roll `5 rad/s`、shoulder/elbow `6-8 rad/s`，reset residual 使用 25 policy steps（`0.5 s`）渐入。这些覆盖只位于 `hdmi-tienkung-base.yaml`，不改变 G1 行为。

### 外力接口

Isaac Lab v2.3.2 使用：

```python
asset.set_external_force_and_torque(...)
```

不要恢复旧的 `permanent_wrench_composer` 调用，否则随机外力开启后会出现：

```text
AttributeError: 'Articulation' object has no attribute 'permanent_wrench_composer'
```

## Motion 数据约定

每个 motion 目录至少包含：

```text
motion_directory/
├── meta.json
└── motion.npz
```

`meta.json` 的核心字段为：

```json
{
  "body_names": ["pelvis", "...", "mybox"],
  "joint_names": ["hip_roll_l_joint", "..."],
  "contact_body_names": [
    "ankle_roll_l_link",
    "ankle_roll_r_link",
    "left_hand",
    "right_hand"
  ],
  "fps": 50.0
}
```

`contact_body_names` 的顺序必须与 `motion.npz` 中 `body_contact` 的最后一维严格一致。老 G1 数据缺少该字段时，loader 仍使用原有的 8 列 G1 接触顺序，以保持兼容。

TienKung `move_mybox` 数据位于：

```text
data/motion/tienkung/mirobotA/box_1/
```

当前数据包含：

- 548 frames（其中放箱后的恢复动作放慢为原时长的 2 倍，末尾包含 50 frames 静态站立）；
- 20 个 TienKung joints；
- 24 个机器人 bodies 和 1 个 `mybox` body；
- 双足、双手 4 列 body contact；
- 针对 TienKung 手部 collider 处理后的 object trajectory、`object_contact`、`feet_contact` 和 `object_points`。

## 从 G1 转换 object motion

转换脚本使用 TienKung MuJoCo FK 和逐帧 least-squares IK。它跟踪 pelvis、膝、足、肩、肘和双手位置，并对 object 做以下专门处理：

- 从 `object_points` 的局部包围盒和 G1 有效接触点自动推断左右接触面；
- 把 TienKung 球形手端的中心目标放到箱体表面之外一段可配置的接触间距；该间距可以小于 collider 半径，以允许可控穿透；
- 根据最终手端姿态反算箱体表面接触点的 `contact_eef_pos_offset`，使箱体尺寸随机化只缩放箱体表面 anchor，不缩放手部接触间距；
- 在 object contact 区间平滑箱体位置和姿态，并在接触开始、结束附近渐变；
- 对 TienKung root、joint 和足部轨迹进行 21-frame Savitzky-Golay 平滑，再重新计算 body/joint linear/angular velocity；
- IK 只使用 TienKung hard range 中间的 90%，并额外保留 `0.05 rad` reference 余量，防止肩、膝 reference 长期贴住 Isaac soft limit；
- 根据每只脚的低位高度基线、竖直速度和进入/离开滞回阈值重新推断 `feet_contact`，并禁止双脚同时腾空的异常区间；
- object contact 结束后只对机器人恢复动作做时间拉伸和末端减速，箱体仍按原始速度落地；默认将恢复段从 88 frames 扩展到 176 frames，并追加 50 frames 静态站立，避免策略学习到快速起身及带速度结束的参考动作；
- 将最终表面 anchor 和手部中心 anchor 写入 `meta.json` 的 `object_retarget`，便于任务配置复用。

完整转换命令：

```bash
python scripts/retarget_g1_object_to_tienkung.py \
  --source data/motion/g1/mirobotA/box_1 \
  --output data/motion/tienkung/mirobotA/box_1 \
  --object-name mybox
```

默认参数与当前 TienKung 资产一致：手部 collider 半径为 `0.05 m`，球心到箱体表面的参考间距为 `0.03 m`，因此动作允许约 `0.02 m` 的 collider 穿透。object 平滑窗口为 11 frames，root/joint/foot 平滑窗口为 21 frames，接触渐变为 10 frames，IK joint limit factor 为 `0.9`，reference limit margin 为 `0.05 rad`。放箱后恢复时长倍率为 `2.0`，末尾静态站立为 50 frames（1 秒）。资产参数变化时显式覆盖：

```bash
python scripts/retarget_g1_object_to_tienkung.py \
  --source data/motion/g1/mirobotA/box_1 \
  --output data/motion/tienkung/mirobotA/box_1 \
  --object-name mybox \
  --hand-collider-radius 0.05 \
  --hand-contact-clearance 0.03 \
  --object-smoothing-window 11 \
  --contact-blend-frames 10 \
  --motion-smoothing-window 21 \
  --joint-limit-factor 0.9 \
  --joint-limit-margin 0.05 \
  --post-release-time-scale 2.0 \
  --post-release-hold-frames 50
```

`--post-release-time-scale` 的有效范围为 `[1, 2]`。该处理改变了第 321 帧之后的 reference 时间轴；已有 checkpoint 可以用于回归检查，但要让策略稳定学习放箱后的减速起身和站立段，需要重新训练 teacher，之后再按需 finetune student。

转换完成后，将 `meta.json` 中的 `surface_contact_anchors` 同步到任务 YAML 的 `contact_target_pos_offset`，并将 `contact_eef_offsets` 同步到 `contact_eef_pos_offset`。当前 `move_mybox` 已同步。`hand_center_contact_anchors` 是 IK 使用的球心目标，只用于诊断，不应直接写入任务 contact target。`hand_collider_radius`、`hand_contact_clearance` 和 `hand_collider_penetration` 分别记录物理半径、参考间距和预期穿透量；`feet_contact_inference` 记录足端高度/速度滞回阈值以及双脚腾空修正统计。若需要复现旧行为，可增加 `--copy-object-motion`，此时 object pose 和 wrist target 都直接沿用 G1 数据。

指定其他 MuJoCo 模型：

```bash
python scripts/retarget_g1_object_to_tienkung.py \
  --source data/motion/g1/mirobotA/box_1 \
  --output data/motion/tienkung/mirobotA/box_1 \
  --object-name mybox \
  --mjcf /absolute/path/to/tienkung.xml
```

快速验证脚本和模型是否可用，可以只转换少量帧到临时目录：

```bash
python scripts/retarget_g1_object_to_tienkung.py \
  --source data/motion/g1/mirobotA/box_1 \
  --output /tmp/tienkung-retarget-smoke \
  --object-name mybox \
  --max-frames 2 \
  --max-nfev 2
```

当前 retarget 以 body position IK 为主，body orientation 由 TienKung FK 计算。后续若需要进一步提高 imitation 质量，可以增加 orientation residual 和 IK 内部的显式关节角速度约束。

## 使用方式

### 1. 验证机器人资产

```bash
python scripts/smoke_tienkung.py --steps 200
```

成功时会输出类似：

```text
TIENKUNG_SMOKE_OK joints=20 bodies=24
```

### 2. 回放 TienKung object motion

有图形界面的回放：

```bash
python scripts/play.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  task.num_envs=1 \
  task.command.replay_motion=true
```

无窗口回放：

```bash
python scripts/play.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  task.num_envs=1 \
  headless=true \
  wandb.mode=disabled \
  +task.command.replay_motion=true
```

`scripts/play.py` 当前不会根据 `max_iters` 自动退出。无窗口 smoke test 应在确认运行正常后手动按 `Ctrl-C`，并检查没有遗留的 `play.py` 进程。

### 3. 小规模训练验证

先用 64 个环境完成一轮 PPO 更新：

```bash
python scripts/train.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  task.num_envs=64 \
  total_frames=2048 \
  save_interval=-1 \
  eval_render=false \
  wandb.mode=disabled
```

这里 `64 envs × 32 train_every = 2048 frames`，因此会执行一轮训练更新。训练结束后脚本还会执行完整 evaluation episode，耗时会明显长于 PPO 更新本身。

### 4. Teacher policy 正式训练

`ppo_haic_train` 的主 rollout policy 是使用 privileged observation 的 teacher。同时，默认配置 `enable_residual_distillation=true`，该阶段还会训练 adaptation modules，并通过 residual distillation 初步训练 student `actor_adapt`。因此 teacher checkpoint 已包含 student 相关权重，但此阶段的回放和评估仍然使用 teacher。

TienKung 的 student policy 额外接收两类与机器人运动学匹配的输入：`joint_vel_history`（历史关节速度，时间索引与 `joint_pos_history` 相同）和 `ref_joint_vel_future`（reference motion 的未来关节速度）。这两项用于弥补 TienKung reference 中非零、较快的腿部关节速度，而 G1 的原始 `box_1` 数据中关节速度基本为零。对应配置位于 `cfg/task/base/hdmi-tienkung-base.yaml`。

TienKung `move_mybox` 的足部奖励阈值也按当前 50 Hz retargeted reference 对齐：`feet_air_time.thres=0.3`，`feet_air_lift.low_thres=0.05`、`high_thres=0.10`。原来的 `0.6 s` 和 `0.2~0.4 m` 高于该 reference 的实际单脚腾空时间和 clearance，可能诱发大步幅、低抬脚的折中动作。由于新增 observation 会改变 actor 输入维度，需要从头重新训练 teacher，再进行 student finetune，不能直接复用旧 checkpoint。

Teacher 和 student 都使用 `reference action + residual` 的输出形式。student 不直接回归完整关节 action，而是围绕当前 `ref_joint_pos_` 学习 residual；这对 TienKung 尤其重要，因为 ankle action scale 较小，直接回归 full action 时 privileged-state 预测误差容易放大成大步幅、低抬脚和站立不稳。`student_residual=true` 是默认值。旧的、未包含该标记的 teacher checkpoint 在启动 finetune 时会自动用 teacher actor 初始化 student actor，并按新的 reference-residual 方式继续训练。

如果 teacher 正常而 student 出现“大步幅、低抬脚或站不稳”，不要直接把旧 teacher checkpoint 当作已经训练好的 student 使用。先用 teacher checkpoint 重新 finetune：

```bash
python scripts/train.py \
  algo=ppo_haic_finetune \
  task=TienKung/haic/move_mybox \
  task.num_envs=256 \
  checkpoint_path=/absolute/path/to/teacher/checkpoint_final.pt \
  exp_name=tienkung-box-student-residual-v1 \
  wandb.mode=disabled
```

然后使用 finetune 产生的新 checkpoint 评估 student。可以先检查动作输出，确认 residual 没有重新变成大幅 full-action 偏移：

```bash
python scripts/inspect_policy_actions.py \
  algo=ppo_haic_finetune \
  task=TienKung/haic/move_mybox \
  task.num_envs=1 \
  checkpoint_path=/absolute/path/to/student/checkpoint_final.pt \
  headless=true \
  wandb.mode=disabled \
  +diagnostic_steps=548
```

重点关注 `raw_residual_rms`、`target_speed_abs_max`、`joint_speed_abs_max_rad_s` 和 `root_pitch_abs_max_deg`。如果仍使用没有 `student_residual` 字段的旧 checkpoint，启动日志会出现迁移 warning；迁移只保证网络结构兼容，不等于 student 已经训练完成。

离线调试：

```bash
python scripts/train.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  task.num_envs=256 \
  wandb.mode=disabled
```

使用 Weights & Biases 记录实验：

```bash
python scripts/train.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  task.num_envs=256 \
  wandb.mode=online
```

通过 `exp_name` 设置 W&B run name 中的实验名称：

```bash
python scripts/train.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  exp_name=tienkung-box-v1 \
  wandb.mode=online
```

当前训练脚本会在 `exp_name` 前后附加 W&B run ID 和启动时间，因此最终名称类似 `aayrxpvr-tienkung-box-v1-2026-08-13-10-30`。

根据显存逐步增加 `task.num_envs`，不要直接沿用基础配置中的 4096 environments。

动作保护与旧 teacher checkpoint 兼容，可以直接 play 检查启动跳变是否消失。但 action scale、reference motion 和实际下发 target 都已改变，正式结果应重新训练 teacher，再基于新 teacher 训练 student，不应把旧 checkpoint 作为最终模型。

### 5. Student policy 微调

如果目标是获得不依赖 privileged state 的最终部署策略，还需要从 teacher checkpoint 启动 `ppo_haic_finetune`。首次 finetune 的 `checkpoint_path` 必须指向 teacher，而不是尚未生成的 student run。

从在线 W&B teacher run 启动：

```bash
python scripts/train.py \
  algo=ppo_haic_finetune \
  task=TienKung/haic/move_mybox \
  task.num_envs=256 \
  checkpoint_path=run:<teacher-wandb-run-path> \
  exp_name=tienkung-box-student-v1 \
  wandb.mode=online
```

如果 teacher 使用 `wandb.mode=disabled`，传入本地 checkpoint 的绝对路径：

```bash
python scripts/train.py \
  algo=ppo_haic_finetune \
  task=TienKung/haic/move_mybox \
  task.num_envs=256 \
  checkpoint_path=/absolute/path/to/checkpoint_final.pt \
  exp_name=tienkung-box-student-v1 \
  wandb.mode=disabled
```

完整训练关系为：

```text
ppo_haic_train
  teacher PPO + student 初步蒸馏
          |
          v
ppo_haic_finetune
  student 独立 rollout + PPO 微调
          |
          v
使用 ppo_haic_finetune 回放、评估和导出
```

### 6. 评估 checkpoint

评估 teacher：

```bash
python scripts/play.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  checkpoint_path=run:<teacher-wandb-run-path>
```

需要逐关节检查网络 raw residual、实际下发 residual、target/actual speed 和限位状态时使用：

```bash
python scripts/inspect_policy_actions.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  task.num_envs=1 \
  checkpoint_path=/absolute/path/to/checkpoint_final.pt \
  headless=true \
  +diagnostic_steps=548 \
  +diagnostic_output=/tmp/tienkung_policy_actions.npz
```

诊断统计会排除 episode reset 边界，避免把 simulator 状态重置误判成关节速度尖峰；同时记录 motion frame、object contact、实际/参考 root quaternion 和 root linear velocity，并单独汇总末尾静态站立段的 pitch 跟踪误差与速度。

评估最终 student：

```bash
python scripts/play.py \
  algo=ppo_haic_finetune \
  task=TienKung/haic/move_mybox \
  checkpoint_path=run:<student-wandb-run-path>
```

导出策略时增加：

```text
export_policy=true
```

## 新增其他机器人时需要修改什么

接入第三种机器人时，建议按下面的顺序完成。

1. 在 `active_adaptation/assets/` 新建机器人资产配置，填写初始状态、actuator、关节限制和资产路径。
2. 在 `active_adaptation/assets/__init__.py` 的 `ROBOTS` 中注册机器人。
3. 新建 `cfg/task/base/hdmi-<robot>-base.yaml`，覆盖关节/body regex、root、足端、手端、contact sensor 和 camera path。
4. 保证 action scaling 覆盖策略需要控制的全部关节；全关节控制时启用 `require_all_joints: true`。
5. 检查手或工具端是否有真实 collider。只有 visual 或空 tracking frame 无法产生 object contact force。
6. 为具体 object 新建 `cfg/task/<Robot>/haic/<task>.yaml`，校准 `contact_target_pos_offset` 和 `contact_eef_pos_offset`。
7. 将 motion retarget 到目标机器人的 joint/body 顺序，并在 metadata 中写入准确的 `contact_body_names`。
8. 依次执行资产 smoke test、单环境 replay、少量环境 PPO smoke test，最后再扩大并行环境数。

对于 cart、wheelchair 等 articulated object，还必须转换 object joint position/velocity，不能只复制刚体 object pose。

## 常见问题

### 找不到 TienKung URDF

确认默认路径存在，或者设置：

```bash
export TIENKUNG_URDF=/absolute/path/to/tienkung2_lite.urdf
```

### `body_contact` 索引或 shape 报错

检查 `meta.json` 的 `contact_body_names` 数量和顺序是否与 `motion.npz` 的 `body_contact.shape[-1]` 一致。不同机器人的 body 名称不能共用同一份 contact metadata。

### 手端靠近箱体但接触奖励始终为零

依次检查：

- 手端 body 是否有 collider；
- `contact_sensor_prim_path` 是否包含该 body；
- `contact_eef_body_name` 和 `contact_frc_eef_body_name` 是否使用目标机器人的真实 body 名称；
- motion 中 `object_contact` 和 `body_contact` 在接触帧是否为真；
- 接触 offset 是否与 object 尺寸和手端 frame 一致。

### `wandb.mode=disabled` 写入配置失败

训练脚本会在保存 `cfg.yaml` 前创建 `run.dir`。如果旧分支仍报 `FileNotFoundError: .../files/cfg.yaml`，同步 `scripts/train.py` 中的目录创建修复。

### Isaac 启动时提示 head/hand 没有质量或 visual

当前 TienKung URDF 中 `head`、`left_hand` 和 `right_hand` 主要作为固定 tracking frame。HAIC 会为双手补充 contact collider；这些 warning 本身不阻止已验证的 headless replay 和训练。若需要可靠的相机自遮挡或精确手部动力学，应在源 URDF 中补全 mesh、collision、mass 和 inertia。

### 单环境 play 创建 PhysicsScene 时显存不足

如果日志先出现 `PxgCudaDeviceMemoryAllocator failed to allocate memory`，随后才出现 `create_articulation_view` 的空指针，根因是 PhysX GPU pair buffer 分配失败，而不是机器人 articulation 或 motion 损坏。

框架会根据 `task.num_envs` 缩放 pair capacities：单环境 play 使用 Isaac Lab 默认下限，4096 环境训练保留原训练容量。仍需手工控制时，可以覆盖：

```bash
python scripts/play.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  task.num_envs=1 \
  task.command.replay_motion=true \
  task.sim.gpu_found_lost_pairs_capacity=2097152 \
  task.sim.gpu_found_lost_aggregate_pairs_capacity=33554432 \
  task.sim.gpu_total_aggregate_pairs_capacity=2097152
```

GUI renderer 本身仍需要额外显存。如果 GPU 上同时有大规模训练，容量缩放后仍然不足，应先停止训练，或者增加 `headless=true` 仅做数值回放。

## 当前验证记录

TienKung `move_mybox` 已完成以下验证：

- 20 joints、24 robot bodies 的 Isaac asset smoke test；
- 410-frame motion 的 finite、shape 和 quaternion norm 检查；
- 单环境 object motion replay；
- 双手 filtered contact force 与非零 `eef_contact_exp`；
- 64 environments、2048 frames 的单轮 PPO 训练；
- 训练后的 1000-step evaluation。
