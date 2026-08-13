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

`active_adaptation/envs/mdp/action.py` 增加了两个配置项：

- `strict: false`：允许继承的 G1 action regex 在 TienKung 上没有匹配项；
- `require_all_joints: true`：如果任一 TienKung 关节未进入动作空间，初始化时直接报错。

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

- 410 frames；
- 20 个 TienKung joints；
- 24 个机器人 bodies 和 1 个 `mybox` body；
- 双足、双手 4 列 body contact；
- 原始 object trajectory、`object_contact`、`feet_contact` 和 `object_points`。

## 从 G1 转换 object motion

转换脚本使用 TienKung MuJoCo FK 和逐帧 least-squares IK。它跟踪 pelvis、膝、足、肩、肘和双手位置，并在 object contact 阶段提高双手目标权重。

完整转换命令：

```bash
python scripts/retarget_g1_object_to_tienkung.py \
  --source data/motion/g1/mirobotA/box_1 \
  --output data/motion/tienkung/mirobotA/box_1 \
  --object-name mybox
```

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

当前 retarget 以 body position IK 为主，body orientation 由 TienKung FK 计算。它足以用于训练流程验证，但高质量 imitation 训练还可以继续增加 orientation residual、轨迹平滑和关节速度约束。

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
  +task.command.replay_motion=true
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

### 4. 正式训练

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

根据显存逐步增加 `task.num_envs`，不要直接沿用基础配置中的 4096 environments。

### 5. 评估 checkpoint

```bash
python scripts/play.py \
  algo=ppo_haic_train \
  task=TienKung/haic/move_mybox \
  checkpoint_path=run:<wandb-run-path>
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

## 当前验证记录

TienKung `move_mybox` 已完成以下验证：

- 20 joints、24 robot bodies 的 Isaac asset smoke test；
- 410-frame motion 的 finite、shape 和 quaternion norm 检查；
- 单环境 object motion replay；
- 双手 filtered contact force 与非零 `eef_contact_exp`；
- 64 environments、2048 frames 的单轮 PPO 训练；
- 训练后的 1000-step evaluation。

