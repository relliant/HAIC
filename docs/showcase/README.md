# 从 G1 到天工与 RxP2 的搬箱适配

同一段 G1 搬箱动作移植到另一台机器人时，手要够到箱体，蹲下时双膝要留出间距，脚也要踩在正确的高度。本 fork 针对 20 自由度的天工和 27 自由度的 RxP2 重新求解机器人姿态、手部接触与箱体轨迹。下面的三段视频用 MuJoCo 回放仓库中的参考动作，文末给出 RxP2 策略的训练结果。

## 平地搬箱

| 天工 · 无腰部和腕部关节 | RxP2 · 三自由度腰部 |
| --- | --- |
| [![天工屈膝、双手抬箱并放下](media/tienkung-box.gif)](media/tienkung-box.mp4) | [![RxP2 俯身取箱，向前搬运并放下](media/rxp2-box.gif)](media/rxp2-box.mp4) |
| [完整视频 · 11 秒](media/tienkung-box.mp4) · [参考动作](../../data/motion/tienkung/mirobotA/box_1) | [完整视频 · 11 秒](media/rxp2-box.mp4) · [参考动作](../../data/motion/rx_p2/mirobotA/box_1) |

两段回放都来自 G1 的同一段搬箱动作。天工用固定手部坐标系确定箱体两侧的接触点。RxP2 用腕部坐标系定位手掌，按自身的臂展调整箱体位置。两套配置还分别定义了关节控制范围、足端和手部碰撞体。[天工适配说明](../../README_tienkung.md) · [RxP2 适配说明](../../README_rx_p2.md)

### 天工下蹲时的膝间距

![同一时刻的正面回放。左侧为修正前，双膝在下蹲时向内收。右侧为修正后，双膝保持分开。](media/tienkung-knee-comparison.gif)

左图与右图同步回放取箱阶段。天工和 G1 的髋关节旋转顺序不同，早期的逆运动学解在下蹲时把双膝往内带。对髋侧摆和旋转增加正则约束后，整段动作中两个膝关节中心的最小横向距离从 **6.3 cm 增至 24.8 cm**。这两个数值可以从修正前后的刚体位置直接复算。[修正前的动作](../../data/motion/tienkung/mirobotA/box_1.pre_bc_fix) · [修正后的动作](../../data/motion/tienkung/mirobotA/box_1) · [重定向实现](../../scripts/retarget_g1_object_to_tienkung.py)

## RxP2 斜坡搬箱

[![RxP2 在平地抬箱，沿坡面走上平台，再将箱体放下](media/rxp2-slope.gif)](media/rxp2-slope.mp4)

斜坡任务还要处理地面高度的变化。重定向时保留坡面几何，根据 RxP2 的尺寸缩放箱体，并根据箱体下方的地形高度计算抬升量。完整回放包含坡顶放箱与松手后的恢复动作。[完整视频 · 15.5 秒](media/rxp2-slope.mp4) · [参考动作](../../data/motion/rx_p2/mirobotA/box_slope) · [斜坡重定向实现](../../scripts/retarget_g1_object_to_rx_p2_slope.py)

**策略训练结果。** 在同一斜坡任务上，从头训练的 v4 教师策略记录到的成功率为 **0%**。v6 沿用 v4 的奖励配置，从已学会平地搬箱的教师策略权重开始训练，在 **10 亿个仿真帧**后，训练日志中的 `train/stats/success` 达到 **60%**。该指标来自训练过程，以上视频展示的是供策略跟踪的参考动作。[训练日志](../../TRAINING_LOG.md#rx_p2-box_slope-系列) · [斜坡任务配置](../../cfg/task/RxP2/haic/box_slope.yaml)

[返回项目首页](../../README.md)
