"""Open Duck Mini V2 physics-first prone stand-up task for mjlab (MuJoCo Warp)."""

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Optional

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.openduck_constants import OPENDUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.openduck_symmetry import OPENDUCK_SYMMETRY_CFG
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

# Measured heights on open_duck_mini_v2_standup.xml under gravity:
#   standing: base_z=0.161m, head_site_z=0.397m
#   prone:    base_z=0.053m, head_site_z=0.107m
#   supine:   base_z=0.154m, head_site_z=0.153m  <-- base_z is only 7mm below stand!
# Therefore head_site_z (24.4cm gap vs supine) + upright gate completely seals supine reward hacking.
STAND_Z = 0.161
HEAD_STAND_Z = 0.395
PRONE_Z = 0.053
EPISODE_LENGTH_S = 6.0
NUM_STEPS_PER_ENV = 24

# Joint indices in the 14-actuator articulation:
#   0-4: left leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
#   5-8: neck/head (neck_pitch, head_pitch, head_yaw, head_roll)
#   9-13: right leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
_NECK_JOINTS = [5, 6, 7, 8]

# Tuck offsets matching Open Duck Mini V2 joint signs
_TUCK_INDICES = [2, 3, 4, 11, 12, 13]
_TUCK_OFFSETS = [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]

# Exact XML joint limits (rad) with 0.02 rad inner margin for safe clamping at reset
_JOINT_LO = [
    -0.50, -0.41, -1.20, -1.55, -1.55,
    -0.33, -0.76, -2.75, -0.50,
    -0.50, -0.41, -0.50, -1.55, -1.55,
]
_JOINT_HI = [
    +0.50, +0.41, +0.50, +1.55, +1.55,
    +1.11, +0.76, +2.75, +0.50,
    +0.50, +0.41, +1.20, +1.55, +1.55,
]


def _smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    t = torch.clamp((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ref_pose_from_u(u: torch.Tensor, default_q: torch.Tensor) -> torch.Tensor:
    """State-driven 3-stage reference pose q_ref(u) from CEM-verified physical standup.
    u = 1 - 2*(qx^2 + qy^2) in [-1, 1].
    Keyframe A (u <= 0.35): CEM Seg 2 tuck-and-load (feet under CoM, beak brace -0.35).
    Keyframe B (u = 0.72): CEM Seg 3 push-through crouch.
    Keyframe C (u >= 0.92): HOME standing pose.
    """
    q_a = default_q.clone()
    q_a[:, 1] = -0.18
    q_a[:, 10] = +0.18
    q_a[:, 2] = +0.45
    q_a[:, 11] = -0.45
    q_a[:, 3] = +1.42
    q_a[:, 12] = +1.42
    q_a[:, 4] = -0.85
    q_a[:, 13] = -0.85
    q_a[:, 5] = -0.28
    q_a[:, 6] = -0.30

    q_b = default_q.clone()
    q_b[:, 1] = 0.0
    q_b[:, 10] = 0.0
    q_b[:, 2] = +0.20
    q_b[:, 11] = -0.20
    q_b[:, 3] = +1.40
    q_b[:, 12] = +1.40
    q_b[:, 4] = -1.10
    q_b[:, 13] = -1.10
    q_b[:, 5] = +0.05
    q_b[:, 6] = 0.0

    q_c = default_q

    w_ab = torch.clamp((u - 0.35) / (0.72 - 0.35), 0.0, 1.0).unsqueeze(-1)
    w_bc = torch.clamp((u - 0.72) / (0.92 - 0.72), 0.0, 1.0).unsqueeze(-1)
    q_ab = (1.0 - w_ab) * q_a + w_ab * q_b
    return torch.where(u.unsqueeze(-1) < 0.72, q_ab, (1.0 - w_bc) * q_b + w_bc * q_c)


def standup_keyframe_guide(
    env: ManagerBasedRlEnv,
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """State-driven 3-stage keyframe guidance q_ref(u), gated at u > 0.00 (active in prone tuck, 0 in supine)."""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    u = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    u_gate = _smoothstep(u, 0.00, 0.20)
    q_ref = _ref_pose_from_u(u, asset.data.default_joint_pos)
    err_sq = torch.mean(torch.square(asset.data.joint_pos - q_ref), dim=-1)
    return u_gate * torch.exp(-err_sq / (std * std))


def trunk_height_gaussian(
    env: ManagerBasedRlEnv,
    std: float = 0.06,
    target_height: float = STAND_Z,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated Gaussian reward on trunk z (gated u > 0.45 so kneeling plank gets 0)."""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    u = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    u_gate = _smoothstep(u, 0.45, 0.70)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    return u_gate * torch.exp(-(((z - target_height) / std) ** 2))


def head_height_l1_clamped(
    env: ManagerBasedRlEnv,
    target_height: float = HEAD_STAND_Z,
    max_err: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Clamped L1 penalty on head site height (0.397m stand vs 0.153m supine -> no supine loophole)."""
    asset = env.scene[asset_cfg.name]
    hz = torch.nan_to_num(
        asset.data.site_pos_w[:, asset_cfg.site_ids, 2].squeeze(-1)
        - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    return -torch.clamp(torch.abs(hz - target_height), max=max_err)


def head_height_gaussian(
    env: ManagerBasedRlEnv,
    std: float = 0.08,
    target_height: float = HEAD_STAND_Z,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright-gated Gaussian reward on head site height."""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    u = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    u_gate = _smoothstep(u, 0.25, 0.55)
    hz = torch.nan_to_num(
        asset.data.site_pos_w[:, asset_cfg.site_ids, 2].squeeze(-1)
        - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    return u_gate * torch.exp(-(((hz - target_height) / std) ** 2))


def pose_stand_legs_gated(
    env: ManagerBasedRlEnv,
    std: float = 0.5,
    u_low: float = 0.65,
    u_high: float = 0.90,
    z_low: float = 0.115,
    z_high: float = 0.155,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Pull legs to HOME only once torso is already rising upright (prevents prone local-minima)."""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    u = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    gate = _smoothstep(u, u_low, u_high) * _smoothstep(z, z_low, z_high)
    q = asset.data.joint_pos[:, _LEG_JOINTS]
    q_def = asset.data.default_joint_pos[:, _LEG_JOINTS]
    err_sq = torch.mean(torch.square(q - q_def), dim=-1)
    return gate * torch.exp(-err_sq / (std * std))


def pose_stand_l1_gated(
    env: ManagerBasedRlEnv,
    u_low: float = 0.65,
    u_high: float = 0.90,
    z_low: float = 0.115,
    z_high: float = 0.155,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 leg-to-HOME penalty gated by uprightness and height."""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    u = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    gate = _smoothstep(u, u_low, u_high) * _smoothstep(z, z_low, z_high)
    q = asset.data.joint_pos[:, _LEG_JOINTS]
    q_def = asset.data.default_joint_pos[:, _LEG_JOINTS]
    return gate * (-torch.mean(torch.abs(q - q_def), dim=-1))


def height_l1_clamped(
    env: ManagerBasedRlEnv,
    target_height: float = STAND_Z,
    max_err: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Clamped L1 height penalty so rare air-bounces do not blow up Value Loss."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    return -torch.clamp(torch.abs(z - target_height), max=max_err)


def hip_roll_splay_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize hip_roll splay strongly once upright/standing, moderately during prone tuck."""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    u = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    gate = 0.25 + 0.75 * _smoothstep(u, 0.50, 0.80)
    return gate * torch.mean(torch.square(asset.data.joint_pos[:, [1, 10]]), dim=-1)


def servo_slew_excess_penalty(
    env: ManagerBasedRlEnv,
    max_delta: float = 0.095,
) -> torch.Tensor:
    """Penalize per-tick action jumps exceeding real STS3215 5.24 rad/s (0.1048 rad/tick)."""
    delta = torch.abs(env.action_manager.action - env.action_manager.prev_action)
    return torch.sum(torch.square(torch.relu(delta - max_delta)), dim=1)


def joint_vel_excess_penalty(
    env: ManagerBasedRlEnv,
    max_vel: float = 4.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint speeds approaching STS3215 5.24 rad/s no-load ceiling."""
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(torch.relu(torch.abs(asset.data.joint_vel) - max_vel)), dim=1)


def joint_torques_l2_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L2 torque regularization to keep standing current & impact low."""
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.actuator_force), dim=1)


def action_target_bounds_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize raw policy targets exceeding real mechanical joint limits (eliminates windup)."""
    asset = env.scene[asset_cfg.name]
    raw_tgt = asset.data.default_joint_pos + env.action_manager.action
    lo = torch.tensor(_JOINT_LO, device=raw_tgt.device, dtype=raw_tgt.dtype).unsqueeze(0)
    hi = torch.tensor(_JOINT_HI, device=raw_tgt.device, dtype=raw_tgt.dtype).unsqueeze(0)
    over = torch.relu(raw_tgt - hi) + torch.relu(lo - raw_tgt)
    return torch.sum(torch.square(over), dim=1)


def servo_power_excess_penalty(
    env: ManagerBasedRlEnv,
    max_power: float = 4.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize single-joint mechanical power exceeding real 7.4V STS3215 ~4.2 W ceiling."""
    asset = env.scene[asset_cfg.name]
    mech_power = torch.abs(asset.data.actuator_force * asset.data.joint_vel)
    return torch.sum(torch.square(torch.relu(mech_power - max_power)), dim=1)


def bus_current_excess_penalty(
    env: ManagerBasedRlEnv,
    max_bus_current: float = 14.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize estimated 14-servo total battery bus current exceeding safe 2S LiPo/BMS budget."""
    asset = env.scene[asset_cfg.name]
    abs_tau = torch.abs(asset.data.actuator_force)
    # STS3215 7.4V: ~0.06A idle + 2.64A * (|tau| / 3.23Nm)
    bus_i = torch.sum(0.06 + 2.64 * (abs_tau / 3.23), dim=1)
    return torch.square(torch.relu(bus_i - max_bus_current))


@dataclass(kw_only=True)
class HardwareJointPositionActionCfg(JointPositionActionCfg):
    """JointPositionAction with 0/20/40ms bus latency, hard joint-range clamp, and slew cap."""

    max_slew_rad_per_step: float = 0.075
    enable_delay: bool = True

    def build(self, env: ManagerBasedRlEnv) -> "HardwareJointPositionAction":
        return HardwareJointPositionAction(self, env)


class HardwareJointPositionAction(JointPositionAction):
    """Enforces 0/1/2-tick communication delay, zero-windup limit clamp, and hardware slew rate."""

    cfg: HardwareJointPositionActionCfg

    def __init__(self, cfg: HardwareJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._hist_1 = torch.zeros_like(self._raw_actions)
        self._hist_2 = torch.zeros_like(self._raw_actions)
        self._prev_targets = self._offset.clone()
        self._delay_ticks = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._jnt_lo = torch.tensor(_JOINT_LO, device=self.device, dtype=self._raw_actions.dtype).unsqueeze(0)
        self._jnt_hi = torch.tensor(_JOINT_HI, device=self.device, dtype=self._raw_actions.dtype).unsqueeze(0)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._hist_1[env_ids] = 0.0
        self._hist_2[env_ids] = 0.0
        self._step_count[env_ids] = 0
        if self.cfg.enable_delay:
            n = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
            r = torch.rand(n, device=self.device)
            # 25% 0ms (0 tick), 55% 20ms (1 tick), 20% 40ms (2 ticks)
            self._delay_ticks[env_ids] = torch.where(
                r < 0.25,
                torch.zeros(n, dtype=torch.long, device=self.device),
                torch.where(
                    r < 0.80,
                    torch.ones(n, dtype=torch.long, device=self.device),
                    torch.full((n,), 2, dtype=torch.long, device=self.device),
                ),
            )
        else:
            self._delay_ticks[env_ids] = 0

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self.cfg.enable_delay:
            eff_d = torch.minimum(self._delay_ticks, self._step_count).unsqueeze(-1)
            delayed = torch.where(
                eff_d == 0,
                self._raw_actions,
                torch.where(eff_d == 1, self._hist_1, self._hist_2),
            )
            self._hist_2[:] = self._hist_1
            self._hist_1[:] = self._raw_actions
        else:
            delayed = self._raw_actions

        # Hard clamp raw target to physical joint limits BEFORE slew rate (eliminates windup!)
        raw_tgt = torch.clamp(delayed * self._scale + self._offset, self._jnt_lo, self._jnt_hi)
        just_reset = self._step_count == 0
        if just_reset.any():
            cur_q = torch.clamp(
                self._entity.data.joint_pos[:, self._target_ids], self._jnt_lo, self._jnt_hi
            )
            self._prev_targets = torch.where(just_reset.unsqueeze(-1), cur_q, self._prev_targets)
        self._step_count += 1

        max_d = self.cfg.max_slew_rad_per_step
        clamped_tgt = torch.clamp(raw_tgt, self._prev_targets - max_d, self._prev_targets + max_d)
        clamped_tgt = torch.clamp(clamped_tgt, self._jnt_lo, self._jnt_hi)
        self._prev_targets[:] = clamped_tgt
        self._processed_actions[:] = clamped_tgt


def com_over_feet_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Tight upright-gated CoM-over-feet reward (zero above 15cm, kills kneeling plank)."""
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    u = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    u_gate = _smoothstep(u, -0.05, 0.15)
    root_xy = asset.data.root_link_pos_w[:, :2]
    foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]
    mid_foot_xy = foot_pos.mean(dim=1)
    dist_mid = torch.norm(root_xy - mid_foot_xy, dim=-1)
    dist_max = torch.norm(root_xy.unsqueeze(1) - foot_pos, dim=-1).max(dim=-1).values
    dist_xy = 0.5 * dist_mid + 0.5 * dist_max
    base_rew = 0.5 * (1.0 - torch.clamp(dist_xy / 0.15, 0.0, 1.0)) + 0.5 * torch.exp(
        -((dist_xy / 0.07) ** 2)
    )
    return u_gate * base_rew


def pose_neck_gated(
    env: ManagerBasedRlEnv,
    std: float = 0.4,
    height_low: float = 0.115,
    height_high: float = 0.155,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Only pull neck/head back to HOME once torso is nearly upright & raised.
    During ground push-off (z < height_low), neck is 100% free to brace on floor."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    q = asset.data.joint_pos[:, _NECK_JOINTS]
    q_def = asset.data.default_joint_pos[:, _NECK_JOINTS]
    err_sq = torch.mean(torch.square(q - q_def), dim=-1)
    return gate * torch.exp(-err_sq / (std * std))


def set_openduck_standup_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    standing_prob: float = 0.30,
    mid_prone_prob: float = 0.45,
    full_prone_prob: float = 0.25,
    mid_tilt_range_deg: tuple[float, float] = (20.0, 75.0),
    full_tilt_range_deg: tuple[float, float] = (85.0, 115.0),
    tuck_range: tuple[float, float] = (0.3, 1.0),
):
    """Reverse-angle RSI curriculum reset on floor with legal joint clamping.
    All prone tilts rotate around body +Y (true forward pitch, NOT roll!)."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = len(env_ids)
    dev = env.device
    asset = env.scene[asset_cfg.name]

    total = standing_prob + mid_prone_prob + full_prone_prob
    p0 = standing_prob / total
    p1 = (standing_prob + mid_prone_prob) / total

    u_cat = torch.rand(n, device=dev)
    is_stand = u_cat < p0
    is_mid = (u_cat >= p0) & (u_cat < p1)

    # Random world yaw
    yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    q_yaw = torch.stack([cy, torch.zeros(n, device=dev), torch.zeros(n, device=dev), sy], dim=-1)

    # Forward pitch around body +Y
    tilt_stand = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.radians(8.0)
    tilt_mid = torch.deg2rad(
        torch.rand(n, device=dev) * (mid_tilt_range_deg[1] - mid_tilt_range_deg[0]) + mid_tilt_range_deg[0]
    )
    tilt_full = torch.deg2rad(
        torch.rand(n, device=dev) * (full_tilt_range_deg[1] - full_tilt_range_deg[0]) + full_tilt_range_deg[0]
    )
    tilt = torch.where(is_stand, tilt_stand, torch.where(is_mid, tilt_mid, tilt_full))
    cp, sp = torch.cos(0.5 * tilt), torch.sin(0.5 * tilt)
    q_pitch = torch.stack([cp, torch.zeros(n, device=dev), sp, torch.zeros(n, device=dev)], dim=-1)

    # Quaternion multiply q_yaw * q_pitch * q_roll (train +-25 deg crooked falls)
    w1, x1, y1, z1 = q_yaw.unbind(-1)
    w2, x2, y2, z2 = q_pitch.unbind(-1)
    q_yp = torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )
    roll = torch.where(
        is_stand,
        torch.zeros(n, device=dev),
        (torch.rand(n, device=dev) * 2.0 - 1.0) * math.radians(25.0),
    )
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    w1, x1, y1, z1 = q_yp.unbind(-1)
    quat = torch.stack(
        [
            w1 * cr - x1 * sr,
            w1 * sr + x1 * cr,
            y1 * cr + z1 * sr,
            z1 * cr - y1 * sr,
        ],
        dim=-1,
    )

    # Floor-resting heights (no 20cm free-fall drop!)
    # mid_prone: z scales linearly with cos(tilt) from 0.075 (75 deg) to 0.155 (20 deg)
    cos_mid = torch.cos(tilt_mid)
    cos_lo = math.cos(math.radians(75.0))
    cos_hi = math.cos(math.radians(20.0))
    frac_mid = torch.clamp((cos_mid - cos_lo) / max(cos_hi - cos_lo, 1e-6), 0.0, 1.0)
    z_mid = 0.110 + frac_mid * (0.160 - 0.110)
    z_stand = torch.rand(n, device=dev) * 0.015 + 0.160
    z_full = torch.rand(n, device=dev) * 0.030 + 0.085  # clear floor at 85-115 deg, settles 3-6cm onto 0.053m
    new_z = torch.where(is_stand, z_stand, torch.where(is_mid, z_mid, z_full))

    env.sim.data.qpos[env_ids, 2] = env.scene.terrain.env_origins[env_ids, 2] + new_z
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qvel[env_ids, :] = 0.0

    # Joint initialization:
    # - mid_prone uses RSI corridor _ref_pose_from_u(cos(tilt_mid)) + noise
    # - full_prone uses HOME + clamped tuck
    q_default = asset.data.default_joint_pos[env_ids]
    q_rsi = _ref_pose_from_u(cos_mid, q_default) + (torch.rand(n, 14, device=dev) * 0.20 - 0.10)

    q_full = q_default.clone()
    tuck_full = torch.rand(n, device=dev) * (tuck_range[1] - tuck_range[0]) + tuck_range[0]
    for j_idx, off in zip(_TUCK_INDICES, _TUCK_OFFSETS):
        q_full[:, j_idx] += off * tuck_full
    # Randomize initial neck/head angles on full_prone falls (covers real twisted-head landings)
    q_full[:, 5] = torch.rand(n, device=dev) * (0.90 - (-0.28)) + (-0.28)
    q_full[:, 6] = torch.rand(n, device=dev) * 1.20 - 0.60
    q_full[:, 7] = torch.rand(n, device=dev) * 2.00 - 1.00
    q_full[:, 8] = torch.rand(n, device=dev) * 0.70 - 0.35

    q_joints = torch.where(is_stand.unsqueeze(-1), q_default, torch.where(is_mid.unsqueeze(-1), q_rsi, q_full))

    j_lo = torch.tensor(_JOINT_LO, device=dev, dtype=q_joints.dtype).unsqueeze(0)
    j_hi = torch.tensor(_JOINT_HI, device=dev, dtype=q_joints.dtype).unsqueeze(0)
    q_joints = torch.clamp(q_joints, j_lo, j_hi)
    env.sim.data.qpos[env_ids, 7 : 7 + 14] = q_joints


def make_openduck_standup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Open Duck Mini V2 physics-first prone standup env config."""
    site_names = ["left_foot", "right_foot"]

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_bottom_tpu|right_foot_bottom_tpu)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    cfg = make_velocity_env_cfg()
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.entities = {"robot": OPENDUCK_STANDUP_ROBOT_CFG}
    cfg.scene.sensors = (feet_ground_cfg,)
    cfg.viewer.body_name = "trunk_assembly"
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Match native MuJoCo physics step & solver iterations 1:1 (0.002s * 10 = 50Hz)
    cfg.sim.mujoco.timestep = 0.002
    cfg.decimation = 10
    cfg.sim.mujoco.iterations = 15
    cfg.sim.mujoco.ls_iterations = 10

    # Hardware-safe action: scale=1.0 + 0/20/40ms delay + zero-windup limit clamp + 3.75 rad/s gentle slew
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    cfg.actions["joint_pos"] = HardwareJointPositionActionCfg(
        entity_name=joint_pos_action.entity_name,
        actuator_names=joint_pos_action.actuator_names,
        scale=1.0,
        use_default_offset=joint_pos_action.use_default_offset,
        max_slew_rad_per_step=0.075,
        enable_delay=(not play),
    )

    # Drop locomotion-only rewards & unused root_angmom sensor term
    for name in (
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
        "upright",
        "soft_landing",
        "angular_momentum",
    ):
        cfg.rewards.pop(name, None)

    # Observations: Actor = projected_gravity + gyro + joint_pos + joint_vel + actions + command (0)
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    cfg.observations["critic"].terms.pop("foot_height", None)

    # Wire sensor names to Open Duck Mini V2's XML sensors (gyro, local_linvel)
    for grp in ("actor", "critic"):
        cfg.observations[grp].terms["base_ang_vel"] = deepcopy(
            cfg.observations[grp].terms["base_ang_vel"]
        )
        cfg.observations[grp].terms["base_ang_vel"].params["sensor_name"] = "robot/gyro"
        cfg.observations[grp].nan_policy = "sanitize"

    cfg.observations["critic"].terms["base_lin_vel"] = deepcopy(
        cfg.observations["critic"].terms["base_lin_vel"]
    )
    cfg.observations["critic"].terms["base_lin_vel"].params["sensor_name"] = "robot/local_linvel"

    # Sensor noise & IMU bias margin
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.04, n_max=0.04)
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.04, n_max=0.04)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.008, n_max=0.008)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    # Neutralize velocity command slot
    cmd = deepcopy(cfg.commands["twist"])
    cfg.commands["twist"] = cmd
    cmd.rel_standing_envs = 0.0
    cmd.rel_heading_envs = 0.0
    cmd.heading_command = False
    cmd.ranges.heading = None
    cmd.ranges.lin_vel_x = (-0.01, 0.01)
    cmd.ranges.lin_vel_y = (-0.01, 0.01)
    cmd.ranges.ang_vel_z = (-0.05, 0.05)

    # ── Physics-guided rewards (v9: anti-kneel + tight CoM-over-feet + balanced RSI) ──
    cfg.rewards["standup_keyframe_guide"] = RewardTermCfg(
        func=standup_keyframe_guide,
        weight=6.0,
        params={"std": 0.5},
    )
    cfg.rewards["hip_roll_neutral"] = RewardTermCfg(
        func=hip_roll_splay_penalty,
        weight=-8.0,
    )
    cfg.rewards["pose_stand_legs_gated"] = RewardTermCfg(
        func=pose_stand_legs_gated,
        weight=12.0,
        params={"std": 0.35, "u_low": 0.65, "u_high": 0.90, "z_low": 0.115, "z_high": 0.155},
    )
    cfg.rewards["pose_stand_l1_gated"] = RewardTermCfg(
        func=pose_stand_l1_gated,
        weight=6.0,
        params={"u_low": 0.65, "u_high": 0.90, "z_low": 0.115, "z_high": 0.155},
    )
    cfg.rewards["pose_neck_gated"] = RewardTermCfg(
        func=pose_neck_gated,
        weight=3.0,
        params={"std": 0.4, "height_low": 0.115, "height_high": 0.155},
    )
    cfg.rewards["com_over_feet"] = RewardTermCfg(
        func=com_over_feet_reward,
        weight=14.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
        },
    )
    cfg.rewards["trunk_height_stand"] = RewardTermCfg(
        func=trunk_height_gaussian,
        weight=10.0,
        params={
            "std": 0.06,
            "target_height": STAND_Z,
        },
    )
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=head_height_gaussian,
        weight=12.0,
        params={
            "std": 0.10,
            "target_height": HEAD_STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", site_names=("head",)),
        },
    )
    cfg.rewards["height_stand_sharp"] = RewardTermCfg(
        func=head_height_gaussian,
        weight=4.0,
        params={
            "std": 0.03,
            "target_height": HEAD_STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", site_names=("head",)),
        },
    )
    cfg.rewards["height_stand_l1"] = RewardTermCfg(
        func=head_height_l1_clamped,
        weight=20.0,
        params={
            "target_height": HEAD_STAND_Z,
            "max_err": 0.45,
            "asset_cfg": SceneEntityCfg("robot", site_names=("head",)),
        },
    )
    cfg.rewards["com_upward_velocity"] = RewardTermCfg(
        func=microduck_mdp.com_upward_velocity,
        weight=3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",)),
            "max_height": STAND_Z + 0.010,
            "max_vz": 0.35,
        },
    )
    cfg.rewards["gentle_rise"] = RewardTermCfg(
        func=microduck_mdp.trunk_vertical_accel_penalty,
        weight=+0.05,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",))},
    )
    cfg.rewards["upright_linear"] = RewardTermCfg(
        func=microduck_mdp.body_upright_linear,
        weight=2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",))},
    )
    cfg.rewards["upright_sharp"] = RewardTermCfg(
        func=microduck_mdp.upright_gaussian_at_height,
        weight=6.0,
        params={
            "std": 0.3,
            "height_low": PRONE_Z,
            "height_high": STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",)),
        },
    )
    cfg.rewards["standing_composite"] = RewardTermCfg(
        func=microduck_mdp.standing_composite_score,
        weight=15.0,
        params={
            "target_height": STAND_Z,
            "height_std": 0.04,
            "upright_std": 0.40,
            "pose_std": 0.40,
            "joint_indices": _LEG_JOINTS,
            "target_overrides": None,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",)),
        },
    )

    # Height + tilt gated angular velocity braking (eliminates crest overshoot)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_assembly",)
    cfg.rewards["crest_brake"] = RewardTermCfg(
        func=microduck_mdp.body_ang_vel_at_height,
        weight=-0.25,
        params={
            "height_low": 0.12,
            "height_high": 0.16,
            "tilt_full_deg": 15.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",)),
        },
    )
    # Stage-2 Cloud Polish hardware-safe penalties (v12d):
    # Drives knee limit hit -> <2%, windup -> ~0 rad, 40ms stand current -> ~3A, peak launch I down.
    cfg.rewards["dof_pos_limits"].weight = -12.0
    cfg.rewards["action_rate_l2"].weight = -1.00
    cfg.rewards["action_target_bounds"] = RewardTermCfg(
        func=action_target_bounds_penalty,
        weight=-8.0,
    )
    cfg.rewards["joint_vel_excess"] = RewardTermCfg(
        func=joint_vel_excess_penalty,
        weight=-3.0,
        params={"max_vel": 3.6},
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=joint_torques_l2_penalty,
        weight=-0.07,
    )
    cfg.rewards["servo_power_excess"] = RewardTermCfg(
        func=servo_power_excess_penalty,
        weight=-0.18,
        params={"max_power": 4.2},
    )
    cfg.rewards["bus_current_excess"] = RewardTermCfg(
        func=bus_current_excess_penalty,
        weight=-0.45,
        params={"max_bus_current": 14.0},
    )

    # ── Events, Stage-4 Full Hardware Domain Randomization & Curriculum ─────
    cfg.curriculum.pop("terrain_levels", None)
    cfg.curriculum.pop("command_vel", None)
    cfg.events.pop("push_robot", None)
    cfg.events.pop("base_com", None)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
        "left_foot_bottom_tpu",
        "right_foot_bottom_tpu",
    )
    cfg.events["foot_friction"].params["ranges"] = (0.35, 1.4)
    if "encoder_bias" in cfg.events:
        cfg.events["encoder_bias"].params["bias_range"] = (-0.035, 0.035)

    if not play:
        cfg.events["body_friction"] = EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_collision",)),
                "operation": "scale",
                "ranges": (0.4, 1.8),
            },
        )
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",)),
                "operation": "add",
                "ranges": (-0.012, 0.012),
            },
        )
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly", "head_assembly")),
                "alpha_range": (math.log(0.85) / 2.0, math.log(1.15) / 2.0),
            },
        )
        cfg.events["randomize_pd_gains"] = EventTermCfg(
            func=dr.pd_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "kp_range": (0.85, 1.15),
                "kd_range": (0.85, 1.15),
                "operation": "scale",
            },
        )
        cfg.events["randomize_joint_damping"] = EventTermCfg(
            func=dr.joint_damping,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "ranges": (0.75, 1.35),
                "operation": "scale",
            },
        )
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=dr.joint_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "ranges": (0.70, 1.50),
                "operation": "scale",
            },
        )
        cfg.events["randomize_joint_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "ranges": (0.85, 1.15),
                "operation": "scale",
            },
        )
        cfg.events["randomize_effort"] = EventTermCfg(
            func=dr.effort_limits,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "effort_limit_range": (0.80, 1.10),
                "operation": "scale",
            },
        )

    cfg.events["set_ground_state"] = EventTermCfg(
        func=set_openduck_standup_state,
        mode="reset",
        params={
            "standing_prob": 0.15,
            "mid_prone_prob": 0.30,
            "full_prone_prob": 0.55,
            "mid_tilt_range_deg": (20.0, 75.0),
            "full_tilt_range_deg": (85.0, 115.0),
            "tuck_range": (0.0, 1.0),
        },
    )

    cfg.terminations.pop("fell_over", None)

    cfg.curriculum["ground_state_mix"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={
            "event_name": "set_ground_state",
            "param_stages": [
                {
                    "step": 0,
                    "params": {
                        "standing_prob": 0.15,
                        "mid_prone_prob": 0.30,
                        "full_prone_prob": 0.55,
                    },
                },
                {
                    "step": 150 * NUM_STEPS_PER_ENV,
                    "params": {
                        "standing_prob": 0.15,
                        "mid_prone_prob": 0.15,
                        "full_prone_prob": 0.70,
                    },
                },
            ],
        },
    )

    if play:
        cfg.curriculum.pop("ground_state_mix", None)
        cfg.events["set_ground_state"].params["standing_prob"] = 0.0
        cfg.events["set_ground_state"].params["mid_prone_prob"] = 0.0
        cfg.events["set_ground_state"].params["full_prone_prob"] = 1.0

    return cfg


OpenDuckStandUpRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.40,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=OPENDUCK_SYMMETRY_CFG,
    ),
    wandb_project="openduck_v2",
    experiment_name="openduck_standup",
    run_name="openduck_standup",
    save_interval=100,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=3_000,
)
