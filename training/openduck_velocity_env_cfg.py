"""Open Duck Mini V2 physics-first omnidirectional velocity env config (51-D obs).

Designed to pair 1:1 with policy_openduck_v12d_l4.onnx:
  - Same robot XML (open_duck_mini_v2_standup.xml), 50 Hz (0.002s x 10)
  - Same 51-D actor observation contract:
      [gyro(3), projected_gravity(3), q-home(14), qd*1.0(14), last_action(14), cmd[vx,vy,wz](3)]
  - Omnidirectional command coverage:
      forward/backward vx in [-0.25, +0.30] m/s
      strafe vy in [-0.20, +0.20] m/s
      yaw turn wz in [-1.20, +1.20] rad/s + 25% dedicated turn-in-place bucket
      (v5e: half of that bucket is a slow turn, |wz| uniform in [0.10, 0.48])
  - Exact 51-D bilateral symmetry (OPENDUCK_SYMMETRY_CFG: +vx, -vy, -wz)
  - STS3215 hardware-safe action pipeline (hard limit clamp + 0.1048 rad/tick slew + delay)
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.openduck_constants import OPENDUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.mdp import (
    VelocityCommandCommandOnly,
    VelocityCommandCommandOnlyCfg,
)
from mjlab_microduck.tasks.openduck_standup_env_cfg import (
    HardwareJointPositionActionCfg,
    action_target_bounds_penalty,
    joint_torques_l2_penalty,
    joint_vel_excess_penalty,
)
from mjlab_microduck.tasks.openduck_symmetry import OPENDUCK_SYMMETRY_CFG
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

NUM_STEPS_PER_ENV = 24
EPISODE_LENGTH_S = 20.0


def root_height_below_min(
    env: ManagerBasedRlEnv,
    min_height: float = 0.125,
) -> torch.Tensor:
    """Terminate crouched/sitting exploits immediately when trunk drops below standing height."""
    asset = env.scene["robot"]
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    return z < min_height


def root_height_above_ground(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Trunk height above the terrain origin (NaN treated as 0)."""
    asset = env.scene["robot"]
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    return torch.nan_to_num(z, nan=0.0)


def track_yaw_velocity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
) -> torch.Tensor:
    """Yaw-rate tracking only.

    Unlike ``mdp.track_angular_velocity`` the roll/pitch rates are not folded into
    the same Gaussian: trunk wobble under exploration noise (~0.8 rad/s RMS)
    saturates that kernel and erases the yaw gradient. Roll/pitch rates stay
    covered by the separate ``body_ang_vel`` penalty.
    """
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    yaw_error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-yaw_error / std**2)


def yaw_rate_filtered(env: ManagerBasedRlEnv, tau: float) -> torch.Tensor:
    """Measured yaw rate, low-pass filtered with time constant ``tau`` seconds.

    The alternating gait swings the instantaneous yaw rate by roughly 0.4-0.5 rad/s RMS
    around its mean (the coarse yaw term averages only ~0.55 of its maximum in training).
    Averaged over error noise of variance ``s^2`` a kernel ``exp(-e^2 / std^2)`` acts like
    one with ``std^2 + 2 s^2``: while walking, the fine yaw kernel (``std^2 0.03``) was as
    wide as the coarse one and gave almost no gradient on a 0.1-0.2 rad/s mean error.
    That is why v5d fixed the standing drift but not walking drift or slow turns.
    Filtering first removes most of the step oscillation.

    The filter state lives on the env and is advanced once per environment step
    (``common_step_counter``); every term using the same ``tau`` shares the value.
    """
    wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    filters = getattr(env, "_openduck_yaw_rate_filters", None)
    if filters is None:
        filters = env._openduck_yaw_rate_filters = {}
    value, stamp = filters.get(tau, (wz.clone(), -1))
    if value.shape != wz.shape:
        value, stamp = wz.clone(), -1
    if stamp != env.common_step_counter:
        alpha = env.step_dt / (tau + env.step_dt)
        value = value * (1.0 - alpha) + wz * alpha
        # First step of an episode: start from the measured rate, not the previous episode's.
        value = torch.where(env.episode_length_buf <= 1, wz, value)
        filters[tau] = (value, env.common_step_counter)
    return value


def track_yaw_velocity_filtered(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    tau: float,
) -> torch.Tensor:
    """``track_yaw_velocity`` on the low-pass filtered yaw rate (see ``yaw_rate_filtered``)."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    yaw_error = torch.square(command[:, 2] - yaw_rate_filtered(env, tau))
    return torch.exp(-yaw_error / std**2)


_LEG_IDX = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
_HEAD_IDX = (5, 6, 7, 8)


def stand_still(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    command_threshold: float,
) -> torch.Tensor:
    """Pose-gated motionless trunk reward while commanded to stand.

    v7: gated by max leg error from HOME (std=0.12 rad) so the policy gets ZERO reward for
    freezing in a crooked splayed/scissor stance (e.g. right_hip_yaw=+30 deg) and must step
    back to symmetric HOME first.
    """
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    motion2 = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1) + torch.square(
        asset.data.root_link_ang_vel_b[:, 2]
    )
    leg_err = torch.abs(asset.data.joint_pos[:, _LEG_IDX] - asset.data.default_joint_pos[:, _LEG_IDX])
    max_leg_err = torch.max(leg_err, dim=1).values
    pose_gate = torch.exp(-torch.square(max_leg_err) / (0.12 ** 2))
    value = torch.exp(-motion2 / std**2) * pose_gate
    standing = torch.linalg.vector_norm(command, dim=1) < command_threshold
    return torch.where(standing, value, torch.ones_like(value))


def stand_height_above_max(
    env: ManagerBasedRlEnv,
    max_height: float = 0.178,
) -> torch.Tensor:
    """Squared-hinge cost for standing taller than ``max_height`` (negative weight)."""
    excess = torch.clamp(root_height_above_ground(env) - max_height, min=0.0)
    return torch.square(excess)


def stand_pose_home(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float,
) -> torch.Tensor:
    """Multi-scale max-error HOME pose reward active only when commanded to stand.

    Uses max leg joint error (not diluted 1/14 mean) so any single splayed/twisted joint
    (like right_hip_yaw=+30 deg or left_hip_roll=-8 deg) must return cleanly to HOME.
    """
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    leg_err = torch.abs(asset.data.joint_pos[:, _LEG_IDX] - asset.data.default_joint_pos[:, _LEG_IDX])
    max_err2 = torch.square(torch.max(leg_err, dim=1).values)
    value = 0.5 * torch.exp(-max_err2 / (0.28 ** 2)) + 0.5 * torch.exp(-max_err2 / (0.09 ** 2))
    standing = torch.linalg.vector_norm(command, dim=1) < command_threshold
    return torch.where(standing, value, torch.ones_like(value))


def stand_head_home(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float,
) -> torch.Tensor:
    """Sharp HOME-centering reward for the 4 neck/head joints while commanded to stand."""
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    head_err = torch.abs(asset.data.joint_pos[:, _HEAD_IDX] - asset.data.default_joint_pos[:, _HEAD_IDX])
    max_err2 = torch.square(torch.max(head_err, dim=1).values)
    value = 0.5 * torch.exp(-max_err2 / (0.18 ** 2)) + 0.5 * torch.exp(-max_err2 / (0.05 ** 2))
    standing = torch.linalg.vector_norm(command, dim=1) < command_threshold
    return torch.where(standing, value, torch.ones_like(value))


def stand_pose_l2_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float,
) -> torch.Tensor:
    """Strong direct L2 penalty on leg + 3x-weighted head deviation from HOME while standing."""
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    diff2 = torch.square(asset.data.joint_pos - asset.data.default_joint_pos)
    leg_sum = torch.sum(diff2[:, _LEG_IDX], dim=1)
    head_sum = torch.sum(diff2[:, _HEAD_IDX], dim=1)
    err_sum = leg_sum + 3.0 * head_sum
    standing = torch.linalg.vector_norm(command, dim=1) < command_threshold
    return torch.where(standing, err_sum, torch.zeros_like(err_sum))


def stand_action_rate_l2(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float,
) -> torch.Tensor:
    """Strong action-rate penalty active ONLY while commanded to stand (kills standing buzz)."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    diff2 = torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)
    standing = torch.linalg.vector_norm(command, dim=1) < command_threshold
    return torch.where(standing, diff2, torch.zeros_like(diff2))


def stand_joint_vel_l2(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float,
) -> torch.Tensor:
    """Joint-velocity penalty active ONLY while commanded to stand (enforces dead-still DS=100%)."""
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    qd2 = torch.sum(torch.square(asset.data.joint_vel), dim=1)
    standing = torch.linalg.vector_norm(command, dim=1) < command_threshold
    return torch.where(standing, qd2, torch.zeros_like(qd2))


def swing_foot_height_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    command_name: str,
    command_threshold: float = 0.01,
    min_height: float = 0.005,
    target_height: float = 0.032,
) -> torch.Tensor:
    """Continuous reward during single-leg swing for lifting the swing foot cleanly to 25-32 mm.

    Strictly gated on num_in_air == 1 so it drives crisp alternating single-leg stance / swing
    steps and never rewards double-foot hopping.
    """
    contact_sensor = env.scene[sensor_name]
    height_sensor = env.scene[height_sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    in_air = contact_sensor.data.found == 0
    num_in_air = torch.sum(in_air.float(), dim=1)
    single_swing = (num_in_air == 1.0).float()
    heights = torch.nan_to_num(height_sensor.data.heights, nan=0.0)
    h_up = torch.clamp((heights - min_height) / max(target_height - min_height, 1e-4), 0.0, 1.0)
    h_over = torch.clamp((heights - 0.048) / 0.030, 0.0, 1.0)
    foot_score = torch.clamp(h_up - h_over, 0.0, 1.0)
    reward = single_swing * torch.sum(in_air.float() * foot_score, dim=1)
    moving = (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2]) > command_threshold).float()
    return reward * moving


def neck_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize high-frequency head/neck shaking (action dims 5..8) without slowing legs."""
    diff = env.action_manager.action[:, 5:9] - env.action_manager.prev_action[:, 5:9]
    return torch.sum(torch.square(diff), dim=1)


def straight_leg_alignment_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
) -> torch.Tensor:
    """Penalize hip_roll sideways splay and hip_yaw toe-out during standing and straight fwd/back.

    Active at stand and pure forward/backward walking (no vx blackout, so standing hip_yaw stays
    straight too). Smoothly gated off during lateral strafing (|vy|) or turning (|wz|).
    """
    asset = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    q_err = asset.data.joint_pos - asset.data.default_joint_pos
    roll_err2 = torch.square(q_err[:, 1]) + torch.square(q_err[:, 10])
    yaw_err2 = torch.square(q_err[:, 0]) + torch.square(q_err[:, 9])
    head_tilt_err2 = torch.square(q_err[:, 7]) + torch.square(q_err[:, 8])
    cost = 3.5 * roll_err2 + 2.0 * yaw_err2 + 0.8 * head_tilt_err2
    straight_gate = torch.exp(
        -torch.square(cmd[:, 1] / 0.12) - torch.square(cmd[:, 2] / 0.45)
    )
    return cost * straight_gate


class SlowTurnVelocityCommand(VelocityCommandCommandOnly):
    """Turn-in-place practice that also covers slow turns.

    The base turn-in-place bucket forces ``|wz|`` into ``[0.4 * max, max]``, so
    "lin = 0, |wz| < 0.48 rad/s" was almost never sampled (~0.4 % of envs through
    the uniform part). model_3193 therefore generalised freely there: left turns came
    out linear (gain ~1.0) but right turns did nothing below 0.35 rad/s and jumped to
    1.26x at 0.4, and the side of the dead zone moved between checkpoints. This term
    redraws ``turn_in_place_slow_share`` of the bucket with ``|wz|`` uniform in
    ``[turn_in_place_slow_min, turn_in_place_slow_max]``; the rest of the bucket
    keeps the command the base class drew.
    """

    cfg: VelocityCommandCommandOnlyCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        # Bucket members are exactly the envs the base class zeroed and forced to or
        # above its floor; a uniform sample is never exactly (0, 0).
        bucket = (
            (self.vel_command_b[env_ids, 0] == 0.0)
            & (self.vel_command_b[env_ids, 1] == 0.0)
            & (self.vel_command_b[env_ids, 2].abs() >= self.cfg.turn_in_place_slow_max - 1e-6)
        )
        slow_ids = env_ids[bucket]
        if len(slow_ids) > 0:
            r = torch.empty(len(slow_ids), device=self.device)
            slow_ids = slow_ids[r.uniform_(0.0, 1.0) < self.cfg.turn_in_place_slow_share]
            if len(slow_ids) > 0:
                mag = torch.empty(len(slow_ids), device=self.device).uniform_(
                    self.cfg.turn_in_place_slow_min, self.cfg.turn_in_place_slow_max
                )
                self.vel_command_b[slow_ids, 2] = torch.sign(self.vel_command_b[slow_ids, 2]) * mag
                self.vel_command_w[slow_ids] = self.vel_command_b[slow_ids]

        # v6 + v10: dedicate shares of remaining moving envs to (a) pure slow fwd/back/strafe
        # and (b) pure straight fwd/back (vy=0, wz=0, cruise-to-fast speed) so straight walking
        # and backing receive dense straight_leg_alignment training signal.
        p_trans = getattr(self.cfg, "rel_slow_trans_envs", 0.0)
        p_straight = getattr(self.cfg, "rel_straight_envs", 0.0)
        if p_trans > 0.0 or p_straight > 0.0:
            rem_mask = (~bucket) & (~self.is_standing_env[env_ids])
            rem_ids = env_ids[rem_mask]
            if len(rem_ids) > 0:
                u = torch.empty(len(rem_ids), device=self.device).uniform_(0.0, 1.0)
                st_ids = rem_ids[u < p_trans]
                if len(st_ids) > 0:
                    n = len(st_ids)
                    axis_sel = torch.empty(n, device=self.device).uniform_(0.0, 1.0)
                    is_x = axis_sel < 0.55
                    # 60% backward bias within slow-x so stop->reverse is heavily practised
                    sgn_x = torch.where(
                        torch.empty(n, device=self.device).uniform_(0.0, 1.0) < 0.60, -1.0, 1.0
                    )
                    mag_x = torch.empty(n, device=self.device).uniform_(0.05, 0.15)
                    sgn_y = torch.where(
                        torch.empty(n, device=self.device).uniform_(0.0, 1.0) < 0.50, -1.0, 1.0
                    )
                    mag_y = torch.empty(n, device=self.device).uniform_(0.05, 0.14)
                    self.vel_command_b[st_ids, 0] = torch.where(is_x, sgn_x * mag_x, torch.zeros_like(mag_x))
                    self.vel_command_b[st_ids, 1] = torch.where(is_x, torch.zeros_like(mag_y), sgn_y * mag_y)
                    self.vel_command_b[st_ids, 2] = 0.0
                    self.is_standing_env[st_ids] = False
                    self.vel_command_w[st_ids] = self.vel_command_b[st_ids]

                str_ids = rem_ids[(u >= p_trans) & (u < p_trans + p_straight)]
                if len(str_ids) > 0:
                    n = len(str_ids)
                    is_back = torch.empty(n, device=self.device).uniform_(0.0, 1.0) < 0.55
                    vx_fwd = torch.empty(n, device=self.device).uniform_(0.12, 0.30)
                    vx_bwd = -torch.empty(n, device=self.device).uniform_(0.12, 0.25)
                    self.vel_command_b[str_ids, 0] = torch.where(is_back, vx_bwd, vx_fwd)
                    self.vel_command_b[str_ids, 1] = 0.0
                    self.vel_command_b[str_ids, 2] = 0.0
                    self.is_standing_env[str_ids] = False
                    self.vel_command_w[str_ids] = self.vel_command_b[str_ids]


@dataclass(kw_only=True)
class SlowTurnVelocityCommandCfg(VelocityCommandCommandOnlyCfg):
    turn_in_place_slow_share: float = 0.0
    """Fraction of the turn-in-place bucket redrawn as a slow turn (0 = base behaviour)."""
    turn_in_place_slow_min: float = 0.0
    """Lower bound of the slow-turn magnitude range."""
    turn_in_place_slow_max: float = 0.0
    """Upper bound of the slow-turn range = the base bucket floor, 0.4 * max |wz|."""
    rel_slow_trans_envs: float = 0.0
    """Fraction of remaining non-standing/non-turn envs redrawn as pure slow vx or vy."""
    rel_straight_envs: float = 0.0
    """Fraction of remaining non-standing/non-turn envs redrawn as pure straight fwd/back."""

    def build(self, env: ManagerBasedRlEnv) -> SlowTurnVelocityCommand:
        return SlowTurnVelocityCommand(self, env)


def make_openduck_velocity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Open Duck Mini V2 omnidirectional walking env config."""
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

    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in site_names),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    cfg = make_velocity_env_cfg()
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.entities = {"robot": OPENDUCK_STANDUP_ROBOT_CFG}
    cfg.scene.sensors = (feet_ground_cfg, foot_height_scan_cfg)
    cfg.viewer.body_name = "trunk_assembly"
    cfg.episode_length_s = EPISODE_LENGTH_S

    # 1:1 native physics rate (50 Hz)
    cfg.sim.mujoco.timestep = 0.002
    cfg.decimation = 10
    cfg.sim.mujoco.iterations = 15
    cfg.sim.mujoco.ls_iterations = 10

    # Hardware-safe action: zero-windup joint clamp + STS3215 nominal 5.24 rad/s slew (0.1048/tick)
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    cfg.actions["joint_pos"] = HardwareJointPositionActionCfg(
        entity_name=joint_pos_action.entity_name,
        actuator_names=joint_pos_action.actuator_names,
        scale=1.0,
        use_default_offset=joint_pos_action.use_default_offset,
        max_slew_rad_per_step=0.1048,
        enable_delay=(not play),
    )

    # Observations: exact 51-D actor layout matching standup policy
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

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

    for term, safe_fn in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_height", microduck_mdp.foot_height_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[term].func = safe_fn

    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.02, n_max=0.02)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.005, n_max=0.005)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    if "encoder_bias" in cfg.events:
        cfg.events["encoder_bias"].params["bias_range"] = (-0.035, 0.035)
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False

    # Commands: full omnidirectional + dedicated 25% turn-in-place bucket
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
    command.resampling_time_range = (4.0, 7.0)
    command.rel_standing_envs = 0.06
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.ranges.lin_vel_x = (-0.25, 0.30)
    command.ranges.lin_vel_y = (-0.20, 0.20)
    command.ranges.ang_vel_z = (-1.20, 1.20)
    # v5e: half of the turn-in-place bucket practises slow turns (SlowTurnVelocityCommand);
    # the reward terms are unchanged from v5d.
    cfg.commands["twist"] = SlowTurnVelocityCommandCfg(**vars(command))
    cfg.commands["twist"].rel_turn_in_place_envs = 0.25
    # v6: keep slow-turn coverage down to 0.05 rad/s and add 25% slow pure-translation bucket.
    cfg.commands["twist"].turn_in_place_slow_share = 0.5
    cfg.commands["twist"].turn_in_place_slow_min = 0.05
    cfg.commands["twist"].rel_slow_trans_envs = 0.20
    cfg.commands["twist"].rel_straight_envs = 0.25
    cfg.commands["twist"].turn_in_place_slow_max = 0.4 * max(
        abs(command.ranges.ang_vel_z[0]), abs(command.ranges.ang_vel_z[1])
    )

    # Rewards: omnidirectional tracking + natural alternating gait + hardware safety
    cfg.rewards.pop("angular_momentum", None)
    cfg.rewards.pop("soft_landing", None)

    # 7.0 (v5b): with 5.0 omni_v5 plateaued at ~0.03 m forward / 4 s because standing
    # still already collects ~0.33 of this term; 7.0 widens the standing-vs-walking gap.
    cfg.rewards["track_linear_velocity"].weight = 7.0
    # v5c (from model_1996): 0.06 made a 0.07 m/s stand drift cost only ~0.05 of this
    # term, so the policy kept sliding at zero command under 20-40 ms delay. 0.04 doubles
    # the gradient there while large errors (>0.4 m/s) still get some signal.
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.04)

    # Yaw-only kernel (see track_yaw_velocity): omni_v4 measured a turning signal
    # gain of only 2.6x when widening the stock kernel 0.20 -> 0.50 because the
    # roll/pitch term stays saturated; the yaw-only kernel gives ~7.9x.
    cfg.rewards["track_angular_velocity"].func = track_yaw_velocity
    cfg.rewards["track_angular_velocity"].weight = 4.5
    # v5c: 0.50 barely distinguished a 0.5 from a 1.0 rad/s turn (reward 0.61 vs 1.0),
    # so turn rate saturated at ~1.1 rad/s and a +0.5 command came out at 0.6.
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.25)

    # v5d: multi-scale tracking. The coarse kernels above carry the gradient for large errors
    # but are nearly flat below ~0.1 rad/s: a 0.1 rad/s yaw drift under a lateral command or
    # at stand cost only ~0.35/s, so a sustained strafe veered into a turn within 20 s and the
    # duck pivoted ~16 deg/s when the command was released. The fine kernels add pressure on
    # small errors and leave the coarse landscape untouched.
    # v5f: the fine yaw kernel sees a 0.2 s low-pass of the yaw rate (yaw_rate_filtered); the
    # coarse kernel stays instantaneous, so the incentive for a fast response to command
    # steps is unchanged.
    # v6: balanced filtered fine yaw + stronger fine linear tracking (breaks slow reverse/strafe dead zone).
    cfg.rewards["track_yaw_fine"] = RewardTermCfg(
        func=track_yaw_velocity_filtered,
        weight=2.5,
        params={"std": math.sqrt(0.02), "command_name": "twist", "tau": 0.3},
    )
    cfg.rewards["track_lin_fine"] = deepcopy(cfg.rewards["track_linear_velocity"])
    cfg.rewards["track_lin_fine"].weight = 3.5
    cfg.rewards["track_lin_fine"].params["std"] = math.sqrt(0.01)

    # v7: pose-gated stand_still + max-err stand_pose + strong stand_pose_l2 penalty
    # forces both legs & head squarely back to symmetric HOME at zero command.
    cfg.rewards["stand_still"] = RewardTermCfg(
        func=stand_still,
        weight=2.0,
        params={"std": math.sqrt(0.0025), "command_name": "twist", "command_threshold": 0.01},
    )
    cfg.rewards["stand_pose"] = RewardTermCfg(
        func=stand_pose_home,
        weight=4.0,
        params={"command_name": "twist", "command_threshold": 0.01},
    )
    cfg.rewards["stand_pose_l2"] = RewardTermCfg(
        func=stand_pose_l2_penalty,
        weight=-6.0,
        params={"command_name": "twist", "command_threshold": 0.01},
    )
    cfg.rewards["stand_head_home"] = RewardTermCfg(
        func=stand_head_home,
        weight=4.5,
        params={"command_name": "twist", "command_threshold": 0.01},
    )
    # v8: eliminate standing micro-buzz & opposing torque oscillation without slowing walking
    cfg.rewards["stand_action_rate"] = RewardTermCfg(
        func=stand_action_rate_l2,
        weight=-8.0,
        params={"command_name": "twist", "command_threshold": 0.01},
    )
    cfg.rewards["stand_joint_vel"] = RewardTermCfg(
        func=stand_joint_vel_l2,
        weight=-0.8,
        params={"command_name": "twist", "command_threshold": 0.01},
    )

    # Slight headroom (0.178 m) so high-knee 25-30 mm stepping doesn't collide with stance cap.
    cfg.rewards["stand_height"] = RewardTermCfg(
        func=stand_height_above_max,
        weight=-1000.0,
        params={"max_height": 0.178},
    )

    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_assembly",)
    cfg.rewards["upright"].weight = 2.8
    cfg.rewards["upright"].params["std"] = math.sqrt(0.08)

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_assembly",)
    cfg.rewards["body_ang_vel"].weight = -0.05

    std_standing = {
        r".*hip_yaw.*": 0.10,
        r".*hip_roll.*": 0.06,
        r".*hip_pitch.*": 0.15,
        r".*knee.*": 0.15,
        r".*ankle.*": 0.10,
        r".*(neck|head).*": 0.08,
    }
    std_walking = {
        r".*hip_yaw.*": 0.55,
        r".*hip_roll.*": 0.35,
        r".*hip_pitch.*": 0.75,
        r".*knee.*": 0.70,
        r".*ankle.*": 0.50,
        r".*(neck|head).*": 0.08,
    }
    cfg.rewards["pose"].params["std_standing"] = std_standing
    cfg.rewards["pose"].params["std_walking"] = std_walking
    cfg.rewards["pose"].params["std_running"] = std_walking
    cfg.rewards["pose"].params["walking_threshold"] = 0.01
    cfg.rewards["pose"].weight = 0.8

    # v7: distinct alternating ~2.2-2.5 Hz high-lift steps (air_time >= 0.12 s + continuous
    # single-leg swing height reward up to 32 mm + stronger anti-scuffing).
    cfg.rewards["air_time"].weight = 3.0
    cfg.rewards["air_time"].params["command_threshold"] = 0.01
    cfg.rewards["air_time"].params["threshold_min"] = 0.12
    cfg.rewards["air_time"].params["threshold_max"] = 0.32

    cfg.rewards["swing_foot_lift"] = RewardTermCfg(
        func=swing_foot_height_reward,
        weight=4.0,
        params={
            "sensor_name": "feet_ground_contact",
            "height_sensor_name": "foot_height_scan",
            "command_name": "twist",
            "command_threshold": 0.01,
            "min_height": 0.005,
            "target_height": 0.032,
        },
    )

    cfg.rewards["foot_clearance"].weight = -8.0
    cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.01
    cfg.rewards["foot_clearance"].params["target_height"] = 0.032

    cfg.rewards["foot_swing_height"].weight = -4.0
    cfg.rewards["foot_swing_height"].params["sensor_name"] = "feet_ground_contact"
    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.01
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.032

    cfg.rewards["foot_slip"].weight = -0.60
    cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.01

    cfg.rewards["dof_pos_limits"].weight = -8.0
    cfg.rewards["action_rate_l2"].weight = -0.03
    cfg.rewards["action_target_bounds"] = RewardTermCfg(
        func=action_target_bounds_penalty,
        weight=-1.5,
    )
    cfg.rewards["neck_action_rate"] = RewardTermCfg(
        func=neck_action_rate_l2,
        weight=-2.5,
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=joint_torques_l2_penalty,
        weight=-0.006,
    )
    # v10: pull hip_roll sideways splay & hip_yaw toe-out inward during stand + straight fwd/back
    cfg.rewards["straight_leg_alignment"] = RewardTermCfg(
        func=straight_leg_alignment_l2,
        weight=-10.0,
        params={"command_name": "twist"},
    )

    # Logging only: stance height shows up as Episode_Metrics/root_height.
    cfg.metrics["root_height"] = MetricsTermCfg(func=root_height_above_ground)

    # Events & Domain Randomization
    cfg.events.pop("base_com", None)
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.015)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
        "left_foot_bottom_tpu",
        "right_foot_bottom_tpu",
    )
    cfg.events["foot_friction"].params["ranges"] = (0.50, 1.35)

    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(35.0)
    cfg.terminations["low_height"] = TerminationTermCfg(
        func=root_height_below_min,
        time_out=False,
        params={"min_height": 0.125},
    )
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": (feet_ground_cfg.name,)},
    )

    if not play:
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 8.0),
            params={
                "velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly",)),
                "operation": "add",
                "ranges": (-0.008, 0.008),
            },
        )
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_assembly", "head_assembly")),
                "alpha_range": (math.log(0.90) / 2.0, math.log(1.10) / 2.0),
            },
        )
        cfg.events["randomize_joint_damping"] = EventTermCfg(
            func=dr.joint_damping,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "ranges": (0.80, 1.25), "operation": "scale"},
        )
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=dr.joint_friction,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "ranges": (0.80, 1.30), "operation": "scale"},
        )
        cfg.events["randomize_joint_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot"), "ranges": (0.90, 1.10), "operation": "scale"},
        )
        cfg.events["randomize_effort"] = EventTermCfg(
            func=dr.effort_limits,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "effort_limit_range": (0.85, 1.10), "operation": "scale"},
        )
    else:
        cfg.events.pop("push_robot", None)

    # Curricula: smooth action-rate tightening + standing fraction ramp
    cfg.curriculum.pop("terrain_levels", None)
    cfg.curriculum.pop("command_vel", None)

    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.03},
                {"step": 300 * NUM_STEPS_PER_ENV, "weight": -0.08},
                {"step": 450 * NUM_STEPS_PER_ENV, "weight": -0.18},
                {"step": 900 * NUM_STEPS_PER_ENV, "weight": -0.55},
            ],
        },
    )
    cfg.curriculum["foot_swing_height_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "foot_swing_height",
            "weight_stages": [
                {"step": 0, "weight": -0.02},
                {"step": 250 * NUM_STEPS_PER_ENV, "weight": -0.5},
                {"step": 450 * NUM_STEPS_PER_ENV, "weight": -4.0},
            ],
        },
    )
    cfg.curriculum["foot_clearance_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "foot_clearance",
            "weight_stages": [
                {"step": 0, "weight": -0.2},
                {"step": 250 * NUM_STEPS_PER_ENV, "weight": -1.5},
                {"step": 450 * NUM_STEPS_PER_ENV, "weight": -8.0},
            ],
        },
    )
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=microduck_mdp.standing_envs_curriculum,
        params={
            "command_name": "twist",
            "standing_stages": [
                {"step": 0, "rel_standing_envs": 0.06},
                {"step": 250 * NUM_STEPS_PER_ENV, "rel_standing_envs": 0.10},
                {"step": 450 * NUM_STEPS_PER_ENV, "rel_standing_envs": 0.15},
            ],
        },
    )
    if play:
        cfg.curriculum.pop("action_rate_weight", None)
        cfg.curriculum.pop("foot_swing_height_weight", None)
        cfg.curriculum.pop("foot_clearance_weight", None)
        cfg.curriculum.pop("standing_envs", None)

    return cfg


OpenDuckVelocityRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            # 0.55 rad (omni_v1-v4) exceeded the hip_yaw half range (0.52 rad), so
            # turning offsets were buried in noise and HOME stance fell every ~0.7 s.
            "init_std": 0.25,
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
        entropy_coef=0.0015,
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
    experiment_name="openduck_velocity",
    run_name="openduck_velocity",
    save_interval=200,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=1_200,
)
