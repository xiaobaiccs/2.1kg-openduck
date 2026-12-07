"""Deploy-time self-check for the OpenDuck velocity config (run inside the WSL venv via deploy_check.sh).

1. Load env/rl cfg through the task registry and print every knob that matters.
2. Unit-test the custom reward functions on a fake env (no simulation).
3. Step a small real env and check per-term reward values, the stance-height cap and sign conventions.
"""
import math

import torch

import mjlab.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-Velocity-Flat-OpenDuckV2"
FAILS = []

# Expected values for the currently deployed config (v5g). Update together with the cfg file.
EXPECT = {
    "track_angular_velocity.func": "track_yaw_velocity",
    "track_angular_velocity.std^2": 0.25,
    "track_angular_velocity.weight": 4.5,
    "track_linear_velocity.std^2": 0.04,
    "track_linear_velocity.weight": 7.0,
    "track_yaw_fine.std^2": 0.03,
    "track_yaw_fine.weight": 2.0,
    "track_yaw_fine.func": "track_yaw_velocity_filtered",
    "track_yaw_fine.tau": 0.2,
    "stand_still.weight": 2.0,
    "stand_still.std^2": 0.0025,
    "stand_still.command_threshold": 0.01,
    "track_lin_fine.std^2": 0.01,
    "track_lin_fine.weight": 2.0,
    "air_time.weight": 3.0,
    "air_time.threshold_min": 0.02,
    "air_time.threshold_max": 0.28,
    "stand_height.weight": -1000.0,
    "stand_height.max_height": 0.172,
    "foot_slip.weight": -0.05,
    "rel_turn_in_place_envs": 0.25,
    "turn_in_place_slow_share": 0.5,
    "turn_in_place_slow_min": 0.10,
    "turn_in_place_slow_max": 0.48,  # 0.4 * 1.2
    "command_class": "SlowTurnVelocityCommand",
    "init_std": 0.25,
    "low_height.min_height": 0.125,
    "fell_over.limit_deg": 35.0,
    "timestep": 0.002,
    "decimation": 10,
}


def check(label, got, want, tol=0.0):
    ok = (abs(got - want) <= tol) if isinstance(want, float) else (got == want)
    print(f"  [{'OK' if ok else 'FAIL'}] {label}: {got!r}" + ("" if ok else f"  (want {want!r})"))
    if not ok:
        FAILS.append(label)


def want(key, tol=0.0):
    return EXPECT[key], tol


print("=================== 1. registry ===================")
cfg = load_env_cfg(TASK)
rl = load_rl_cfg(TASK)
print("reward terms:")
for name, term in cfg.rewards.items():
    fn = getattr(term.func, "__name__", type(term.func).__name__)
    params = {k: v for k, v in term.params.items() if not hasattr(v, "resolve")}
    print(f"  {name:24s} weight={term.weight:+8.4f} func={fn:28s} params={params}")
print("commands:", {k: (v.ranges.lin_vel_x, v.ranges.lin_vel_y, v.ranges.ang_vel_z,
                        v.rel_standing_envs, getattr(v, "rel_turn_in_place_envs", None),
                        getattr(v, "turn_in_place_slow_share", None),
                        getattr(v, "turn_in_place_slow_min", None),
                        getattr(v, "turn_in_place_slow_max", None), type(v).__name__)
                    for k, v in cfg.commands.items()})
print("metrics:", list(cfg.metrics.keys()))
print("terminations:", {k: v.params for k, v in cfg.terminations.items()})
print("actor distribution_cfg:", rl.actor.distribution_cfg)

r = cfg.rewards
w, t = want("track_angular_velocity.func")
check("track_angular_velocity.func", r["track_angular_velocity"].func.__name__, w)
check("track_angular_velocity std^2", r["track_angular_velocity"].params["std"] ** 2, *want("track_angular_velocity.std^2", 1e-9))
check("track_angular_velocity weight", r["track_angular_velocity"].weight, *want("track_angular_velocity.weight"))
check("track_linear_velocity std^2", r["track_linear_velocity"].params["std"] ** 2, *want("track_linear_velocity.std^2", 1e-9))
check("track_linear_velocity weight", r["track_linear_velocity"].weight, *want("track_linear_velocity.weight"))
for fine in ("track_yaw_fine", "track_lin_fine"):
    check(f"{fine} std^2", r[fine].params["std"] ** 2, *want(f"{fine}.std^2", 1e-9))
    check(f"{fine} weight", r[fine].weight, *want(f"{fine}.weight"))
    check(f"{fine} command_name", r[fine].params.get("command_name"), "twist")
# v5f: the fine yaw kernel sees a low-pass filtered yaw rate; the fine linear kernel is unchanged.
check("track_lin_fine func", r["track_lin_fine"].func.__name__, r["track_linear_velocity"].func.__name__)
check("track_yaw_fine func", r["track_yaw_fine"].func.__name__, *want("track_yaw_fine.func"))
check("track_yaw_fine tau", r["track_yaw_fine"].params.get("tau"), *want("track_yaw_fine.tau"))
if "stand_still.weight" in EXPECT:  # v5g
    check("stand_still weight", r["stand_still"].weight, *want("stand_still.weight"))
    check("stand_still std^2", r["stand_still"].params["std"] ** 2, *want("stand_still.std^2", 1e-9))
    check("stand_still command_threshold", r["stand_still"].params["command_threshold"], *want("stand_still.command_threshold"))
    check("stand_still command_name", r["stand_still"].params.get("command_name"), "twist")
check("air_time weight", r["air_time"].weight, *want("air_time.weight"))
check("air_time threshold_min", r["air_time"].params["threshold_min"], *want("air_time.threshold_min"))
check("air_time threshold_max", r["air_time"].params["threshold_max"], *want("air_time.threshold_max"))
check("stand_height weight", r["stand_height"].weight, *want("stand_height.weight"))
check("stand_height max_height", r["stand_height"].params["max_height"], *want("stand_height.max_height"))
check("foot_slip weight", r["foot_slip"].weight, *want("foot_slip.weight"))
check("rel_turn_in_place_envs", cfg.commands["twist"].rel_turn_in_place_envs, *want("rel_turn_in_place_envs"))
check("turn_in_place_slow_share", cfg.commands["twist"].turn_in_place_slow_share, *want("turn_in_place_slow_share"))
check("turn_in_place_slow_min", cfg.commands["twist"].turn_in_place_slow_min, *want("turn_in_place_slow_min"))
check("turn_in_place_slow_max", cfg.commands["twist"].turn_in_place_slow_max, *want("turn_in_place_slow_max", 1e-9))
check("slow_max == base bucket floor 0.4 * max|wz|",
      cfg.commands["twist"].turn_in_place_slow_max,
      0.4 * max(abs(cfg.commands["twist"].ranges.ang_vel_z[0]), abs(cfg.commands["twist"].ranges.ang_vel_z[1])), 1e-9)
check("init_std", rl.actor.distribution_cfg["init_std"], *want("init_std"))
# Pitfall guardrails from the handover (section 4) must hold for every version.
check("air_time weight < upright + pose", r["air_time"].weight < r["upright"].weight + r["pose"].weight, True)
check("low_height min_height", cfg.terminations["low_height"].params["min_height"], *want("low_height.min_height"))
check("fell_over limit deg", round(math.degrees(cfg.terminations["fell_over"].params["limit_angle"]), 3), *want("fell_over.limit_deg"))
check("foot_swing_height weight (stage 0) < 0", r["foot_swing_height"].weight < 0, True)
check("foot_clearance weight (stage 0) < 0", r["foot_clearance"].weight < 0, True)
check("timestep", cfg.sim.mujoco.timestep, *want("timestep"))
check("decimation", cfg.decimation, *want("decimation"))

print("\n=================== 2. unit tests on a fake env ===================")
from mjlab_microduck.tasks import openduck_velocity_env_cfg as duck_cfg  # noqa: E402

root_height_above_ground = duck_cfg.root_height_above_ground
stand_height_above_max = duck_cfg.stand_height_above_max
track_yaw_velocity = duck_cfg.track_yaw_velocity


class FakeEnv:
    def __init__(self, z, wz, cmd_z, lin=(0.0, 0.0), cmd_lin=(0.1, 0.0)):
        env = self

        class Data:
            root_link_pos_w = torch.tensor([[0.0, 0.0, z]])
            root_link_ang_vel_b = torch.tensor([[9.0, -7.0, wz]])  # roll/pitch must be ignored
            root_link_lin_vel_b = torch.tensor([[lin[0], lin[1], 0.0]])

        class Asset:
            data = Data()

        class Terrain:
            env_origins = torch.tensor([[0.0, 0.0, 0.0]])

        class Scene(dict):
            terrain = Terrain()

            def __getitem__(self, k):
                return {"robot": Asset(), "terrain": Terrain()}[k]

        class Cmd:
            def get_command(self, name):
                assert name == "twist"
                return torch.tensor([[cmd_lin[0], cmd_lin[1], cmd_z]])

        env.scene = Scene()
        env.command_manager = Cmd()


check("height at HOME", root_height_above_ground(FakeEnv(0.160, 0, 0)).item(), 0.160, 1e-6)
check("cost at 0.170 (below cap)", stand_height_above_max(FakeEnv(0.170, 0, 0)).item(), 0.0, 1e-9)
check("cost at 0.172 (cap)", stand_height_above_max(FakeEnv(0.172, 0, 0)).item(), 0.0, 1e-9)
check("cost at 0.190 is positive (paired with a negative weight)",
      stand_height_above_max(FakeEnv(0.190, 0, 0)).item(), 0.018**2, 1e-9)
check("cost at 0.140 (crouch: not penalised here)", stand_height_above_max(FakeEnv(0.140, 0, 0)).item(), 0.0, 1e-9)
std = math.sqrt(0.50)
check("yaw track: perfect", track_yaw_velocity(FakeEnv(0.16, 1.0, 1.0), std, "twist").item(), 1.0, 1e-6)
check("yaw track: still vs cmd 1.0", track_yaw_velocity(FakeEnv(0.16, 0.0, 1.0), std, "twist").item(), math.exp(-1.0 / 0.5), 1e-6)
check("yaw track: half tracking", track_yaw_velocity(FakeEnv(0.16, 0.5, 1.0), std, "twist").item(), math.exp(-0.25 / 0.5), 1e-6)

if "stand_still.weight" in EXPECT:  # v5g: stand-still objective, gated on a zero command
    std_s = math.sqrt(want("stand_still.std^2")[0])
    thr = want("stand_still.command_threshold")[0]
    check("stand_still: at rest under a zero command",
          duck_cfg.stand_still(FakeEnv(0.16, 0.0, 0.0, cmd_lin=(0.0, 0.0)), std_s, "twist", thr).item(), 1.0, 1e-6)
    check("stand_still: 0.05 m/s creep under a zero command",
          duck_cfg.stand_still(FakeEnv(0.16, 0.0, 0.0, lin=(0.05, 0.0), cmd_lin=(0.0, 0.0)), std_s, "twist", thr).item(),
          math.exp(-1.0), 1e-6)
    check("stand_still: 0.05 rad/s yaw under a zero command",
          duck_cfg.stand_still(FakeEnv(0.16, 0.05, 0.0, cmd_lin=(0.0, 0.0)), std_s, "twist", thr).item(), math.exp(-1.0), 1e-6)
    check("stand_still: not scored under a moving command",
          duck_cfg.stand_still(FakeEnv(0.16, 1.0, 0.0, lin=(0.3, 0.2)), std_s, "twist", thr).item(), 1.0, 1e-6)

# v5f: the fine yaw kernel sees a low-pass filtered yaw rate. The fake env carries the counters
# the filter reads; step() calls the filter once, as the reward manager does every env step.
TAU = want("track_yaw_fine.tau")[0]
has_filter = hasattr(duck_cfg, "yaw_rate_filtered")
check("filter functions present iff tau is set", has_filter == (TAU is not None), True)
if has_filter:
    std_fine = math.sqrt(want("track_yaw_fine.std^2")[0])

    class FilterEnv:
        def __init__(self, n, dt=0.02):
            self.step_dt, self.common_step_counter = dt, 0
            self.episode_length_buf = torch.ones(n, dtype=torch.long)

            class Data:
                root_link_ang_vel_b = torch.zeros(n, 3)

            class Asset:
                data = Data()

            class Scene(dict):
                def __getitem__(self, key):
                    return Asset()

            class Cmd:
                command = torch.zeros(n, 3)

                def get_command(self, name):
                    return Cmd.command

            self.scene, self.command, self.command_manager = Scene(), Cmd.command, Cmd()
            self.wz = Data.root_link_ang_vel_b

        def step(self, wz):
            self.wz[:, 2] = torch.tensor(wz, dtype=torch.float32)
            self.common_step_counter += 1
            self.episode_length_buf += 1
            self.last = duck_cfg.yaw_rate_filtered(self, TAU)

    env = FilterEnv(4)
    for k in range(200):
        env.step([1.0, -1.0, 1.0, -1.0] if k % 2 == 0 else [-1.0, 1.0, -1.0, 1.0])
    f = env.last.clone()
    r_inst = track_yaw_velocity(env, std_fine, "twist")[0].item()
    r_filt = duck_cfg.track_yaw_velocity_filtered(env, std_fine, "twist", TAU)[0].item()
    print(f"filter: +/-1 rad/s step oscillation -> {[round(v, 4) for v in f.tolist()]}; fine yaw kernel value "
          f"instantaneous {r_inst:.2e} vs filtered {r_filt:.3f}")
    check("filter suppresses step oscillation (|value| < 0.06)", bool((f.abs() < 0.06).all()), True)
    check("filter: a second call in the same step returns the same value",
          bool(torch.equal(f, duck_cfg.yaw_rate_filtered(env, TAU))), True)
    env.step([1.0, -1.0, 1.0, -1.0])
    check("filter advances on the next step", bool(not torch.equal(f, env.last)), True)
    env = FilterEnv(3)
    for _ in range(200):
        env.step([0.3, 0.3, 0.3])
    check("filter converges to a constant rate", bool((env.last - 0.3).abs().max() < 1e-4), True)
    env.common_step_counter += 1
    env.episode_length_buf += 1
    env.episode_length_buf[1] = 1  # env 1: first step after a reset
    env.wz[:, 2] = torch.tensor([0.3, 0.9, 0.3])
    f = duck_cfg.yaw_rate_filtered(env, TAU)
    check("filter restarts from the measured rate on the first step of an episode",
          abs(f[1].item() - 0.9) < 1e-6 and abs(f[0].item() - 0.3) < 1e-6, True)
    env.command[:, 2] = torch.tensor([0.3, 0.9, 0.0])
    r = duck_cfg.track_yaw_velocity_filtered(env, std_fine, "twist", TAU)
    want_r = torch.exp(-torch.tensor([0.0, 0.0, 0.09]) / std_fine**2)
    print(f"     filtered kernel values {[round(v, 4) for v in r.tolist()]} (want {[round(v, 4) for v in want_r.tolist()]})")
    check("filtered kernel = exp(-e^2/std^2) of the filtered rate", bool((r - want_r).abs().max() < 1e-3), True)

print("\n=================== 3. real env smoke (32 envs, CPU, scripted actions) ===================")
env_cfg = load_env_cfg(TASK)
env_cfg.scene.num_envs = 32
env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
opt = env.sim.model.opt
print(f"compiled model: timestep={opt.timestep.flatten()[0].item()} iterations={opt.iterations} "
      f"ls_iterations={opt.ls_iterations} solver={int(opt.solver)} integrator={int(opt.integrator)} cone={int(opt.cone)}")
names = list(env.reward_manager.active_terms)
print("reward manager terms:", names)
print("metric manager terms:", list(env.metrics_manager.active_terms))
robot = env.scene["robot"]
env.reset()
z0 = (robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]).mean().item()


def raw_values():
    """Raw (unweighted) per-term values: _step_reward holds weight * value (per second)."""
    out = {}
    for i, name in enumerate(names):
        w = env.reward_manager.get_term_cfg(name).weight
        out[name] = env.reward_manager._step_reward[:, i] / w if w != 0 else torch.zeros(32)
    return out


def trunk_z():
    return (robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]).mean().item()


W_STAND = env.reward_manager.get_term_cfg("stand_height").weight
n_steps = 150
for _ in range(n_steps):
    env.step(torch.zeros(32, 14))
raw = raw_values()
print(f"zero-action stand: mean trunk height t0={z0:.4f} -> after {n_steps} steps={trunk_z():.4f} m, "
      f"non-finite reward terms={sum(int((~torch.isfinite(v)).sum()) for v in raw.values())}")
for name in names:
    w = env.reward_manager.get_term_cfg(name).weight
    v = raw[name].mean().item()
    print(f"  {name:24s} value={v:+.6f}  weight={w:+.3f}  per-second={v * w:+.4f}")
check("stand_height ~ 0 at HOME", raw["stand_height"].mean().item(), 0.0, 1e-5)
check("track_angular_velocity in [0,1]", bool(((raw["track_angular_velocity"] >= 0) & (raw["track_angular_velocity"] <= 1)).all()), True)
check("no non-finite rewards", sum(int((~torch.isfinite(v)).sum()) for v in raw.values()), 0)
# Sign guard (omni_v1 lesson): penalties return non-negative costs, rewards non-negative values,
# so that weight * value never rewards the behaviour it is meant to punish.
penalties = [n for n in names if env.reward_manager.get_term_cfg(n).weight < 0]
rewards = [n for n in names if env.reward_manager.get_term_cfg(n).weight > 0]
check("penalty terms return non-negative costs", all(bool((raw[n] >= -1e-9).all()) for n in penalties), True)
check("reward terms return non-negative values", all(bool((raw[n] >= -1e-9).all()) for n in rewards), True)
check("stand_height weighted contribution <= 0", bool(((raw["stand_height"] * W_STAND) <= 1e-6).all()), True)

# Straighten the legs (knee angle decreases from the HOME 78 deg bend): a taller stance must trigger
# the cap, a deeper crouch must not.
act = torch.zeros(32, 14)
act[:, 3] = -0.20   # left_knee  (HOME 1.368 -> straight leg is 0)
act[:, 12] = -0.20  # right_knee (HOME 1.379)
for _ in range(100):
    env.step(act)
z_tall = trunk_z()
cost_tall = raw_values()["stand_height"].mean().item()
print(f"straighter-leg stance: mean trunk height={z_tall:.4f} m, stand_height cost={cost_tall:+.6f} "
      f"(reward {cost_tall * W_STAND:+.4f}/s)")
if z_tall > 0.175:
    check("cap active above 0.175 m (cost > 0, reward < 0)", (cost_tall > 1e-6) and (cost_tall * W_STAND < 0), True)
else:
    check("cap inactive below 0.172 m", (cost_tall == 0.0) or (z_tall > 0.172), True)

act[:, 3] = 0.20   # deeper knee bend
act[:, 12] = 0.20
for _ in range(100):
    env.step(act)
z_crouch = trunk_z()
cost_crouch = raw_values()["stand_height"].mean().item()
print(f"deeper-crouch stance: mean trunk height={z_crouch:.4f} m, stand_height cost={cost_crouch:+.6f}")
check("cap inactive when crouched", cost_crouch, 0.0, 1e-9)

# v5e: command sampler statistics. Pure resampling (init_velocity_prob = 0), no stepping.
term = env.command_manager.get_term("twist")
cmd_cfg = cfg.commands["twist"]
check("command term class", type(term).__name__, *want("command_class"))
rows = []
for _ in range(400):
    term._resample_command(torch.arange(term.num_envs, device=term.device))
    rows.append(torch.cat([term.vel_command_b, term.is_standing_env.unsqueeze(1)], dim=1))
samp = torch.cat(rows)
floor = cmd_cfg.turn_in_place_slow_max
hi = max(abs(cmd_cfg.ranges.ang_vel_z[0]), abs(cmd_cfg.ranges.ang_vel_z[1]))
# Bucket members (slow or fast) are the envs with exactly zero linear command; a uniform
# sample is never exactly (0, 0), so the yaw magnitude is not part of the test here.
bucket = (samp[:, 0] == 0.0) & (samp[:, 1] == 0.0)
bucket_yaw = samp[bucket, 2]
mag = bucket_yaw.abs()
slow = mag < floor - 1e-6
print(f"command sampler over {len(samp)} resamples: turn-in-place bucket {bucket.float().mean().item():.3f} "
      f"(cfg {cmd_cfg.rel_turn_in_place_envs}), slow share of bucket {slow.float().mean().item():.3f} "
      f"(cfg {cmd_cfg.turn_in_place_slow_share}), slow |wz| {mag[slow].min().item():.3f}~{mag[slow].max().item():.3f}, "
      f"fast |wz| {mag[~slow].min().item():.3f}~{mag[~slow].max().item():.3f}, "
      f"slow +/- {int((bucket_yaw[slow] > 0).sum())}/{int((bucket_yaw[slow] < 0).sum())}, "
      f"fast +/- {int((bucket_yaw[~slow] > 0).sum())}/{int((bucket_yaw[~slow] < 0).sum())}")
check("bucket fraction ~ rel_turn_in_place_envs (+-0.02)",
      abs(bucket.float().mean().item() - cmd_cfg.rel_turn_in_place_envs) <= 0.02, True)
check("slow share ~ cfg (+-0.05)", abs(slow.float().mean().item() - cmd_cfg.turn_in_place_slow_share) <= 0.05, True)
check("slow |wz| inside [slow_min, slow_max)",
      bool(((mag[slow] >= cmd_cfg.turn_in_place_slow_min - 1e-6) & (mag[slow] < floor + 1e-6)).all()), True)
check("fast |wz| inside [slow_max, max|wz|]",
      bool(((mag[~slow] >= floor - 1e-6) & (mag[~slow] <= hi + 1e-6)).all()), True)
check("bucket envs are not standing envs", bool((samp[bucket, 3] == 0).all()), True)
check("both turn directions in the slow and the fast bucket",
      bool(((bucket_yaw[slow] > 0).any() and (bucket_yaw[slow] < 0).any()
            and (bucket_yaw[~slow] > 0).any() and (bucket_yaw[~slow] < 0).any())), True)
check("commands outside the bucket keep their sampled values",
      bool(((samp[~bucket, :3] != 0.0).any(dim=1)).all()), True)
env.close()

print("\n=================== RESULT ====================")
print("ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED: {FAILS}")
raise SystemExit(0 if not FAILS else 1)
