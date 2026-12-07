"""Bilateral (left-right) symmetry augmentation for the 51-D Open Duck Mini V2 standup env.

Actor observation layout (51-dim flat tensor):
    [0:3]   base_ang_vel      (roll, pitch, yaw)
    [3:6]   projected_gravity (gx, gy, gz)
    [6:20]  joint_pos_rel     (14 joints, relative to home)
    [20:34] joint_vel         (14 joints)
    [34:48] last_action       (14 joints)
    [48:51] twist command     (lin_vel_x, lin_vel_y, ang_vel_z)

Joint sign conventions verified on open_duck_mini_v2_standup.xml:
    0: left_hip_yaw    (-1)    9:  right_hip_yaw   (-1)
    1: left_hip_roll   (-1)    10: right_hip_roll  (-1)
    2: left_hip_pitch  (-1)    11: right_hip_pitch (-1)
    3: left_knee       (+1)    12: right_knee      (+1)
    4: left_ankle      (+1)    13: right_ankle     (+1)
    5: neck_pitch      (+1)
    6: head_pitch      (+1)
    7: head_yaw        (-1)
    8: head_roll       (-1)
"""

import torch
from tensordict import TensorDict

OPENDUCK_SYMMETRY_CFG = {
    "use_data_augmentation": False,
    "use_mirror_loss": True,
    "mirror_loss_coeff": 0.5,
    "data_augmentation_func": "mjlab_microduck.tasks.openduck_symmetry.openduck_standup_symmetry",
}

_JOINT_PERM: list[int] = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]
_JOINT_SIGN: list[float] = [
    -1.0, -1.0, -1.0, 1.0, 1.0,
    1.0, 1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0, 1.0, 1.0,
]

_OBS_PERM: list[int] = (
    [0, 1, 2]
    + [3, 4, 5]
    + [6 + j for j in _JOINT_PERM]
    + [20 + j for j in _JOINT_PERM]
    + [34 + j for j in _JOINT_PERM]
    + [48, 49, 50]
)

_OBS_SIGN: list[float] = (
    [-1.0, 1.0, -1.0]
    + [1.0, -1.0, 1.0]
    + _JOINT_SIGN
    + _JOINT_SIGN
    + _JOINT_SIGN
    + [1.0, -1.0, -1.0]
)

_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_tensors(device: torch.device):
    if device not in _cache:
        _cache[device] = (
            torch.tensor(_OBS_PERM, dtype=torch.long, device=device),
            torch.tensor(_OBS_SIGN, dtype=torch.float32, device=device),
            torch.tensor(_JOINT_PERM, dtype=torch.long, device=device),
            torch.tensor(_JOINT_SIGN, dtype=torch.float32, device=device),
        )
    return _cache[device]


def openduck_standup_symmetry(
    env,
    obs: TensorDict | None,
    actions: torch.Tensor | None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Mirror 51-D observations and 14-D actions across the sagittal plane."""
    del env
    aug_obs: TensorDict | None = None
    aug_actions: torch.Tensor | None = None

    if obs is not None:
        actor_orig: torch.Tensor = obs["actor"]
        obs_perm, obs_sign, _, _ = _get_tensors(actor_orig.device)
        actor_sym = actor_orig[:, obs_perm] * obs_sign
        critic_orig: torch.Tensor = obs["critic"]
        aug_obs = TensorDict(
            {
                "actor": torch.cat([actor_orig, actor_sym], dim=0),
                "critic": torch.cat([critic_orig, critic_orig], dim=0),
            },
            batch_size=[actor_orig.shape[0] * 2],
            device=actor_orig.device,
        )

    if actions is not None:
        _, _, act_perm, act_sign = _get_tensors(actions.device)
        actions_sym = actions[:, act_perm] * act_sign
        aug_actions = torch.cat([actions, actions_sym], dim=0)

    return aug_obs, aug_actions
