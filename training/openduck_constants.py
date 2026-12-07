"""Open Duck Mini V2 robot constants for mjlab (MuJoCo Warp)."""

import os
from pathlib import Path
import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

_ROBOT_DIR: Path = Path(os.path.dirname(__file__)) / "open_duck_mini_v2"
OPENDUCK_STANDUP_XML: Path = _ROBOT_DIR / "open_duck_mini_v2_standup.xml"

assert OPENDUCK_STANDUP_XML.exists(), f"XML not found: {OPENDUCK_STANDUP_XML}"


def get_openduck_standup_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(OPENDUCK_STANDUP_XML))


HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.161),
    joint_pos={
        "left_hip_yaw": 0.002,
        "left_hip_roll": 0.053,
        "left_hip_pitch": -0.63,
        "left_knee": 1.368,
        "left_ankle": -0.784,
        "neck_pitch": 0.0,
        "head_pitch": 0.0,
        "head_yaw": 0.0,
        "head_roll": 0.0,
        "right_hip_yaw": -0.003,
        "right_hip_roll": -0.065,
        "right_hip_pitch": 0.635,
        "right_knee": 1.379,
        "right_ankle": -0.796,
    },
    joint_vel={".*": 0.0},
)

# XML already defines exact contype/conaffinity/condim/friction on all collision geoms:
#   - left_foot_bottom_tpu / right_foot_bottom_tpu: condim=3, friction=1.0
#   - body_floor_collision (trunk/head/thigh/shin): condim=3, friction=0.4
OPENDUCK_ACTUATORS = XmlActuatorCfg(target_names_expr=(r".*",))

OPENDUCK_STANDUP_ROBOT_CFG = EntityCfg(
    spec_fn=get_openduck_standup_spec,
    init_state=HOME_FRAME,
    collisions=(),
    articulation=EntityArticulationInfoCfg(
        actuators=(OPENDUCK_ACTUATORS,),
        soft_joint_pos_limit_factor=0.90,
    ),
)
