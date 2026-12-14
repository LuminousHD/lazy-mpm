"""Isaac Lab articulation config for the 5-joint SO-101 excavator.  Import only inside an Isaac Lab app.

Written against Isaac Lab 3.0 (release/3.0.0). The URDF is converted to USD on first spawn and cached.
"""
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim.converters import UrdfConverterCfg

from fossor_sim import EXCAVATOR_URDF

# STS3215 joint model from TheRobotStudio's MuJoCo SO-101 (Simulation/SO101/joints_properties.xml,
# adapted from Open Duck Mini): kp 17.8 N.m/rad, damping 0.6, armature 0.028, friction loss 0.052 N.m,
# force range +-3.35 N.m. Starting values only; fit them to a servo sweep log before deployment and
# randomise them during training.
STS3215 = dict(stiffness=17.8, damping=0.60, armature=0.028, friction=0.052, joint_effort_limit=3.35)

SO101_EXCAVATOR_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=EXCAVATOR_URDF,
        fix_base=True,
        merge_fixed_joints=False,            # keep the bucket_tip frame
        collision_type="Convex Decomposition",   # the bucket is concave; a single hull would fill its mouth
        self_collision=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=STS3215["stiffness"], damping=STS3215["damping"]),
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 1.2,      # stick hanging down and slightly forward
            "bucket": 0.6,          # bucket curled ~35 deg (carry)
        },
    ),
    actuators={
        "sts3215": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "bucket"],
            stiffness=STS3215["stiffness"],
            damping=STS3215["damping"],
            armature=STS3215["armature"],
            friction=STS3215["friction"],
            joint_effort_limit=STS3215["joint_effort_limit"],
        ),
    },
)
