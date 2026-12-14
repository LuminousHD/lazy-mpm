"""Joint convention mapping between the sim (URDF, radians) and the real arm (LeRobot so101_excavator, degrees).

LeRobot (use_degrees=True) reports each joint in degrees with 0 at the middle of the calibrated range.
The URDF uses TheRobotStudio's "new calibration" (0 = middle of range) for the four arm joints, and the CAD pose
(floor at right angles to the stick) for the bucket.

    lerobot_deg = SIGN * degrees(q_urdf) + OFFSET_DEG

ESTIMATES until the zero-pose reading on the real arm: signs +1, arm offsets 0,
bucket offset +27 deg (the middle of the CAD clear range -128..+74 is -27 deg in URDF terms).
"""
import math

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "bucket")
SIGN = {j: 1.0 for j in JOINTS}
OFFSET_DEG = {"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0, "bucket": 27.0}
MEASURED = False   # flip to True once SIGN/OFFSET_DEG come from the real arm


def urdf_to_lerobot(q_rad: dict) -> dict:
    return {j: SIGN[j] * math.degrees(q_rad[j]) + OFFSET_DEG[j] for j in JOINTS}


def lerobot_to_urdf(q_deg: dict) -> dict:
    return {j: math.radians((q_deg[j] - OFFSET_DEG[j]) / SIGN[j]) for j in JOINTS}
