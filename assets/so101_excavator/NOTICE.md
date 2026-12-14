# Third-party files

`so101_excavator.urdf` is generated from `Simulation/SO101/so101_new_calib.urdf` in
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache License 2.0), modified by
`build_urdf.py` (gripper removed, wrist roll replaced by the bucket joint, new wrist and bucket links, joint limits).

These meshes are copied unchanged from `Simulation/SO101/assets/` of that repository (Apache License 2.0):
`base_motor_holder_so101_v1.stl`, `base_so101_v2.stl`, `motor_holder_so101_base_v1.stl`,
`motor_holder_so101_wrist_v1.stl`, `rotation_pitch_so101_v1.stl`, `sts3215_03a_v1.stl`,
`under_arm_so101_v1.stl`, `upper_arm_so101_v1.stl`, `waveshare_mounting_plate_so101_v2.stl`.

`stick_80mm.stl`, `motor_holder_og.stl`, `bucket_M_55x55x41.stl` and `bucket_servo.stl` come from
`cad/bucket` (see `cad/bucket/source/vendor/NOTICE.md` for the parts of those derived from TheRobotStudio's CAD),
scaled to metres.
