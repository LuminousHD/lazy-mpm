"""Fossor Fossor simulation package: robot asset config, kinematics and calibration shared by sim and real arm."""
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.abspath(os.path.join(PKG_DIR, "..", "assets"))
EXCAVATOR_URDF = os.path.join(ASSETS_DIR, "so101_excavator", "so101_excavator.urdf")
