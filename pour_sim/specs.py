"""Geometry, workspace, and task constants for PiperX + wrist-mounted Orbbec Gemini 305 pick-and-pour.

Units: meters, kilograms, seconds, radians; liquid volumes in microliters (uL).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

UL = 1e-9  # cubic meters per microliter

# AgileX PiPER-X 6-DoF arm + AGX parallel 2F gripper (prismatic half-opening in meters)
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
GRIPPER_JOINTS = (
    "gripper_joint1",  # actuated half-opening in [0.0, 0.05] m (0 = closed, 0.05 = 100 mm open)
    "gripper_joint2",  # equality-coupled mimic = -gripper_joint1
)
GRIPPER_OPEN = 0.05
GRIPPER_CLOSED = 0.0
# Working half-opening range for 29.4 mm OD tubes (total aperture = 2 * cmd):
#   - Open:   0.032 m (64 mm gap -> ~17 mm clearance per side, clear of 65 mm rack)
#   - Closed: 0.010 m (20 mm target -> clamps firmly onto 29.4 mm tube via rubber pads)
GRIPPER_CMD_OPEN = 0.035
GRIPPER_CMD_OPEN_SIDE = 0.032
GRIPPER_CMD_CLOSED = 0.010
GRIPPER_GRASP_SITE_Z = 0.121  # gripper_base +z distance to pinch center between rubber pads


def gripper_joint_positions(half_opening: float) -> tuple[float, float]:
    """AGX parallel gripper driver and equality-coupled mimic positions (meters)."""
    h = float(min(max(half_opening, 0.0), 0.05))
    return h, -h


# ----------------------------------------------------------------------------------------------
# Containers
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ContainerSpec:
    """Inner geometry of a cylindrical liquid container, measured from its lowest inner point."""

    radius: float
    depth: float
    cone_height: float = 0.0

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2

    def volume_at_height(self, h: float) -> float:
        h = min(max(h, 0.0), self.depth)
        if self.cone_height > 0.0:
            hc = self.cone_height
            if h <= hc:
                return self.area * hc / 3.0 * (h / hc) ** 3 / UL
            return (self.area * hc / 3.0 + self.area * (h - hc)) / UL
        return self.area * h / UL

    def height_of_volume(self, volume_ul: float) -> float:
        v = max(volume_ul, 0.0) * UL
        if self.cone_height > 0.0:
            vc = self.area * self.cone_height / 3.0
            if v <= vc:
                return self.cone_height * (v / vc) ** (1.0 / 3.0)
            return self.cone_height + (v - vc) / self.area
        return v / self.area

    @property
    def capacity_ul(self) -> float:
        return self.volume_at_height(self.depth)

    def inside_xy(self, dx: float, dy: float, margin: float = 0.0) -> bool:
        return math.hypot(dx, dy) <= self.radius - margin


# Source: 1 dynamic 50 mL conical Falcon tube randomly seated in 1 of 3 holes of the 65 mm rack.
TUBE_50ML = ContainerSpec(radius=0.0135, depth=0.114, cone_height=0.020)
TUBE_WALL = 0.0012
TUBE_OUTER_RADIUS = TUBE_50ML.radius + TUBE_WALL  # 14.7 mm (29.4 mm OD)
TUBE_TIP_THICKNESS = 0.001                        # bottom thickness below inner floor
TUBE_TOTAL_HEIGHT = TUBE_TIP_THICKNESS + TUBE_50ML.depth  # 115.0 mm
TUBE_MASS_KG = 0.042                              # ~13 g Falcon tube + ~29 g water
TUBE_COM_Z = 0.048                                # low-weighted by water

N_SLOTS = 3
N_TUBES = 1
SLOTS = tuple(f"slot_{i}" for i in range(1, N_SLOTS + 1))
TUBES = ("tube_1",)
TUBE_NAME = "tube_1"

# 3D-printed 65 mm rack (`tube_rack_65mm.stl`)
TUBE_RACK_PITCH = 0.065
TUBE_RACK_BASE = 0.0045                           # matches 4.5 mm STL floor surrounding centering dimple
TUBE_RACK_LOWER_DECK_Z = 0.022                    # lower guide deck catches conical bottom
TUBE_RACK_UPPER_DECK_Z = 0.060                    # upper guide deck holds tube vertical
TUBE_RACK_SLOT_HALF = 0.0182                      # 36.4 mm throat -> 3.5 mm radial clearance around 29.4 mm tube
TUBE_RACK_HALF = (0.090, 0.024)
TUBE_REST_Z = 0.0045                              # world z of tube bottom tip when seated in rack
TUBE_GRASP_HEIGHT = 0.092                         # nominal world z of grasp_center for tube grasp

# Destination: 3D-printed dish (`pour_dish_70mm.stl`), 70 mm OD x 45 mm tall (73 mm base collar).
DISH = ContainerSpec(radius=0.033, depth=0.042)
DISH_WALL = 0.002
DISH_FLOOR_Z = 0.003
DISH_HEIGHT = DISH_FLOOR_Z + DISH.depth

# 3D-printed PLA filament color (#FC9A32) for both tube_rack_65mm.stl and pour_dish_70mm.stl
PRINTED_ORANGE_HEX = "#FC9A32"
PRINTED_ORANGE_RGB = (252.0 / 255.0, 154.0 / 255.0, 50.0 / 255.0)  # (0.9882, 0.6039, 0.1961)

# Clear water visual parameters
WATER_RGB = (0.86, 0.93, 0.98)
WATER_ALPHA = 0.22
STREAM_ALPHA = 0.42
LIQUID_COLORS = {"water": WATER_RGB}
COLORS = ("water",)
LIQUID_ALPHA = WATER_ALPHA

# Task pouring constants (pick -> lift -> transfer -> tilt & pour)
DEFAULT_TUBE_VOLUME_UL = 30000.0   # 30 mL nominal water fill
POUR_SUCCESS_FRACTION = 0.80       # >= 80% of initial water volume poured into dish
POUR_MAX_RATE_UL_S = 18000.0       # ~18 mL/s full-tilt flow rate (drains 30 mL in ~1.8-2.5 s)
POUR_MAX_SPILL_FRACTION = 0.10     # <= 10% spilled for clean success

# Wrist-mounted Orbbec Gemini 305 nominal specs (94 deg H x 68 deg V RGB, 88 deg H x 65 deg V Depth, 16:10)
GEMINI305_FOVY_DEG = 68.0
GEMINI305_RGB_SIZE = (256, 160)    # (width, height), 16:10 native aspect (1280x800 / 5)
GEMINI305_DEPTH_MIN_M = 0.055      # 4 cm min, 7 cm ideal stereo range
GEMINI305_DEPTH_MAX_M = 1.20
GEMINI305_DEPTH_SCALE = 10000.0    # uint16 units per meter (0.1 mm resolution; 0 = invalid)

# Diagnostic external overhead camera (visualization only, never used by policy)
C920_FOVY_DEG = 43.31
OVERHEAD_CAM_POS = (0.36, 0.0, 0.98)
OVERHEAD_CAM_TARGET = (0.36, 0.0, 0.05)

# ----------------------------------------------------------------------------------------------
# PiperX 65 mm printed-rack workspace layout (r = 0.46 m, +-24 deg, fixed 15 deg downward pitch)
# ----------------------------------------------------------------------------------------------
SHARED_RACK_RADIUS = 0.46
SHARED_RACK_THETA_DEG = -24.0
SHARED_DISH_RADIUS = 0.46
SHARED_DISH_THETA_DEG = 24.0
SHARED_TUBE_RACK_PITCH = 0.065                    # 65 mm pitch (`tube_rack_65mm.stl`)
SHARED_TUBE_RACK_HALF = (0.090, 0.024)            # 180 x 48 mm footprint
SHARED_OVERHEAD_CAM_POS = (0.36, 0.0, 0.98)
SHARED_OVERHEAD_CAM_TARGET = (0.36, 0.0, 0.05)

SHARED_WORKSPACE_LOW = (0.14, -0.36, 0.085)
SHARED_WORKSPACE_HIGH = (0.56, 0.36, 0.32)
WORKSPACE_LOW = SHARED_WORKSPACE_LOW
WORKSPACE_HIGH = SHARED_WORKSPACE_HIGH

SIDE_PITCH_RAD = math.radians(15.0)               # fixed 15 deg downward wrist pitch (vertical finger pads + 25-40 deg J4 margin)
SIDE_YAW_RANGE = (-0.95, 0.95)                    # rad (~-54..+54 deg) horizontal approach heading
SIDE_ROLL_RANGE = (0.0, 2.25)                     # rad (0..129 deg) pure wrist roll for pouring
YAW_RANGE = SIDE_YAW_RANGE
TILT_RANGE = SIDE_ROLL_RANGE

SIDE_GRASP_HEIGHT = 0.095                         # world z of grasp_center for 15-deg pitched side-grasp
SIDE_POUR_HEIGHT = 0.155                          # world z of grasp_center for roll-pour over dish

# Elevated ready pose so Gemini 305 (94x68 deg) sees BOTH the 3-hole rack (+ tube) AND dish at t=0
SHARED_READY_SIDE_POS = (0.225, 0.0, 0.255)
SHARED_READY_SIDE_YAW = 0.0
SHARED_READY_SIDE_ROLL = 0.0
SHARED_READY_TOPDOWN_POS = SHARED_READY_SIDE_POS
SHARED_READY_TOPDOWN_YAW = SHARED_READY_SIDE_YAW
READY_EE_POS = SHARED_READY_SIDE_POS
READY_EE_YAW = SHARED_READY_SIDE_YAW
READY_EE_TILT = SHARED_READY_SIDE_ROLL


def slot_xy(slot_index: int, pitch: float = SHARED_TUBE_RACK_PITCH) -> tuple[float, float]:
    """Rack-frame (x, y) center of slot 0..2; slot 0 is at -x (left as seen from front of bench)."""
    return ((slot_index - (N_SLOTS - 1) / 2.0) * pitch, 0.0)


# Alias retained for compatibility with STL export scripts
tube_xy = slot_xy
