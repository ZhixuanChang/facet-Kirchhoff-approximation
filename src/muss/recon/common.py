# -*- coding: utf-8 -*-
#######################################################################################################################
# Copyright (C) Robotics and Acoutic Imaging Laboratory, School of Mechanical Engineering, Zhejiang University
#######################################################################################################################
# File Name    : common.py
# File ID      : MUSS.RECON.COMMON
# Description  : Common block for ultrasonic image reconstruction.
#
# Current Ver  : v0.1.4
# Author       : Chang, Zhixuan
#      ______   _        _
#     |____  / | |      |@| __    __
#         / /  | |____   _  \ \__/ / ~    ~  _____   ______
#        / /   |  __  \ / \  \ ** / | |  | |/  _ `\ /  __, \
#      _/ /___ | |  | | | |  / __ \ | \__/ || |_| | | |  | |
#     |_______||_|  |_| |_| /_/  \_\ \____/ \_____,\|_|  |_|
# Update Time  : 2026-08-30
# Update Note  : Correct the intf_pos docstring: shape (Ni, 2) whose rows
#                are the (x, z) coordinates of the interface points of
#                the single two-layer interface, matching what the Snell
#                delay path in fmc2d_das consumes.
#
# History Ver  : v0.1.3
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-26
# Update Note  : Make Medium multi-layer capable: c becomes a list of
#                per-layer speeds of sound (default_factory to satisfy
#                the dataclass mutable-default rule); probe_pos and
#                intf_pos are added for the upcoming layered Snell
#                paths and default to None (unset) for now.
#
# History Ver  : v0.1.2
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-26
# Update Note  : Convert Probe/Medium/ImageGrid to standard dataclass
#                field declarations (slots=True); drops the manual
#                __init__ that left @dataclass field-less.
#
# History Ver  : v0.1.1
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-24
# Update Note  : Add Probe.width field (element width, in m) required by the
#                F-number aperture mask (see fmc2d_das._cal_mask_fmc2d).
#
# History Ver  : v0.1.0
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-22
# Update Note  : Create file (Initial Version)
#
# History Ver  : <NA>
# Author       : <NA>
# Update Time  : <NA>
# Update Note  : <NA>
#
#######################################################################################################################

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray

@dataclass(slots=True)
class Probe:
    pitch: float = 0.6e-3
    Nelements: int = 64
    fc: float = 5.0e6
    fs: float = 50.0e6
    bandwidth: float = 0.6
    width: float = 0.5e-3

@dataclass(slots=True)
class Medium:
    """
    Description the global medium parameters.

    Global Cartesian coordinate is used to descripe the imaging scene. The origin is set to the incident intersection
      point between the center beam line in wedge and the specimen.

    # Properties
    - c: a list contains speed of sound in the medium. Each element corresponds to a specific layer. When the length is
        1, it means the simulation is implemented in homogeneous medium. When the length is 2 or longer, it means the
        simulation is implemented in layered medium.
    - probe_pos: the pose of the probe, represented by a three-element vector. The first element is x-coordinate, the
        second is z-coordinate, and the last is the tilted angle.
    - intf_pos: the interface between the two layers sampled by a set of points. The shape is (Ni, 2), where each row
        is the (x, z) coordinate of one interface point.
    """
    c: list[float] = field(default_factory=lambda: [1500.0])
    probe_pos: NDArray[np.float64] | None = None
    intf_pos: NDArray[np.float64] | None = None

@dataclass(slots=True)
class ImageGrid:
    hx: float = 40.0e-3
    hz: float = 30.0e-3
    dx: float = 0.1e-3
    dz: float = 0.1e-3
    px: float = 0.0e-3
    pz: float = 15.0e-3
