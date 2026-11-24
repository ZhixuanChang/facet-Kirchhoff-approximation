# -*- coding: utf-8 -*-
#######################################################################################################################
# Copyright (C) Robotics and Acoutic Imaging Laboratory, School of Mechanical Engineering, Zhejiang University
#######################################################################################################################
# File Name    : fmc2d_das.py
# File ID      : muss.recon.fmc2d_das
# Description  : Ultrasonic image reconstruction algorithms.
#
# Current Ver  : v0.7.0
# Author       : Chang, Zhixuan
#      ______   _        _
#     |____  / | |      |@| __    __
#         / /  | |____   _  \ \__/ / ~    ~  _____   ______
#        / /   |  __  \ / \  \ ** / | |  | |/  _ `\ /  __, \
#       _/ /___ | |  | | | |  / __ \ | \__/ || |_| | | |  | |
#     |_______||_|  |_| |_| /_/  \_\ \____/ \_____,\|_|  |_|
# Update Time  : 2026-09-26
# Update Note  : Rework the standalone specific-mode imaging chain
#                into the muss handle style: the public entry points
#                are now fmc2d_das_specific_mode_create (Fmc2dDasSpecific-
#                ModeParam -> Fmc2dDasSpecificModeHandle; computes the
#                incident/scattered delay tables selected by
#                mode_i/mode_s in {"direct", "halfskip"} -- homogeneous
#                vs layered by len(c) -- plus the optional spread_angle
#                coverage masks) and fmc2d_das_specific_mode_exec
#                (buffer-aliasing envelope reconstruction with the
#                optional max normalization). The MATLAB-style free
#                functions of v0.4.0/v0.5.0 are privatized (_compute_
#                fmc_direct_focal_delay, _compute_layered_fmc_direct_
#                focal_delay, _compute_layered_fmc_half_skip_focal_
#                delay, _compute_element_coverage_mask; fmc_das_
#                specific_mode is superseded by exec). The float64
#                kernels are reused verbatim, so the MATLAB golden
#                tests keep their 1e-12 (delays) / 1e-9 (images)
#                tolerances unchanged (callers migrated to the new
#                API). The matching all-float32 numba.cuda twin lives
#                in muss.recon.fmc2d_das_cuda.
#
# History Ver  : v0.6.0
# Author       : Chang, Zhixuan
# Update Time  : 2026-09-20
# Update Note  : Move the handle-chain DAS accumulation to float32
#                precision: _fmc2d_das_jit now accumulates the coherent
#                sum in complex64 (the Hilbert IQ data was already
#                complex64 because fmc2d_das_exec feeds scipy hilbert a
#                float32 rfdata; only the accumulator was complex128).
#                This prepares the matching numba.cuda implementation
#                (GeForce FP64 runs at 1/64 of the FP32 rate). Verified
#                against pre-refactor float64 golden snapshots
#                (tests/test_fmc2d_das_float32.py, data in
#                tests/data/fmc2d_das_f32/): peak-normalized max
#                difference within the 1e-4 tolerance (measured values
#                printed by the test). The specific-mode MATLAB chain
#                below keeps its float64 pipeline and 1e-12 golden tests
#                unchanged.
#
# History Ver  : v0.5.0
# Author       : Chang, Zhixuan
# Update Time  : 2026-09-11
# Update Note  : Add per-element beam-coverage masking to the specific-mode
#                chain: new compute_element_coverage_mask builds per-element
#                0/1 tables (nz, nx, Ne) from the element centers, the probe
#                normal (derived from the element alignment), a beam spread
#                half-angle in the probe-side layer and Snell refraction at
#                the flat interface (supercritical boundary rays raise);
#                the back-wall skip coverage is evaluated exactly as the
#                direct coverage at the wall-mirrored depth 2*H - z.
#                fmc_das_specific_mode gains optional mask_i/mask_s tables
#                ((nz, nx, nv), multiplied per TX/RX element onto each (i, j)
#                contribution, zero-mask pairs skipped) via a new kernel;
#                without masks the original kernel runs unchanged
#                (bitwise-identical, golden tests unaffected).
#
# History Ver  : v0.4.0
# Author       : Chang, Zhixuan
# Update Time  : 2026-09-10
# Update Note  : Add the standalone specific-mode imaging chain ported
#                from the PipeDetection MATLAB toolbox (exp/): public
#                compute_fmc_direct_focal_delay, compute_layered_fmc_
#                direct_focal_delay, compute_layered_fmc_half_skip_
#                focal_delay and fmc_das_specific_mode. Unlike the
#                handle API above (int32 sample-index delays + integer
#                indexing + F# mask), these mirror the MATLAB
#                semantics 1:1: float64 seconds-domain delays laid out
#                (Nz, Nx, Ne), separate incident/scattered delay
#                tables, linear time-axis interpolation with 0.0
#                outside [t_array[0], t_array[-1]] and max
#                normalization. The hardcoded MATLAB interface
#                sampling step becomes intf_dx=0.5e-3 keyword and
#                t_array may be any strictly increasing vector
#                (binary-search interpolation). One layered kernel serves
#                both layered modes via the z2 offset vector and shares an
#                element->interface leg0 table plus a per-row interface->
#                pixel tile (values unchanged vs the per-element
#                formulation, sqrt work reduced by ~Ne); the DAS kernel
#                pranges over image rows and streams each (i, j) trace
#                once per row (banded reads instead of random gathers,
#                accumulation order unchanged). ROI
#                sizes round half away from zero like MATLAB round (not
#                np.round). Verified against MATLAB-generated golden
#                fixtures (tests/test_fmc2d_das_modes.py) within float
#                tolerances; numba-vs-NumPy speedups recorded in
#                examples/ex_fmc2d_das_modes_benchmark.py.
#
# History Ver  : v0.3.3
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-30
# Update Note  : Harden and accelerate the Layered path after review:
#                _cal_focal_delay_fmc2d_snell becomes a numba prange
#                kernel (_cal_focal_delay_fmc2d_snell_jit) + wrapper
#                with element->interface legs hoisted out of the z loop
#                (~1000x faster table precompute) and a single c
#                normalization (ravel) shared by validation and the
#                kernel call; _validate_layered_medium requires >= 2
#                interface points; new _validate_layered_roi enforces
#                strictly monotonic interface x, interface x-range
#                coverage and grid/element separation into opposite
#                layers (grids crossing the interface are rejected);
#                Layered reuses _gen_roi_vec/_gen_elem_pos (probe_pos
#                rotation support) instead of inline duplicated
#                formulas. Direct path unchanged (bitwise-identical).
#
# History Ver  : v0.3.2
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-30
# Update Note  : Add mode to fmc2d_das_create (default "Direct",
#                case-insensitive): Direct keeps the homogeneous focal
#                delays + F# mask (behavior identical to v0.3.1); Layered
#                wires in the Snell path (_cal_focal_delay_fmc2d_snell)
#                with strict medium validation (len(c)==2, probe_pos
#                3-vector, intf_pos (Ni, 2)) and an all-ones aperture
#                mask until _cal_mask_fmc2d_layered is implemented. Fix
#                the handle construction: one-shot keyword ctor so the
#                mask is always set (a bare Fmc2dDasHandle() raised
#                TypeError and mask was never assigned).
#
# History Ver  : v0.3.1
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-26
# Update Note  : Adapt the homogeneous paths to the multi-layer Medium.c
#                vector: _cal_focal_delay_fmc2d and _cal_mask_fmc2d
#                normalize medium.c (scalar or per-layer list, as in
#                mfield) and use c[0] (probe-side layer) until the Snell
#                path (_cal_focal_delay_fmc2d_snell) is wired in.
#
# History Ver  : v0.3.0
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-26
# Update Note  : Add public DAS interface: fmc2d_das_create(Fmc2dDasParam)
#                deep-copies the param into Fmc2dDasHandle, precomputes
#                focal_delay and the F# mask, and preallocates img;
#                fmc2d_das_exec(Fmc2dDasHandle, rfdata) validates the rfdata
#                shape, runs hilbert + jit DAS into the shared handle.img
#                buffer and returns it (aliasing: consecutive calls
#                overwrite). Privatize the raw wrappers (breaking API):
#                cal_focal_delay_fmc2d -> _cal_focal_delay_fmc2d,
#                cal_mask_fmc2d -> _cal_mask_fmc2d, fmc2d_das -> _fmc2d_das.
#
# History Ver  : v0.2.0
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-24
# Update Note  : Add F-number reception aperture control: cal_mask_fmc2d
#                precomputes a per-element aperture mask from probe.width/fc
#                (element directivity); fmc2d_das/_fmc2d_das_jit take the mask
#                and gate the coherent sum (breaking API: new mask argument).
#                Also extract _gen_roi_grid/_gen_elem_pos helpers shared by
#                cal_focal_delay_fmc2d and cal_mask_fmc2d.
#
# History Ver  : v0.1.1
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-23
# Update Note  : Fix fmc2d_das jit structure: scipy.signal.hilbert cannot run in
#                numba nopython mode -> wrapper computes hilbert (axis=1, time
#                axis) and jitted kernel does allocation-free pixel loops with
#                prange; wrapper now returns img.
#
# History Ver  : v0.1.0
# Author       : Chang, Zhixuan
# Update Time  : 2026-08-22
# Update Note  : Create file (Initial Version)
#
#######################################################################################################################

import copy
from dataclasses import dataclass, field

import numpy as np
from numba import jit, prange
from numpy.typing import NDArray
from scipy.signal import hilbert
from muss.recon.common import Probe, Medium, ImageGrid

@dataclass
class Fmc2dDasParam:
    probe: Probe = field(default_factory=Probe)
    medium: Medium = field(default_factory=Medium)
    image_grid: ImageGrid = field(default_factory=ImageGrid)

@dataclass
class Fmc2dDasHandle:
    param: Fmc2dDasParam
    focal_delay: NDArray[np.int32]
    mask: NDArray[np.int32]
    img: NDArray[np.float32]

def _gen_roi_vec(grid: ImageGrid) -> tuple[NDArray[np.float64], NDArray[np.float64], np.int32, np.int32]:
    nx = np.round(grid.hx / grid.dx).astype(np.int32)
    nz = np.round(grid.hz / grid.dz).astype(np.int32)
    x_vec = np.arange(-0.5 * (nx - 1), 0.5 * (nx + 1)) * grid.dx + grid.px
    z_vec = np.arange(-0.5 * (nz - 1), 0.5 * (nz + 1)) * grid.dz + grid.pz

    return x_vec, z_vec, nx, nz

def _gen_roi_grid(grid: ImageGrid) -> tuple[NDArray[np.float64], NDArray[np.float64], np.int32, np.int32]:
    x_vec, z_vec, nx, nz = _gen_roi_vec(grid)
    x_mesh, z_mesh = np.meshgrid(x_vec, z_vec)

    return x_mesh, z_mesh, nx, nz

def _gen_elem_pos(probe: Probe, probe_pos: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
    n_vec = np.arange(-0.5 * (probe.Nelements - 1), 0.5 * (probe.Nelements + 1)) * probe.pitch
    if probe_pos is None:
        elem_x_vec = n_vec
        elem_z_vec = np.zeros((probe.Nelements), dtype=np.float64)
    else:
        pos = np.atleast_1d(np.asarray(probe_pos, dtype=np.float64)).ravel()
        elem_x_vec = n_vec * np.cos(pos[2]) + pos[0]
        elem_z_vec = n_vec * np.sin(pos[2]) + pos[1]
    elem_pos = np.concatenate((elem_x_vec[:, np.newaxis], elem_z_vec[:, np.newaxis]), axis=1)

    return elem_pos

@jit(nopython=True, parallel=True, cache=True)
def _cal_focal_delay_fmc2d_jit(
    elem_pos: NDArray[np.float64],
    x_mesh: NDArray[np.float64],
    z_mesh: NDArray[np.float64],
    focal_delay: NDArray[np.int32],
    fs: float,
    c: float
):
    for i in prange(elem_pos.shape[0]):
        focal_delay[i,:,:] = np.round(
            fs * np.sqrt((x_mesh - elem_pos[i, 0])**2 + (z_mesh - elem_pos[i, 1])**2) / c
        ).astype(np.int32)

@jit(nopython=True, parallel=True, cache=True)
def _cal_focal_delay_fmc2d_snell_jit(
    elem_pos: NDArray[np.float64],
    intf_pos: NDArray[np.float64],
    x_vec: NDArray[np.float64],
    z_vec: NDArray[np.float64],
    focal_delay: NDArray[np.int32],
    fs: float,
    c0: float,
    c1: float
):
    Nelements = elem_pos.shape[0]
    Ni = intf_pos.shape[0]
    nx = x_vec.shape[0]
    for i in prange(Nelements):
        tof0 = np.empty(Ni, dtype=np.float64)
        for k in range(Ni):
            tof0[k] = np.sqrt((intf_pos[k, 0] - elem_pos[i, 0])**2
                              + (intf_pos[k, 1] - elem_pos[i, 1])**2) / c0
        for j in range(z_vec.shape[0]):
            for kx in range(nx):
                tof_min = tof0[0] + np.sqrt((x_vec[kx] - intf_pos[0, 0])**2
                                            + (z_vec[j] - intf_pos[0, 1])**2) / c1
                for k in range(1, Ni):
                    tof = tof0[k] + np.sqrt((x_vec[kx] - intf_pos[k, 0])**2
                                            + (z_vec[j] - intf_pos[k, 1])**2) / c1
                    if tof < tof_min:
                        tof_min = tof
                focal_delay[i, j, kx] = np.round(tof_min * fs)

def _cal_focal_delay_fmc2d_snell(
        elem_pos: NDArray[np.float64],
        intf_pos: NDArray[np.float64],
        x_vec: NDArray[np.float64],
        z_vec: NDArray[np.float64],
        focal_delay: NDArray[np.int32],
        fs: float,
        c: list
):
    c_arr = np.atleast_1d(np.asarray(c, dtype=np.float64)).ravel()
    print('Calculating focal delay (Snell) ...')
    _cal_focal_delay_fmc2d_snell_jit(np.asarray(elem_pos, dtype=np.float64),
                                     np.asarray(intf_pos, dtype=np.float64),
                                     np.asarray(x_vec, dtype=np.float64),
                                     np.asarray(z_vec, dtype=np.float64),
                                     focal_delay, fs, c_arr[0], c_arr[1])

def _cal_mask_fmc2d_layered(
        elem_pos: NDArray[np.float64],
        intf_pos: NDArray[np.float64],
        x_vec: NDArray[np.float64],
        z_vec: NDArray[np.float64],
        mask: NDArray[np.int32],
        c: list[float]
):
    return

def _cal_focal_delay_fmc2d(probe: Probe, medium: Medium, grid: ImageGrid) -> NDArray[np.int32]:
    elem_pos = _gen_elem_pos(probe)
    x_mesh, z_mesh, nx, nz = _gen_roi_grid(grid)

    c = np.atleast_1d(np.asarray(medium.c, dtype=np.float64)).ravel()
    assert c.size >= 1 and np.all(np.isfinite(c)) and np.all(c > 0), \
        'medium.c must contain positive finite speeds of sound (m/s).'

    focal_delay = np.zeros((probe.Nelements, nz, nx), dtype=np.int32)
    print('Calculating focal delay ...')
    _cal_focal_delay_fmc2d_jit(elem_pos, x_mesh, z_mesh, focal_delay, probe.fs, c[0])

    return focal_delay

@jit(nopython=True, parallel=True, cache=True)
def _cal_mask_fmc2d_jit(
    elem_pos: NDArray[np.float64],
    x_mesh: NDArray[np.float64],
    z_mesh: NDArray[np.float64],
    mask: NDArray[np.int32],
    thres: float,
    eps: float
):
    for i in prange(elem_pos.shape[0]):
        dz = z_mesh - elem_pos[i, 1]
        # force zeros behind the array (pixel z below element z); the
        # directivity cone applies to forward pixels only
        angle = (x_mesh - elem_pos[i, 0]) / (dz + eps)
        mask[i,:,:] = ((np.abs(angle) < thres) & (dz > 0)).astype(np.int32)


def _cal_mask_fmc2d(probe: Probe, medium: Medium, grid: ImageGrid) -> NDArray[np.int32]:
    elem_pos = _gen_elem_pos(probe)
    x_mesh, z_mesh, nx, nz = _gen_roi_grid(grid)

    mask = np.zeros((probe.Nelements, nz, nx), dtype=np.int32)
    print('Calculating F# mask ...')

    c = np.atleast_1d(np.asarray(medium.c, dtype=np.float64)).ravel()
    assert c.size >= 1 and np.all(np.isfinite(c)) and np.all(c > 0), \
        'medium.c must contain positive finite speeds of sound (m/s).'

    spread_angle = np.arcsin(min(0.6 * c[0] / probe.fc / probe.width, 1.0))
    thres = np.tan(spread_angle)
    _cal_mask_fmc2d_jit(elem_pos, x_mesh, z_mesh, mask, thres, np.finfo(np.float64).eps)

    return mask

@jit(nopython=True, parallel=True, cache=True)
def _fmc2d_das_jit(
    iqdata: NDArray[np.complex64],
    focal_delay: NDArray[np.int32],
    mask: NDArray[np.int32],
    img: NDArray[np.float32]
):
    Nelements = iqdata.shape[0]
    nsamp = iqdata.shape[1]
    nz = img.shape[0]
    nx = img.shape[1]
    # complex64 accumulation (float32 pipeline): the IQ samples are
    # complex64 and the coherent sum stays complex64 end to end
    iqdata_sum = np.zeros((nz, nx), dtype=np.complex64)
    for i in range(Nelements):
        for j in range(Nelements):
            delay_i = focal_delay[i]
            delay_j = focal_delay[j]
            for kz in prange(nz):
                for kx in range(nx):
                    idx = delay_i[kz, kx] + delay_j[kz, kx]
                    if idx < nsamp:
                        iqdata_sum[kz, kx] = iqdata_sum[kz, kx] + iqdata[i, idx, j] * mask[i, kz, kx] * mask[j, kz, kx]
    for kz in prange(nz):
        for kx in range(nx):
            img[kz, kx] = abs(iqdata_sum[kz, kx])

def _validate_layered_medium(medium: Medium) -> None:
    c = np.atleast_1d(np.asarray(medium.c, dtype=np.float64)).ravel()
    if c.size != 2 or not np.all(np.isfinite(c)) or np.any(c <= 0):
        raise ValueError(
            f"Layered mode requires medium.c to be two positive finite speeds of "
            f"sound [c0, c1] (probe-side layer first), got {medium.c!r}."
        )

    if medium.probe_pos is None:
        raise ValueError("Layered mode requires medium.probe_pos (x, z, angle) to be set.")
    probe_pos = np.atleast_1d(np.asarray(medium.probe_pos, dtype=np.float64)).ravel()
    if probe_pos.size != 3 or not np.all(np.isfinite(probe_pos)):
        raise ValueError(
            f"Layered mode requires medium.probe_pos to be a finite 3-vector "
            f"(x, z, angle), got {medium.probe_pos!r}."
        )

    if medium.intf_pos is None:
        raise ValueError("Layered mode requires medium.intf_pos to be set.")
    intf_pos = np.atleast_2d(np.asarray(medium.intf_pos, dtype=np.float64))
    if intf_pos.shape[0] < 2 or intf_pos.shape[1] != 2 or not np.all(np.isfinite(intf_pos)):
        raise ValueError(
            f"Layered mode requires medium.intf_pos of shape (Ni, 2) with at least two "
            f"finite interface points (x, z), got shape {np.shape(medium.intf_pos)}."
        )

def _validate_layered_roi(medium: Medium, grid: ImageGrid, elem_pos: NDArray[np.float64]) -> None:
    intf_pos = np.asarray(medium.intf_pos, dtype=np.float64)
    intf_x = intf_pos[:, 0]
    intf_z = intf_pos[:, 1]
    if np.all(np.diff(intf_x) > 0):
        pass
    elif np.all(np.diff(intf_x) < 0):
        intf_x = intf_x[::-1]
        intf_z = intf_z[::-1]
    else:
        raise ValueError(
            "Layered mode requires medium.intf_pos points ordered along a strictly "
            "monotonic x (interface graphs over x are supported; overhangs are not)."
        )

    x_vec, z_vec, _, _ = _gen_roi_vec(grid)
    for xs, desc in ((x_vec, "image grid"), (elem_pos[:, 0], "probe elements")):
        if np.any(xs < intf_x[0]) or np.any(xs > intf_x[-1]):
            raise ValueError(
                f"Layered mode requires the {desc} x-range to lie within the interface "
                f"x-range [{intf_x[0]:.6g}, {intf_x[-1]:.6g}] m."
            )

    side_elem = np.sign(elem_pos[:, 1] - np.interp(elem_pos[:, 0], intf_x, intf_z))
    if np.any(side_elem == 0) or np.any(side_elem != side_elem[0]):
        raise ValueError(
            "Layered mode requires all probe elements on one side of the interface."
        )
    side_grid = np.sign(z_vec[:, np.newaxis] - np.interp(x_vec, intf_x, intf_z)[np.newaxis, :])
    if np.any(side_grid == 0) or np.any(side_grid != side_grid.flat[0]) or side_grid.flat[0] != -side_elem[0]:
        raise ValueError(
            "Layered mode requires the image grid to lie entirely in the second layer, "
            "on the opposite side of the interface from the probe (grids crossing the "
            "interface are not supported yet)."
        )

def fmc2d_das_create(param: Fmc2dDasParam, mode: str = "Direct") -> Fmc2dDasHandle:
    """Initialize the 2-D FMC DAS reconstructor.

    Deep-copies `param` into the handle (later mutation of the caller's
    param cannot desynchronize the precomputed tables), computes the
    per-element focal delay table and the reception aperture mask, and
    preallocates the output image buffer (nz, nx) float32.

    `mode` selects the delay law (case-insensitive):
      - "Direct" (default): homogeneous-medium geometric delays and the
        F-number reception mask, identical to the previous behavior.
      - "Layered": two-layer Snell delays through the interface points in
        medium.intf_pos. Requires medium.c of length 2, medium.probe_pos
        as a finite 3-vector, medium.intf_pos as (Ni, 2) finite (x, z)
        points with strictly monotonic x spanning the grid and element
        x-ranges, and the image grid lying entirely in the second layer
        (opposite the probe; grids crossing the interface are not
        supported yet). The reception mask is all-ones (full aperture)
        until the layered mask (_cal_mask_fmc2d_layered) is implemented.

    Returns:
        Fmc2dDasHandle ready for repeated fmc2d_das_exec calls.

    Raises:
        ValueError: if `mode` is not "Direct"/"Layered", or Layered medium
        fields or grid geometry are missing or malformed.
    """
    grid = param.image_grid
    x_vec, z_vec, nx, nz = _gen_roi_vec(grid)
    Nelements = param.probe.Nelements

    mode_key = mode.lower() if isinstance(mode, str) else mode
    if mode_key == "direct":
        focal_delay = _cal_focal_delay_fmc2d(param.probe, param.medium, grid)
        mask = _cal_mask_fmc2d(param.probe, param.medium, grid)
    elif mode_key == "layered":
        _validate_layered_medium(param.medium)
        probe_pos = np.atleast_1d(np.asarray(param.medium.probe_pos, dtype=np.float64)).ravel()
        elem_pos = _gen_elem_pos(param.probe, probe_pos)
        _validate_layered_roi(param.medium, grid, elem_pos)
        focal_delay = np.zeros((Nelements, nz, nx), dtype=np.int32)
        _cal_focal_delay_fmc2d_snell(elem_pos, param.medium.intf_pos, x_vec, z_vec,
                                     focal_delay, param.probe.fs, param.medium.c)
        mask = np.ones((Nelements, nz, nx), dtype=np.int32)
    else:
        raise ValueError(f"mode must be 'Direct' or 'Layered', got {mode!r}.")

    return Fmc2dDasHandle(
        param=copy.deepcopy(param),
        focal_delay=focal_delay,
        mask=mask,
        img=np.zeros((nz, nx), dtype=np.float32),
    )

def fmc2d_das_exec(handle: Fmc2dDasHandle, rfdata: NDArray[np.float32]) -> NDArray[np.float32]:
    """Run one DAS reconstruction on an FMC frame.

    rfdata must be shaped (Nelements, nsamp, Nelements), matching the
    probe stored in the handle at create time; otherwise ValueError.

    Returns:
        handle.img -- the SAME preallocated buffer on every call (zero
        allocation per frame); consecutive calls overwrite it. Copy the
        result if it must survive a subsequent exec.
    """
    Nelements = handle.param.probe.Nelements
    if rfdata.ndim != 3 or rfdata.shape[0] != Nelements or rfdata.shape[2] != Nelements:
        raise ValueError(
            f"rfdata must have shape ({Nelements}, nsamp, {Nelements}), "
            f"got {rfdata.shape}"
        )

    iqdata = hilbert(rfdata, axis=1)
    _fmc2d_das_jit(iqdata, handle.focal_delay, handle.mask, handle.img)
    return handle.img

def _fmc2d_das(
    rfdata: NDArray[np.float32], 
    focal_delay: NDArray[np.int32],
    mask: NDArray[np.int32], 
    img: NDArray[np.float32]
) -> NDArray[np.float32]:
    iqdata = hilbert(rfdata, axis=1)
    _fmc2d_das_jit(iqdata, focal_delay, mask, img)
    return img

# -------------------------------------------------------------------------------------------------
# Specific-mode layered imaging chain (handle API), ported from the PipeDetection MATLAB toolbox:
#   computeFmcDirectFocalDelay.m, computeLayeredFmcDirectFocalDelay.m,
#   computeLayeredFmcHalfSkipFocalDelay.m, fmcDasSpecificMode.m
#
# Unlike the handle API at the top of this file (int32 sample-index focal delays, integer
# indexing, F# mask, no normalization), this chain keeps the MATLAB semantics:
#   - focal delays are float64 seconds laid out (Nz, Nx, Ne);
#   - rfdata is (nt, nv, nv) with Hilbert transform along the time axis (axis 0);
#   - the DAS interpolates the IQ traces linearly on t_array with 0.0 outside
#     [t_array[0], t_array[-1]] and normalizes the envelope by its maximum.
# The two MATLAB hardcodes are parameterized with MATLAB-identical defaults: the interface
# sampling step (intf_dx = 0.5e-3) and t_array, which may be any strictly increasing vector.
# The public entry points are fmc2d_das_specific_mode_create / fmc2d_das_specific_mode_exec;
# the v0.4.0/v0.5.0 MATLAB-style free functions are private helpers below.
# -------------------------------------------------------------------------------------------------

def _matlab_colon(start: float, step: float, stop: float, name: str) -> NDArray[np.float64]:
    # MATLAB-like start:step:stop, including the endpoint when (stop-start)/step is an
    # integer within floating-point roundoff (e.g. MATLAB 0:0.1:0.3 has 4 points).
    q = (stop - start) / step
    tol = 8.0 * np.finfo(np.float64).eps * max(1.0, abs(q))
    n = int(np.floor(q + tol)) + 1
    if n < 1:
        raise ValueError(
            f"{name}: empty range start:step:stop ({start:.6g}:{step:.6g}:{stop:.6g}); "
            f"the interface x-range must span the required element/grid x-ranges."
        )
    return start + np.arange(n, dtype=np.float64) * step

def _validate_delay_args(
        roi_size, roi_pixel_size, roi_pos, elem_pos
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    roi_size = np.atleast_1d(np.asarray(roi_size, dtype=np.float64)).ravel()
    roi_pixel_size = np.atleast_1d(np.asarray(roi_pixel_size, dtype=np.float64)).ravel()
    roi_pos = np.atleast_1d(np.asarray(roi_pos, dtype=np.float64)).ravel()
    if roi_size.size != 2 or not np.all(np.isfinite(roi_size)) or np.any(roi_size <= 0):
        raise ValueError(f"roi_size must be two positive finite values [hx, hz] in m, got {roi_size!r}.")
    if (roi_pixel_size.size != 2 or not np.all(np.isfinite(roi_pixel_size))
            or np.any(roi_pixel_size <= 0)):
        raise ValueError(
            f"roi_pixel_size must be two positive finite values [dx, dz] in m, got {roi_pixel_size!r}."
        )
    if roi_pos.size != 2 or not np.all(np.isfinite(roi_pos)):
        raise ValueError(f"roi_pos must be two finite values [px, pz] in m, got {roi_pos!r}.")

    elem_pos = np.atleast_2d(np.asarray(elem_pos, dtype=np.float64))
    if elem_pos.ndim != 2 or elem_pos.shape[1] != 2 or elem_pos.shape[0] < 1 \
            or not np.all(np.isfinite(elem_pos)):
        raise ValueError(
            f"elem_pos must be a finite (Ne, 2) array of element (x, z) coordinates in m, "
            f"got shape {np.shape(elem_pos)}."
        )

    return roi_size, roi_pixel_size, roi_pos, elem_pos

def _validate_speeds(c, count: int) -> NDArray[np.float64]:
    c_arr = np.atleast_1d(np.asarray(c, dtype=np.float64)).ravel()
    if c_arr.size != count or not np.all(np.isfinite(c_arr)) or np.any(c_arr <= 0):
        raise ValueError(
            f"c must contain {count} positive finite speeds of sound in m/s "
            f"(probe-side layer first), got {c!r}."
        )
    return c_arr

def _roi_vecs_from_matlab_args(
        roi_size: NDArray[np.float64], roi_pixel_size: NDArray[np.float64], roi_pos: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # img_size = round(roi_size ./ roi_pixel_size); x_vec/z_vec as in the MATLAB sources
    # ((-(N-1)/2 : (N-1)/2) * pixel + pos), column-major independent. MATLAB
    # round() rounds halves away from zero (round(0.5) = 1), unlike np.round
    # (half-to-even); the quotients are validated positive, so floor(q + 0.5)
    # matches MATLAB exactly.
    img_size = np.floor(roi_size / roi_pixel_size + 0.5).astype(np.int64)
    x_vec = (np.arange(img_size[0]) - 0.5 * (img_size[0] - 1)) * roi_pixel_size[0] + roi_pos[0]
    z_vec = (np.arange(img_size[1]) - 0.5 * (img_size[1] - 1)) * roi_pixel_size[1] + roi_pos[1]
    return x_vec, z_vec

@jit(nopython=True, parallel=True, cache=True)
def _compute_fmc_direct_focal_delay_jit(
        elem_pos: NDArray[np.float64],
        x_vec: NDArray[np.float64],
        z_vec: NDArray[np.float64],
        delay: NDArray[np.float64],
        c: float
):
    Nelements = elem_pos.shape[0]
    for i in prange(Nelements):
        for j in range(z_vec.shape[0]):
            for l in range(x_vec.shape[0]):
                delay[j, l, i] = np.sqrt((x_vec[l] - elem_pos[i, 0])**2
                                         + (z_vec[j] - elem_pos[i, 1])**2) / c

@jit(nopython=True, parallel=True, cache=True)
def _compute_layered_fmc_focal_delay_jit(
        elem_pos: NDArray[np.float64],
        intf_x_vec: NDArray[np.float64],
        x_vec: NDArray[np.float64],
        z_vec: NDArray[np.float64],
        z2_vec: NDArray[np.float64],
        delay: NDArray[np.float64],
        c0: float,
        c1: float
):
    # delay(j, l, i) = min over interface samples k of
    #   sqrt((x_vec[l] - intf_x_vec[k])**2 + z2_vec[j]**2) / c1
    #   + sqrt((intf_x_vec[k] - elem_pos[i, 0])**2 + elem_pos[i, 1]**2) / c0
    # z2_vec = z_vec for the direct layered mode and 2*H - z_vec for the half-skip mode.
    # The element->interface legs are element-invariant given k (leg0 table)
    # and the interface->pixel legs are element-invariant given (j, l, k)
    # (per-row tile), so both sqrt families are computed once and shared;
    # the per-pixel k-sequential min keeps the results bitwise identical.
    Nelements = elem_pos.shape[0]
    Ni = intf_x_vec.shape[0]
    nx = x_vec.shape[0]

    leg0 = np.empty((Nelements, Ni), dtype=np.float64)
    for i in range(Nelements):
        for k in range(Ni):
            leg0[i, k] = np.sqrt((intf_x_vec[k] - elem_pos[i, 0])**2 + elem_pos[i, 1]**2) / c0

    for j in prange(z_vec.shape[0]):
        z2 = z2_vec[j]
        tile = np.empty((nx, Ni), dtype=np.float64)
        for l in range(nx):
            for k in range(Ni):
                tile[l, k] = np.sqrt((x_vec[l] - intf_x_vec[k])**2 + z2**2) / c1
        for i in range(Nelements):
            for l in range(nx):
                tof_min = leg0[i, 0] + tile[l, 0]
                for k in range(1, Ni):
                    tof = leg0[i, k] + tile[l, k]
                    if tof < tof_min:
                        tof_min = tof
                delay[j, l, i] = tof_min

@jit(nopython=True, parallel=True, cache=True)
def _fmc_das_specific_mode_jit(
        iqdata: NDArray[np.complex128],
        t_array: NDArray[np.float64],
        delay_i: NDArray[np.float64],
        delay_s: NDArray[np.float64],
        img: NDArray[np.float64]
):
    # img[kz, kx] = abs(sum_{i,j} interp1(t_array, iqdata[:, j, i],
    #                                     delay_i[kz, kx, i] + delay_s[kz, kx, j],
    #                                     "linear", 0.0))
    # Rows are prange'd and each (i, j) trace is streamed once along kx
    # against the smooth tau field (banded reads instead of random gathers);
    # the per-pixel (i, j) accumulation order is unchanged, so the results
    # are bitwise identical to the pixel-major formulation.
    nt = t_array.shape[0]
    nz = img.shape[0]
    nx = img.shape[1]
    nv = delay_i.shape[2]
    t_first = t_array[0]
    t_last = t_array[nt - 1]
    for kz in prange(nz):
        acc = np.zeros(nx, dtype=np.complex128)
        for i in range(nv):
            for j in range(nv):
                for kx in range(nx):
                    tau = delay_i[kz, kx, i] + delay_s[kz, kx, j]
                    if tau < t_first or tau > t_last:
                        continue
                    lo = 0
                    hi = nt - 1
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if t_array[mid] <= tau:
                            lo = mid
                        else:
                            hi = mid
                    if t_array[lo] == tau:
                        acc[kx] = acc[kx] + iqdata[lo, j, i]
                    else:
                        frac = (tau - t_array[lo]) / (t_array[hi] - t_array[lo])
                        acc[kx] = acc[kx] + (iqdata[lo, j, i]
                                             + (iqdata[hi, j, i] - iqdata[lo, j, i]) * frac)
        for kx in range(nx):
            img[kz, kx] = abs(acc[kx])

@jit(nopython=True, parallel=True, cache=True)
def _fmc_das_specific_mode_masked_jit(
        iqdata: NDArray[np.complex128],
        t_array: NDArray[np.float64],
        delay_i: NDArray[np.float64],
        delay_s: NDArray[np.float64],
        mask_i: NDArray[np.float64],
        mask_s: NDArray[np.float64],
        img: NDArray[np.float64]
):
    # Masked variant of _fmc_das_specific_mode_jit: each (i, j) contribution
    # is weighted by mask_i[kz, kx, i] * mask_s[kz, kx, j] (TX and RX element
    # coverage); zero-mask pairs are skipped. With all-ones masks the results
    # match the unmasked kernel to floating-point rounding (~1e-15 relative).
    nt = t_array.shape[0]
    nz = img.shape[0]
    nx = img.shape[1]
    nv = delay_i.shape[2]
    t_first = t_array[0]
    t_last = t_array[nt - 1]
    for kz in prange(nz):
        acc = np.zeros(nx, dtype=np.complex128)
        for i in range(nv):
            for kx in range(nx):
                mi = mask_i[kz, kx, i]
                if mi == 0.0:
                    continue
                di = delay_i[kz, kx, i]
                for j in range(nv):
                    if mask_s[kz, kx, j] == 0.0:
                        continue
                    tau = di + delay_s[kz, kx, j]
                    if tau < t_first or tau > t_last:
                        continue
                    lo = 0
                    hi = nt - 1
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if t_array[mid] <= tau:
                            lo = mid
                        else:
                            hi = mid
                    w = mi * mask_s[kz, kx, j]
                    if t_array[lo] == tau:
                        acc[kx] = acc[kx] + iqdata[lo, j, i] * w
                    else:
                        frac = (tau - t_array[lo]) / (t_array[hi] - t_array[lo])
                        # left-associated like the unmasked kernel
                        # (acc + sample) + slope*frac; all-ones masks then
                        # match it to floating-point rounding (~1e-15 rel)
                        acc[kx] = acc[kx] + iqdata[lo, j, i] * w \
                            + (iqdata[hi, j, i] - iqdata[lo, j, i]) * frac * w
        for kx in range(nx):
            img[kz, kx] = abs(acc[kx])


def _compute_element_coverage_mask(
        roi_size, roi_pixel_size, roi_pos, elem_pos, c, spread_angle, H=None
):
    """Per-element beam-coverage masks for the layered specific-mode chain.

    For each element, two boundary rays leave the element center at
    +/- ``spread_angle`` (rad) about the probe normal (the perpendicular of
    the element-alignment direction pointing toward the flat interface at
    z = 0, where the elements lie in the probe-side layer z < 0). The rays
    refract at the interface (Snell, fluid c = [c0, c1]); the DIRECT
    coverage of an element is the region between its two refracted boundary
    lines ``x = x_cross + z * tan(theta_t)``.

    With a back-wall depth ``H`` (parallel to the interface), the SKIP
    coverage is the region between the wall-reflected boundary lines,
    evaluated exactly as the direct coverage at the wall-mirrored depth
    ``2*H - z`` (image-source equivalent).

    Returns
    -------
    mask_direct, mask_skip : ndarray (nz, nx, Ne) of 0/1, or None
        Coverage tables aligned with the delay tables of
        ``_compute_layered_fmc_direct_focal_delay`` /
        ``_compute_layered_fmc_half_skip_focal_delay``; ``mask_skip`` is None
        when ``H`` is None.

    Raises
    ------
    ValueError
        On malformed ROI/element/speed arguments, non-positive spread angle,
        boundary rays that do not reach the interface, or supercritical
        refraction of a boundary ray.
    """
    roi_size, roi_pixel_size, roi_pos, elem_pos = _validate_delay_args(
        roi_size, roi_pixel_size, roi_pos, elem_pos)
    c_arr = _validate_speeds(c, 2)
    if elem_pos.shape[0] < 2:
        raise ValueError("elem_pos needs at least two elements to define the probe normal.")
    s = float(spread_angle)
    if not np.isfinite(s) or s <= 0.0 or s >= 0.5 * np.pi:
        raise ValueError(f"spread_angle must be in ]0, pi/2) rad, got {spread_angle!r}.")
    if H is not None:
        H_arr = np.atleast_1d(np.asarray(H, dtype=np.float64)).ravel()
        if H_arr.size != 1 or not np.isfinite(H_arr) or H_arr[0] <= 0:
            raise ValueError(f"H must be a positive finite back-wall depth in m, got {H!r}.")
        H = H_arr[0]
    x_vec, z_vec = _roi_vecs_from_matlab_args(roi_size, roi_pixel_size, roi_pos)

    # probe normal: perpendicular of the element alignment, z-component > 0
    d = elem_pos[-1] - elem_pos[0]
    d = d / np.hypot(d[0], d[1])
    n = np.array([-d[1], d[0]])
    if n[1] <= 0:
        n = -n

    # per-element boundary-ray refraction: crossing x and refracted tan
    cs, sn = np.cos(s), np.sin(s)
    bdir = np.array([[n[0] * cs - n[1] * sn, n[0] * sn + n[1] * cs],
                     [n[0] * cs + n[1] * sn, -n[0] * sn + n[1] * cs]])
    if np.any(bdir[:, 1] <= 0):
        raise ValueError("boundary rays must propagate toward the interface (z = 0).")
    sin_i = bdir[:, 0]  # interface normal is (0, 1)
    sin_t = (c_arr[1] / c_arr[0]) * sin_i
    if np.any(np.abs(sin_t) >= 1.0):
        bad = np.degrees(np.arcsin(np.clip(np.abs(sin_i[np.abs(sin_t) >= 1.0]), 0.0, 1.0)))
        raise ValueError(
            f"supercritical boundary ray (incidence {bad} deg >= critical "
            f"{np.degrees(np.arcsin(c_arr[0] / c_arr[1])):.2f} deg): reduce spread_angle."
        )
    tan_t = sin_t / np.sqrt(1.0 - sin_t**2)

    Nelements = elem_pos.shape[0]
    xc = np.empty((Nelements, 2), dtype=np.float64)
    for e in range(Nelements):
        for k in range(2):
            t = -elem_pos[e, 1] / bdir[k, 1]
            xc[e, k] = elem_pos[e, 0] + t * bdir[k, 0]

    def region(z_eval):
        lineA = xc[:, 0][np.newaxis, np.newaxis, :] + z_eval[:, np.newaxis, np.newaxis] * tan_t[0]
        lineB = xc[:, 1][np.newaxis, np.newaxis, :] + z_eval[:, np.newaxis, np.newaxis] * tan_t[1]
        xg = x_vec[np.newaxis, :, np.newaxis]
        lo = np.minimum(lineA, lineB)
        hi = np.maximum(lineA, lineB)
        return ((xg >= lo) & (xg <= hi)).astype(np.float64)

    mask_direct = region(z_vec)
    mask_skip = None if H is None else region(2.0 * H - z_vec)
    return mask_direct, mask_skip


def _compute_fmc_direct_focal_delay(roi_size, roi_pixel_size, roi_pos, elem_pos, c) -> NDArray[np.float64]:
    """Homogeneous-medium FMC focal delays (port of computeFmcDirectFocalDelay.m).

    delay[j, l, i] = ||(x_vec[l], z_vec[j]) - elem_pos[i, :]|| / c, in seconds.
    """
    roi_size, roi_pixel_size, roi_pos, elem_pos = _validate_delay_args(
        roi_size, roi_pixel_size, roi_pos, elem_pos)
    c_arr = _validate_speeds(c, 1)
    x_vec, z_vec = _roi_vecs_from_matlab_args(roi_size, roi_pixel_size, roi_pos)

    delay = np.empty((z_vec.shape[0], x_vec.shape[0], elem_pos.shape[0]), dtype=np.float64)
    _compute_fmc_direct_focal_delay_jit(elem_pos, x_vec, z_vec, delay, c_arr[0])
    return delay

def _compute_layered_fmc_direct_focal_delay(
        roi_size, roi_pixel_size, roi_pos, elem_pos, c, intf_dx: float = 0.5e-3
) -> NDArray[np.float64]:
    """Two-layer FMC focal delays through a flat interface at z = 0
    (port of computeLayeredFmcDirectFocalDelay.m).

    The interface is sampled at intf_dx over [min(elem_x), max(x_vec)] and the
    delay is the Fermat minimum over those samples:
    delay[j, l, i] = min_k sqrt((x - xi_k)^2 + z^2)/c[1]
                           + sqrt((xi_k - ex_i)^2 + ez_i^2)/c[0], in seconds.
    """
    roi_size, roi_pixel_size, roi_pos, elem_pos = _validate_delay_args(
        roi_size, roi_pixel_size, roi_pos, elem_pos)
    c_arr = _validate_speeds(c, 2)
    if not np.isfinite(intf_dx) or intf_dx <= 0:
        raise ValueError(f"intf_dx must be a positive finite interface sampling step in m, got {intf_dx!r}.")
    x_vec, z_vec = _roi_vecs_from_matlab_args(roi_size, roi_pixel_size, roi_pos)

    intf_x_vec = _matlab_colon(elem_pos[:, 0].min(), float(intf_dx), x_vec[-1], "compute_layered_fmc_direct_focal_delay")
    delay = np.empty((z_vec.shape[0], x_vec.shape[0], elem_pos.shape[0]), dtype=np.float64)
    _compute_layered_fmc_focal_delay_jit(elem_pos, intf_x_vec, x_vec, z_vec, z_vec, delay,
                                         c_arr[0], c_arr[1])
    return delay

def _compute_layered_fmc_half_skip_focal_delay(
        roi_size, roi_pixel_size, roi_pos, elem_pos, c, H, intf_dx: float = 0.5e-3
) -> NDArray[np.float64]:
    """Two-layer FMC half-skip focal delays with a back-wall reflection at
    depth H (port of computeLayeredFmcHalfSkipFocalDelay.m).

    The scattered leg aims at the pixel mirrored about the back wall
    (vertical offset 2*H - z) and the interface is sampled at intf_dx over
    [min(min(elem_x), min(x_vec)), max(max(x_vec), max(elem_x))]:
    delay[j, l, i] = min_k sqrt((x - xi_k)^2 + (2*H - z)^2)/c[1]
                           + sqrt((xi_k - ex_i)^2 + ez_i^2)/c[0], in seconds.
    """
    roi_size, roi_pixel_size, roi_pos, elem_pos = _validate_delay_args(
        roi_size, roi_pixel_size, roi_pos, elem_pos)
    c_arr = _validate_speeds(c, 2)
    H_arr = np.atleast_1d(np.asarray(H, dtype=np.float64)).ravel()
    if H_arr.size != 1 or not np.all(np.isfinite(H_arr)):
        raise ValueError(f"H must be a finite back-wall depth in m, got {H!r}.")
    H = H_arr[0]
    if not np.isfinite(intf_dx) or intf_dx <= 0:
        raise ValueError(f"intf_dx must be a positive finite interface sampling step in m, got {intf_dx!r}.")
    x_vec, z_vec = _roi_vecs_from_matlab_args(roi_size, roi_pixel_size, roi_pos)

    start = min(elem_pos[:, 0].min(), x_vec[0])
    stop = max(x_vec[-1], elem_pos[:, 0].max())
    intf_x_vec = _matlab_colon(start, float(intf_dx), stop, "compute_layered_fmc_half_skip_focal_delay")
    z2_vec = 2.0 * H - z_vec
    delay = np.empty((z_vec.shape[0], x_vec.shape[0], elem_pos.shape[0]), dtype=np.float64)
    _compute_layered_fmc_focal_delay_jit(elem_pos, intf_x_vec, x_vec, z_vec, z2_vec, delay,
                                         c_arr[0], c_arr[1])
    return delay

@dataclass
class Fmc2dDasSpecificModeParam:
    """Creation parameters of the specific-mode layered FMC reconstructor.

    elem_pos: (Ne, 2) finite element (x, z) coordinates in m; arbitrary
        geometry (the flat interface of the layered modes lies at z = 0,
        no element-side validation is enforced, matching the MATLAB
        sources).
    c: speeds of sound [m/s]; length 1 = homogeneous medium (direct mode
        only), length 2 = two-layer medium [c0 probe-side, c1 image-side].
    t_array: strictly increasing time axis [s] of the RF samples. May be
        None at create time for delay-table-only usage;
        fmc2d_das_specific_mode_exec then raises until it is set.
    image_grid: ImageGrid ROI (hx, hz, dx, dz, px, pz), mapping 1:1 to
        the MATLAB (roi_size, roi_pixel_size, roi_pos) triple.
    H: back-wall depth [m]; required by the half-skip mode (and by the
        skip coverage mask).
    intf_dx: interface sampling step [m] of the Fermat minimum (the
        MATLAB sources hardcode 0.5e-3).
    spread_angle: element beam-coverage half-angle [rad] for the optional
        TX/RX coverage masks; None disables them (full aperture).
    """
    elem_pos: NDArray[np.float64]
    c: list[float]
    t_array: NDArray[np.float64] | None = None
    image_grid: ImageGrid = field(default_factory=ImageGrid)
    H: float | None = None
    intf_dx: float = 0.5e-3
    spread_angle: float | None = None


@dataclass
class Fmc2dDasSpecificModeHandle:
    """Precomputed reconstruction state of the specific-mode chain."""
    param: Fmc2dDasSpecificModeParam
    delay_i: NDArray[np.float64]              # (nz, nx, Ne) incident delays [s]
    delay_s: NDArray[np.float64]              # (nz, nx, Ne) scattered delays [s]
    mask_i: NDArray[np.float64] | None        # (nz, nx, Ne) 0/1 TX coverage
    mask_s: NDArray[np.float64] | None        # (nz, nx, Ne) 0/1 RX coverage
    img: NDArray[np.float64] | None = None    # (nz, nx) envelope buffer (exec allocates)


def _validate_specific_mode(mode, name: str) -> str:
    key = mode.lower() if isinstance(mode, str) else mode
    if key not in ("direct", "halfskip"):
        raise ValueError(
            f"{name} must be 'direct' or 'halfskip' (case-insensitive), got {mode!r}."
        )
    return key


def fmc2d_das_specific_mode_create(
        param: Fmc2dDasSpecificModeParam,
        mode_i: str = "direct",
        mode_s: str = "direct"
) -> Fmc2dDasSpecificModeHandle:
    """Initialize the specific-mode layered FMC reconstructor.

    Deep-copies `param` into the handle (later mutation of the caller's
    param cannot desynchronize the precomputed tables) and computes the
    incident/scattered focal-delay tables selected by `mode_i`/`mode_s`
    (case-insensitive):
      - "direct": homogeneous geometric delays when len(c) == 1, or the
        two-layer Fermat minimum through the flat interface at z = 0 when
        len(c) == 2 (computeFmcDirectFocalDelay.m /
        computeLayeredFmcDirectFocalDelay.m);
      - "halfskip": two-layer delays with the layer-2 endpoint mirrored
        about the back wall at depth H (computeLayeredFmcHalfSkipFocal-
        Delay.m); requires len(c) == 2 and param.H.

    With param.spread_angle set, per-element beam-coverage masks matched
    to the two legs are computed as well (direct coverage for a "direct"
    leg, wall-mirrored skip coverage for a "halfskip" leg); otherwise both
    masks are None (full aperture) and exec runs the unmasked kernel. The
    delay tables are float64 seconds laid out (nz, nx, Ne), bit-identical
    to the MATLAB sources (golden-tested within 1e-12).

    Returns:
        Fmc2dDasSpecificModeHandle ready for repeated
        fmc2d_das_specific_mode_exec calls.

    Raises:
        ValueError: on unknown modes, malformed elem_pos/c/H/intf_dx/
            spread_angle/t_array, or "halfskip" without a two-layer
            medium or a back-wall depth.
    """
    key_i = _validate_specific_mode(mode_i, "mode_i")
    key_s = _validate_specific_mode(mode_s, "mode_s")

    c_arr = np.atleast_1d(np.asarray(param.c, dtype=np.float64)).ravel()
    if c_arr.size not in (1, 2) or not np.all(np.isfinite(c_arr)) or np.any(c_arr <= 0):
        raise ValueError(
            f"param.c must contain one (homogeneous) or two (layered) positive "
            f"finite speeds of sound in m/s, got {param.c!r}."
        )
    if (key_i == "halfskip" or key_s == "halfskip") and c_arr.size != 2:
        raise ValueError("the halfskip mode requires a two-layer param.c = [c0, c1].")
    if param.spread_angle is not None and c_arr.size != 2:
        raise ValueError(
            "param.spread_angle (coverage masks) requires a two-layer "
            "param.c = [c0, c1]: the Snell-refracted coverage is undefined "
            "in a homogeneous medium."
        )

    H = param.H
    if H is not None:
        H_arr = np.atleast_1d(np.asarray(H, dtype=np.float64)).ravel()
        if H_arr.size != 1 or not np.isfinite(H_arr[0]):
            raise ValueError(f"param.H must be a finite back-wall depth in m, got {param.H!r}.")
        H = float(H_arr[0])
    if (key_i == "halfskip" or key_s == "halfskip") and H is None:
        raise ValueError("the halfskip mode requires param.H (back-wall depth in m) to be set.")

    if param.t_array is not None:
        t = np.ascontiguousarray(np.asarray(param.t_array, dtype=np.float64).ravel())
        if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
            raise ValueError("param.t_array must be a strictly increasing finite time vector in s.")
    else:
        t = None

    grid = param.image_grid
    roi_size = np.array([grid.hx, grid.hz], dtype=np.float64)
    roi_pixel = np.array([grid.dx, grid.dz], dtype=np.float64)
    roi_pos = np.array([grid.px, grid.pz], dtype=np.float64)

    def delay_table(key):
        if c_arr.size == 1:
            return _compute_fmc_direct_focal_delay(roi_size, roi_pixel, roi_pos,
                                                   param.elem_pos, c_arr[0])
        if key == "direct":
            return _compute_layered_fmc_direct_focal_delay(roi_size, roi_pixel, roi_pos,
                                                           param.elem_pos, c_arr, param.intf_dx)
        return _compute_layered_fmc_half_skip_focal_delay(roi_size, roi_pixel, roi_pos,
                                                          param.elem_pos, c_arr, H, param.intf_dx)

    delay_i = delay_table(key_i)
    delay_s = delay_table(key_s)

    if param.spread_angle is not None:
        mask_d, mask_sk = _compute_element_coverage_mask(roi_size, roi_pixel, roi_pos,
                                                         param.elem_pos, c_arr,
                                                         param.spread_angle, H)
        mask_i = mask_d if key_i == "direct" else mask_sk
        mask_s = mask_d if key_s == "direct" else mask_sk
    else:
        mask_i = mask_s = None

    param_copy = copy.deepcopy(param)
    param_copy.t_array = t
    param_copy.H = H

    return Fmc2dDasSpecificModeHandle(
        param=param_copy,
        delay_i=delay_i,
        delay_s=delay_s,
        mask_i=mask_i,
        mask_s=mask_s,
        img=None,
    )


def fmc2d_das_specific_mode_exec(
        handle: Fmc2dDasSpecificModeHandle, rfdata, normalize: bool = True
) -> NDArray[np.float64]:
    """Run one specific-mode DAS reconstruction on an FMC frame.

    rfdata must be shaped (nt, nv, nv) (time, receiver j, transmitter i)
    matching the handle tables: nv equals the element count of
    param.elem_pos and nt equals param.t_array.size (param.t_array must
    have been set; create accepts None only for delay-table-only usage).

    Each trace is Hilbert transformed along time and sampled at
    delay_i[..., i] + delay_s[..., j] with linear interpolation (0.0
    outside [t_array[0], t_array[-1]]); the contributions are coherently
    summed over all (i, j) pairs, optionally weighted by the coverage
    masks, and the envelope is written into handle.img. With
    normalize=True (default) the envelope is divided by its maximum
    (matching fmcDasSpecificMode.m; an all-zero envelope yields NaN);
    with normalize=False the raw envelope is returned (absolute
    amplitudes, e.g. for influence maps).

    Returns:
        handle.img -- the SAME (nz, nx) float64 buffer on every call
        (allocated on the first call; consecutive calls overwrite it).
        Copy the result if it must survive a subsequent exec.
    """
    di = np.ascontiguousarray(handle.delay_i)
    ds = np.ascontiguousarray(handle.delay_s)
    nv = di.shape[2]

    rf = np.asarray(rfdata)
    if rf.ndim != 3 or rf.shape[1] != nv or rf.shape[2] != nv:
        raise ValueError(
            f"rfdata must have shape (nt, {nv}, {nv}) to match the delay "
            f"tables, got {rf.shape}."
        )
    if di.shape != ds.shape:
        raise ValueError(
            f"the incident and scattered delay tables do not match: got "
            f"{di.shape} and {ds.shape}."
        )

    if handle.param.t_array is None:
        raise ValueError(
            "param.t_array must be set before exec (create accepts None only "
            "for delay-table-only usage)."
        )
    t = np.ascontiguousarray(np.asarray(handle.param.t_array, dtype=np.float64).ravel())
    nt = rf.shape[0]
    if t.shape[0] != nt:
        raise ValueError(f"t_array must have one entry per RF sample ({nt}), got {t.shape[0]}.")

    nz, nx = di.shape[0], di.shape[1]
    if handle.img is None or handle.img.shape != (nz, nx):
        handle.img = np.zeros((nz, nx), dtype=np.float64)

    iqdata = np.ascontiguousarray(hilbert(np.asarray(rfdata, dtype=np.float64), axis=0))

    if handle.mask_i is None and handle.mask_s is None:
        _fmc_das_specific_mode_jit(iqdata, t, di, ds, handle.img)
    else:
        mi = (np.ones((nz, nx, nv), dtype=np.float64) if handle.mask_i is None
              else np.ascontiguousarray(handle.mask_i))
        ms = (np.ones((nz, nx, nv), dtype=np.float64) if handle.mask_s is None
              else np.ascontiguousarray(handle.mask_s))
        if mi.shape != (nz, nx, nv) or ms.shape != (nz, nx, nv):
            raise ValueError(
                f"mask_i/mask_s must have shape ({nz}, {nx}, {nv}) to match the "
                f"delay tables, got {mi.shape} and {ms.shape}."
            )
        _fmc_das_specific_mode_masked_jit(iqdata, t, di, ds, mi, ms, handle.img)

    if normalize:
        peak = handle.img.max()
        with np.errstate(invalid="ignore", divide="ignore"):
            handle.img /= peak
    return handle.img
