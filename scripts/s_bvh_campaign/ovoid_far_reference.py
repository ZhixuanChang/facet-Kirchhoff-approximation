"""Two illuminated original-ovoid surface rules for the canonical reciprocal S."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import roots_legendre

from s_bvh_campaign import ovoid_geometry
from s_bvh_campaign.core import json_write, sha256
from s_bvh_campaign.ovoid_far_mesh import evaluate


def hemisphere(incidence, order):
    """Integrate over the lit hemisphere in pre-stretch normal coordinates."""
    g, weights = roots_legendre(order)
    cos_theta = (g + 1) / 2
    axis = -incidence / np.array([1., .8, 1.2])
    axis /= np.linalg.norm(axis)
    side = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    side /= np.linalg.norm(side)
    phi = (np.arange(2*order) + .37) * np.pi / order
    radial = np.cos(phi)[:, None]*side + np.sin(phi)[:, None]*np.cross(axis, side)
    unit = cos_theta[:, None, None]*axis + np.sqrt(1-cos_theta**2)[:, None, None]*radial
    xyz, normal, jac = ovoid_geometry.surface(unit.reshape(-1, 3))
    weight = np.repeat(weights / 2, 2*order) * np.pi / order * jac
    if np.any(normal @ incidence >= 0):
        raise ValueError("Unlit point in hemisphere quadrature")
    return xyz, normal*weight[:, None]


@lru_cache(maxsize=1)
def disk_normalization():
    """Obtain the volume and axial centroid from horizontal elliptical slices."""
    t, w = roots_legendre(24)
    radial_factor = 1 - .25*t**3
    z = 1.2*(radial_factor*t + .375*t**2 - .075)
    dz_dt = 1.2*(1 + .75*t - t**3)
    disk_area = .8*np.pi*radial_factor**2*(1-t**2)
    volume = np.sum(w * disk_area * dz_dt)
    z_center = np.sum(w * z * disk_area * dz_dt) / volume
    return np.cbrt((4*np.pi / 3) / volume), z_center


def meridians(incidence, order):
    """Cut each Cartesian meridian at its exact shadow boundary.

    Construct the signed area vector from the two parametric tangents.
    This rule derives points, normals, area and volume centering independently
    of the support-coordinate surface implementation used by hemisphere().
    """
    g, w = roots_legendre(order)
    # Nonperiodic Gauss quadrature on four quarter circles, distinct from
    # the shifted periodic trapezoidal rule of the hemisphere parameterization.
    phi = (np.arange(4)[:, None]*np.pi/2 + (g+1)*np.pi/4).ravel()
    phi_w = np.tile(w*np.pi/4, 4)
    cosine, sine = np.cos(phi)[:, None], np.sin(phi)[:, None]
    a = incidence[0]*cosine + incidence[1]*sine/.8
    b = incidence[2]/1.2
    if abs(b) < 1e-12:
        raise ValueError("The canonical meridian rule requires a nonzero axial incidence")
    cut = np.arctan2(abs(b), -np.sign(b)*a)
    lower, upper = (cut, np.pi) if b > 0 else (0., cut)
    theta = lower + (g+1)*(upper-lower)/2
    t, s = np.cos(theta), np.sin(theta)
    radius = (1-.25*t**3)*s
    dr = (1-.25*t**3)*t + .75*t**2*s**2
    z = 1.2*((1-.25*t**3)*t + .375*t**2 - .075)
    dz = -1.2*s*(1+.75*t-t**3)
    scale, centroid = disk_normalization()
    xyz = scale*np.stack([radius*cosine, .8*radius*sine, z-centroid], axis=-1)
    tangent_theta = np.stack([dr*cosine, .8*dr*sine, dz], axis=-1)
    tangent_phi = np.stack([-radius*sine, .8*radius*cosine, np.zeros_like(z)], axis=-1)
    area_vector = scale**2*np.cross(tangent_theta, tangent_phi)
    weights = phi_w[:, None]*(upper-lower)/2*w
    if np.any(area_vector @ incidence >= 0):
        raise ValueError("Unlit point in meridian quadrature")
    return xyz.reshape(-1, 3), (weights[:, :, None]*area_vector).reshape(-1, 3)


def run(inputs, legacy_root, archive, rule, orders):
    sys.path.insert(0, str(legacy_root))
    from tools import facet_v2_ka_mesh as legacy
    from meter_scale import historical_geometry
    incidence, observers = legacy.views()
    contract = json.loads((inputs/"sphere-contract.json").read_text())
    nodes = {"hemisphere": hemisphere, "meridians": meridians}[rule]
    for order in orders:
        output = archive / f"reference-{rule}-q{order}"
        output.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()

        def directed(di, obs, k):
            xyz, area_vector = nodes(di, order)
            answer = np.zeros((len(obs), len(k)), complex)
            for i, o in enumerate(obs):
                phase = xyz @ (di-o)
                weights = area_vector @ o
                for first in range(0, len(xyz), 1024):
                    selected = slice(first, first+1024)
                    answer[i] += weights[selected] @ np.exp(1j*phase[selected, None]*k)
            return answer

        h, d = evaluate(directed, contract, incidence, observers, legacy.rotation())
        np.savez_compressed(output/"response.npz", H=h, D=d,
                            frequencies_hz=contract["frequencies_hz"], time_s=contract["time_s"])
        records = [Path(__file__), Path(__file__).with_name("ovoid_far_mesh.py"),
                   Path(__file__).with_name("core.py"), Path(legacy.__file__),
                   Path(ovoid_geometry.__file__), Path(historical_geometry.__file__),
                   inputs/"sphere-contract.json"]
        json_write(output/"run.json", dict(rule=rule, order=order, seconds=time.perf_counter()-start,
                   response_sha256=sha256(output/"response.npz"), sources={p.name:sha256(p) for p in records}))
        print(rule, order, round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("legacy_root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("rule", choices=("hemisphere", "meridians"))
    parser.add_argument("--orders", type=int, nargs="+", default=[24, 36, 48])
    args = parser.parse_args()
    run(args.inputs, args.legacy_root, args.archive, args.rule, args.orders)
