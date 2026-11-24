"""Frozen canonical plane-wave panel integrals for the two ovoid ladders."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from s_bvh_campaign.core import json_write, reciprocal_farfield, sha256, signed_rf
from s_bvh_campaign.ovoid_geometry import mesh


CONFIGS = [(ka, pose) for ka in (2, 5) for pose in (0, 1)]


def evaluate(directed, contract, incidence, observers, rotation):
    frequency = np.asarray(contract["frequencies_hz"])
    speed = contract["medium"]["c0_m_s"]
    h = []
    for ka, pose in CONFIGS:
        radius = ka * speed / (2 * np.pi * 750000.)
        k = 2 * np.pi * frequency * radius / speed
        transform = rotation if pose else np.eye(3)
        integral = reciprocal_farfield(lambda d, o: directed(d, o, k),
                                       incidence @ transform, observers @ transform)
        h.append(-1j * frequency / speed * radius**2 * integral
                 * np.exp(2j * np.pi * frequency * 20e-6))
    h = np.asarray(h)
    d = np.asarray([signed_rf(spectrum, contract) for spectrum in h])
    if h.shape != (4, 32, 149) or d.shape != (4, 32, 256):
        raise ValueError("Incomplete canonical observations")
    return h, d


def compute(inputs, legacy_root, archive, method):
    from s_bvh_campaign import ovoid_geometry
    from meter_scale import historical_geometry

    sys.path.insert(0, str(legacy_root))
    from tools import facet_v2_ka_mesh as legacy
    incidence, observers = legacy.views()
    contract = json.loads((inputs / "sphere-contract.json").read_text())
    for level in range(2, 6):
        name = f"ovoid-{method}-G{level}"
        output = archive / name
        output.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()
        vertices, faces = mesh(inputs, method, level)
        triangles = vertices[faces]
        twice_area = np.cross(triangles[:, 1]-triangles[:, 0],
                              triangles[:, 2]-triangles[:, 0])
        if np.min(np.einsum("ij,ij->i", twice_area, triangles[:, 0])) <= 0:
            raise ValueError("Degenerate or inward ovoid facet")
        np.savez_compressed(output / "mesh.npz", vertices=vertices, faces=faces)

        def panels(d, obs, k):
            # Sum the archived integral in manageable blocks, including its
            # order-four Duffy evaluation for near-normal incidence.
            answer = np.zeros((len(obs), len(k)), complex)
            for start_face in range(0, len(faces), 384):
                answer += legacy.panel_response(vertices, faces[start_face:start_face+384], d, obs, k)
            return answer

        h, d = evaluate(panels, contract, incidence, observers, legacy.rotation())
        np.savez_compressed(output / "response.npz", H=h, D=d,
                            frequencies_hz=contract["frequencies_hz"], time_s=contract["time_s"])
        records = [Path(__file__), Path(ovoid_geometry.__file__), Path(historical_geometry.__file__),
                   Path(legacy.__file__), Path(__file__).with_name("core.py"),
                   inputs/"sphere-contract.json", inputs/f"sphere-{method}-G{level}.npz"]
        json_write(output / "run.json", dict(id=name, method=method, level=level, facets=len(faces),
                   seconds=time.perf_counter()-start, mesh_sha256=sha256(output/"mesh.npz"),
                   response_sha256=sha256(output/"response.npz"),
                   sources={p.name:sha256(p) for p in records}))
        print(name, len(faces), round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("legacy_root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("method", choices=("icosphere", "fibonacci"))
    args = parser.parse_args()
    compute(args.inputs, args.legacy_root, args.archive, args.method)
