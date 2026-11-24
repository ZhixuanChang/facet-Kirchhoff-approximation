"""Prepare and run the two canonical ovoid finite-aperture native ladders.

Run with the native muss interpreter and PYTHONPATH including scripts and
the selected muss src directory. Each response is a complete 32-by-32 FMC.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from rf_benchmark.contract import contract_digest
from s_bvh_campaign.core import json_write, manifest, sha256
from s_bvh_campaign.ovoid_geometry import mesh
from s_bvh_campaign.summarize import comparison, verify


METHODS = ('icosphere', 'fibonacci')
LEVELS = (2, 3, 4, 5)


def prepare(inputs, root):
    target = root/'finite-inputs'
    target.mkdir(parents=True, exist_ok=False)
    sphere = inputs/'sphere-contract.json'
    source_manifest = json.loads((inputs/'manifest.json').read_text())
    assert source_manifest[sphere.name]['sha256'] == sha256(sphere)
    contract = json.loads(sphere.read_text())
    assert contract['case_sha256'] == contract_digest(contract)
    contract['geometry']['kind'] = 'ovoid'
    contract['case_sha256'] = contract_digest(contract)
    json_write(target/'ovoid-contract.json', contract)
    rows = []
    for method in METHODS:
        for level in LEVELS:
            source = inputs/f'sphere-{method}-G{level}.npz'
            assert source_manifest[source.name]['sha256'] == sha256(source)
            vertices, faces = mesh(inputs, method, level)
            name = f'ovoid-{method}-G{level}.npz'
            np.savez_compressed(target/name, vertices=vertices, faces=faces)
            rows.append(dict(method=method, level=level, facets=len(faces),
                             file=name, sha256=sha256(target/name),
                             source=source.name, source_sha256=sha256(source)))
    json_write(target/'inputs.json', dict(
        source_directory=inputs.as_posix(),
        sphere_contract_sha256=sha256(sphere),
        ovoid_contract_sha256=sha256(target/'ovoid-contract.json'),
        mesh_generator_sha256=sha256(Path(__file__).with_name('ovoid_geometry.py')),
        base_geometry_sha256=sha256(Path(__file__).parent.parent/'meter_scale/historical_geometry.py'),
        meshes=rows))
    print(f'Prepared and verified {manifest(target)} inputs.', flush=True)


def acquire(root, muss_root, methods, levels):
    inputs = root/'finite-inputs'
    verify(inputs)
    for level in levels:
        for method in methods:
            history = []
            consecutive = 0
            for order in range(2, 13):
                out = root/f'finite-{method}-G{level}-q{order}'
                if not (out/'manifest.json').exists():
                    subprocess.run([
                        sys.executable, '-m', 's_bvh_campaign.native',
                        '--muss-root', str(muss_root), '--mesh',
                        str(inputs/f'ovoid-{method}-G{level}.npz'),
                        '--contract', str(inputs/'ovoid-contract.json'),
                        '--output', str(out), '--order', str(order)
                    ], check=True)
                verify(out)
                record = json.loads((out/'result.json').read_text())
                assert record['status'] == 'completed' and record['identity_stable']
                with np.load(out/'response.npz') as raw:
                    current = {name:raw[name] for name in ('H_sc','D_sc')}
                if history:
                    step = comparison(history[-1], current, .001)
                    consecutive = consecutive + 1 if step['passed'] else 0
                    print(method, level, order, 'stable transitions', consecutive, flush=True)
                history.append(current)
                if consecutive >= 2:
                    break
            else:
                raise RuntimeError(f'Quadrature did not stabilize for {method} G{level}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'acquire'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--muss-root', type=Path)
    p.add_argument('--levels', type=int, nargs='+', choices=LEVELS, default=LEVELS)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    a = p.parse_args()
    if a.action == 'prepare':
        prepare(a.inputs, a.root)
    else:
        acquire(a.root, a.muss_root.resolve(), a.methods, a.levels)


if __name__ == '__main__':
    main()
