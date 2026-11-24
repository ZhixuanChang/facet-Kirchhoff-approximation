"""Reconcile the finite ovoid evidence and grade the complete H/RF ladders."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from rf_benchmark.contract import contract_digest, settings_digest
from s_bvh_campaign.core import json_write, manifest as write_manifest, sha256, signed_rf
from s_bvh_campaign.ovoid_finite import LEVELS, METHODS
from s_bvh_campaign.summarize import comparison, confirm_ladder, verify


SOURCE_FILES = (
    'scripts/s_bvh_campaign/ovoid_finite.py',
    'scripts/s_bvh_campaign/ovoid_finite_summary.py',
    'scripts/s_bvh_campaign/ovoid_geometry.py',
    'scripts/s_bvh_campaign/native.py',
    'scripts/s_bvh_campaign/summarize.py',
    'scripts/s_bvh_campaign/core.py',
    'scripts/rf_benchmark/contract.py',
    'scripts/meter_scale/historical_geometry.py',
    'data/provenance/s-bvh-geometry-fix-archive.json',
    'data/evidence/s-bvh-geometry-fix-2026-11-16-01/preflight.json',
)


def freeze_sources(root):
    target = root/'finite-source'
    project = Path(__file__).resolve().parents[2]
    target.mkdir(parents=True, exist_ok=False)
    for name in SOURCE_FILES:
        copied = target/name
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project/name, copied)
        assert sha256(copied) == sha256(project/name)
    write_manifest(target)


def observable(folder, contract, native=False):
    with np.load(folder/'response.npz') as raw:
        h, d = raw['H_sc'], raw['D_sc']
        assert np.array_equal(raw['frequencies'], contract['frequencies_hz'])
        assert np.array_equal(raw['time'], contract['time_s'])
        assert h.shape == (32, 149) and d.shape == (32, 256)
        np.testing.assert_allclose(d, signed_rf(h, contract), rtol=0, atol=1e-12)
        if native:
            full = raw['H_tx']
            assert full.shape == (32, 32, 149) and np.isfinite(full).all()
            assert np.array_equal(full, full.swapaxes(0, 1))
            assert np.array_equal(h, np.einsum('t,trf->rf', contract['source_weights'], full))
    return {'H_sc': h, 'D_sc': d}


def summarize(root, reference, reference_qualified, sources):
    inputs = root/'finite-inputs'
    archives = {}

    def reconcile(folder):
        key = folder.relative_to(root).as_posix()
        archives[key] = dict(payloads=verify(folder), manifest_sha256=sha256(folder/'manifest.json'))

    reconcile(inputs)
    reconcile(root/'finite-source')
    for name in SOURCE_FILES:
        assert sha256(root/'finite-source'/name) == sha256(Path(__file__).resolve().parents[2]/name)
    manifest = json.loads((inputs/'inputs.json').read_text())
    contract = json.loads((inputs/'ovoid-contract.json').read_text())
    contract_sha = sha256(inputs/'ovoid-contract.json')
    assert contract_sha == manifest['ovoid_contract_sha256']
    assert contract_digest(contract) == contract['case_sha256']
    sphere = json.loads((sources/'sphere-contract.json').read_text())
    assert sha256(sources/'sphere-contract.json') == manifest['sphere_contract_sha256']
    sphere['geometry']['kind'] = 'ovoid'
    sphere['case_sha256'] = contract_digest(sphere)
    assert sphere == contract
    assert reference_qualified is True
    reference_files = verify(reference)
    ref = observable(reference, contract)
    rows_by_mesh = {}
    far_mesh_digests = {}
    identities = []
    for mesh in manifest['meshes']:
        method, level = mesh['method'], mesh['level']
        name = f'ovoid-{method}-G{level}'
        assert sha256(inputs/mesh['file']) == mesh['sha256']
        assert sha256(sources/mesh['source']) == mesh['source_sha256']
        if (root/'far-01').is_dir():
            digest = sha256(root/'far-01'/name/'mesh.npz')
            assert digest == mesh['sha256']
            far_mesh_digests[name] = digest
        rows, outputs = [], []
        folders = sorted(root.glob(f'finite-{method}-G{level}-q*'),
                         key=lambda p: int(p.name.rsplit('q', 1)[1]))
        for folder in folders:
            reconcile(folder)
            meta = json.loads((folder/'result.json').read_text())
            assert meta['mesh_sha256'] == mesh['sha256'] and meta['contract_sha256'] == contract_sha
            assert meta['status'] == 'completed' and meta['identity_stable']
            assert not meta['source']['source_dirty']
            assert meta['metadata']['backend'] == 'cuda_cpp'
            assert meta['metadata']['surface_operator'] == 'reciprocal_S_additive_leg_masks'
            assert meta['metadata']['executed_mechanisms'] == ['surface']
            assert meta['stats']['visibility']['resolved_algorithm'] == 'convex'
            assert meta['runner_sha256'] == sha256(Path(__file__).with_name('native.py'))
            identity = {k:meta['source'][k] for k in (
                'source_revision', 'binary_sha256', 'build_manifest_sha256', 'device')}
            identity['runtime_sources_digest'] = settings_digest(meta['source']['runtime_source_sha256'])
            if identity not in identities:
                identities.append(identity)
            order = meta['order']
            nodes = meta['stats']['workload']['integration_nodes']
            assert nodes == mesh['facets']*order**2
            actual = observable(folder, contract, native=True)
            row = dict(order=order, path=folder.name, integration_nodes=nodes,
                       accuracy=comparison(actual, ref))
            if outputs:
                row['refinement'] = comparison(outputs[-1], actual, .001)
            rows.append(row)
            outputs.append(actual)
        assert [r['order'] for r in rows] == list(range(2, max(r['order'] for r in rows)+1))
        chosen = confirm_ladder(rows, outputs)
        assert rows[-1]['quadrature_qualified']
        rows_by_mesh[name] = dict(facets=mesh['facets'], method=method, level=level,
                                  results=rows, minimum_passing_order=chosen,
                                  qualified_pass=chosen is not None)
    assert set(rows_by_mesh) == {f'ovoid-{m}-G{g}' for m in METHODS for g in LEVELS}
    assert len(identities) == 1
    native_archive = json.loads((root/'finite-source/data/provenance/s-bvh-geometry-fix-archive.json').read_text())
    prior = Path(__file__).resolve().parents[2]/native_archive['root']
    assert sha256(prior/'manifest.json') == native_archive['root_manifest_sha256']
    preflight_hash = json.loads((prior/'manifest.json').read_text())['preflight.json']['sha256']
    assert sha256(prior/'preflight.json') == preflight_hash
    accepted = json.loads((prior/'preflight.json').read_text())['source']
    for key in ('source_revision', 'binary_sha256', 'build_manifest_sha256'):
        assert identities[0][key] == accepted[key]
    assert identities[0]['runtime_sources_digest'] == settings_digest(accepted['runtime_source_sha256'])
    assert {d.name for d in root.glob('finite-*') if d.is_dir()} == set(archives)
    return dict(schema=1, root=root.as_posix(), gates=dict(reference_and_quadrature=.001,
                overall=.01, channel=.02), backend='native mixed-precision CUDA; auto/target convex',
                scope='32 coherent receive channels, 149 complex bins, 256 signed RF samples; surface S',
                tested_orders='Increasing integer triangle orders starting at 2, as in the canonical smooth-body ladder',
                contract_sha256=contract_sha, sources=identities, reference=dict(
                    path=reference.relative_to(root).as_posix(), passed=True,
                    verified_payload_files=reference_files, manifest_sha256=sha256(reference/'manifest.json'),
                    response_sha256=sha256(reference/'response.npz'),
                    result_sha256=sha256(reference/'result.json')),
                verification='Complete reciprocal 32 x 32 matrices, exact weighted contraction, signed RF replay, source identities, directory counts and payload hashes checked',
                verified_payload_count=sum(v['payloads'] for v in archives.values()),
                verified_file_count=sum(v['payloads']+1 for v in archives.values()),
                native_run_count=sum(len(m['results']) for m in rows_by_mesh.values()),
                archives=archives, finite=rows_by_mesh, independent_finite={},
                matching_far_field_mesh_digests=far_mesh_digests,
                scripts={p:sha256(Path(__file__).with_name(p)) for p in (
                    'ovoid_finite.py','ovoid_finite_summary.py','native.py','core.py','summarize.py')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--freeze-sources', action='store_true',
                   help='Create the immutable local source snapshot on the first grading run')
    a = p.parse_args()
    reference = a.root/'reference-qualified'
    refmeta = json.loads((reference/'result.json').read_text())
    assert refmeta['contract_sha256'] == sha256(a.root/'finite-inputs/ovoid-contract.json')
    if a.freeze_sources:
        freeze_sources(a.root)
    summary = summarize(a.root, reference, refmeta['qualified'], a.inputs)
    json_write(a.output, summary)
    for name, item in summary['finite'].items():
        last = item['results'][-1]
        print(name, last['order'], item['minimum_passing_order'],
              [last['accuracy'][key][metric] for key in ('H_sc','D_sc')
               for metric in ('relative_l2','max_channel_relative_l2')])


if __name__ == '__main__':
    main()
