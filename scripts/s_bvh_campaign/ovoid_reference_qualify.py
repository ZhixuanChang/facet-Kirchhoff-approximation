"""Verify both original-ovoid reference ladders and freeze the primary response."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from s_bvh_campaign import core
from s_bvh_campaign.summarize import verify


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare(actual, reference):
    result = {key: core.metrics(actual[key], reference[key], .001, .001)
              for key in ('H_sc', 'D_sc')}
    result['passed'] = all(r['passed'] for r in result.values())
    return result


def validate_acquisition(reference, contract):
    oriented = reference['K_half_tx']
    reciprocal = oriented + oriented.transpose(1, 0, 2)
    np.testing.assert_array_equal(reciprocal, reference['H_tx'])
    weighted = np.einsum('t,trf->rf', contract['source_weights'], reciprocal)
    np.testing.assert_array_equal(weighted, reference['H_sc'])
    np.testing.assert_array_equal(contract['frequencies_hz'], reference['frequencies'])
    np.testing.assert_array_equal(contract['time_s'], reference['time'])
    # Explicitly build both frequency halves, checking the signed waveform
    # without using the production IRFFT or the acquisition synthesis helper.
    n = contract['fft_size']
    bins = np.asarray(contract['active_bins'])
    pulse = np.array(contract['pulse_spectrum_real']) + 1j * np.array(contract['pulse_spectrum_imag'])
    spectrum = np.zeros((len(weighted), n), complex)
    spectrum[:, bins] = weighted.conj() * pulse[bins]
    spectrum[:, -bins] = spectrum[:, bins].conj()
    wave = np.fft.ifft(spectrum, axis=-1).real[:, :len(contract['time_s'])]
    np.testing.assert_allclose(wave, reference['D_sc'], rtol=5e-14,
                               atol=1e-14 * np.max(abs(wave)))


def qualify(root, sphere_contract, output):
    project = Path(__file__).resolve().parents[2]
    contract_path = root / 'finite-inputs/ovoid-contract.json'
    contract_hash = core.sha256(contract_path)
    contract, sphere = read(contract_path), read(sphere_contract)
    if contract['geometry']['kind'] != 'ovoid' or sphere['geometry']['kind'] != 'sphere':
        raise ValueError('Wrong target identities')
    for key in sphere.keys() | contract.keys():
        if key == 'case_sha256':
            continue
        left, right = sphere[key], contract[key]
        if key == 'geometry':
            left, right = ({k: v for k, v in value.items() if k != 'kind'} for value in (left, right))
        if left != right:
            raise ValueError(f'Disagreement with canonical acquisition in {key}')
    runs, checks, source_hashes = {}, {}, {}
    finest = {}
    for method, orders in dict(cap=[18, 24, 30], meridian=[24, 30, 36]).items():
        previous = None
        for order in orders:
            name = f'reference-{method}-{order}'
            directory = root / name
            payload_files = verify(directory)
            meta = read(directory / 'result.json')
            if (meta['method'], meta['order'], meta['contract_sha256'], meta['status']) != (
                    method, order, contract_hash, 'completed'):
                raise ValueError(f'Unexpected acquisition record in {name}')
            for source, digest in meta['sources'].items():
                if core.sha256(project / source) != digest:
                    raise ValueError(f'Source identity changed for {source}')
                source_hashes[source] = digest
            with np.load(directory / 'response.npz') as arrays:
                validate_acquisition(arrays, contract)
                current = {key: arrays[key] for key in ('H_sc', 'D_sc')}
            runs[name] = dict(payload_files=payload_files,
                              manifest_sha256=core.sha256(directory / 'manifest.json'),
                              response_sha256=core.sha256(directory / 'response.npz'))
            if previous is not None:
                checks[f'{last_name}_against_{name}'] = compare(previous, current)
            previous, last_name = current, name
        finest[method] = current
    checks['independent_meridian36_against_cap30'] = compare(finest['meridian'], finest['cap'])
    accepted = all(comparison['passed'] for comparison in checks.values())
    output.mkdir(parents=True, exist_ok=False)
    primary_name = 'reference-cap-30'
    if accepted:
        shutil.copyfile(root / primary_name / 'response.npz', output / 'response.npz')
        if core.sha256(output / 'response.npz') != runs[primary_name]['response_sha256']:
            raise ValueError('Primary response copy mismatch')
    script = Path(__file__).resolve().relative_to(project).as_posix()
    source_hashes[script] = core.sha256(project / script)
    helper = 'scripts/s_bvh_campaign/summarize.py'
    source_hashes[helper] = core.sha256(project / helper)
    for name in source_hashes:
        target = output / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / name, target)
        if core.sha256(target) != source_hashes[name]:
            raise ValueError(f'Frozen source copy mismatch in {name}')
    core.json_write(output / 'result.json', dict(
        qualified=accepted, operator='S', shape='canonical equal-volume original ovoid',
        primary=primary_name, independent='reference-meridian-36',
        contract='finite-inputs/ovoid-contract.json', contract_sha256=contract_hash,
        inherited_sphere_contract_sha256=core.sha256(sphere_contract),
        gates=dict(global_relative_l2=.001, per_channel_relative_l2=.001),
        runs=runs, comparisons=checks, sources=source_hashes,
        data_shapes=dict(H_tx=[32, 32, len(contract['frequencies_hz'])],
                         H_sc=[32, len(contract['frequencies_hz'])], D_sc=[32, len(contract['time_s'])])))
    core.manifest(output)
    count = verify(output)
    print(f'reference qualified={accepted}; {len(runs)} run manifests and {count} qualified payloads verified')
    if not accepted:
        raise RuntimeError('Reference qualification failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--sphere-contract', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    options = parser.parse_args()
    qualify(options.root, options.sphere_contract, options.output)
