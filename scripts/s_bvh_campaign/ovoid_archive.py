"""Verify the complete ovoid campaign against its run and publication manifests."""
import argparse
import json
from pathlib import Path

from s_bvh_campaign.core import json_write, sha256


def inventory(root, provenance):
    far = json.loads((provenance / 'ovoid-far.json').read_text())
    finite = json.loads((provenance / 'ovoid-finite.json').read_text())
    reference = json.loads((root / 'reference-qualified/result.json').read_text())
    if not reference['qualified']:
        raise ValueError('Finite-aperture reference did not qualify')
    expected = {name: entry['manifest_sha256'] for name, entry in finite['archives'].items()}
    expected[finite['reference']['path']] = finite['reference']['manifest_sha256']
    for name, run in reference['runs'].items():
        expected[name] = run['manifest_sha256']
    expected['far-01'] = far['manifest_sha256']
    records = {}
    for directory in sorted(root.iterdir()):
        manifest = directory / 'manifest.json'
        entries = json.loads(manifest.read_text())
        checksum = sha256(manifest)
        if checksum != expected.get(directory.name):
            raise ValueError(f'Unrecognized or changed run manifest: {directory}')
        paths = {p.relative_to(directory).as_posix(): p for p in directory.rglob('*')
                 if p.is_file() and p != manifest}
        if set(paths) != set(entries):
            raise ValueError(f'File list differs from manifest: {directory}')
        for name, path in paths.items():
            if path.stat().st_size != entries[name]['bytes'] or sha256(path) != entries[name]['sha256']:
                raise ValueError(f'Payload differs from manifest: {path}')
        records[directory.name] = dict(files=1 + len(paths), manifest_sha256=checksum,
                                       bytes=manifest.stat().st_size + sum(v['bytes'] for v in entries.values()))
    if set(records) != set(expected):
        raise ValueError('Missing campaign run')
    return dict(root=root.as_posix(), runs=records,
                files=sum(r['files'] for r in records.values()),
                bytes=sum(r['bytes'] for r in records.values()),
                summaries={name: sha256(provenance / name) for name in ('ovoid-far.json', 'ovoid-finite.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('index', type=Path)
    parser.add_argument('--create', action='store_true', help='Write an index to a fresh path')
    args = parser.parse_args()
    result = inventory(args.root, args.index.parent)
    if args.create:
        json_write(args.index, result)
    if result != json.loads(args.index.read_text()):
        raise ValueError('Published archive identity differs from the current files')
    print(f"Verified {result['files']} files in {len(result['runs'])} runs, {result['bytes']} bytes.")
