"""Reconcile every payload in a run tree with its stage manifests."""
import argparse
import hashlib
import json
from pathlib import Path


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def declarations(path):
    raw = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(raw, list):
        return {row['path']: (row['bytes'], row['sha256']) for row in raw}
    return {name: (row['bytes'], row['sha256']) if isinstance(row, dict) else tuple(row)
            for name, row in raw.items()}


def inventory(root):
    files = sorted(p for p in root.rglob('*') if p.is_file())
    expected = {}
    manifests = [p for p in files if p.name=='manifest.json']
    for file in manifests:
        for name, (size, digest) in declarations(file).items():
            path = (file.parent/name).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f'Manifest entry outside archive: {name}')
            record = size, digest.lower()
            if expected.setdefault(path, record) != record:
                raise ValueError(f'Conflicting stage identities for {path}')
    if missing := (set(expected) - set(files)):
        raise ValueError(f'Missing manifest entries: {sorted(missing)}')
    table = []
    for path in files:
        size, sha = path.stat().st_size, checksum(path)
        if path in expected and expected[path] != (size, sha):
            raise ValueError(f'Payload differs from its manifest: {path}')
        table.append(dict(path=path.relative_to(root).as_posix(), bytes=size, sha256=sha,
                          stage_verified=path in expected, manifest=path in manifests))
    if set(files) != set(p for p in root.rglob('*') if p.is_file()):
        raise RuntimeError('Archive tree changed during verification')
    return table


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path, help='New run directory outside the audited tree')
    a = p.parse_args()
    root, out = a.root.resolve(), a.output.resolve()
    if out.is_relative_to(root):
        p.error('The audit itself must live outside the tree it covers')
    rows = inventory(root)
    out.mkdir(parents=True, exist_ok=False)
    target = out/'inventory.json'
    target.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    raw = [r['path'] for r in rows if not (r['manifest'] or r['stage_verified'])]
    result = dict(archive=root.name, files=len(rows), bytes=sum(r['bytes'] for r in rows),
        manifests=sum(r['manifest'] for r in rows), stage_verified=sum(r['stage_verified'] for r in rows),
        without_stage_manifest=raw, inventory_sha256=checksum(target), source_sha256=checksum(Path(__file__)))
    (out/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
