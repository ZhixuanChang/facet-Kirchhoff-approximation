"""Preserve the simulation adapter sources and the binaries used on both hosts."""
import argparse
import json
from pathlib import Path
import shutil

from array_control import digest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('dll', type=Path)
    p.add_argument('remote', type=Path, help='Downloaded fields_solver.so and geometry.py')
    p.add_argument('out', type=Path)
    p.add_argument('--cylinder', type=Path, required=True, help='Final cylinder acquisition folder')
    p.add_argument('--fp64-dll', type=Path, required=True)
    p.add_argument('--field-history', type=Path, required=True)
    args = p.parse_args()
    base = Path(__file__).resolve().parent
    chan = json.loads((args.archive/'channels-mesh-final-sphere/sphere/metadata.json').read_text())
    field = json.loads((args.archive/'fields-scene-sphere-01/run.json').read_text())
    src = {name: base/name for name in (chan['sources']|field['sources'])}
    earlier = args.archive/'channels-archived-source-01'
    mixed_src = {name: earlier/name if (earlier/name).is_file() else base/name
                 for name in chan['sources']}
    checks = [(mixed_src[name],sha) for name,sha in chan['sources'].items()]
    cyl = json.loads((args.cylinder/'metadata.json').read_text())
    cyl_src = {}
    for name, sha in cyl['sources'].items():
        options = [base/name, earlier/name]
        source = next((f for f in options if f.is_file() and digest(f)==sha), None)
        if source is None:
            raise ValueError(f'Cylinder source not identified: {name}')
        cyl_src[name] = source
    if cyl['dll_sha256'] not in [digest(args.dll),digest(args.fp64_dll)]:
        raise ValueError('Unknown final cylinder DLL')
    field_src = {}
    for name,sha in field['sources'].items():
        options = [src[name], args.remote/name, *args.field_history.rglob('*.py')]
        f = next((file for file in options if file.is_file() and digest(file)==sha),None)
        if f is None:
            raise ValueError(f'Original field source not identified: {name}')
        field_src[name] = f
    checks.extend((field_src[name],sha) for name,sha in field['sources'].items())
    checks.append((base/'fields_scene.py',field['scene_script_sha256']))
    so = args.remote/'fields_solver.so'
    checks += [(args.dll,chan['dll_sha256']),(so,field['binary_sha256'])]
    for file, sha in checks:
        if digest(file)!=sha:
            raise ValueError(f'Source or binary differs from run metadata: {file}')
    args.out.mkdir(parents=True,exist_ok=False)
    sources = args.out/'scripts/meter_scale'
    sources.mkdir(parents=True)
    for file in sorted(base.iterdir()):
        if file.is_file() and file.suffix in {'.py','.cu','.txt'}:
            shutil.copy2(file,sources/file.name)
    (args.out/'remote').mkdir()
    for name,file in field_src.items():
        shutil.copy2(file,args.out/'remote'/name)
    shutil.copy2(base/'fields_scene.py',args.out/'remote/fields_scene.py')
    shutil.copy2(so,args.out/'remote'/so.name)
    shutil.copy2(args.dll,args.out/args.dll.name)
    for stage,paths in [('sphere-ovoid',mixed_src),('cylinder',cyl_src)]:
        target=args.out/stage
        target.mkdir()
        for name,f in paths.items():
            shutil.copy2(f,target/name)
    shutil.copy2(args.fp64_dll,args.out/'broadband-fp64.dll')
    for rel in ['scripts/s_bvh_campaign/core.py']:
        (args.out/rel).parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(base.parents[1]/rel,args.out/rel)
    info = dict(channel_metadata_sha256=digest(args.archive/'channels-mesh-final-sphere/sphere/metadata.json'),
        field_metadata_sha256=digest(args.archive/'fields-scene-sphere-01/run.json'),
        remote_geometry='Original-surface geometry on Linux before the extension to facet levels 6 through 8.',
        channel_dll=chan['dll_sha256'],cylinder_dll=cyl['dll_sha256'],field_so=field['binary_sha256'],
        muss_source_commit='acaac9c4de11a5806a6f75c5a6439c6b393eadb5')
    (args.out/'source-identity.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    inventory = {f.relative_to(args.out).as_posix(): dict(bytes=f.stat().st_size,sha256=digest(f))
                 for f in sorted(args.out.rglob('*')) if f.is_file()}
    (args.out/'manifest.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    print(f'Saved {len(inventory)} replay files')
