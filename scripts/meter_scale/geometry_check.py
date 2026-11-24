"""Check the closed surface meshes used for the metre-range channel records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from array_control import digest
from geometry import case, target_mesh


def check(name, level, archive=None):
    xyz, faces = target_mesh(name, level)
    center = case(name).target_transform[:3, 3]
    local = xyz[faces]-center
    normals = np.cross(local[:, 1]-local[:, 0], local[:, 2]-local[:, 0])
    six_volume = np.einsum('ni,ni->n', local[:, 0], normals)
    if np.any(six_volume<=0):
        raise ValueError('Degenerate or inverted triangle')
    n = len(xyz)
    edge_ids = []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        a, b = faces[:, i], faces[:, j]
        edge_ids.append(np.minimum(a, b)*n+np.maximum(a, b))
    keys, counts = np.unique(np.concatenate(edge_ids), return_counts=True)
    if not np.all(counts==2) or n-len(keys)+len(faces)!=2:
        raise ValueError('Mesh is not a closed genus-zero surface')
    v = six_volume.sum()/6
    centroid = center+np.einsum('n,ni->i', six_volume, local.sum(axis=1))/(24*v)
    theta = np.rad2deg(np.arctan2(xyz[:, 0], xyz[:, 2]))
    outward = normals/np.linalg.norm(normals, axis=1)[:, None]
    if archive:
        np.savez_compressed(archive/f'{name}-L{level}.npz', vertices_m=xyz,
                            triangles=faces, outward_normals=outward)
    return dict(level=level, vertices=n, triangles=len(faces), unique_edges=len(keys),
                edge_occurrences=2, mesh_volume_m3=float(v),
                fraction_volume_error=float(v/(4*np.pi*.020**3/3)-1),
                mesh_centroid_m=centroid.tolist(),
                centroid_error_m=float(np.linalg.norm(centroid-center)),
                mesh_area_m2=float(np.linalg.norm(normals,axis=1).sum()/2),
                vertex_bounds_m=[xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
                projected_vertex_azimuth_deg=[float(theta.min()), float(theta.max())],
                outward_normals_float64_sha256=hashlib.sha256(outward.astype('<f8').tobytes()).hexdigest(),
                vertices_float64_sha256=hashlib.sha256(xyz.astype('<f8').tobytes()).hexdigest(),
                faces_int64_sha256=hashlib.sha256(faces.astype('<i8').tobytes()).hexdigest())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--save-meshes', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for shape, levels in [('sphere', (6, 7)), ('cylinder', (4, 5)), ('ovoid', (7, 8))]:
        records[shape] = [check(shape, n, args.output if args.save_meshes and n==levels[-1] else None)
                          for n in levels]
        print(shape, records[shape][-1]['projected_vertex_azimuth_deg'], flush=True)
    file = args.output/'geometry.json'
    file.write_text(json.dumps(dict(shapes=records, source_sha256=digest(Path(__file__)),
                        original='31af6cbe698e45abce5125af0bbc3ec9de5d4e48'), indent=2), encoding='utf-8')
    (args.output/'manifest.json').write_text(json.dumps({f.name:dict(bytes=f.stat().st_size,
                      sha256=digest(f)) for f in sorted(args.output.iterdir())}, indent=2), encoding='utf-8')
