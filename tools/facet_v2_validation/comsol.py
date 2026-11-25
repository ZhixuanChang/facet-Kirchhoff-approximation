"""Hash-bound COMSOL BEM recipes, native batch execution and complex RF import."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from .contracts import (ROOT, RFResult, atomic_json, case_digest, case_from_dict, digest,
                        file_digest, json_value)
from .geometry import port_rule, target_mesh
from .rf import make_pulse, synthesize
from .supervisor import run_owned

INSTALL = Path(os.environ.get('COMSOL_INSTALL', 'C:/Program Files/COMSOL/COMSOL63/Multiphysics'))
COMPILER = INSTALL/'bin/win64/comsolcompile.exe'
BATCH = INSTALL/'bin/win64/comsolbatch.exe'
TEMPLATE = Path(__file__).with_name('comsol_bem.java')


def _write_stl(path, vertices, faces):
    with Path(path).open('w', encoding='ascii', newline='\n') as output:
        output.write('solid validation_target\n')
        for face in faces:
            triangle = vertices[face]
            normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
            normal /= np.linalg.norm(normal)
            output.write('facet normal '+' '.join(format(v, '.17g') for v in normal)+'\nouter loop\n')
            for point in triangle:
                output.write('vertex '+' '.join(format(v, '.17g') for v in point)+'\n')
            output.write('endloop\nendfacet\n')
        output.write('endsolid validation_target\n')


def _source_expression(case, points, weights):
    terms = []
    for point, weight in zip(points.reshape(-1, 3), weights):
        if weight == 0:
            continue
        radius = 'sqrt('+ '+'.join(f'({axis}-({value:.17g}[m]))^2'
                                  for axis, value in zip('xyz', point))+')'
        terms.append(f'({weight:.17g})*exp(-i*2*pi*freq*{radius}/c0)/{radius}')
    return 'rho0*1[m^3/s^2]/(4*pi)*('+ '+'.join(terms)+')'


def _write_partitioned_mesh(path, vertices, faces):
    """COMSOL native surface mesh, one geometric face per literal triangle."""
    with Path(path).open('w', encoding='ascii', newline='\n') as output:
        output.write('0 1\n1 # number of tags\n5 mesh1\n1 # number of types\n3 obj\n')
        output.write('0 0 1\n4 Mesh\n4 # version\n3 # sdim\n')
        output.write(f'{len(vertices)} # number of mesh vertices\n0 # lowest mesh vertex index\n')
        output.write('# Mesh vertex coordinates\n')
        np.savetxt(output, vertices, fmt='%.17g')
        output.write('1 # number of element types\n3 tri # type name\n')
        output.write(f'3 # number of vertices per element\n{len(faces)} # number of elements\n# Elements\n')
        np.savetxt(output, faces, fmt='%d')
        output.write(f'{len(faces)} # number of geometric entity indices\n# Geometric entity indices\n')
        np.savetxt(output, np.arange(len(faces)), fmt='%d')


def comsol_requests(case, discretization, output_dir):
    """Write a complete independent source/receiver recipe before any solve."""
    started = time.perf_counter()
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    pulse = make_pulse(case)
    ports, weights = port_rule(case, discretization.aperture_order)
    vertices, faces = target_mesh(case, discretization.mesh_level)
    mesh_path = destination/'target.stl'
    _write_stl(mesh_path, vertices, faces)
    partitioned = destination/'target.mphtxt'
    _write_partitioned_mesh(partitioned, vertices, faces)
    source_weights = (case.source_weights[:, None]*weights).ravel()
    source_expression = _source_expression(case, ports, source_weights)
    source_file = destination/'source-expression.txt'
    source_file.write_text(source_expression, encoding='ascii')
    receiver_file = destination/'receivers.csv'
    np.savetxt(receiver_file, ports.reshape(-1, 3), delimiter=',', fmt='%.17g')
    probe_points = np.array([[x, 0., z] for z in (.004, .008) for x in (-.003, .003)])
    point_probe_count = len(probe_points)
    if case.case_id.startswith('Q-'):
        probe_points = np.concatenate((probe_points, (ports+[0., 0., .004]).reshape(-1, 3)))
    probe_file = destination/'source-probes.csv'
    np.savetxt(probe_file, probe_points, delimiter=',', fmt='%.17g')
    preferences = destination/'initial-preferences.prefs'
    preferences.write_text('security.external.filepermission=full\n', encoding='ascii')
    frequencies = pulse['frequencies'][pulse['active_bins']]
    role = ('analytic_sphere' if case.shape == 'sphere' else
            'shared_literal_polyhedron' if case.shape == 'polyhedron' else
            'shared_surface_tessellation')
    replacements = dict(OUTPUT=json.dumps(str(destination)), STL=json.dumps(str(mesh_path)),
        PARTITIONED=json.dumps(str(partitioned)),
        SOURCE=json.dumps(str(source_file)), RECEIVERS=json.dumps(str(receiver_file)),
        PROBES=json.dumps(str(probe_file)), RHO=f'{case.rho0:.17g}', C0=f'{case.c0:.17g}',
        HMAX=f'{case.c0/case.record.fc/discretization.bem_divisions:.17g}',
        FREQUENCIES=json.dumps(' '.join(format(v, '.17g') for v in frequencies)),
        RADIUS=f'{case.radius:.17g}',
        CENTER=', '.join(format(v, '.17g') for v in case.target_transform[:3, 3]),
        SPHERE='true' if case.shape == 'sphere' else 'false',
        RTOL=f'{discretization.bem_rtol:.17g}',
        FARFIELD='true' if discretization.bem_farfield else 'false',
        ACA_TOL=f'{discretization.bem_aca_tolerance:.17g}',
        QUADRATURE_EXTRA=str(discretization.bem_quadrature_extra))
    java = TEMPLATE.read_text(encoding='ascii')
    for name, value in replacements.items():
        java = java.replace('@'+name+'@', value)
    java_path = destination/'FacetBEM.java'
    java_path.write_text(java, encoding='ascii')
    job = dict(schema_version=1, case=json_value(case), case_sha256=case_digest(case),
        discretization=json_value(discretization), geometry_role=role,
        mesh_sha256=file_digest(mesh_path), mesh_file=str(mesh_path),
        partitioned_file=str(partitioned), partitioned_sha256=file_digest(partitioned),
        source_expression=source_expression, source_weights=source_weights.tolist(),
        source_file=str(source_file), source_sha256=file_digest(source_file),
        receiver_file=str(receiver_file), receiver_sha256=file_digest(receiver_file),
        probe_file=str(probe_file), probe_sha256=file_digest(probe_file),
        preferences_file=str(preferences), preferences_sha256=file_digest(preferences),
        probe_coordinates=probe_points.tolist(), receive_coordinates=ports.tolist(),
        point_probe_count=point_probe_count,
        receive_weights=weights.tolist(), frequencies=frequencies.tolist(),
        phasor_convention='exp(+iwt)', pressure_expression='pabe.p',
        interface='PressureAcousticsBoundaryElements', boundary='SoundHard',
        java_source=java, java_file=str(java_path), java_sha256=file_digest(java_path),
        compiler=str(COMPILER), binary=str(BATCH), output_dir=str(destination),
        request_json=str(destination/'request.json'))
    # COMSOL native recovery filenames can exceed Windows MAX_PATH in deep jobs.
    job['runtime_root'] = str(ROOT/'.superpowers'/'cs'/digest(
        dict(case=case_digest(case), discretization=discretization, output=str(destination)))[:12])
    job['request_sha256'] = digest(job)
    atomic_json(job['request_json'], job)
    # This value is operational metadata outside the immutable request body.
    job['preparation_seconds'] = time.perf_counter()-started
    return job


def _validate_request(path, expected_hash):
    request = json.loads(Path(path).read_text(encoding='utf-8'))
    identity = request.pop('request_sha256')
    if identity != expected_hash or digest(request) != identity:
        raise ValueError('COMSOL request identity mismatch')
    for prefix in ('mesh', 'partitioned', 'source', 'receiver', 'probe', 'java', 'preferences'):
        if file_digest(request[prefix+'_file']) != request[prefix+'_sha256']:
            raise ValueError('COMSOL '+prefix+' input hash mismatch')
    request['request_sha256'] = identity
    return request


def read_bem_mesh(path):
    """Read the actual first-order surface mesh exported by COMSOL 6.3."""
    lines = [line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines()]
    count = int(next(line.split()[0] for line in lines if '# number of mesh vertices' in line))
    start = next(i for i, line in enumerate(lines) if line == '# Mesh vertex coordinates')+1
    vertices = np.array([[float(v) for v in line.split()] for line in lines[start:start+count]])
    tri_start = next(i for i, line in enumerate(lines) if line.startswith('3 tri # type name'))
    header = next(i for i in range(tri_start+1, len(lines))
                  if '# number of vertices per element' in lines[i])
    if int(lines[header].split()[0]) != 3:
        raise ValueError('Unsupported COMSOL surface mesh element order')
    tri_count = int(lines[header+1].split()[0])
    start = next(i for i in range(header+2, len(lines)) if lines[i] == '# Elements')+1
    faces = np.array([[int(v) for v in line.split()] for line in lines[start:start+tri_count]])
    lowest = int(next(line.split()[0] for line in lines if '# lowest mesh vertex index' in line))
    faces -= lowest
    if vertices.shape != (count, 3) or faces.shape != (tri_count, 3):
        raise ValueError('Incomplete COMSOL surface mesh export')
    return vertices, faces


def audit_geometry(case, discretization, vertices, faces):
    """A smooth mesh import must not be mistaken for the requested literal body."""
    samples = np.concatenate((vertices, vertices[faces].mean(axis=1)))
    if case.shape == 'sphere':
        # Curved CAD faces have planar exported element interiors; audit their vertices.
        deviation = np.max(abs(np.linalg.norm(vertices-case.target_transform[:3, 3], axis=1)-case.radius))
    else:
        from scipy.spatial import ConvexHull
        target_vertices, _ = target_mesh(case, discretization.mesh_level)
        planes = ConvexHull(target_vertices).equations
        deviation = np.max(abs((samples@planes[:, :3].T+planes[:, 3]).max(axis=1)))
    return dict(matched=bool(deviation/case.radius < 1e-6),
                maximum_relative_support_deviation=float(deviation/case.radius),
                mesh_vertices=len(vertices), mesh_triangles=len(faces))


def read_comsol_receipt(path, expected_case_sha256):
    receipt = json.loads(Path(path).read_text(encoding='utf-8'))
    if receipt['case_sha256'] != expected_case_sha256:
        raise ValueError('COMSOL case identity mismatch')
    request = _validate_request(receipt['request_json'], receipt['request_sha256'])
    if request['case_sha256'] != expected_case_sha256:
        raise ValueError('COMSOL request case identity mismatch')
    if case_digest(case_from_dict(request['case'])) != expected_case_sha256:
        raise ValueError('COMSOL physical case hash mismatch')
    if receipt['mesh_sha256'] != request['mesh_sha256']:
        raise ValueError('COMSOL mesh identity mismatch')
    if receipt['status'] != 'completed':
        return RFResult(expected_case_sha256, receipt['request_sha256'], 'comsol_bem',
                        receipt['status'], artifacts=dict(receipt=str(path)))
    for key in ('samples', 'model'):
        actual = file_digest(receipt[key+('_npz' if key == 'samples' else '_mph')])
        if actual != receipt[key+'_sha256']:
            raise ValueError('COMSOL '+key+' output hash mismatch')
    if 'bem_mesh_file' in receipt and file_digest(receipt['bem_mesh_file']) != receipt['bem_mesh_sha256']:
        raise ValueError('COMSOL realized mesh output hash mismatch')
    if receipt['phasor_convention'] != 'exp(+iwt)':
        raise ValueError('Unqualified COMSOL phasor convention')
    if receipt['interface'] != request['interface']:
        raise ValueError('COMSOL interface identity mismatch')
    with np.load(receipt['samples_npz'], allow_pickle=False) as arrays:
        frequencies = arrays['frequencies'].copy()
        values = arrays['real']+1j*arrays['imag']
    expected = np.array(request['frequencies'])
    if frequencies.shape != expected.shape or not np.allclose(frequencies, expected, rtol=1e-12):
        raise ValueError('Incomplete or reordered COMSOL frequency sweep')
    shape = (len(expected), 32, len(request['receive_weights']))
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError('Incomplete or nonfinite COMSOL receiver samples')
    averaged = np.einsum('fep,p->ef', values, request['receive_weights'])
    pulse = make_pulse(case_from_dict(request['case']))
    rf = synthesize(np.conj(averaged), pulse, pulse['time'])
    qualification = dict(receipt.get('qualification', {}))
    qualification.update(rigid_reference=receipt['boundary'] == 'SoundHard',
        boundary_model=receipt['boundary'], geometry_role=request['geometry_role'],
        numerical=qualification.get('numerical', 'not_checked'))
    return RFResult(expected_case_sha256, receipt['request_sha256'], 'comsol_bem', 'completed',
        pulse['time'], rf, timing=receipt.get('timing', {}),
        memory=receipt.get('memory', {}), qualification=qualification,
        artifacts=dict(receipt=str(path), model=receipt['model_mph'],
                       samples=receipt['samples_npz'], solver_identity=receipt['solver_identity']))


def collect_batch_receipt(job, timing):
    """Import solver-written frequency/point labels; never infer missing bins."""
    destination = Path(job['output_dir'])
    from .contracts import Discretization
    vertices, faces = read_bem_mesh(destination/'bem-mesh.mphtxt')
    geometry = audit_geometry(case_from_dict(job['case']), Discretization(**job['discretization']),
                              vertices, faces)
    if not geometry['matched']:
        raise ValueError('COMSOL geometry does not match the requested boundary')
    data = np.loadtxt(destination/'receiver-samples.csv', delimiter=',', skiprows=1, ndmin=2)
    frequencies = np.array(job['frequencies'])
    count = len(job['receive_weights'])*32
    if data.shape != (len(frequencies)*count, 4):
        raise ValueError('Incomplete COMSOL frequency export')
    records = data.reshape(len(frequencies), count, 4)
    if (not np.allclose(records[:, :, 0], frequencies[:, None], rtol=1e-12) or
            not np.array_equal(records[:, :, 1], np.tile(np.arange(count), (len(frequencies), 1)))):
        raise ValueError('Reordered COMSOL frequency or receiver export')
    values = records[:, :, 2]+1j*records[:, :, 3]
    sample_path = destination/'samples.npz'
    shape = (len(frequencies), 32, len(job['receive_weights']))
    np.savez_compressed(sample_path, frequencies=records[:, 0, 0],
                        real=values.real.reshape(shape), imag=values.imag.reshape(shape))
    solver = json.loads((destination/'solver-timing.json').read_text(encoding='utf-8'))
    receipt = dict(schema_version=1, status='completed', request_json=job['request_json'],
        request_sha256=job['request_sha256'], case_sha256=job['case_sha256'],
        mesh_sha256=job['mesh_sha256'], phasor_convention='exp(+iwt)',
        interface=job['interface'], boundary=job['boundary'],
        samples_npz=str(sample_path), samples_sha256=file_digest(sample_path),
        model_mph=str(destination/'model.mph'), model_sha256=file_digest(destination/'model.mph'),
        solver_identity=dict(version=solver['version'], binary_sha256=file_digest(job['binary'])),
        bem_mesh_file=str(destination/'bem-mesh.mphtxt'),
        bem_mesh_sha256=file_digest(destination/'bem-mesh.mphtxt'),
        solver_summary=solver,
        timing=dict(timing, **{key: value for key, value in solver.items() if key.endswith('_seconds')}),
        qualification=dict(numerical='not_checked', geometry_audit=geometry))
    path = atomic_json(destination/'receipt.json', receipt)
    return read_comsol_receipt(path, job['case_sha256'])


def run_comsol(job, deadline):
    """Compile, solve the entire band and export under one owned deadline."""
    started = time.perf_counter()
    destination = Path(job['output_dir'])
    request = _validate_request(job['request_json'], job['request_sha256'])
    if any(job[key] != value for key, value in request.items()):
        raise ValueError('Mutable COMSOL job differs from its frozen request')
    for binary in ('compiler', 'binary'):
        if not Path(job[binary]).is_file():
            return RFResult(job['case_sha256'], job['request_sha256'], 'comsol_bem',
                            'not_run', artifacts=dict(reason='Missing COMSOL '+binary))
    preference_dir = destination/'preferences'
    preference_dir.mkdir(exist_ok=True)
    shutil.copyfile(job['preferences_file'], preference_dir/'comsol.prefs')
    runtime = Path(job['runtime_root'])
    for name in ('tmp', 'recovery'):
        (runtime/name).mkdir(parents=True, exist_ok=True)
    commands = [(job['compiler'], job['java_file']),
        (job['binary'], '-inputfile', str(destination/'FacetBEM.class'),
         '-nosave', '-batchlog', str(destination/'batch.log'), '-prefsdir', str(preference_dir),
         '-tmpdir', str(runtime/'tmp'), '-recoverydir', str(runtime/'recovery'), '-np', '10')]
    stages = []
    for index, command in enumerate(commands):
        process = run_owned(list(command), deadline, destination/f'process-{index}',
                            cwd=str(destination))
        stages.append(process)
        if process['status'] != 'completed' or process['exit_code'] != 0:
            return RFResult(job['case_sha256'], job['request_sha256'], 'comsol_bem',
                process['status'] if process['status'] != 'completed' else 'failed',
                timing=dict(complete_seconds=time.perf_counter()-started),
                artifacts=dict(process=process, request=job['request_json']))
    timing = dict(complete_seconds=time.perf_counter()-started+job.get('preparation_seconds', 0.))
    timing.update(compiler_seconds=stages[0]['elapsed_seconds'],
                  batch_process_seconds=stages[1]['elapsed_seconds'])
    try:
        return collect_batch_receipt(job, timing)
    except (OSError, ValueError, KeyError) as error:
        return RFResult(job['case_sha256'], job['request_sha256'], 'comsol_bem', 'failed',
                        timing=timing, artifacts=dict(reason=str(error), request=job['request_json']))
