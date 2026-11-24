"""Native k-Wave CUDA exchange, explicit finite-area ports, and RF recovery."""
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import time

import h5py
import numpy as np
from scipy.fft import next_fast_len
from scipy.integrate import cumulative_trapezoid
from scipy.io import savemat
from scipy.signal import resample_poly

from .contracts import ROOT, RFResult, atomic_json, case_digest, digest, file_digest, json_value
from .geometry import inside_target
from .rf import evaluate_pulse, make_pulse
from .supervisor import run_owned

BINARY = Path(os.environ.get('KWAVE_CUDA_BINARY', 'kspaceFirstOrder-CUDA.exe'))
KWAVE_ROOT = Path(os.environ.get('KWAVE_ROOT', 'k-Wave'))
MATLAB = Path('C:/Program Files/MATLAB/R2024b/bin/matlab.exe')


def make_grid(case, settings):
    if case.group != 'B':
        raise ValueError('The bounded full-wave grid is restricted to compact-array cases')
    dx = settings.grid_spacing
    pml = max(settings.pml_points, int(np.ceil(.002/dx)))
    # Shared bounds allow one background per grid/source across all four B cases.
    lengths = [.024, .012, .020]
    shape = [int(next_fast_len(int(np.ceil(length/dx))+2*pml, real=True)-2*pml)
             for length in lengths]
    origin = [-(shape[0]//2)*dx, -(shape[1]//2)*dx+dx/2, -round(.002/dx)*dx]
    dt = settings.cfl*dx/case.c0
    end = case.record.t0+(case.record.nfft-1)/case.record.fs
    return dict(shape=shape, spacing=dx, origin=origin, dt=dt,
                nt=int(np.ceil(end/dt))+1, pml_points=pml, pml_alpha=settings.pml_alpha,
                expanded_shape=[n+2*pml for n in shape])


def _axes(grid):
    return [grid['origin'][axis]+np.arange(grid['shape'][axis])*grid['spacing']
            for axis in range(3)]


def rasterized_apertures(case, grid, *, include_calibration=True):
    axes = _axes(grid)
    dx = grid['spacing']
    iz = int(np.argmin(abs(axes[2])))
    if abs(axes[2][iz]) > dx*1e-8:
        raise ValueError('Source plane does not coincide with the physical z=0 grid plane')
    source = np.zeros(grid['shape'], float)
    port_entries = []
    for port in range(case.array.elements):
        cx = (port-(case.array.elements-1)/2)*case.array.pitch
        wx = np.maximum(0., np.minimum(axes[0]+dx/2, cx+case.array.width/2)
                        -np.maximum(axes[0]-dx/2, cx-case.array.width/2))
        wy = np.maximum(0., np.minimum(axes[1]+dx/2, case.array.height/2)
                        -np.maximum(axes[1]-dx/2, -case.array.height/2))
        ix, iy = np.nonzero(wx[:, None]*wy[None, :] > dx*dx*1e-12)
        weights = wx[ix]*wy[iy]/(case.array.width*case.array.height)
        if not np.isclose(weights.sum(), 1., atol=1e-12):
            raise ValueError('Computational grid clips a physical rectangular aperture')
        source[ix, iy, iz] += case.source_weights[port]*weights
        indices = np.ravel_multi_index((ix, iy, np.full(len(ix), iz)), grid['shape'], order='F')
        port_entries.append((indices, weights))
    probe_indices = []
    for x in (-.003, .003):
        for z in (.004, .008, .012):
            location = tuple(int(np.argmin(abs(axis-value)))
                             for axis, value in zip(axes, (x, 0., z)))
            probe_indices.append(np.ravel_multi_index(location, grid['shape'], order='F'))
    calibration_entries = []
    if include_calibration:
        cal_z = int(np.argmin(abs(axes[2]-.004)))
        if abs(axes[2][cal_z]-.004) > dx*1e-8:
            raise ValueError('Calibration receive plane is not aligned with the grid')
        offset = (cal_z-iz)*grid['shape'][0]*grid['shape'][1]
        calibration_entries = [(indices+offset, weights) for indices, weights in port_entries]
    sensors = np.unique(np.r_[*[entry[0] for entry in port_entries+calibration_entries], probe_indices])
    sensor_mask = np.zeros(int(np.prod(grid['shape'])), bool)
    sensor_mask[sensors] = True
    receive = np.zeros((case.array.elements, len(sensors)))
    for port, (indices, weights) in enumerate(port_entries):
        receive[port, np.searchsorted(sensors, indices)] = weights
    calibration = np.zeros((len(calibration_entries), len(sensors)))
    for port, (indices, weights) in enumerate(calibration_entries):
        calibration[port, np.searchsorted(sensors, indices)] = weights
    coordinates = np.column_stack(np.unravel_index(sensors, grid['shape'], order='F'))*dx+grid['origin']
    source_indices = np.flatnonzero(source.ravel(order='F'))
    return dict(source_mask=source != 0, sensor_mask=sensor_mask.reshape(grid['shape'], order='F'),
                source_weights=source.ravel(order='F')[source_indices], source_indices=source_indices,
                sensor_indices=sensors, sensor_coordinates=coordinates, receive_matrix=receive,
                calibration_receive_matrix=calibration,
                probe_rows=np.searchsorted(sensors, probe_indices),
                port_areas=np.full(case.array.elements, case.array.width*case.array.height))


def background_key(case, settings):
    return digest(dict(grid=make_grid(case, settings), array=case.array,
        source_weights=case.source_weights, record=case.record, c0=case.c0, rho0=case.rho0,
        binary=str(BINARY), source_convention='integrated_mass_source_v1',
        sensor_schema=2,
        exporter_sha256=file_digest(Path(__file__).with_name('kwave_export.m'))))


def _density(case, grid, ratio, background):
    density = np.full(grid['shape'], case.rho0, dtype=np.float32)
    if background:
        return density
    axes = _axes(grid)
    xx, yy = np.meshgrid(axes[0], axes[1], indexing='ij')
    for index, z in enumerate(axes[2]):
        points = np.stack((xx, yy, np.full_like(xx, z)), axis=-1)
        mask = inside_target(case, points)
        density[:, :, index][mask] = case.rho0*ratio
    if not np.any(density != case.rho0):
        raise ValueError('The target is not represented by any physical voxel')
    return density


def prepare_kwave(case, settings, output_dir, *, background=False, cache_dir=None):
    started = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pulse = make_pulse(case)
    grid = make_grid(case, settings)
    mapping = rasterized_apertures(case, grid, include_calibration=background)
    source_time = np.arange(grid['nt'])*grid['dt']
    source = evaluate_pulse(source_time, pulse['parameters'])/pulse['parameters']['amplitude_scale']
    integral = cumulative_trapezoid(source, source_time, initial=0.)
    integral[source_time > 2*pulse['parameters']['center']] = 0.
    # k-Wave's additive pressure source yields M=2*p/(c*dx), with cell volume dx^3.
    # Integrating the canonical pulse gives p= rho*g*S, rather than an extra dS/dt.
    drive = case.rho0*case.c0/(2*grid['spacing']**2)*integral
    source_p = (mapping['source_weights'][:, None]*drive[None, :]).astype(np.float32)
    mat_path = output_dir/'export-input.mat'
    savemat(mat_path, dict(density=_density(case, grid, settings.density_ratio, background),
        source_mask=mapping['source_mask'], sensor_mask=mapping['sensor_mask'], source_p=source_p),
        do_compression=True)
    mapping_path = output_dir/'mapping.npz'
    np.savez_compressed(mapping_path, **{key: value for key, value in mapping.items()
                        if key not in ('source_mask', 'sensor_mask')})
    run_sha = digest(dict(case=case, discretization=settings, background=background,
                          source_convention='integrated_mass_source_v1', sensor_schema=2))
    job = dict(schema_version=1, case_sha256=case_digest(case), run_sha256=run_sha,
        case=json_value(case), discretization=json_value(settings),
        kind='background' if background else 'target', backend='kwave_cuda',
        grid=grid, c0=case.c0, rho0=case.rho0, binary=str(BINARY), kwave_root=str(KWAVE_ROOT),
        input_mat=str(mat_path), input_mat_sha256=file_digest(mat_path),
        input_h5=str(output_dir/'input.h5'), output_h5=str(output_dir/'output.h5'),
        export_receipt=str(output_dir/'export.json'), mapping_npz=str(mapping_path),
        mapping_sha256=file_digest(mapping_path), sensor_count=len(mapping['sensor_indices']),
        output_fs=case.record.fs, output_nfft=case.record.nfft, output_t0=case.record.t0,
        source_time_offset=grid['dt']/2,
        background_key=background_key(case, settings), timing={})
    job['job_json'] = str(output_dir/'job.json')
    if not background:
        cache = Path(cache_dir or output_dir.parent/'background-cache')/job['background_key']
        job['background_job_json'] = str(cache/'job.json')
        if not (cache/'job.json').exists():
            prepare_kwave(case, settings, cache, background=True)
    job['timing']['preparation_seconds'] = time.perf_counter()-started
    atomic_json(job['job_json'], job)
    return job


def _read_pressure(job):
    with h5py.File(job['output_h5'], 'r') as source:
        if 'p' not in source:
            raise ValueError('CUDA output is incomplete: pressure dataset missing')
        values = np.asarray(source['p']).squeeze()
    expected = (job['sensor_count'], job['grid']['nt'])
    if values.shape == expected[::-1]:
        values = values.T
    elif values.shape != expected:
        raise ValueError(f'CUDA output is incomplete: expected {expected}, got {values.shape}')
    if not np.isfinite(values).all():
        raise ValueError('CUDA output contains nonfinite pressure')
    return values.astype(np.float64)


def _resample(values, job):
    dt, fs = job['grid']['dt'], job['output_fs']
    offset = job.get('source_time_offset', 0.)
    if offset:
        size = next_fast_len(2*values.shape[-1], real=True)
        frequency = np.fft.rfftfreq(size, dt)
        spectrum = np.fft.rfft(values, n=size, axis=-1)
        spectrum *= np.exp(-2j*np.pi*frequency*offset)
        values = np.fft.irfft(spectrum, n=size, axis=-1)[..., :values.shape[-1]]
    ratio = Fraction(float(fs*dt)).limit_denominator(100000)
    if ratio != 1:
        values = resample_poly(values, ratio.numerator, ratio.denominator, axis=-1,
                               window=('kaiser', 9.))
    if values.shape[-1] < job['output_nfft']:
        raise ValueError('Resampled CUDA record is incomplete')
    return values[..., :job['output_nfft']]


def read_kwave_output(job):
    raw = _read_pressure(job)
    if 'mapping_sha256' in job and file_digest(job['mapping_npz']) != job['mapping_sha256']:
        raise ValueError('CUDA receive mapping hash mismatch')
    if job['kind'] == 'target':
        background = json.loads(Path(job['background_job_json']).read_text(encoding='utf-8'))
        if background['background_key'] != job['background_key']:
            raise ValueError('Background cache identity mismatch')
        if file_digest(background['mapping_npz']) != background['mapping_sha256']:
            raise ValueError('CUDA background mapping hash mismatch')
        with np.load(background['mapping_npz'], allow_pickle=False) as bg_mapping:
            with np.load(job['mapping_npz'], allow_pickle=False) as target_mapping:
                selected = np.searchsorted(bg_mapping['sensor_indices'], target_mapping['sensor_indices'])
                if (np.any(selected >= len(bg_mapping['sensor_indices'])) or not np.array_equal(
                        bg_mapping['sensor_indices'][selected], target_mapping['sensor_indices'])):
                    raise ValueError('Background lacks a requested physical receiver')
        raw -= _read_pressure(background)[selected]
    with np.load(job['mapping_npz'], allow_pickle=False) as mapping:
        rf = _resample(mapping['receive_matrix']@raw, job)
    time_axis = job['output_t0']+np.arange(job['output_nfft'])/job['output_fs']
    return RFResult(job['case_sha256'], job['run_sha256'], 'kwave_cuda', 'completed',
        time=time_axis, rf=rf, timing=job.get('timing', {}),
        qualification=dict(rigid_reference=False, numerical='not_checked',
            impedance='not_checked', source_time_offset=job.get('source_time_offset', 0.),
            source_convention='integrated_mass_source_v1'),
        artifacts=dict(job_json=job.get('job_json'), output_h5=job['output_h5'],
                       output_h5_sha256=file_digest(job['output_h5'])))


def read_kwave_calibration(job):
    if job['kind'] != 'background':
        raise ValueError('Source/receiver calibration requires a target-free output')
    if 'mapping_sha256' in job and file_digest(job['mapping_npz']) != job['mapping_sha256']:
        raise ValueError('CUDA receive mapping hash mismatch')
    raw = _read_pressure(job)
    with np.load(job['mapping_npz'], allow_pickle=False) as mapping:
        matrix = mapping['calibration_receive_matrix']
        if matrix.shape[0] != 32:
            raise ValueError('Missing finite receive calibration apertures')
        return dict(receiver_rf=_resample(matrix@raw, job),
            receiver_centers=matrix@mapping['sensor_coordinates'],
            probe_rf=_resample(raw[mapping['probe_rows']], job),
            probe_coordinates=mapping['sensor_coordinates'][mapping['probe_rows']].copy())


def cuda_command(job, *, benchmark_steps=None):
    command = [job['binary'], '-i', job['input_h5'], '-o', job['output_h5'],
               '-g', '0', '-c', '0', '--p_raw', '--verbose', '1']
    if benchmark_steps is not None:
        command.extend(['--benchmark', str(benchmark_steps)])
    return command


def legacy_hdf5_copy(raw_path, destination):
    """Preserve the raw export; use fixed ASCII attributes for CUDA 1.3 HDF5."""
    raw_path, destination = Path(raw_path), Path(destination)
    if raw_path.resolve() == destination.resolve():
        raise ValueError('Legacy conversion must preserve a separate raw MATLAB export')
    shutil.copy2(raw_path, destination)
    count = 0
    with h5py.File(destination, 'r+') as output:
        def convert(node):
            nonlocal count
            for name, value in list(node.attrs.items()):
                if isinstance(value, str):
                    encoded = value.encode('ascii', errors='strict')
                    del node.attrs[name]
                    node.attrs.create(name, np.bytes_(encoded), dtype=f'S{max(1, len(encoded))}')
                    count += 1
        convert(output)
        output.visititems(lambda name, node: convert(node))
    return dict(raw_sha256=file_digest(raw_path), compatible_sha256=file_digest(destination),
                converted_attributes=count, compatibility='fixed_ascii_attributes_v1')


def validate_export(job):
    receipt = json.loads(Path(job['export_receipt']).read_text(encoding='utf-8'))
    if (receipt.get('run_sha256') != job['run_sha256']
            or receipt.get('input_mat_sha256') != job['input_mat_sha256']):
        raise ValueError('MATLAB export identity does not match the frozen CUDA request')
    if file_digest(job['input_mat']) != job['input_mat_sha256']:
        raise ValueError('MATLAB source arrays changed after the export identity was frozen')
    if receipt.get('input_h5_sha256') != file_digest(job['input_h5']):
        raise ValueError('Exported HDF5 changed after its MATLAB receipt was frozen')
    return receipt


def validate_compatibility(job):
    directory = Path(job['job_json']).parent
    receipt = json.loads((directory/'hdf5-compatibility.json').read_text(encoding='utf-8'))
    if (receipt['raw_sha256'] != file_digest(job['input_h5']) or
            receipt['compatible_sha256'] != file_digest(directory/'input-cuda13.h5')):
        raise ValueError('Immutable CUDA HDF5 compatibility artifact hash mismatch')
    return receipt


def parse_cuda_log(text):
    def number(pattern, segment=text):
        match = re.search(pattern, segment, flags=re.S)
        return float(match.group(1)) if match else None
    fft = re.search(r'FFT plans creation(.+?)Computational resources', text, flags=re.S)
    simulation = re.search(r'\|\s*Simulation\s*\|(.+?)Sampled data post-processing', text, flags=re.S)
    return dict(binary_complete_seconds=number(r'Total execution time:\s*([\d.]+)s'),
        fft_preprocessing_seconds=number(r'Elapsed time:\s*([\d.]+)s', fft.group(1)) if fft else None,
        simulation_seconds=number(r'Elapsed time:\s*([\d.]+)s', simulation.group(1)) if simulation else None,
        host_peak_reported_mb=number(r'Peak host memory in use:\s*([\d.]+)MB'),
        gpu_peak_reported_mb=number(r'Peak device memory in use:\s*([\d.]+)MB'),
        memory_scope='native_cuda_binary_reported_peak')


def _execute_job(job, deadline, *, benchmark_steps=None):
    input_dir = Path(job['job_json']).parent
    output_dir = Path(job.get('execution_dir', input_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir/'execution-started.json'
    if marker.exists():
        raise ValueError('Refusing to overwrite a previously attempted CUDA execution')
    atomic_json(marker, dict(run_sha256=job['run_sha256'], started_wall=time.time()))
    stages = []
    if not Path(job['input_h5']).exists():
        package_dir = Path(__file__).parent.as_posix().replace("'", "''")
        job_path = job['job_json'].replace('\\', '/').replace("'", "''")
        code = f"addpath('{package_dir}'); kwave_export('{job_path}');"
        stages.append(run_owned([MATLAB, '-batch', code], deadline, output_dir/'export-process'))
        if stages[-1]['status'] != 'completed':
            return stages
    validate_export(job)
    compatible = input_dir/'input-cuda13.h5'
    conversion_path = input_dir/'hdf5-compatibility.json'
    if not compatible.exists() and not conversion_path.exists():
        atomic_json(conversion_path, legacy_hdf5_copy(job['input_h5'], compatible))
    validate_compatibility(job)
    command = cuda_command(dict(job, input_h5=str(compatible)), benchmark_steps=benchmark_steps)
    stages.append(run_owned(command, deadline, output_dir/'cuda-process', cwd=Path(job['binary']).parent))
    return stages


def _cache_receipt(job, stages):
    return dict(background_key=job['background_key'], output_sha256=file_digest(job['output_h5']),
        mapping_sha256=file_digest(job['mapping_npz']), input_h5_sha256=file_digest(job['input_h5']),
        binary_sha256=file_digest(job['binary']), stages=stages)


def _cache_valid(job, receipt):
    return (receipt.get('background_key') == job['background_key'] and
        all(receipt.get(name+'_sha256') == file_digest(path) for name, path in
            [('output', job['output_h5']), ('mapping', job['mapping_npz']),
             ('input_h5', job['input_h5']), ('binary', job['binary'])]))


def run_kwave(job, deadline):
    started = time.perf_counter()
    if not Path(job['binary']).is_file():
        return RFResult(job['case_sha256'], job['run_sha256'], 'kwave_cuda', 'not_run',
                        qualification=dict(reason='native_cuda_binary_unavailable'))
    stages = []
    background_reused = False
    if job['kind'] == 'target':
        background = json.loads(Path(job['background_job_json']).read_text(encoding='utf-8'))
        cache_receipt = Path(background['job_json']).parent/'cuda-complete.json'
        cache_ok = False
        if cache_receipt.exists() and Path(background['output_h5']).exists():
            saved = json.loads(cache_receipt.read_text(encoding='utf-8'))
            cache_ok = _cache_valid(background, saved)
            if cache_ok:
                validate_export(background)
                validate_compatibility(background)
        if cache_receipt.exists() and not cache_ok:
            raise ValueError('Immutable completed CUDA background cache hash mismatch')
        background_reused = cache_ok
        if not cache_ok:
            stages.extend(_execute_job(background, deadline))
            if stages[-1]['status'] == 'completed':
                _read_pressure(background)
                atomic_json(cache_receipt, _cache_receipt(background, stages.copy()))
        if stages and stages[-1]['status'] != 'completed':
            return RFResult(job['case_sha256'], job['run_sha256'], 'kwave_cuda', stages[-1]['status'],
                            timing=dict(stages=stages, complete_seconds=time.perf_counter()-started))
    stages.extend(_execute_job(job, deadline))
    if stages[-1]['status'] != 'completed':
        return RFResult(job['case_sha256'], job['run_sha256'], 'kwave_cuda', stages[-1]['status'],
                        timing=dict(stages=stages, complete_seconds=time.perf_counter()-started))
    result = read_kwave_output(job)
    if job['kind'] == 'background':
        atomic_json(Path(job['job_json']).parent/'cuda-complete.json', _cache_receipt(job, stages.copy()))
    host_overhead = 0.
    for stage in stages:
        if stage.get('command') and Path(stage['command'][0]).name.lower() == 'matlab.exe':
            export_file = Path(stage['output_dir']).parent/'export.json'
            export = json.loads(export_file.read_text(encoding='utf-8'))
            host_overhead += max(0., stage['elapsed_seconds']-export['script_seconds'])
    result.timing = dict(job.get('timing', {}), stages=stages,
        background_reused=background_reused, matlab_host_overhead_seconds=host_overhead,
        complete_seconds=time.perf_counter()-started+job.get('timing', {}).get('preparation_seconds', 0.)-host_overhead)
    log = Path(stages[-1]['output_dir'])/'stdout.log'
    result.memory = parse_cuda_log(log.read_text(encoding='utf-8', errors='replace'))
    result.timing.update({key: value for key, value in result.memory.items()
                          if key.endswith('_seconds')})
    return result
