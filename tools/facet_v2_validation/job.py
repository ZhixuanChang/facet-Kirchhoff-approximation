"""A single owned campaign job; no backend may silently substitute another solver."""
import time
_HOST_STARTED = time.perf_counter()

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import comsol, kwave, native, reference
from .contracts import (Discretization, RFResult, atomic_json, case_from_dict,
                        digest, file_digest, read_result, write_result)
from .geometry import port_rule
from .rf import make_pulse, rf_metrics, synthesize
from .supervisor import Deadline


def _expected_receive(case, aperture_order, deadline):
    points, weights = port_rule(case, aperture_order)
    pressure = reference.incident_rf(case, (points+[0., 0., .004]).reshape(-1, 3),
                                     aperture_order, deadline)
    return np.einsum('p,ept->et', weights, pressure.reshape(32, len(weights), -1))


def _save_calibration(result, case, actual, points, receiver, output, deadline):
    high_order = (4, 4)
    expected_points = reference.incident_rf(case, points, high_order, deadline)
    expected_receive = _expected_receive(case, high_order, deadline)
    point_metrics = rf_metrics(actual, expected_points)
    receive_metrics = rf_metrics(receiver, expected_receive)
    path = Path(output)/'source-rx-calibration.npz'
    np.savez_compressed(path, actual_point_rf=actual, expected_point_rf=expected_points,
                        actual_receive_rf=receiver, expected_receive_rf=expected_receive)
    result.qualification.update(source_point_metrics=point_metrics,
        source_receive_metrics=receive_metrics,
        source_rx_error=max(point_metrics['global_relative_l2'], receive_metrics['global_relative_l2']))
    result.artifacts.update(calibration_npz=str(path), calibration_sha256=file_digest(path))


def _comsol_calibration(result, case, job, settings, output, deadline):
    pulse = make_pulse(case)
    data = np.loadtxt(Path(job['output_dir'])/'source-probe-samples.csv',
                      delimiter=',', skiprows=1, ndmin=2)
    count = len(job['probe_coordinates'])
    rows = data.reshape(len(job['frequencies']), count, 4)
    if (not np.allclose(rows[:, :, 0], np.array(job['frequencies'])[:, None], rtol=1e-12)
            or not np.array_equal(rows[:, :, 1], np.tile(np.arange(count), (len(rows), 1)))):
        raise ValueError('COMSOL calibration point/frequency labels are incomplete')
    values = rows[:, :, 2]+1j*rows[:, :, 3]
    rf = synthesize(np.conj(values.T), pulse, pulse['time'])
    npoint = job['point_probe_count']
    weights = np.array(job['receive_weights'])
    receiver = np.einsum('p,ept->et', weights, rf[npoint:].reshape(32, len(weights), -1))
    _save_calibration(result, case, rf[:npoint], np.array(job['probe_coordinates'][:npoint]),
                      receiver, output, deadline)
    exact = reference.solve_rigid_sphere(case, replace(settings, aperture_order=(4, 4)), deadline)
    write_result(exact, Path(output)/'exact-anchor')
    result.qualification['sphere_anchor_metrics'] = rf_metrics(result.rf, exact.rf)


def _gpu_admission(context, case, settings):
    if context['backend'] not in ('native', 'kwave_cuda'):
        return dict(admitted=True)
    required = 1024.
    if context['backend'] == 'kwave_cuda':
        grid = kwave.make_grid(case, settings)
        required = 512.+float(np.prod(grid['expanded_shape']))*.0009
    try:
        process = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                  check=True, capture_output=True, text=True, timeout=10)
        free = float(process.stdout.strip().splitlines()[0])
        return dict(admitted=required <= .7*free, free_gpu_mb=free,
                    estimated_required_gpu_mb=required, reserved_free_fraction=.3)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return dict(admitted=False, estimated_required_gpu_mb=required,
                    inventory_error=type(error).__name__, reason='GPU memory inventory could not be verified')


def execute(context, deadline):
    started = time.perf_counter()
    case = case_from_dict(context['case'])
    settings = Discretization(**context['settings'])
    output = Path(context['output_dir'])
    backend, kind = context['backend'], context['kind']
    admission = _gpu_admission(context, case, settings)
    atomic_json(output/'resource-admission.json', admission)
    if admission['admitted'] is False:
        return RFResult(context['case_sha256'], digest(context), backend, 'not_run',
                        artifacts=dict(admission, reason=admission.get('reason',
                            'Predicted device memory does not leave the required 30 percent margin')))
    if backend == 'source_contract':
        pulse = make_pulse(case)
        filtered = np.zeros_like(pulse['spectrum'])
        filtered[pulse['active_bins']] = pulse['spectrum'][pulse['active_bins']]
        actual = np.fft.irfft(filtered, n=pulse['transform_size'])[:case.record.nfft]
        error = float(np.linalg.norm(actual-pulse['samples'])/np.linalg.norm(pulse['samples']))
        result = RFResult(context['case_sha256'], digest(context), backend, 'completed',
            pulse['time'], np.tile(pulse['samples'], (32, 1)),
            qualification=dict(data_role='source_pulse', spectral_truncation_relative_l2=error,
                retained_frequencies=len(pulse['active_bins']),
                effective_frequency_hz=[float(pulse['frequencies'][pulse['active_bins'][i]]) for i in (0, -1)]))
        delay_samples, distance = 40, 40*case.c0/case.record.fs
        transfer = case.rho0/(4*np.pi*distance)*np.exp(2j*np.pi*
            pulse['frequencies'][pulse['active_bins']]*distance/case.c0)
        green_rf = synthesize(transfer[None], pulse, pulse['time'])
        expected = np.zeros((1, case.record.nfft))
        expected[:, delay_samples:] = case.rho0/(4*np.pi*distance)*pulse['samples'][:-delay_samples]
        result.qualification['green_rf_relative_l2'] = rf_metrics(green_rf, expected)['global_relative_l2']
        np.savez_compressed(output/'pulse.npz', **{key: value for key, value in pulse.items()
            if isinstance(value, np.ndarray)})
    elif backend == 'ka':
        result, reciprocal = reference.solve_ka_pair(case, settings, deadline)
        reciprocal_path = write_result(reciprocal, output/'reciprocal')
        result.artifacts['reciprocal_result'] = str(reciprocal_path)
    elif backend == 'sphere':
        result = reference.solve_rigid_sphere(case, settings, deadline)
    elif backend == 'native':
        if kind == 'repeats':
            calls = []
            with native.prepare_native(case, settings) as prepared:
                for index in range(context.get('repetitions', 3)):
                    deadline.check()
                    result = native.solve_native(case, settings, deadline, prepared=prepared)
                    path = write_result(result, output/f'repeat-{index+1}')
                    calls.append(dict(index=index+1, result=str(path), **result.timing))
                    atomic_json(output/'repetitions.json', calls)
            result.timing.update(repetitions=calls, median_seconds=float(np.median(
                [call['complete_seconds'] for call in calls])) if len(calls) == 3 else None,
                cache_preparation_seconds=prepared.preparation_seconds)
        else:
            result = native.solve_native(case, settings, deadline)
            if kind == 'parity':
                python = native.solve_native(case, settings, deadline, backend='python')
                path = write_result(python, output/'python')
                result.qualification['same_model_python_metrics'] = rf_metrics(result.rf, python.rf)
                result.artifacts['python_result'] = str(path)
    elif backend == 'kwave_cuda':
        if kind == 'repeats':
            source = json.loads(Path(context['reuse_job_json']).read_text(encoding='utf-8'))
            calls = []
            for index in range(context.get('repetitions', 3)):
                deadline.check()
                destination = output/f'repeat-{index+1}'
                destination.mkdir(parents=True, exist_ok=True)
                job = dict(source, output_h5=str(destination/'output.h5'), execution_dir=str(destination),
                           timing=dict(preparation_seconds=0., reused_input_job=source['job_json']))
                result = kwave.run_kwave(job, deadline)
                path = write_result(result, destination)
                calls.append(dict(index=index+1, result=str(path), **result.timing))
                atomic_json(output/'repetitions.json', calls)
                if result.status != 'completed':
                    break
            result.timing.update(repetitions=calls, median_seconds=float(np.median(
                [call['complete_seconds'] for call in calls])) if len(calls) == 3 and result.status == 'completed' else None)
        else:
            is_background = kind == 'background'
            destination = (Path(context['cache_dir'])/kwave.background_key(case, settings)
                           if is_background else output/'kwave')
            job = kwave.prepare_kwave(case, settings, destination, background=is_background,
                                      cache_dir=context['cache_dir'])
            result = kwave.run_kwave(job, deadline)
            if result.status == 'completed':
                calibration_started = time.perf_counter()
                calibration_job = job if is_background else json.loads(
                    Path(job['background_job_json']).read_text(encoding='utf-8'))
                calibration = kwave.read_kwave_calibration(calibration_job)
                _save_calibration(result, case, calibration['probe_rf'], calibration['probe_coordinates'],
                                  calibration['receiver_rf'], output, deadline)
                result.timing['qualification_seconds'] = time.perf_counter()-calibration_started
                if is_background:
                    result.qualification['data_role'] = 'background_source_plane'
    elif backend == 'comsol_bem':
        job = comsol.comsol_requests(case, settings, output/'comsol')
        result = comsol.run_comsol(job, deadline)
        if result.status == 'completed' and case.case_id.startswith('Q-'):
            calibration_started = time.perf_counter()
            _comsol_calibration(result, case, job, settings, output, deadline)
            result.timing['qualification_seconds'] = time.perf_counter()-calibration_started
    else:
        raise ValueError('Unknown explicit campaign backend')
    result.timing['backend_call_seconds'] = result.timing.get('complete_seconds')
    result.timing['complete_seconds'] = (time.perf_counter()-started
        -result.timing.get('matlab_host_overhead_seconds', 0.)
        -result.timing.get('qualification_seconds', 0.))
    result.timing['worker_host_import_seconds'] = started-_HOST_STARTED
    result.memory['admission'] = admission
    return result


def main():
    context = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    deadline = Deadline(context.pop('deadline'))
    output = Path(context['output_dir'])
    try:
        result = execute(context, deadline)
    except TimeoutError as error:
        result = RFResult(context['case_sha256'], digest(context), context['backend'], 'timeout',
                          artifacts=dict(reason=str(error)))
    except Exception as error:
        result = RFResult(context['case_sha256'], digest(context), context['backend'], 'failed',
                          artifacts=dict(reason=type(error).__name__+': '+str(error)))
    path = write_result(result, output)
    print(json.dumps(dict(task_id=context['task_id'], status=result.status, result=str(path),
                         complete_seconds=result.timing.get('complete_seconds'))), flush=True)


if __name__ == '__main__':
    main()
