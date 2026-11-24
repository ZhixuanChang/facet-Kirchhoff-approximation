"""Immutable campaign inventory, independent qualification axes and paid attempts."""
from __future__ import annotations

from dataclasses import asdict
from dataclasses import replace
from datetime import datetime
import json
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

from .contracts import (ROOT, FROZEN_REVISION, Discretization, RFResult, atomic_json,
    case_digest, case_from_dict, digest, file_digest, freeze_manifest, json_value,
    load_manifest, make_cases, qualification_case, read_result, write_result)
from .supervisor import Ledger, run_owned

PHASE_SECONDS = dict(Q=1800., A=4500., B=7200.)


def _git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, check=True, capture_output=True,
                          text=True, encoding='utf-8').stdout.strip()


def capture_environment():
    from . import comsol, kwave, native
    if not Path(sys.executable).resolve().is_relative_to((ROOT/'.venv').resolve()):
        raise RuntimeError('Use this worktree uv-managed interpreter')
    if _git('diff', FROZEN_REVISION, '--', 'src/muss', 'native'):
        raise RuntimeError('Production v2 differs from the frozen revision')
    production = _git('ls-files', 'src/muss', 'native').splitlines()
    harness = sorted(path for path in Path(__file__).parent.iterdir()
                     if path.suffix in ('.py', '.m', '.java'))
    files = {str(ROOT/path): file_digest(ROOT/path) for path in production if (ROOT/path).is_file()}
    files.update({str(ROOT/path): file_digest(ROOT/path) for path in ('uv.lock', 'pyproject.toml')})
    files.update({str(path): file_digest(path) for path in harness})
    for path in [ROOT/'src/muss/sim/_sim_cuda_cpp_build.json',
                 *(ROOT/'src/muss/sim').glob('_sim_cuda_cpp_native*.pyd')]:
        if path.is_file():
            files[str(path)] = file_digest(path)
    external = [kwave.BINARY, kwave.MATLAB, comsol.BATCH, comsol.COMPILER,
        kwave.KWAVE_ROOT/'kspaceFirstOrder3D.m', kwave.KWAVE_ROOT/'kWaveGrid.m']
    manual = os.environ.get('KWAVE_USER_MANUAL')
    if manual:
        external.append(Path(manual))
    external.extend(sorted(kwave.BINARY.parent.glob('*.dll')))
    external.extend(sorted(kwave.KWAVE_ROOT.rglob('*.m')))
    toolkit_bin = Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.5/bin')
    external.extend(toolkit_bin/name for name in ('cufft64_10.dll', 'cudart64_110.dll'))
    files.update({str(path): file_digest(path) for path in external if path.is_file()})
    try:
        build = native.validate_build()
    except (OSError, ValueError, RuntimeError) as error:
        build = dict(status='unavailable', reason=str(error))
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True,
            timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        gpu = type(error).__name__
    return dict(evidence_mode='formal', created_local=datetime.now().isoformat(),
        interpreter=sys.executable, python=sys.version, platform=platform.platform(),
        processor=platform.processor(), logical_cpus=os.cpu_count(),
        harness_commit=_git('rev-parse', 'HEAD'), production_revision=FROZEN_REVISION,
        frozen_files=files, native_build=build, gpu_inventory=gpu,
        packages={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'h5py', 'matplotlib')},
        backends={name: dict(path=str(path), available=path.is_file()) for name, path in
                  [('kwave_cuda', kwave.BINARY), ('matlab', kwave.MATLAB), ('comsol_bem', comsol.BATCH)]})


def qualify(*, source_rx_error=None, numerical_changes=(), impedance_changes=(),
            rigid_bias=None, strict_rigid=False, numerical_target=.01):
    source = ('not_checked' if source_rx_error is None else
              'qualified' if source_rx_error <= .01 else 'not_converged')
    numeric = ('not_checked' if len(numerical_changes) < 2 or any(value is None for value in numerical_changes) else
               'qualified' if max(numerical_changes) <= numerical_target else 'not_converged')
    impedance = ('not_applicable' if strict_rigid else 'not_checked' if not impedance_changes else
                 'stable' if impedance_changes[-1] <= .01 else 'not_converged')
    rigid = strict_rigid and source == numeric == 'qualified'
    role = ('qualified_rigid_reference' if rigid else 'rigid_reference_unqualified' if strict_rigid else
            'numerically_stable_surrogate' if source == numeric == 'qualified' else 'diagnostic_surrogate')
    return dict(source_rx=source, source_rx_error=source_rx_error, numerical=numeric,
        numerical_changes=list(numerical_changes), impedance=impedance,
        impedance_changes=list(impedance_changes), rigid_bias=rigid_bias,
        qualified_rigid_reference=rigid, reference_role=role)


def freeze_run(output):
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root/'manifest.json').exists() or (root/'budget.json').exists():
        raise ValueError('Refusing to replace an existing campaign or reset its budget')
    identity = capture_environment()
    archive = root/'frozen-harness.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
        for path in sorted(Path(__file__).parent.iterdir()):
            if path.suffix in ('.py', '.m', '.java', '.md'):
                output.write(path, path.name)
    identity['harness_archive_sha256'] = file_digest(archive)
    settings = dict(A=json_value(Discretization(mesh_level=2, aperture_order=(4, 8))),
                    B=json_value(Discretization(mesh_level=1, aperture_order=(2, 2))))
    identity.update(settings=settings, phase_seconds=PHASE_SECONDS,
        qualification_case=json_value(qualification_case()),
        resolution_recipe=dict(surface_orders=[16, 32, 64],
            aperture_control_A=[6, 12], aperture_control_B=[4, 4],
            kwave_spacings=[.00025, .0002, .0002*2/3], kwave_selected_spacing=.0002,
            kwave_optional_finer_spacing=.0002*2/3, density_ratios=[30., 100., 300.],
            bem_divisions=[4, 5, 6], single_tx_indices=[0, 15], pml_alpha_control=[2., 1.5],
            native_mesh_levels_A=[1, 2, 3], native_mesh_levels_B=[0, 1, 2]))
    cases = make_cases()
    import numpy as np
    from .rf import make_pulse
    identity['source_contracts'] = {}
    for group in ('A', 'B'):
        case = next(case for case in cases if case.group == group)
        pulse = make_pulse(case)
        path = root/f'source-{group}.npz'
        np.savez_compressed(path, **{key: value for key, value in pulse.items()
                                    if isinstance(value, np.ndarray)})
        identity.setdefault('frozen_files', {})[str(path)] = file_digest(path)
        identity['source_contracts'][group] = dict(path=str(path), sha256=file_digest(path),
            record=json_value(case.record), source_weights=case.source_weights.tolist())
    freeze_manifest(cases, root/'manifest.json', identity=identity)
    atomic_json(root/'state.json', dict(schema_version=1,
        cases={case.case_id: dict(status='not_run', results={}, attempts=[]) for case in cases},
        qualification=dict(status='not_run', results={}, attempts=[]), tasks={}))
    Ledger(root/'budget.json')
    return root/'manifest.json'


class Campaign:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = load_manifest(self.root/'manifest.json')
        self.cases = {item['case_id']: case_from_dict(item) for item in self.manifest['cases']}
        anchor = self.manifest['identity']['qualification_case']
        self.cases[anchor['case_id']] = case_from_dict(anchor)

    def state(self):
        return json.loads((self.root/'state.json').read_text(encoding='utf-8'))

    def save_state(self, state):
        atomic_json(self.root/'state.json', state)

    def assert_frozen(self):
        for path, expected in self.manifest['identity'].get('frozen_files', {}).items():
            if not Path(path).is_file() or file_digest(path) != expected:
                raise RuntimeError('Frozen campaign file changed: '+path)

    def case_table(self):
        state = self.state()
        return [dict(case_id=case.case_id, group=case.group, shape=case.shape, ka=case.ka,
                     status=state['cases'][case.case_id]['status'],
                     global_relative_l2=state['cases'][case.case_id].get('global_relative_l2'))
                for case in self.cases.values() if not case.case_id.startswith('Q-')]

    def phase_remaining(self, task, ledger):
        phase = task['case_id'][0]
        used = sum(row.get('elapsed_seconds', 0.) for row in ledger.snapshot()['attempts'].values()
                   if row['case_id'][0] == phase)
        return max(0., PHASE_SECONDS[phase]-used)

    def execute_attempt(self, task, *, executor=None, ledger=None):
        if executor is None:
            self.assert_frozen()
        ledger = ledger or Ledger(self.root/'budget.json')
        state = self.state()
        task_id = task['task_id']
        if task_id in state['tasks']:
            return state['tasks'][task_id]
        case = self.cases[task['case_id']]
        if 'source_index' in task:
            if not case.case_id.startswith('Q-') or task['source_index'] not in (0, 15):
                raise ValueError('Single-element source profiles are restricted to qualification')
            import numpy as np
            weights = np.zeros(32)
            weights[task['source_index']] = 1.
            case = replace(case, source_weights=weights)
        settings = dict(self.manifest['identity']['settings'][case.group], **task.get('settings', {}))
        context = dict(task, case=json_value(case), case_sha256=case_digest(case), settings=settings,
                       output_dir=str(self.root/'jobs'/digest(task_id)[:12]),
                       cache_dir=str(self.root/'background-cache'))
        identity = digest(context)
        paid = ledger.snapshot()['attempts'].get(task_id)
        if paid is not None:
            if paid['identity'] != identity:
                raise ValueError('Paid campaign attempt identity mismatch')
            if paid['status'] == 'running':
                raise RuntimeError('Campaign attempt still has an active owner')
            result_path = Path(paid.get('receipt', {}).get('result',
                str(Path(context['output_dir'])/'result.json')))
            result = read_result(result_path, context['case_sha256']) if result_path.exists() else None
            entry = dict(status=result.status if result else paid['status'], context=context,
                result=str(result_path) if result else None, recovered=True,
                budget_status=paid['status'], elapsed_seconds=paid['elapsed_seconds'])
            state['tasks'][task_id] = entry
            target = state['qualification'] if case.case_id.startswith('Q-') else state['cases'][case.case_id]
            if task_id not in target['attempts']:
                target['attempts'].append(task_id)
            if result is not None and result.status == 'completed':
                target['results'][task.get('result_key', task['backend'])] = str(result_path)
            self.save_state(state)
            return entry
        resource = 'gpu' if task['backend'] in ('native', 'kwave_cuda') else 'cpu'
        try:
            deadline = ledger.reserve(case.case_id, task_id, identity, resource=resource,
                requested_seconds=self.phase_remaining(task, ledger))
        except TimeoutError as error:
            entry = dict(status='not_run', reason=str(error), context=context)
            state['tasks'][task_id] = entry
            self.save_state(state)
            return entry
        destination = Path(context['output_dir'])
        destination.mkdir(parents=True, exist_ok=True)
        request_path = atomic_json(destination/'task.json', dict(context, deadline=deadline.end))
        started = time.perf_counter()
        process = None
        try:
            if executor is not None:
                result = executor(context, deadline)
                result_path = write_result(result, destination)
            else:
                process = run_owned([sys.executable, '-m', 'tools.facet_v2_validation.job', str(request_path)],
                                    deadline, destination/'runner')
                result_path = destination/'result.json'
                if process['status'] != 'completed' or not result_path.exists():
                    result = RFResult(case_digest(case), identity, task['backend'],
                        process['status'] if process['status'] != 'completed' else 'failed',
                        artifacts=dict(process=process))
                    write_result(result, destination)
                else:
                    result = read_result(result_path, case_digest(case))
            entry = dict(status=result.status, result=str(result_path), context=context,
                         process=process, elapsed_seconds=time.perf_counter()-started)
        except Exception as error:
            result = RFResult(case_digest(case), identity, task['backend'], 'failed',
                              artifacts=dict(reason=type(error).__name__+': '+str(error)))
            result_path = write_result(result, destination)
            entry = dict(status='failed', result=str(result_path), context=context,
                         elapsed_seconds=time.perf_counter()-started)
        finally:
            # Even an export failure or externally killed worker retains its charge.
            ledger.commit(dict(job_id=task_id, status=result.status,
                elapsed_seconds=time.perf_counter()-started, result=str(result_path)))
        state = self.state()
        state['tasks'][task_id] = entry
        target = state['qualification'] if case.case_id.startswith('Q-') else state['cases'][case.case_id]
        target['attempts'].append(task_id)
        if result.status == 'completed':
            target['results'][task.get('result_key', task['backend'])] = str(result_path)
        self.save_state(state)
        return entry

    def import_comsol(self, path):
        ledger = Ledger(self.root/'budget.json').snapshot()
        active = [row for row in ledger['attempts'].values()
                  if row['status'] == 'running' and row.get('resource') == 'comsol_external']
        if not active:
            raise ValueError('COMSOL import requires an active budget lease')
        from .comsol import read_comsol_receipt
        receipt = json.loads(Path(path).read_text(encoding='utf-8'))
        matching = next((case for case in self.cases.values()
                         if case_digest(case) == receipt['case_sha256']), None)
        if matching is None:
            raise ValueError('COMSOL import case is not in the frozen campaign')
        return read_comsol_receipt(path, case_digest(matching))
