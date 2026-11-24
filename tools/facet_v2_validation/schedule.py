"""Breadth-first primary acquisition, bounded controls and actual reuse timings."""
from dataclasses import replace
import json
from pathlib import Path

from .campaign import Campaign
from .contracts import atomic_json, case_digest, digest, read_result, write_result
from .rf import rf_metrics
from .supervisor import Ledger


def _task(case, backend, key, *, kind='primary', settings=None, **extra):
    return dict(task_id=case+':'+key, case_id=case, backend=backend, result_key=key,
                kind=kind, settings=settings or {}, **extra)


def preflight_tasks():
    q = 'Q-sphere-ka5'
    tasks = [_task(q, 'source_contract', 'source_contract'),
        _task(q, 'sphere', 'sphere', settings=dict(aperture_order=[4, 4])),
        _task(q, 'sphere', 'sphere_ap', settings=dict(aperture_order=[6, 6]))]
    tasks += [_task(q, 'native', 'native_tx'+str(index), kind='parity', source_index=index,
        settings=dict(mesh_level=0, aperture_order=[1, 1], triangle_order=2, edge_order=2))
        for index in (0, 15)]
    tasks += [_task(q, 'kwave_cuda', 'kwave_background', kind='background'),
              _task(q, 'comsol_bem', 'comsol_bem'), _task(q, 'kwave_cuda', 'kwave_cuda')]
    for index in (0, 15):
        tasks += [_task(q, 'kwave_cuda', 'kwave_tx'+str(index), kind='background', source_index=index),
                  _task(q, 'comsol_bem', 'comsol_tx'+str(index), source_index=index)]
    tasks += [_task(q, 'comsol_bem', 'comsol_mesh5', settings=dict(bem_divisions=5),
                    estimate_from='comsol_bem', estimate_factor=1.8),
        _task(q, 'kwave_cuda', 'kwave_fine', settings=dict(grid_spacing=.0002*2/3),
              estimate_from='kwave_cuda', estimate_factor=2.2),
        _task(q, 'comsol_bem', 'comsol_control',
              settings=dict(bem_farfield=False, bem_rtol=1e-5, bem_quadrature_extra=2),
              estimate_from='comsol_bem', estimate_factor=2.),
        _task(q, 'kwave_cuda', 'kwave_rho100', settings=dict(density_ratio=100.)),
        _task(q, 'kwave_cuda', 'kwave_rho300', settings=dict(density_ratio=300.))]
    return tasks


def main_tasks(campaign):
    cases = [case for case in campaign.cases.values() if not case.case_id.startswith('Q-')]
    tasks = []
    # Every physical case gets its primary evidence before expensive refinements.
    for case in cases:
        tasks.append(_task(case.case_id, 'native', 'native'))
        if case.group == 'A':
            tasks.append(_task(case.case_id, 'ka', 'ka16', settings=dict(surface_order=16)))
            if case.shape == 'sphere':
                tasks.append(_task(case.case_id, 'sphere', 'sphere'))
        else:
            tasks += [_task(case.case_id, 'comsol_bem', 'comsol_bem'),
                      _task(case.case_id, 'kwave_cuda', 'kwave_cuda')]
    for case in cases:
        c = case.case_id
        if case.group == 'A':
            tasks += [_task(c, 'ka', 'ka32', settings=dict(surface_order=32),
                            estimate_from='ka16', estimate_factor=4.3),
                _task(c, 'ka', 'ka64', settings=dict(surface_order=64),
                      estimate_from='ka32', estimate_factor=4.3),
                _task(c, 'ka', 'ka_ap', settings=dict(surface_order=32, aperture_order=[6, 12]),
                      estimate_from='ka32', estimate_factor=2.4)]
            if case.shape == 'sphere':
                tasks.append(_task(c, 'sphere', 'sphere_ap', settings=dict(aperture_order=[6, 12]),
                    estimate_from='sphere', estimate_factor=2.4))
        else:
            tasks += [_task(c, 'comsol_bem', 'comsol_mesh5', settings=dict(bem_divisions=5),
                            estimate_from='comsol_bem', estimate_factor=1.8),
                _task(c, 'comsol_bem', 'comsol_control',
                      settings=dict(bem_farfield=False, bem_rtol=1e-5, bem_quadrature_extra=2),
                      estimate_from='comsol_bem', estimate_factor=2.),
                _task(c, 'comsol_bem', 'comsol_mesh6', settings=dict(bem_divisions=6),
                      estimate_from='comsol_bem', estimate_factor=2.8, adaptive_mesh=True),
                _task(c, 'kwave_cuda', 'kwave_rho100', settings=dict(density_ratio=100.)),
                _task(c, 'kwave_cuda', 'kwave_rho300', settings=dict(density_ratio=300.)),
                _task(c, 'kwave_cuda', 'kwave_coarser300', settings=dict(grid_spacing=.00025, density_ratio=300.),
                      estimate_from='kwave_cuda', estimate_factor=2.2),
                _task(c, 'kwave_cuda', 'kwave_time',
                      settings=dict(density_ratio=300., cfl=.15), estimate_from='kwave_cuda', estimate_factor=1.2),
                _task(c, 'kwave_cuda', 'kwave_pml',
                      settings=dict(density_ratio=300., pml_alpha=1.5), estimate_from='kwave_cuda', estimate_factor=2.2),
                _task(c, 'kwave_cuda', 'kwave_fine300', settings=dict(grid_spacing=.0002*2/3, density_ratio=300.),
                      estimate_from='kwave_cuda', estimate_factor=3.)]
    for case in cases:
        c = case.case_id
        levels = (1, 3) if case.group == 'A' else (0, 2)
        for level in levels:
            tasks.append(_task(c, 'native', 'native_mesh'+str(level), settings=dict(mesh_level=level),
                estimate_from='native', estimate_factor=4.5 if level > 1 else 1.))
        tasks.append(_task(c, 'native', 'native_quadrature',
            settings=dict(triangle_order=6, edge_order=12), estimate_from='native', estimate_factor=2.))
        if case.group == 'B' and case.ka == 5:
            tasks += [_task(c, 'native', 'native_repeats', kind='repeats'),
                      _task(c, 'kwave_cuda', 'kwave_repeats', kind='repeats')]
    return tasks


def _raw(campaign, case_id):
    state = campaign.state()
    result = {}
    for entry in state['tasks'].values():
        context = entry.get('context', {})
        if context.get('case_id') != case_id or not entry.get('result'):
            continue
        path = Path(entry['result'])
        if not path.is_file():
            continue
        value = read_result(path, context['case_sha256'])
        if value.status == 'completed':
            result[context.get('result_key', context['backend'])] = (value, str(path), entry)
    return result


def _change(raw, left, right):
    if left not in raw or right not in raw:
        return None
    return rf_metrics(raw[left][0].rf, raw[right][0].rf)['global_relative_l2']


def _mesh_hash(raw, name):
    if name not in raw:
        return None
    receipt = raw[name][0].artifacts.get('receipt')
    return json.loads(Path(receipt).read_text(encoding='utf-8')).get('bem_mesh_sha256') if receipt else None


def _skip(campaign, task, reason):
    state = campaign.state()
    state['tasks'][task['task_id']] = dict(status='not_run', reason=reason, context=task)
    campaign.save_state(state)


def run_tasks(campaign, tasks, *, max_jobs=None):
    ledger = Ledger(campaign.root/'budget.json')
    count = 0
    for original in tasks:
        task = dict(original)
        if task['task_id'] in campaign.state()['tasks']:
            continue
        paid = ledger.snapshot()['attempts'].get(task['task_id'])
        if paid is not None:
            request = campaign.root/'jobs'/digest(task['task_id'])[:12]/'task.json'
            if request.is_file():
                restored = json.loads(request.read_text(encoding='utf-8'))
                restored.pop('deadline')
                campaign.execute_attempt(restored, ledger=ledger)
            else:
                _skip(campaign, task, 'A paid interrupted attempt has no recoverable request; its charge is retained')
            continue
        raw = _raw(campaign, task['case_id'])
        if task.get('adaptive_mesh') and 'comsol_mesh5' in raw and 'comsol_bem' in raw:
            if (_mesh_hash(raw, 'comsol_mesh5') != _mesh_hash(raw, 'comsol_bem') and
                    _change(raw, 'comsol_mesh5', 'comsol_bem') <= .01):
                _skip(campaign, task, 'The preceding effective mesh refinement already met 1 percent')
                continue
        estimate = None
        if task.get('estimate_from') in raw:
            estimate = raw[task['estimate_from']][2]['elapsed_seconds']*task.get('estimate_factor', 1.)
        budget = ledger.snapshot()
        available = min(campaign.phase_remaining(task, ledger),
            budget['case_seconds']-budget['cases'].get(task['case_id'], {}).get('used_seconds', 0.),
            budget['total_seconds']-budget['used_seconds'],
            budget['started_wall']+budget['total_seconds']-ledger.clock(), budget['job_seconds'])
        if task['kind'] == 'repeats':
            base_key = 'kwave_cuda' if task['backend'] == 'kwave_cuda' else 'native'
            if base_key not in raw:
                _skip(campaign, task, 'A successful primary acquisition is required for lawful cache reuse')
                continue
            if task['backend'] == 'kwave_cuda':
                task['reuse_job_json'] = raw[base_key][0].artifacts['job_json']
                per_call = max(1., raw[base_key][0].timing['complete_seconds'])
                task['repetitions'] = min(3, max(0, int((available-5.)/(per_call*1.15))))
                if task['repetitions'] == 0:
                    _skip(campaign, task, 'Insufficient budget for an additional actual CUDA call')
                    continue
                estimate = task['repetitions']*per_call*1.15
        if available <= 1 or (estimate is not None and estimate > available):
            _skip(campaign, task, 'Predicted whole-job cost exceeds its remaining bounded allocation')
            continue
        entry = campaign.execute_attempt(task, ledger=ledger)
        print(json.dumps(dict(task_id=task['task_id'], status=entry['status'],
            elapsed_seconds=entry.get('elapsed_seconds'), charged_seconds=ledger.snapshot()['used_seconds'])), flush=True)
        count += 1
        if max_jobs is not None and count >= max_jobs:
            break
    analyze(campaign)


def _source_error(qraw, backend):
    names = (['comsol_bem', 'comsol_tx0', 'comsol_tx15'] if backend == 'comsol_bem' else
             ['kwave_background', 'kwave_tx0', 'kwave_tx15'])
    if not all(name in qraw for name in names):
        return None
    values = []
    for name in names:
        qualification = qraw[name][0].qualification
        if 'source_rx_error' not in qualification:
            return None
        values.append(qualification['source_rx_error'])
    return max(values)


def _derive(campaign, raw_item, labels, name):
    result, original, _ = raw_item
    result.qualification.update(labels)
    result.artifacts['raw_receipt'] = original
    identity = digest(dict(raw=file_digest_if_exists(original), labels=labels))
    destination = campaign.root/'analysis'/name/identity[:12]
    return str(write_result(result, destination))


def file_digest_if_exists(path):
    from .contracts import file_digest
    return file_digest(path)


def analyze(campaign):
    from .campaign import qualify
    qraw = _raw(campaign, 'Q-sphere-ka5')
    state = campaign.state()
    source = qraw.get('source_contract')
    analytic_source_error = (max(source[0].qualification['spectral_truncation_relative_l2'],
        source[0].qualification['green_rf_relative_l2']) if source else None)
    pulse_ok = bool(analytic_source_error is not None and analytic_source_error <= .001)
    source_errors = {backend: _source_error(qraw, backend) for backend in ('comsol_bem', 'kwave_cuda')}
    qsummary = dict(pulse_contract_qualified=pulse_ok, source_rx_errors=source_errors)
    chain_names = ('comsol_bem', 'comsol_tx0', 'comsol_tx15')
    chain_errors = {name: qraw[name][0].qualification['sphere_anchor_metrics']['global_relative_l2']
                    for name in chain_names if name in qraw}
    chain_ok = len(chain_errors) == 3 and max(chain_errors.values()) <= .01
    parity = {name: qraw[name][0].qualification['same_model_python_metrics']['global_relative_l2']
              for name in ('native_tx0', 'native_tx15') if name in qraw}
    qsummary.update(comsol_rigid_sphere_errors=chain_errors, comsol_rigid_sphere_qualified=chain_ok,
                    native_cpp_python_errors=parity,
                    scope='Source/receive and chain anchors; numerical controls remain per main case')
    if 'kwave_cuda' in qraw and 'sphere_ap' in qraw:
        qsummary['surrogate_vs_exact_rigid_rf'] = rf_metrics(qraw['kwave_cuda'][0].rf, qraw['sphere_ap'][0].rf)
    state['qualification']['summary'] = qsummary
    state['qualification']['status'] = ('completed' if pulse_ok and chain_ok and len(parity) == 2
        and max(parity.values()) <= 1e-6 and all(
        value is not None and value <= .01 for value in source_errors.values()) else 'reference_unqualified')
    for case in campaign.cases.values():
        if case.case_id.startswith('Q-'):
            continue
        raw = _raw(campaign, case.case_id)
        record = state['cases'][case.case_id]
        selected = {}
        diagnostics = {}
        if 'native' in raw:
            labels = dict(qualified_reference=False, qualified_rigid_reference=False,
                reference_role='candidate', source_rx='same_model_and_unit_anchors',
                numerical='diagnostic_only')
            selected['native'] = _derive(campaign, raw['native'], labels, case.case_id+'/native')
            native_result = raw['native'][0]
            if native_result.mechanism_rf is not None:
                surface = replace(native_result, rf=native_result.mechanism_rf[1].copy(),
                    mechanism_rf=None, backend='cuda_cpp_surface',
                    qualification=dict(labels, data_role='surface_component'),
                    artifacts=dict(native_result.artifacts, not_a_separate_timed_call=True))
                selected['native_surface'] = _derive(campaign,
                    (surface, raw['native'][1], raw['native'][2]), labels, case.case_id+'/native-surface')
        if case.group == 'A':
            levels = [name for name in ('ka16', 'ka32', 'ka64') if name in raw]
            if levels:
                current = levels[-1]
                surface_change = _change(raw, current, levels[-2]) if len(levels) >= 2 else None
                aperture_change = _change(raw, 'ka_ap', 'ka32')
                labels = qualify(source_rx_error=analytic_source_error if pulse_ok else None,
                    numerical_changes=[surface_change, aperture_change], strict_rigid=False,
                    numerical_target=.001)
                labels.update(impedance='not_applicable', reference_role='ka_approximation',
                    qualified_reference=bool(pulse_ok and labels['numerical'] == 'qualified'))
                selected['ka'] = _derive(campaign, raw[current], labels, case.case_id+'/ka')
                reciprocal_raw = {name: (read_result(item[0].artifacts['reciprocal_result'], case_digest(case)),
                    item[0].artifacts['reciprocal_result'], item[2]) for name, item in raw.items()
                    if name in ('ka16', 'ka32', 'ka64', 'ka_ap')}
                rec_surface = _change(reciprocal_raw, current, levels[-2]) if len(levels) >= 2 else None
                rec_aperture = _change(reciprocal_raw, 'ka_ap', 'ka32')
                rec_labels = qualify(source_rx_error=analytic_source_error if pulse_ok else None,
                    numerical_changes=[rec_surface, rec_aperture], numerical_target=.001)
                rec_labels.update(impedance='not_applicable', reference_role='reciprocal_ka_approximation',
                    qualified_reference=bool(pulse_ok and rec_labels['numerical'] == 'qualified'))
                selected['recka'] = _derive(campaign, reciprocal_raw[current], rec_labels, case.case_id+'/recka')
                diagnostics.update(ka_surface_change=surface_change, ka_aperture_change=aperture_change)
                diagnostics.update(recka_surface_change=rec_surface, recka_aperture_change=rec_aperture)
            if case.shape == 'sphere' and 'sphere' in raw:
                current = 'sphere_ap' if 'sphere_ap' in raw else 'sphere'
                changes = [raw[current][0].qualification['modal_tail_change'], _change(raw, 'sphere_ap', 'sphere')]
                labels = qualify(source_rx_error=analytic_source_error if pulse_ok else None,
                    numerical_changes=changes, strict_rigid=True, numerical_target=.001)
                labels['qualified_reference'] = labels['qualified_rigid_reference']
                selected['sphere'] = _derive(campaign, raw[current], labels, case.case_id+'/sphere')
        else:
            mesh_levels = [name for name in ('comsol_mesh5', 'comsol_mesh6') if name in raw
                           and _mesh_hash(raw, name) != _mesh_hash(raw, 'comsol_bem')]
            mesh_name = mesh_levels[-1] if mesh_levels else None
            mesh_change = _change(raw, mesh_name, 'comsol_bem') if mesh_name else None
            control_change = _change(raw, 'comsol_control', 'comsol_bem')
            if 'comsol_bem' in raw:
                current = mesh_name or 'comsol_bem'
                labels = qualify(source_rx_error=source_errors['comsol_bem'] if pulse_ok else None,
                    numerical_changes=[mesh_change, control_change], strict_rigid=True)
                labels.update(sphere_chain_qualified=chain_ok, sphere_chain_errors=chain_errors)
                if not chain_ok:
                    labels.update(qualified_rigid_reference=False, reference_role='rigid_reference_unqualified')
                labels['qualified_reference'] = labels['qualified_rigid_reference']
                selected['comsol_bem'] = _derive(campaign, raw[current], labels, case.case_id+'/comsol')
            if 'kwave_cuda' in raw:
                current = next((name for name in ('kwave_rho300', 'kwave_rho100', 'kwave_cuda')
                                if name in raw), 'kwave_cuda')
                # The frozen selected grid is 0.2 mm; finer data is an extra diagnostic.
                grid_change = _change(raw, 'kwave_rho300', 'kwave_coarser300')
                time_change = _change(raw, 'kwave_time', 'kwave_rho300')
                pml_change = _change(raw, 'kwave_pml', 'kwave_rho300')
                impedance_change = _change(raw, 'kwave_rho300', 'kwave_rho100')
                finer_change = _change(raw, 'kwave_fine300', 'kwave_rho300')
                actual_source = raw[current][0].qualification.get('source_rx_error')
                shared_source = source_errors['kwave_cuda']
                combined_source = max(actual_source, shared_source) if None not in (actual_source, shared_source) else None
                bias = None
                if 'comsol_bem' in selected:
                    target = read_result(selected['comsol_bem'], case_digest(case))
                    bias = rf_metrics(raw[current][0].rf, target.rf)['global_relative_l2']
                labels = qualify(source_rx_error=combined_source if pulse_ok else None,
                    numerical_changes=[grid_change, time_change, pml_change]+([] if finer_change is None else [finer_change]),
                    impedance_changes=[] if impedance_change is None else [impedance_change],
                    rigid_bias=bias, strict_rigid=False)
                labels.update(qualified_reference=False, rigid_difference_includes_geometry_and_numerics=True)
                selected['kwave_cuda'] = _derive(campaign, raw[current], labels, case.case_id+'/kwave')
                diagnostics.update(kwave_grid_change=grid_change, kwave_cfl_change=time_change,
                    kwave_pml_change=pml_change, kwave_impedance_change=impedance_change,
                    kwave_optional_finer_change=finer_change)
            diagnostics.update(comsol_mesh_change=mesh_change, comsol_control_change=control_change)
        for name in ('native_mesh0', 'native_mesh1', 'native_mesh2', 'native_mesh3', 'native_quadrature'):
            if name in raw and 'native' in raw:
                diagnostics[name+'_relative_change'] = _change(raw, name, 'native')
        record['diagnostics'] = diagnostics
        record['results'].update(selected)
        record['selected_results'] = selected
        required = ['native', 'ka'] if case.group == 'A' else ['native', 'comsol_bem', 'kwave_cuda']
        missing = [name for name in required if name not in selected]
        record['global_relative_l2'] = None
        if missing:
            statuses = [entry['status'] for entry in state['tasks'].values()
                        if entry.get('context', {}).get('case_id') == case.case_id]
            record['status'] = 'timeout' if 'timeout' in statuses else 'failed' if 'failed' in statuses else 'not_run'
            record['reason'] = 'Missing primary evidence: '+', '.join(missing)
        else:
            reference_key = 'ka' if case.group == 'A' else 'comsol_bem'
            reference_result = read_result(selected[reference_key], case_digest(case))
            candidate_result = read_result(selected['native'], case_digest(case))
            record['global_relative_l2'] = rf_metrics(candidate_result.rf, reference_result.rf)['global_relative_l2']
            qualified = reference_result.qualification.get('qualified_reference', False)
            record['status'] = 'completed' if qualified else 'reference_unqualified'
            record['reason'] = None if qualified else 'Required reference qualification remains incomplete or unstable'
    campaign.save_state(state)
