"""Deterministic RF tables reconstructed exclusively from hash-verified arrays."""
from pathlib import Path
import csv
from datetime import datetime
import json
import os
import re
import shutil

import numpy as np

from .campaign import Campaign
from .contracts import ROOT, atomic_json, case_digest, file_digest, read_result
from .rf import rf_metrics


def build_snapshot(root):
    campaign = Campaign(root)
    state = campaign.state()
    comparisons = []
    cases = campaign.case_table()
    actual = {}
    pairs = [('native', 'ka'), ('native_surface', 'recka'), ('native', 'sphere'), ('native', 'comsol_bem'),
             ('native', 'kwave_cuda'), ('kwave_cuda', 'comsol_bem'), ('ka', 'sphere')]
    for row in cases:
        case = campaign.cases[row['case_id']]
        record = state['cases'][case.case_id]
        results = {name: read_result(path, case_digest(case)) for name, path in record['results'].items()}
        actual[case.case_id] = {name: dict(status=result.status, timing=result.timing,
            memory=result.memory, qualification=result.qualification,
            artifacts=result.artifacts) for name, result in results.items()}
        for name, result in results.items():
            raw_receipt = result.artifacts.get('raw_receipt', record['results'][name])
            entry = next((entry for entry in state['tasks'].values() if entry.get('result') == raw_receipt), None)
            if entry is not None:
                actual[case.case_id][name]['settings'] = entry['context']['settings']
                actual[case.case_id][name]['charged_attempt_seconds'] = entry.get('elapsed_seconds')
                actual[case.case_id][name]['memory']['owned_peak_committed_bytes'] = (
                    entry.get('process') or {}).get('peak_job_committed_bytes')
        for candidate, reference in pairs:
            if candidate not in results or reference not in results:
                continue
            left, right = results[candidate], results[reference]
            if left.status != 'completed' or right.status != 'completed':
                continue
            if left.time.shape != right.time.shape or not (left.time == right.time).all():
                raise ValueError('RF records have inconsistent time axes')
            metrics = rf_metrics(left.rf, right.rf)
            comparisons.append(dict(case_id=case.case_id, candidate=candidate, reference=reference,
                metric='RF_relative_L2', **metrics,
                reference_qualified=bool(right.qualification.get('qualified_reference',
                    right.qualification.get('qualified_rigid_reference', False))),
                equal_accuracy_speedup=None,
                candidate_complete_seconds=left.timing.get('complete_seconds'),
                reference_complete_seconds=right.timing.get('complete_seconds')))
            primary_reference = 'ka' if case.group == 'A' else 'comsol_bem'
            if candidate == 'native' and reference == primary_reference:
                row['global_relative_l2'] = metrics['global_relative_l2']
    budget_path = campaign.root/'budget.json'
    budget = json.loads(budget_path.read_text(encoding='utf-8'))
    return dict(schema_version=1, manifest_sha256=campaign.manifest['manifest_sha256'],
        cases=cases, comparisons=comparisons, results=actual, budget=budget,
        qualification=state['qualification'])


def audit_run(root):
    import json
    from .contracts import file_digest
    from . import comsol, kwave
    campaign = Campaign(root)
    verified = []
    for task_id, entry in campaign.state()['tasks'].items():
        path = entry.get('result')
        if not path:
            continue
        result = read_result(path, entry['context']['case_sha256'])
        for filename, checksum in [('output_h5', 'output_h5_sha256'),
                                   ('calibration_npz', 'calibration_sha256')]:
            if filename in result.artifacts and checksum in result.artifacts:
                if file_digest(result.artifacts[filename]) != result.artifacts[checksum]:
                    raise ValueError('Archived backend artifact hash mismatch: '+filename)
        if result.status == 'completed' and result.backend == 'comsol_bem':
            comsol.read_comsol_receipt(result.artifacts['receipt'], result.case_sha256)
        if result.status == 'completed' and result.backend == 'kwave_cuda' and result.artifacts.get('job_json'):
            job = json.loads(Path(result.artifacts['job_json']).read_text(encoding='utf-8'))
            kwave.validate_export(job)
            kwave.validate_compatibility(job)
            if job.get('background_job_json'):
                background = json.loads(Path(job['background_job_json']).read_text(encoding='utf-8'))
                kwave.validate_export(background)
                kwave.validate_compatibility(background)
                cached = json.loads((Path(background['job_json']).parent/'cuda-complete.json').read_text())
                if not kwave._cache_valid(background, cached):
                    raise ValueError('Archived CUDA background hash mismatch')
            if file_digest(job['mapping_npz']) != job['mapping_sha256']:
                raise ValueError('Archived receive mapping hash mismatch')
        verified.append(dict(task_id=task_id, status=result.status))
    if file_digest(campaign.root/'frozen-harness.zip') != campaign.manifest['identity']['harness_archive_sha256']:
        raise ValueError('Frozen harness archive hash mismatch')
    return dict(manifest_sha256=campaign.manifest['manifest_sha256'], verified_results=verified,
                all_recorded_raw_results_verified=True)


def _write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _format(value):
    if value is None:
        return 'unknown'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (float, np.floating)):
        return f'{value:.6g}'
    return str(value).replace('|', '/')


def _table(rows, fields):
    lines = ['| '+' | '.join(fields)+' |', '| '+' | '.join('---' for _ in fields)+' |']
    lines += ['| '+' | '.join(_format(row.get(field)) for field in fields)+' |' for row in rows]
    return '\n'.join(lines)


def _figures(campaign, snapshot, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(native='#0072B2', kwave_cuda='#D55E00', ka='#111111', comsol_bem='#111111', sphere='#009E73')
    styles = dict(native='-', kwave_cuda=':', ka='--', comsol_bem='--', sphere='-.')
    representatives = ('A-sphere-ka5', 'A-cylinder-ka5', 'B-egg-ka5', 'B-polyhedron-ka5')
    state = campaign.state()
    metadata = dict(Creator='MUSS rigid RF validation', CreationDate=None, ModDate=None)
    with plt.rc_context({'font.size': 8, 'axes.titlesize': 9, 'legend.fontsize': 6.5,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'}):
        fig, axes = plt.subplots(4, 2, figsize=(7.3, 8.8), layout='constrained')
        for row, case_id in enumerate(representatives):
            case = campaign.cases[case_id]
            records = state['cases'][case_id].get('selected_results', state['cases'][case_id]['results'])
            names = ('native', 'ka', 'sphere') if case.group == 'A' else ('native', 'comsol_bem', 'kwave_cuda')
            plotted = False
            for name in names:
                if name not in records:
                    continue
                result = read_result(records[name], case_digest(case))
                if result.status != 'completed':
                    continue
                label = name
                if name in ('ka', 'comsol_bem', 'sphere') and not result.qualification.get('qualified_reference', False):
                    label += ' [unqualified]'
                axes[row, 0].plot(result.time*1e6, result.rf[15], color=colors[name],
                                   linestyle=styles[name], linewidth=1, label=label)
                plotted = True
            axes[row, 0].set(title=case_id+' / RX 15', xlabel='Time (us)', ylabel='Pressure (Pa)')
            if plotted:
                axes[row, 0].legend()
            else:
                axes[row, 0].text(.5, .5, 'No completed RF', ha='center', transform=axes[row, 0].transAxes)
            ref = 'ka' if case.group == 'A' else 'comsol_bem'
            error_plotted = False
            for comparison in snapshot['comparisons']:
                if comparison['case_id'] != case_id or comparison['reference'] != ref:
                    continue
                name = comparison['candidate']
                if name not in ('native', 'kwave_cuda'):
                    continue
                values = [np.nan if value is None else 100*value for value in comparison['per_channel_relative_l2']]
                axes[row, 1].plot(np.arange(32), values, marker='o' if name == 'native' else '^',
                    markersize=2.5, color=colors[name], linestyle=styles[name], label=name)
                error_plotted = True
            if not error_plotted:
                axes[row, 1].text(.5, .5, 'No completed comparison', ha='center', transform=axes[row, 1].transAxes)
            axes[row, 1].set(title='All RX channels / reference '+ref,
                xlabel='RX index (zero based)', ylabel='RF relative L2 (%)')
            axes[row, 1].set_yscale('symlog', linthresh=.01, base=10)
            axes[row, 1].set_xticks([0, 8, 16, 24, 31])
            for ax in axes[row]:
                ax.grid(alpha=.2)
        fig.savefig(directory/'rf-comparison.png', dpi=300)
        fig.savefig(directory/'rf-comparison.pdf', metadata=metadata)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.2), layout='constrained')
        markers = dict(sphere='o', cylinder='s', egg='^', polyhedron='D')
        for group, ax in zip(('A', 'B'), axes):
            ref = 'ka' if group == 'A' else 'comsol_bem'
            for comparison in snapshot['comparisons']:
                case = campaign.cases[comparison['case_id']]
                name = comparison['candidate']
                x, y = comparison['candidate_complete_seconds'], comparison['global_relative_l2']
                if case.group != group or comparison['reference'] != ref or name not in ('native', 'kwave_cuda'):
                    continue
                if x is None or y is None:
                    continue
                ax.scatter(x, y*100, marker=markers[case.shape], s=35,
                    facecolors=colors[name] if comparison['reference_qualified'] else 'none',
                    edgecolors=colors[name], linewidths=1)
                ax.annotate(case.shape[0].upper()+str(int(case.ka)), (x, y*100),
                            xytext=(4, 3), textcoords='offset points', fontsize=6.5)
            ax.set_xscale('log', base=10)
            ax.set_yscale('symlog', linthresh=.01, base=10)
            ax.set(title=group+' / reference '+ref, xlabel='Complete call (s, log10)', ylabel='RF relative L2 (%)')
            ax.grid(alpha=.2)
        from matplotlib.lines import Line2D
        axes[1].legend(handles=[Line2D([], [], marker='o', color=colors[name], linestyle='none', label=name)
                                 for name in ('native', 'kwave_cuda')], loc='best')
        fig.savefig(directory/'error-cost.png', dpi=300)
        fig.savefig(directory/'error-cost.pdf', metadata=metadata)
        plt.close(fig)


def generate_report(root, output=None):
    campaign = Campaign(root)
    snapshot = build_snapshot(root)
    state = campaign.state()
    if output is None:
        output = state.get('report_path')
    if output is None:
        date = datetime.now().strftime('%Y-%m-%d')
        destination = ROOT/'docs/report'
        numbers = [int(match.group(1)) for path in destination.glob(date+'-*')
                   if (match := re.match(date+r'-(\d+)-', path.name))]
        output = destination/f'{date}-{max(numbers, default=0)+1:02d}-facet-v2-rigid-validation-results.md'
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = output.with_name(output.stem+'-assets')
    directory.mkdir(exist_ok=True)
    atomic_json(directory/'summary.json', snapshot)
    shutil.copy2(campaign.root/'manifest.json', directory/'manifest.json')
    shutil.copy2(campaign.root/'budget.json', directory/'budget.json')
    comparison_fields = ['case_id', 'candidate', 'reference', 'global_relative_l2',
        'reference_qualified', 'candidate_complete_seconds', 'reference_complete_seconds']
    _write_csv(directory/'comparisons.csv', snapshot['comparisons'], comparison_fields)
    channels = []
    for comparison in snapshot['comparisons']:
        for rx in range(32):
            channels.append(dict(case_id=comparison['case_id'], candidate=comparison['candidate'],
                reference=comparison['reference'], rx=rx,
                relative_l2=comparison['per_channel_relative_l2'][rx],
                absolute_rms=comparison['per_channel_absolute_rms'][rx],
                reference_energy=comparison['reference_channel_energy'][rx]))
    _write_csv(directory/'channels.csv', channels,
        ['case_id', 'candidate', 'reference', 'rx', 'relative_l2', 'absolute_rms', 'reference_energy'])
    timing_rows, repeats, raw_arrays = [], [], {}
    for task_id, entry in state['tasks'].items():
        if not entry.get('result'):
            continue
        context = entry['context']
        result = read_result(entry['result'], context['case_sha256'])
        settings = context['settings']
        timing_rows.append(dict(task_id=task_id, backend=context['backend'], status=result.status,
            complete_seconds=result.timing.get('complete_seconds'), charged_seconds=entry.get('elapsed_seconds'),
            solve_seconds=result.timing.get('solve_seconds', result.timing.get('simulation_seconds')),
            compiler_seconds=result.timing.get('compiler_seconds'),
            fft_planning_seconds=result.timing.get('fft_planning_seconds'),
            matlab_host_overhead_seconds=result.timing.get('matlab_host_overhead_seconds'),
            qualification_seconds=result.timing.get('qualification_seconds'),
            host_peak_committed_bytes=(entry.get('process') or {}).get('peak_job_committed_bytes'),
            grid_mm=1000*settings['grid_spacing'], density_ratio=settings['density_ratio'],
            mesh_level=settings['mesh_level'], aperture_order=str(settings['aperture_order'])))
        if result.status == 'completed':
            key = re.sub(r'[^A-Za-z0-9_]', '_', task_id)
            raw_arrays[key+'_time'] = result.time
            raw_arrays[key+'_rf'] = result.rf
            if result.mechanism_rf is not None:
                raw_arrays[key+'_mechanisms'] = result.mechanism_rf
        for call in result.timing.get('repetitions', []):
            repeats.append(dict(task_id=task_id, index=call['index'], complete_seconds=call.get('complete_seconds'),
                                lifecycle=call.get('lifecycle', 'file_and_background_reuse')))
    timing_fields = list(timing_rows[0]) if timing_rows else ['task_id', 'backend', 'status', 'complete_seconds', 'charged_seconds']
    _write_csv(directory/'timings.csv', timing_rows, timing_fields)
    _write_csv(directory/'repetitions.csv', repeats, ['task_id', 'index', 'complete_seconds', 'lifecycle'])
    np.savez_compressed(directory/'raw-rf.npz', **raw_arrays)
    _figures(campaign, snapshot, directory)
    if campaign.manifest['identity'].get('evidence_mode') != 'test_fixture':
        example_directory = ROOT/'examples/results'/campaign.root.name
        example_directory.mkdir(parents=True, exist_ok=True)
        for path in directory.glob('*.png'):
            shutil.copy2(path, example_directory/path.name)
    primary = [row for row in snapshot['comparisons'] if row['candidate'] in ('native', 'kwave_cuda')]
    selected_timing = [dict(case_id=case_id, backend=name,
        complete_seconds=data['timing'].get('complete_seconds'),
        source_rx=data['qualification'].get('source_rx'),
        numerical=data['qualification'].get('numerical'),
        impedance=data['qualification'].get('impedance'),
        mesh_level=data.get('settings', {}).get('mesh_level'),
        grid_mm=1000*data.get('settings', {}).get('grid_spacing', .0002),
        density_ratio=data.get('settings', {}).get('density_ratio'))
        for case_id, results in snapshot['results'].items() for name, data in results.items()
        if name in ('native', 'kwave_cuda', 'comsol_bem')]
    qualifier_rows = [dict(backend=name, source_rx_error=value) for name, value in
                      state['qualification'].get('summary', {}).get('source_rx_errors', {}).items()]
    replacements = dict(
        RUN_ROOT=str(campaign.root), PRODUCTION=campaign.manifest['production_revision'],
        DESIGN=os.path.relpath(ROOT/'docs/agents/specs/2026-10-31-01-facet-v2-rigid-validation-design.md', output.parent).replace('\\', '/'),
        PLAN=os.path.relpath(ROOT/'docs/agents/plans/2026-10-31-01-facet-v2-rigid-validation-implementation.md', output.parent).replace('\\', '/'),
        MANIFEST=snapshot['manifest_sha256'], ASSETS=directory.name,
        ACQUIRED=str(sum(all(name in state['cases'][row['case_id']]['results'] for name in
            (('native', 'ka') if row['group'] == 'A' else ('native', 'comsol_bem', 'kwave_cuda')))
            for row in snapshot['cases'])),
        QUALIFIED=str(sum(row['status'] == 'completed' for row in snapshot['cases'])),
        CASE_TABLE=_table(snapshot['cases'], ['case_id', 'status', 'global_relative_l2']),
        COMPARISONS=_table(primary, comparison_fields),
        TIMINGS=_table(selected_timing, ['case_id', 'backend', 'complete_seconds', 'mesh_level',
            'grid_mm', 'density_ratio', 'source_rx', 'numerical', 'impedance']),
        QUALIFICATION=_table(qualifier_rows, ['backend', 'source_rx_error']),
        QUALIFICATION_DETAILS=json.dumps(state['qualification'].get('summary', {}), indent=2),
        BUDGET=f"{snapshot['budget']['used_seconds']:.3f}",
        GPU=campaign.manifest['identity'].get('gpu_inventory', 'test fixture'),
        REPEATS=_table(repeats, ['task_id', 'index', 'complete_seconds', 'lifecycle']))
    template = Path(__file__).with_name('report-template.md').read_text(encoding='utf-8')
    for name, value in replacements.items():
        template = template.replace('{{'+name+'}}', value)
    output.write_text(template, encoding='utf-8', newline='\n')
    provenance = dict(manifest_sha256=snapshot['manifest_sha256'],
        report_template_sha256=file_digest(Path(__file__).with_name('report-template.md')),
        normalization='Unfitted physical RF; Frobenius and all-channel relative L2',
        transforms=['seconds to microseconds for RF x axes', 'relative error to percent for figures',
                    'log10 time axis', 'symlog error axis with linear threshold 0.01 percent'],
        missing='Retained in tables; no invented RF or connected missing values',
        figure_destination='General research report; journal export requirements not specified',
        files={path.name: file_digest(path) for path in directory.iterdir()
               if path.is_file() and path.name != 'provenance.json'})
    atomic_json(directory/'provenance.json', provenance)
    state['report_path'] = str(output)
    campaign.save_state(state)
    return output
