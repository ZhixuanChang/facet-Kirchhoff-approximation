"""Regenerate deterministic S mesh figures and compact plotting data."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from s_bvh_campaign.core import sha256,json_write
from s_bvh_campaign.figure_style import font_settings,font_provenance


OVOID_ARCHIVE = Path('data/evidence/ovoid-canonical-2026-11-22')
OVOID_FINITE = Path('data/provenance/ovoid-finite.json')
LADDER_SIZE = (5.45, 2.63)


def draw_mesh_ladders(rows, output):
    styles = {'grid': ('#0072B2', 's', 'Regular rings'),
              'hull': ('#D55E00', 'o', 'Staggered hull'),
              'strips': ('#009E73', '^', 'Axial strips'),
              'icosphere': ('#0072B2', 'D', 'Icosahedral'),
              'fibonacci': ('#AA4499', 'v', 'Fibonacci')}
    panels = [('sphere', '(a) Sphere'), ('cylinder', '(b) Capped cylinder'),
              ('ovoid', '(c) Asymmetric ovoid')]
    ratios = np.asarray([row['gate_ratio'] for row in rows])
    if not np.all(np.isfinite(ratios) & (ratios > 0)):
        raise ValueError('Invalid normalized mesh error')
    with plt.rc_context({**font_settings(), 'axes.spines.top': False, 'axes.spines.right': False}):
        fig = plt.figure(figsize=LADDER_SIZE, layout='constrained')
        grid = fig.add_gridspec(2, 3, height_ratios=(3.9, 1))
        axes = []
        for column, (shape, title) in enumerate(panels):
            ax = fig.add_subplot(grid[0, column], sharey=axes[0] if axes else None)
            ax.tick_params(labelleft=column == 0)
            axes.append(ax)
            selected = [row for row in rows if row['shape'] == shape]
            if not selected:
                raise ValueError(f'Missing mesh results for {shape}')
            for method in dict.fromkeys(row['method'] for row in selected):
                points = sorted((r for r in selected if r['method'] == method), key=lambda r: r['level'])
                color, marker, label = styles[method]
                xs = [r['facets'] for r in points]
                ys = [r['gate_ratio'] for r in points]
                ax.loglog(xs, ys, color=color, marker=marker, markersize=4, lw=1, label=label)
                for r in points:
                    if r.get('independent_cpu'):
                        ax.plot(r['facets'], r['gate_ratio'], marker=marker, color=color,
                                markersize=4, markerfacecolor='white')
            ax.axhline(1, color='.25', linestyle='--', linewidth=.8)
            ax.set_ylim(min(ratios)*.7, max(ratios)*1.4)
            ax.set_title(title, loc='left')
            ax.set_xlabel('Number of facets')
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:g}'))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:g}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which='major', alpha=.18, linewidth=.5)
            legend_ax = fig.add_subplot(grid[1, column])
            legend_ax.set_axis_off()
            handles, labels = ax.get_legend_handles_labels()
            legend_ax.legend(handles, labels, loc='upper center', frameon=False,
                             borderpad=0, borderaxespad=0, handlelength=1.6, labelspacing=.15)
        axes[0].set_ylabel('Error / acceptance bound')
        for extension in ('.pdf', '.png'):
            fig.savefig(output.with_suffix(extension), dpi=220, facecolor='white')
        plt.close(fig)


def mesh_figure(root, output, table, provenance, ovoid_result=None):
    ovoid_result = ovoid_result or OVOID_ARCHIVE / 'far-01/result.json'
    inputs = {'sphere': root/'remote-01/far-sphere/result.json',
              'cylinder': root/'remote-01/far-cylinder/result.json', 'ovoid': ovoid_result}
    rows = []
    sources = {}
    for shape, path in inputs.items():
        data = json.loads(path.read_text())
        sources[str(path)] = sha256(path)
        if not all(m[k]['passed'] for step in data['qualification'] for m in step for k in ('H', 'D')):
            raise ValueError(f'Unqualified far-field reference for {shape}')
        for result in data['results']:
            ratio=max(max(m[k]['relative_l2']/.01,m[k]['max_channel_relative_l2']/.02) for m in result['comparisons'] for k in ('H','D'))
            if ratio<=0 or not np.isfinite(ratio):raise ValueError('Log plot requires positive finite errors')
            rows.append(dict(shape=shape,method=result['method'],level=result['level'],facets=result['facets'],gate_ratio=ratio,
                max_global_error_percent=100*max(m[k]['relative_l2'] for m in result['comparisons'] for k in ('H','D')),
                max_channel_error_percent=100*max(m[k]['max_channel_relative_l2'] for m in result['comparisons'] for k in ('H','D'))))
    draw_mesh_ladders(rows, output)
    with table.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],delimiter='\t');writer.writeheader();writer.writerows(rows)
    meta=dict(sources=sources,script_sha256=sha256(__file__),font=font_provenance(),width_inches=LADDER_SIZE[0],height_inches=LADDER_SIZE[1],
        aggregation='Maximum across ka=2,5 and two poses of H/D global error divided by 0.01 and worst-channel error divided by 0.02',
        axes='Both axes log10; all values positive; no missing points, smoothing or exclusions',
        uncertainty='Deterministic numerical outputs; no statistical error bars',
        audience='Sensors working manuscript (MDPI 170 mm class, textwidth 5.4556 in); final submission requirements not reverified',
        outputs={str(p):sha256(p) for p in [output.with_suffix('.pdf'),output.with_suffix('.png'),table]})
    # Plot provenance is a regenerated view; raw archives remain immutable.
    provenance.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--accuracy',type=Path,help='Explicit finite-accuracy view; defaults to the current qualified view when present')
    args=p.parse_args()
    mesh_figure(args.root,Path('figures/s-bvh-mesh'),Path('data/provenance/s-bvh-mesh-plot.tsv'),Path('data/provenance/s-bvh-mesh-figure.json'))
    performance=Path('data/provenance/s-bvh-performance.json')
    if performance.exists():performance_figure(performance)
    accuracy=args.accuracy or Path('data/provenance/s-bvh-accuracy-current.json')
    if args.accuracy is None and not accuracy.exists():accuracy=Path('data/provenance/s-bvh-accuracy.json')
    if args.accuracy is not None and not accuracy.exists():raise FileNotFoundError(accuracy)
    if accuracy.exists():finite_figure(accuracy)


def finite_figure(source, ovoid_source=OVOID_FINITE):
    data = json.loads(source.read_text())
    all_meshes = {**data['finite'], **json.loads(ovoid_source.read_text())['finite']}
    rows = []
    for name, item in all_meshes.items():
        independent = name in data['independent_finite']
        results=data['independent_finite'][name]['results'] if independent else item['results']
        stable=[r for r in results if r['quadrature_qualified']]
        if not stable:raise ValueError('Unqualified finite-mesh curve: '+name)
        r=max(stable,key=lambda r:r['order'])
        ratio=max(max(r['accuracy'][k]['relative_l2']/.01,r['accuracy'][k]['max_channel_relative_l2']/.02) for k in ('H_sc','D_sc'))
        rows.append(dict(mesh=name,shape=name.split('-')[0],method=item['method'],level=item['level'],facets=item['facets'],
                         order=r['order'],gate_ratio=ratio,independent_cpu=independent))
    draw_mesh_ladders(rows, Path('figures/s-bvh-finite'))
    table=Path('data/provenance/s-bvh-finite-plot.tsv')
    with table.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0],delimiter='\t');w.writeheader();w.writerows(rows)
    Path('data/provenance/s-bvh-finite-figure.json').write_text(json.dumps(dict(source=str(source),source_sha256=sha256(source),
        ovoid_source=str(ovoid_source),ovoid_sha256=sha256(ovoid_source),
        script_sha256=sha256(__file__),font=font_provenance(),width_inches=LADDER_SIZE[0],height_inches=LADDER_SIZE[1],
        selection='Highest tested order with two stable refinements, for every mesh including failures',
        markers=('Hollow markers identify independent CPU integrals of native-loader-rejected inputs'
                 if any(r['independent_cpu'] for r in rows) else 'Filled markers identify native CUDA results at every mesh level'),
        aggregation='Maximum of H/D global errors divided by 0.01 and worst-channel errors divided by 0.02',
        axes='Log10 x/y; no dropped coarse levels, smoothing or fitted rates'),indent=2)+'\n')


def performance_figure(source):
    data=json.loads(source.read_text());assert data['status']=='passed'
    styles={'brute_force':('#0072B2','s','Exhaustive'), 'bvh':('#D55E00','o','BVH'),
            'auto':('#555555','^','Convex shortcut')}
    all_values=[v for case in data['cases'].values() for mode in case['by_algorithm'].values()
                for v in mode['complete_seconds']['values']]
    assert min(all_values)>0
    with plt.rc_context({**font_settings(),
                         'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,2,figsize=(5.45,2.4),layout='constrained')
        for ax,name,label in zip(axes,('single','two'),('(a) Isolated cylinder','(b) Two occluding cylinders')):
            cases=sorted([c for c in data['cases'].values() if c['name']==name],key=lambda c:c['facets'])
            modes=('brute_force','bvh','auto') if name=='single' else ('brute_force','bvh')
            for mode in modes:
                color,marker,legend=styles[mode];dist=[c['by_algorithm'][mode]['complete_seconds'] for c in cases]
                x=[c['facets'] for c in cases];y=np.asarray([d['median'] for d in dist])
                error=np.array([y-[d['minimum'] for d in dist],[d['maximum'] for d in dist]-y])
                ax.errorbar(x,y,yerr=error,color=color,marker=marker,markersize=4,linewidth=1,capsize=2,label=legend)
                for xx,d in zip(x,dist):ax.scatter([xx]*3,d['values'],s=10,marker=marker,facecolors='none',edgecolors=color,linewidths=.5)
            ax.set_xscale('log');ax.set_yscale('log')
            ax.set_ylim(min(all_values)*.7,max(all_values)*1.6)
            ax.set_title(label,loc='left',fontsize=8,pad=3);ax.set_xlabel('Total number of facets')
            ax.set_ylabel('Complete call (s)');ax.legend(frameon=False,loc='upper left')
            ax.grid(True,which='major',alpha=.18,linewidth=.5)
        fig.savefig('figures/s-bvh-performance.pdf',facecolor='white')
        fig.savefig('figures/s-bvh-performance.png',dpi=220,facecolor='white');plt.close(fig)
    Path('data/provenance/s-bvh-performance-figure.json').write_text(json.dumps(dict(
        source_sha256=sha256(source),script_sha256=sha256(__file__),font=font_provenance(),width_inches=5.45,height_inches=2.4,
        estimator='Median with observed min/max whiskers; hollow points show all three independent-process measurements',
        axes='Log10 x and y; common y limits; all measurements positive; no exclusions or smoothing',
        scope=data['timing_boundary']),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
