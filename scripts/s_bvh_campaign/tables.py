"""Export compact measured BVH tables directly from the verified summary."""
import json
import math
from pathlib import Path
from s_bvh_campaign.core import sha256


def main():
    source=Path('data/provenance/s-bvh-performance.json');data=json.loads(source.read_text())
    assert data['status']=='passed' and data['independent_processes']==45
    cases=list(data['cases'].values());lines=[f'% Source SHA256: {sha256(source)}',f'% Script SHA256: {sha256(__file__)}']
    def table(label,caption,columns,heading,rows,wide=False):
        lines.extend([r'\begin{table}[!htb]',r'\caption{\label{'+label+'}'+caption+'}',r'\centering\small']
            +([r'\begin{adjustwidth}{-\extralength}{0cm}',r'\raggedleft'] if wide else [])
            +[r'\begin{tabular}{'+columns+'}',r'\toprule',heading+r'\\',r'\midrule',*[row+r'\\' for row in rows],r'\bottomrule',r'\end{tabular}']
            +([r'\end{adjustwidth}'] if wide else [])
            +[r'\end{table}',''])
    def name(c):return ('Single' if c['name']=='single' else 'Two')+' G'+str(c['level'])
    def span(d):
        assert d['n']==3 and len(d['values'])==3
        return f"{d['median']:.3f}"
    rows=[]
    for c in cases:
        a=c['by_algorithm'];rows.append(' & '.join([name(c),str(c['facets']),span(a['brute_force']['complete_seconds']),
            span(a['bvh']['complete_seconds']),span(a['auto']['complete_seconds']) if 'auto' in a else '--',
            f"{c['paired_brute_over_bvh']['complete_seconds']['median']:.3f}"]))
    spread=math.ceil(10*100*max(abs(v-a['complete_seconds']['median'])/a['complete_seconds']['median']
        for c in cases for a in c['by_algorithm'].values() for v in a['complete_seconds']['values']))/10
    table('tab:s-bvh-complete','Complete-call seconds: medians of three independent processes. '
          f'Every repetition lies within {spread:.1f}\\% of its cell median; the archived summary '
          'retains the individual measurements. '
          'The last column is the median of the three paired exhaustive/BVH ratios. '
          'The convex shortcut is defined only for the isolated target.',
          'lrrrrr',r'Case & Facets & Exhaustive & BVH & Convex & Ratio',rows)
    rows=[]
    for c in cases:
        a=c['by_algorithm'];b=a['brute_force'];v=a['bvh'];rows.append(' & '.join([name(c),
            f"{b['visibility_seconds']['median']:.3f}",f"{v['visibility_seconds']['median']:.3f}",
            f"{b['reuse_seconds']['median']:.3f}",f"{v['reuse_seconds']['median']:.3f}",
            f"{1000*v['build_seconds']['median']:.3f}",f"{1000*v['upload_seconds']['median']:.3f}"]))
    table('tab:s-bvh-stages','Median first-call visibility time and complete reuse time (seconds); '
          'BVH CPU tree construction and tree upload (milliseconds). Reuse retains one prepared plan. '
          'All raw repeats and observed ranges are retained in the summary.',
          'lrrrrrr',r'Case & Query exh. & Query BVH & Reuse exh. & Reuse BVH & Build (ms) & Upload (ms)',rows)
    rows=[]
    for c in cases:
        b=c['diagnostics']['brute_force'];v=c['diagnostics']['bvh'];assert b['queries']==v['queries']
        assert b['failed_queries']==v['failed_queries']==b['fallback_queries']==v['fallback_queries']==0
        rows.append(' & '.join([name(c),*[f'{value/1e6:.3f}' for value in
            (b['queries'],b['cached_queries'],b['triangle_tests'],v['triangle_tests'],v['box_tests'])],
            f"{b['triangle_tests']/v['triangle_tests']:.2f}"]))
    table('tab:s-bvh-counters','Separate diagnostic runs: counts are millions of executed or cached queries and primitive/box tests. '
          'The last column is exhaustive/BVH triangle-test count. No failed queries or traversal fallbacks occurred.',
          'lrrrrrr',r'Case & Queries & Cached & Tri. exh. & Tri. BVH & Boxes & Ratio',rows)
    rows=[]
    for c in cases:
        if not c['memory']:continue
        for mode,m in c['memory'].items():
            label={'brute_force':'Exhaustive','bvh':'BVH','auto':'Convex'}[mode]
            values=[m[k]/2**20 for k in ('owned_host_bytes','owned_device_bytes','reported_combined_workspace_peak_bytes','sampled_process_rss_max_bytes')]
            rows.append(' & '.join([name(c),label,*[f'{v:.2f}' for v in values],str(m['sampled_global_device_used_max_mib'])]))
    table('tab:s-bvh-memory','Separate largest-case memory runs, in MiB. Owned host/device values are after the first response; '
          'workspace peak is the backend-reported combined managed quantity. RSS and device-wide usage are maxima of four phase samples, '
          'not continuous peaks. Device-wide usage includes other allocations.',
          'llrrrrr',r'Case & Mode & Host owned & Device owned & Workspace & RSS sample & Device total',rows,wide=True)
    output=Path('data/provenance/s-bvh-bvh-tables.tex');output.write_text('\n'.join(lines).rstrip()+'\n',encoding='utf-8')
    print(output)


if __name__=='__main__':main()
