"""Create a compact identity record for the manuscript and six supplementary videos."""
import argparse
import json
from pathlib import Path

from audit import checksum


def main(a):
    root = a.root.resolve()
    audit = json.loads((a.audit/'report.json').read_text(encoding='utf-8'))
    inventory = a.audit/'inventory.json'
    if audit['archive']!=root.name or audit['inventory_sha256']!=checksum(inventory):
        raise ValueError('Archive audit and current root do not match')
    rows = {row['path']:row for row in json.loads(inventory.read_text(encoding='utf-8'))}
    def identity(path):
        rel=path.resolve().relative_to(root).as_posix()
        row=rows[rel]
        if not (row['manifest'] or row['stage_verified']):
            raise ValueError(f'Unverified publication input: {rel}')
        return dict(path=rel,sha256=row['sha256'],bytes=row['bytes'])
    def stage(folder):
        return identity(root/folder/'manifest.json')
    result = dict(archive=root.name, audit=audit, audit_report_sha256=checksum(a.audit/'report.json'),
        root_relative_to_paper='data/evidence/'+root.name,
        model='single-scattering reciprocal S, homogeneous water, isolated rigid bodies',
        control_runs={name:stage(name) for name in ['array-01','array-refine-01','geometry-02',
            'clock-compare-01','focus-weight-01','channels-native-qualification','recon-points-002','wavefront-01']},
        formal_outputs={}, channel_summary=stage(a.channel_summary),
        field_validation=[stage(name) for name in a.field_checks], replay=stage(a.replay),
        images=stage(a.panels), field_snapshots=stage(a.field_figure), videos=stage(a.videos))
    for i,shape in enumerate(['sphere','cylinder','ovoid']):
        result['formal_outputs'][shape]=dict(acquisition=stage(a.channels[i]), RF_and_images=stage(a.bases[i]),
            refined_images=stage(a.fine[i]), transient_fields=stage('fields-scene-'+shape+'-01'),
            videos=[identity(root/a.videos/f'{shape}-{e}.mp4') for e in (1,2)])
    # This inventory identifies the initial publication set from the sealed campaign.
    names = ('meter-scale-array-control.pdf', 'meter-scale-fields.pdf',
             'meter-scale-images.pdf', 'meter-scale-rf.pdf')
    result['placed_figures'] = {name: checksum(a.figures/name) for name in names}
    with a.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','audit','output','figures'):
        p.add_argument(name,type=Path)
    for name in ('channels','bases','fine'):
        p.add_argument('--'+name,nargs=3,required=True)
    for name in ('channel-summary','replay','panels','field-figure','videos'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--field-checks',nargs='+',required=True)
    main(p.parse_args())
