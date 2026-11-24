"""Reconcile all local field runs and decode every animation frame."""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess

from fields import digest, seal, verify, write_json


def run(a):
    all_runs=sorted(p for p in a.base.glob('fields-*') if p.is_dir() and p!=a.out)
    count=0
    total=0
    records={}
    for p in all_runs:
        verify(p)
        members=list(p.rglob('*'))
        files=[i for i in members if i.is_file()]
        count+=len(files)
        total+=sum(i.stat().st_size for i in files)
        records[p.name]=digest(p/'manifest.json')
    render=a.display
    decoded={}
    for movie in sorted(render.glob('*.mp4')):
        result=subprocess.run([str(a.ffmpeg),'-hide_banner','-loglevel','error','-i',str(movie),
            '-map','0:v:0','-f','framemd5','-'],check=True,capture_output=True,text=True)
        lines=result.stdout.splitlines()
        frames=[l for l in lines if l and l[0]!='#']
        if len(frames)!=400 or not any('900x500' in l for l in lines):
            raise ValueError(f'Unexpected frame count or dimensions: {movie.name}')
        clocks=[list(map(int,l.split(',')[:4])) for l in frames]
        if [l[2] for l in clocks]!=list(range(400)) or not any('1/25' in l for l in lines if '#tb' in l):
            raise ValueError(f'Unexpected video timestamps: {movie.name}')
        decoded[movie.name]=dict(frames=len(frames),size=[900,500],fps=25,
            duration_s=16.,sha256=digest(movie))
    if len(decoded)!=6:
        raise ValueError('Expected six encoded propagation movies')
    if digest(a.figure)!=digest(render/'meter-scale-fields.pdf'):
        raise ValueError('Placed PDF differs from the archived display artifact')
    fonts=subprocess.check_output(['pdffonts',str(a.figure)],text=True)
    entries=fonts.splitlines()[2:]
    if not entries or not all('TimesNewRomanPS' in l and re.search(r'yes\s+yes\s+yes',l) for l in entries):
        raise ValueError(fonts)
    a.out.mkdir(parents=True,exist_ok=False)
    write_json(a.out/'verified.json',dict(run_manifests=records,run_count=len(records),
        reconciled_file_count_including_manifests=count,reconciled_bytes_including_manifests=total,
        decoded=decoded,placed_pdf_sha256=digest(a.figure),fonts=entries,host=platform.node()))
    seal(a.out)
    print('Verified',len(records),'runs,',count,'files,',total,'bytes;',len(decoded),'movies',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('base',type=Path);cli.add_argument('out',type=Path)
    cli.add_argument('--display',type=Path,required=True)
    cli.add_argument('--figure',type=Path,required=True);cli.add_argument('--ffmpeg',type=Path,required=True)
    run(cli.parse_args())
