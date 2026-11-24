"""Verify an additive run and generate the supplemental aperture-response figure."""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def check_files(folder):
    records = json.loads((folder/'manifest.json').read_text())
    files = {p.name:p for p in folder.iterdir() if p.name!='manifest.json'}
    if files.keys()!=records.keys():
        raise ValueError('Manifest and directory contain different filenames')
    for name,p in files.items():
        if (p.stat().st_size != records[name]['bytes'] or
                hashlib.sha256(p.read_bytes()).hexdigest()!=records[name]['sha256']):
            raise ValueError(f'Checksum mismatch: {name}')
    print(f'Validated {len(files)} payload files and one manifest ({sum(p.stat().st_size for p in files.values())} payload bytes)')


def plot(folder, output):
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    colors = ['#2A4155','#9F3917','#176756']
    with plt.rc_context({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,
                         'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6}):
        fig, ax = plt.subplots(figsize=(4.25,2.5),layout='constrained')
        for steer, color, style in zip((0,30,45),colors,('-','--','-.')):
            with np.load(folder/f'angular-{steer}.npz') as data:
                field = data['one_way_response']
                spectrum = data['pulse']*field**2
                peak = abs(np.fft.ifft(spectrum,n=4096,axis=1)).max(axis=1)
                ax.plot(data['angles_deg']-steer,20*np.log10(peak/peak.max()),style,
                        color=color,label=f'{steer}° focus',lw=1.2)
        ax.axhline(-20*np.log10(2),color='.35',ls=':',lw=.7)
        ax.set(xlabel='Angular offset from focus (degrees)',ylabel='Peak echo envelope (dB)',
               xlim=(-3,3),ylim=(-42,1))
        ax.legend(frameon=False,loc='lower center',ncol=3,handlelength=1.7)
        fig.savefig(output)
        plt.close(fig)


if __name__=='__main__':
    run=Path(sys.argv[1])
    check_files(run)
    plot(run,Path(sys.argv[2]))
