"""Publish grouped linear-envelope images and signed channel RF at native size."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

from recon_core import archive, dump, sha256
from geometry import case, original


def panel_style():
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'custom',
                         'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic',
                         'mathtext.bf':'Times New Roman:bold','pdf.fonttype':42,
                         'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,
                         'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.6,
                         'xtick.major.width':.6,'ytick.major.width':.6,'lines.linewidth':.65})


def db(value, scale):
    return 20*np.log10(np.maximum(value/scale,1.e-3))


def clipped_extent(x, y):
    dx,dy=.5*(x[1]-x[0]),.5*(y[1]-y[0])
    return [x[0]-dx,x[-1]+dx,y[-1]+dy,y[0]-dy]


def export(fig, out, stem):
    fig.savefig(out/(stem+'.pdf'),dpi=320)
    fig.savefig(out/(stem+'.png'),dpi=200)
    plt.close(fig)
    tool = subprocess.run(['pdffonts',str(out/(stem+'.pdf'))],text=True,
                          capture_output=True,check=True)
    font_lines = tool.stdout.strip().splitlines()[2:]
    if not font_lines or any('TimesNewRoman' not in s.replace(' ','') or
                             s.split()[-5]!='yes' for s in font_lines):
        raise ValueError('Unexpected PDF fonts: '+tool.stdout)
    sizes=subprocess.run(['pdftohtml','-xml','-i','-zoom','1','-stdout',
                          str(out/(stem+'.pdf'))],capture_output=True,check=True)
    points=[float(n) for n in re.findall(rb'<fontspec[^>]+size="([0-9.]+)"',sizes.stdout)]
    if not points or min(points)<8:
        raise ValueError('PDF text falls below 8 pt at the specified 5.45-inch width.')
    return dict(embedded=font_lines,export_width_in=5.45,
                poppler_reported_min_font_pt=min(points))


def contour(shape):
    model=case(shape)
    t=np.linspace(0,2*np.pi,8193)
    normal=np.column_stack((np.sin(t),np.zeros_like(t),np.cos(t)))
    if shape=='sphere':
        p=model.radius*normal
    elif shape=='ovoid':
        scale,centroid=original._shape_scale(model)
        p=(original._egg_raw(normal)[0]-centroid)*scale
    else:
        # world y is local x; hence the y=0 cut of the circular cylinder
        # joins the two opposite generating lines on its cap rims.
        corners=np.array([[0,-2,-1],[0,2,-1],[0,2,1],[0,-2,1],[0,-2,-1]])*model.radius
        p=np.concatenate([a+np.linspace(0,1,2049)[:,None]*(b-a)
                          for a,b in zip(corners[:-1],corners[1:])])
    return original._to_world(model,p)[:,[0,2]]


def max_bins(a, size, axis):
    """Bin regular endpoint-inclusive sample centers, closing the final bin."""
    if size==1:
        return a
    a=np.moveaxis(a,axis,0)
    if (len(a)-1)%size:
        raise ValueError('Display bin boundaries must share grid nodes.')
    reduced=np.maximum.reduceat(a[:-1],np.arange(0,len(a)-1,size),axis=0)
    reduced[-1]=np.maximum(reduced[-1],a[-1])
    return np.moveaxis(reduced,0,axis)


def image_panels(out, runs, *, refined):
    # 5.45 inches is the actual figure width used in the MDPI manuscript.
    fig,axes = plt.subplots(3,3,figsize=(5.45,5.85),layout='constrained',
                            gridspec_kw=dict(height_ratios=[.75,.85,1.04]))
    stride = 4 if refined else 2
    data = [(np.load(r/'sector.npy',mmap_mode='r')[:,::stride],
             np.load(r/'tfm.npy',mmap_mode='r'),
             np.load(r/'axes.npz',allow_pickle=False)) for r in runs]
    focus_ref = float(max(np.max(a[0]) for a in data))
    tfm_ref = float(max(np.max(a[1]) for a in data))
    outlines={}
    geometry={}
    for col,((sector,tfm,coords),name) in enumerate(zip(data,['Sphere','Cylinder','Ovoid'])):
        angle,depth = coords['angle_deg'][::stride],coords['range_m']
        x,z = coords['x_m']*1e3,coords['z_m']*1e3
        dr_mm=1000*(depth[1]-depth[0])
        ds_mm=z[1]-z[0]
        outline=contour(name.lower())
        outlines[name]=outline
        near_z=outline[np.argmin(outline[:,1])]
        near_r=outline[np.argmin(np.hypot(outline[:,0],outline[:,1]))]
        geometry[name]=dict(frontmost_xz_m=near_z.tolist(),
                            nearest_to_origin_xz_m=near_r.tolist(),
                            target_center_xz_m=[0.,1.])
        axes[0,col].set_title(name,pad=2.)
        # A sector's independent coordinates are displayed directly. The
        # restricted middle panel enlarges the same data at its native nodes.
        full=max_bins(sector,round(5./dr_mm),0)
        z0,z1=[np.argmin(abs(depth-r)) for r in (.970,1.010)]
        a0,a1=[np.argmin(abs(angle-th)) for th in (-5.,5.)]
        detail=max_bins(sector[z0:z1+1,a0:a1+1],round(.125/dr_mm),0)
        tfm_view=max_bins(max_bins(tfm,round(.5/ds_mm),0),round(.5/ds_mm),1)
        dth=.5*(angle[1]-angle[0])
        panels=[(full,[angle[0]-dth,angle[-1]+dth,1.5,.4],focus_ref),
                (detail,[-5.-dth,5.+dth,1010.,970.],focus_ref),
                (tfm_view,[x[0],x[-1],z[-1],z[0]],tfm_ref)]
        for row,(values,extent,ref) in enumerate(panels):
            ax = axes[row,col]
            im = ax.imshow(db(values,ref),vmin=-60,vmax=0,cmap='gray',aspect='auto',
                           interpolation='nearest',extent=extent)
            ax.tick_params(direction='out',length=2)
            if col:
                ax.tick_params(labelleft=False)
        axes[0,col].set(xlim=(-45,45),ylim=(1.5,.4),xticks=[-45,0,45],
                        yticks=[.4,1.,1.5])
        axes[0,col].add_patch(Rectangle((-5.,.970),10.,.040,fill=False,
                                        lw=.6,ec='#deaa51',ls='--'))
        axes[1,col].set(xlim=(-5,5),ylim=(1010,970),xlabel='Steering angle (°)',
                        xticks=[-5,0,5],yticks=[970,990,1010])
        axes[2,col].set(xlim=(-60,60),ylim=(1060,940),xlabel='Lateral x (mm)',
                        xticks=[-60,0,60],yticks=[940,1000,1060])
        axes[2,col].set_aspect('equal')
        axes[2,col].plot(outline[:,0]*1e3,outline[:,1]*1e3,
                         color='#64bed5',lw=.55,ls=(0,(3,3)))
        coords.close()
    axes[0,0].set_ylabel('Sector range (m)')
    axes[1,0].set_ylabel('Sector range (mm)')
    axes[2,0].set_ylabel('TFM depth (mm)')
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.76,pad=.014,
                 label='Envelope relative to the peak for each acquisition (dB)',
                 ticks=[-60,-45,-30,-15,0],aspect=45)
    np.savez_compressed(out/'contours.npz',**outlines)
    return dict(focused_global_peak=focus_ref,tfm_global_peak=tfm_ref,floor_db=-60.,
                display_grid='361 beams by 0.25 degrees; full-range radial bins 5 mm, detail radial bins 0.125 mm, TFM Cartesian bins 0.5 mm. Maximum linear envelope per displayed bin.',
                underlying_grid_step_mm=float(dr_mm),shape_geometry=geometry,
                full_sector_box='-5 to +5 degrees, 0.970 to 1.010 m; gold dashed',tfm_overlays='cyan dashed known y=0 surface section',
                fonts=export(fig,out,'meter-images'))


def rf_panels(out, runs):
    data = [np.load(r/'representative_rf.npz',allow_pickle=False) for r in runs]
    keys = ['focused_signed','fmc_signed']
    refs = {k:float(max(np.max(np.abs(v[k])) for v in data)) for k in keys}
    time_windows = {}
    fig,axes = plt.subplots(4,3,figsize=(5.45,5.85),layout='constrained',
                            gridspec_kw=dict(height_ratios=[1,.63,1,.63]))
    for col,(v,name) in enumerate(zip(data,['Sphere','Cylinder','Ovoid'])):
        t = v['local_time_s']*1e3
        axes[0,col].set_title(name,pad=2.)
        for k,key in enumerate(keys):
            im_ax,line_ax = axes[2*k:2*k+2,col]
            linear = v[key]/refs[key]
            channel=linear[:,63]
            tpeak=t[np.argmax(np.abs(channel))]
            keep=np.abs(t-tpeak)<=.00601
            im = im_ax.imshow(linear[keep].T,aspect='auto',cmap='RdBu_r',
                              norm=Normalize(vmin=-1,vmax=1),interpolation='nearest',
                              extent=clipped_extent(t[keep],np.arange(128)))
            im_ax.set(yticks=[0,63,127])
            line_ax.plot(t,channel,color='#232323')
            line_ax.axhline(0,color='.5',lw=.5,zorder=0)
            line_ax.set(ylim=(-1.04,1.04),yticks=[-1,0,1])
            # All traces use the known trigger clock. A fixed 12 us window in
            # the map resolves the signed RF carrier at its physical print size.
            im_ax.set_xlim(tpeak-.006,tpeak+.006)
            im_ax.set_xticks([tpeak-.004,tpeak+.004])
            im_ax.xaxis.set_major_formatter('{x:.4f}')
            lo,hi = tpeak-.002,tpeak+.002
            line_ax.set(xlim=(lo,hi),xticks=[lo+.0005,hi-.0005])
            line_ax.xaxis.set_major_formatter('{x:.4f}')
            time_windows[name+' '+key] = [float(lo),float(hi)]
            for ax in (im_ax,line_ax):
                ax.tick_params(direction='out',length=2)
                if col:
                    ax.tick_params(labelleft=False)
        axes[-1,col].set_xlabel('Time (ms)')
        v.close()
    axes[0,0].set_ylabel('Focused RX')
    axes[1,0].set_ylabel('RX 63')
    axes[2,0].set_ylabel('FMC RX')
    axes[3,0].set_ylabel('RX 63')
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.76,pad=.014,
                 label='Signed RF relative to each acquisition’s shared peak',
                 ticks=[-1,-.5,0,.5,1],aspect=45)
    return dict(global_abs_peak=refs, event_id=dict(focused_deg=0,FMC_tx=63),
                image_clock='12 us about each RX-63 maximum absolute RF sample; signed trace enlarged to 4 us about identical peak',trace_windows_ms=time_windows,
                rf_signed_trace_rx=63,
                fonts=export(fig,out,'meter-rf'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for s in ('sphere','cylinder','ovoid'):
        p.add_argument('--'+s,required=True,type=Path)
    p.add_argument('--fine',type=Path,nargs=3,metavar=('SPHERE','CYLINDER','OVOID'))
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    runs=[args.sphere,args.cylinder,args.ovoid]
    panel_style()
    source=[]
    for r,key in zip(runs,['sphere','cylinder','ovoid']):
        contract=json.loads((r/'contract.json').read_text(encoding='utf8'))
        if contract['shape']!=key:
            raise ValueError("Panel target identity mismatch.")
        source.append(dict(run=str(r.resolve()),manifest_sha256=sha256(r/'manifest.json')))
    if args.fine:
        for item,initial,fine in zip(source,runs,args.fine):
            meta=json.loads((fine/'contract.json').read_text(encoding='utf8'))
            if meta['initial_manifest_sha256']!=item['manifest_sha256']:
                raise ValueError("Refined image and nominal RF runs do not match.")
            item['fine_run']=str(fine.resolve())
            item['fine_manifest_sha256']=sha256(fine/'manifest.json')
    summary=dict(source=source,plot_source_sha256=sha256(Path(__file__)),
                 images=image_panels(args.out,args.fine or runs,refined=bool(args.fine)),
                 rf=rf_panels(args.out,runs))
    dump(args.out/'display.json',summary)
    print('verified',archive(args.out,'display.json'),flush=True)


if __name__=='__main__':
    main()
