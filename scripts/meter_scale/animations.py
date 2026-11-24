"""Render common-scale field envelopes, signed pressure snapshots and six MP4s."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Wedge
import numpy as np

from fields import C, PULSE_CENTER, digest, seal, verify, write_json


SHAPES=('sphere','cylinder','ovoid')
LOW=-65.
NAMES=('Element 63','0° focused beam 180')
QUANTITIES=('Total','Scattered')


def style():
    actual=font_manager.FontProperties(fname=font_manager.findfont(
        'Times New Roman',fallback_to_default=False)).get_name()
    if actual!='Times New Roman':
        raise ValueError(f'Times New Roman required, found {actual}')
    plt.rcParams.update({'font.family':actual,'font.size':9,'axes.labelsize':9,
        'axes.titlesize':10,'xtick.labelsize':8.6,'ytick.labelsize':8.6,
        'axes.linewidth':.6,'lines.linewidth':.65,'xtick.major.width':.6,
        'ytick.major.width':.6,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.unicode_minus':True,'mathtext.fontset':'custom','mathtext.rm':actual,
        'mathtext.it':actual+':italic','mathtext.bf':actual+':bold'})


def mid_edges(x):
    x=np.asarray(x)
    return np.r_[x[0]-(x[1]-x[0])/2,(x[1:]+x[:-1])/2,x[-1]+(x[-1]-x[-2])/2]


class Scene:
    def __init__(self,path):
        self.path=path
        identity=json.loads((path/'manifest.json').read_text())
        for name in ('axes.npz','overview.npy','detail.npy','run.json'):
            member=path/name
            if [member.stat().st_size,digest(member)]!=identity[name]:
                raise ValueError(f'Field display input differs from its manifest: {member}')
        self.axes=np.load(path/'axes.npz')
        self.overview=np.load(path/'overview.npy',mmap_mode='r')
        self.detail=np.load(path/'detail.npy',mmap_mode='r')
        self.shape=json.loads((path/'run.json').read_text())['shape']
        self.mask=self.axes['overview_valid']
        self.front=self.axes['front_m']
        self.edges=self.axes['time_gate_edges_s']
        self.times=self.axes['detail_time_s']
        self.x=self.axes['x_detail_m']-self.front[0]
        self.z=self.axes['z_detail_m']-self.front[2]
        re,th=np.meshgrid(mid_edges(self.axes['r_m']),
                          np.deg2rad(mid_edges(self.axes['angle_deg'])),indexing='ij')
        self.cx,self.cz=re*np.sin(th),re*np.cos(th)

    def snap(self, stage, ev,q,frame,ref):
        if stage=='overview':
            data=np.full(self.mask.shape,np.nan)
            v=np.maximum(self.overview[:,ev,q,frame]/ref,10**(LOW/20))
            data[self.mask]=20*np.log10(v)
            return np.ma.masked_invalid(data)
        return self.detail[:,ev,q,frame].reshape(len(self.z),len(self.x))/ref


def decorate(ax,scene,stage,compact=False):
    ax.set_aspect('equal')
    if stage=='overview':
        ax.set(xlim=(-1.12,1.12),ylim=(1.53,-.035),xticks=[-1,0,1],yticks=[0,.5,1,1.5])
        ax.plot([-.019175,.019175],[0,0],color='black',lw=1.2,clip_on=False)
        ax.add_patch(Circle((0,1),.035,facecolor='#bec4c4',edgecolor='#333333',lw=.6))
        theta=np.deg2rad(np.arange(-45,46))
        ax.plot(.4*np.sin(theta),.4*np.cos(theta),ls=':',lw=.6,c='#aaa8a6')
        if not compact:
            ax.set(xlabel='Lateral x (m)',ylabel='Depth z (m)')
    else:
        ax.set(xlim=(-3,3),ylim=(-1,-5),xticks=[-3,0,3],yticks=[-5,-3,-1])
        if not compact:
            ax.set(xlabel='Lateral offset from front (mm)',ylabel='Depth offset (mm)')


def draw(ax,scene,stage,ev,q,frame,ref,compact=False):
    data=scene.snap(stage,ev,q,frame,ref)
    if stage=='overview':
        cmap=plt.get_cmap('magma').copy()
        cmap.set_bad('#bdc3c2')
        ax.add_patch(Wedge((0,0),1.5,45,135,width=1.475,facecolor='#34373b',
                          edgecolor='#777777',linewidth=.5,zorder=0))
        points=scene.axes['overview_xyz']
        obj=ax.scatter(points[:,0],points[:,2],c=data[scene.mask],s=.9 if compact else 2.2,
                       cmap=cmap,vmin=LOW,vmax=0,marker='o',edgecolors='none',rasterized=True)
    else:
        xe,ze=mid_edges(scene.x*1000),mid_edges(scene.z*1000)
        obj=ax.imshow(data,origin='lower',interpolation='nearest',cmap='RdBu_r',vmin=-1,vmax=1,
                      extent=[xe[0],xe[-1],ze[0],ze[-1]],aspect='equal')
    decorate(ax,scene,stage,compact)
    return obj


def refs(scenes):
    out={}
    for stage in ('overview','detail'):
        peaks=np.stack([np.max(np.abs(getattr(s,stage)),axis=(0,3)) for s in scenes])
        out[stage]=peaks.max(axis=0)
    return out


def clock_indices(s):
    # Same absolute overview gate. Local clocks are set by geometry before loading any pressure.
    nominal=np.linalg.norm(s.front)/C+PULSE_CENTER
    return [int(np.searchsorted(s.edges,.803e-3)-1)]*2+[
        int(np.argmin(abs(s.times-nominal-t))) for t in (-2.e-6,2.e-6)]


def main_figure(scenes,reference,out):
    fig=plt.figure(figsize=(6.30,7.05))
    axes=np.array([[fig.add_axes([left,bottom,.227,.154]) for left in (.105,.378,.650)]
                   for bottom in (.774,.548,.303,.070)])
    for col,s in enumerate(scenes):
        indices=clock_indices(s)
        for row,(stage,ev,q) in enumerate([('overview',1,0),('overview',1,1),
                                          ('detail',0,0),('detail',0,1)]):
            ax=axes[row,col]
            obj=draw(ax,s,stage,ev,q,indices[row],reference[stage][ev,q],True)
            if row==0:
                ax.set_title(s.shape.capitalize(),pad=4,fontweight='bold')
            if col==0:
                ax.set_ylabel('Depth (m)' if row<2 else 'Δz (mm)')
            else:
                ax.tick_params(labelleft=False)
            if row in (1,3):
                ax.set_xlabel('Lateral x (m)' if row==1 else 'Δx (mm)',labelpad=1)
            if row>=2:
                ax.set_title(f'{s.times[indices[row]]*1e6:.2f} µs',pad=2)
            if col==2:
                box=ax.get_position()
                cb=fig.colorbar(obj,cax=fig.add_axes([.90,box.y0,.013,box.height]),
                                ticks=[LOW,-30,0] if row<2 else [-1,0,1])
                cb.ax.tick_params(labelsize=8.6,length=2)
                cb.ax.set_title('dB' if row<2 else 'rel.',fontsize=8.6)
    labels=('(a)  Focused total envelope at sampled points, 795–810 µs',
            '(b)  Focused scattered envelope at sampled points, 795–810 µs',
            '(c)  Element 63, total pressure during approach','(d)  Element 63, scattered pressure during departure')
    for row,t in enumerate(labels):
        fig.text(.105,(.99,.745,.491,.257)[row],t,ha='left',va='top',fontsize=9,fontweight='bold')
    fig.savefig(out/'meter-scale-fields.pdf',dpi=300)
    fig.savefig(out/'fields-preview.png',dpi=150)
    plt.close(fig)


def video(scene,ev,reference,out,encoder):
    name=out/f'{scene.shape}-{ev+1}.mp4'
    fps=25
    W,H=900,500
    command=[encoder,'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
             '-s',f'{W}x{H}','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast',
             '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(name)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for stage in ('overview','detail'):
            fig,axes=plt.subplots(1,2,figsize=(9,5),dpi=100)
            fig.subplots_adjust(left=.08,right=.91,top=.79,bottom=.20,wspace=.24)
            fig.suptitle(f'{scene.shape.capitalize()}   |   {NAMES[ev]}',y=.955,fontweight='bold',fontsize=18)
            objects=[]
            for q,ax in enumerate(axes):
                obj=draw(ax,scene,stage,ev,q,0,reference[stage][ev,q])
                objects.append(obj)
                title=QUANTITIES[q]+(' envelope at sampled points' if stage=='overview' else ' signed pressure')
                ax.set_title(f'{title}\nReference {reference[stage][ev,q]:.2f} model units',fontsize=12)
                ax.xaxis.label.set_size(11);ax.yaxis.label.set_size(11)
                ax.tick_params(labelsize=10)
            cb=fig.colorbar(objects[-1],cax=fig.add_axes([.930,.28,.014,.38]))
            cb.ax.set_title('dB' if stage=='overview' else 'rel.',fontsize=11)
            footer=fig.text(.5,.074,'',ha='center',fontsize=12)
            times=scene.edges[:-1] if stage=='overview' else scene.times
            for i,t in enumerate(times):
                for q,obj in enumerate(objects):
                    data=scene.snap(stage,ev,q,i,reference[stage][ev,q])
                    if stage=='overview': obj.set_array(data[scene.mask])
                    else: obj.set_data(data)
                if stage=='overview':
                    footer.set_text(f'{t*1e3:.3f}–{scene.edges[i+1]*1e3:.3f} ms after transmit   |   '
                                    '15 µs envelope gate per frame   |   375 µs per playback second')
                else:
                    footer.set_text(f'{t*1e6:.2f} µs after transmit   |   50 ns per frame   |   '
                                    '1.25 µs per playback second')
                fig.canvas.draw()
                rgb=np.asarray(fig.canvas.buffer_rgba())[:,:,:3]
                proc.stdin.write(rgb.tobytes())
            plt.close(fig)
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('MP4 encoder failed')
    return name


def run(a):
    style()
    scenes=[Scene(p) for p in a.scenes]
    if [s.shape for s in scenes]!=list(SHAPES):
        raise ValueError('Supply sphere, cylinder and ovoid in that order')
    ref=refs(scenes)
    a.out.mkdir(exist_ok=False,parents=True)
    if a.reuse_figure:
        prior=json.loads((a.reuse_figure/'display.json').read_text())
        if prior['source_manifests']!={s.shape:digest(s.path/'manifest.json') for s in scenes}:
            raise ValueError('The previous figure was rendered from different field data')
        for file in ('meter-scale-fields.pdf','fields-preview.png'):
            shutil.copyfile(a.reuse_figure/file,a.out/file)
    else:
        main_figure(scenes,ref,a.out)
    if not a.figure_only:
        enc=a.encoder or shutil.which('ffmpeg')
        if not enc:
            raise ValueError('FFmpeg executable required')
        for s in scenes:
            for ev in range(2):
                print(video(s,ev,ref,a.out,str(enc)),flush=True)
    write_json(a.out/'display.json',dict(events=NAMES,quantities=QUANTITIES,
        source_manifests={s.shape:digest(s.path/'manifest.json') for s in scenes},
        normalizers={k:v.tolist() for k,v in ref.items()},normalizer_axes='event,quantity',
        definition='global maximum absolute value across all three scenes and frames, per view/event/quantity',
        overview_db_range=[LOW,0],signed_range=[-1,1],main_frames={s.shape:clock_indices(s) for s in scenes},
        movie_fps=25,movie_frames=dict(overview=140,detail=260),
        renderer=digest(__file__),figure_width_in=6.3))
    seal(a.out)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scenes',type=Path,nargs=3)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--encoder',type=Path)
    cli.add_argument('--figure-only',action='store_true')
    cli.add_argument('--reuse-figure',type=Path)
    run(cli.parse_args())
