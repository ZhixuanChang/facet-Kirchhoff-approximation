"""Plot actual meshing inputs and the complete, signed scene waveforms."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from s_bvh_campaign.core import sha256
from s_bvh_campaign.figure_style import font_settings,font_provenance
from s_bvh_campaign.scene_reference import blocked


def main():
    root=Path('data/evidence/s-bvh-2026-11-16');sources={}
    with plt.rc_context(font_settings()):
        fig=plt.figure(figsize=(3.375,1.65),layout='constrained')
        for i,(method,title,color) in enumerate([('grid','Regular rings','#0072B2'),
                    ('hull','Staggered hull','#D55E00'),('strips','Axial strips','#009E73')]):
            path=root/f'canonical-inputs-01/cylinder-{method}-G1.npz';m=np.load(path);sources[str(path)]=sha256(path)
            triangles=m['vertices'][m['faces']][:,:,[0,2,1]]
            ax=fig.add_subplot(1,3,i+1,projection='3d')
            ax.add_collection3d(Poly3DCollection(triangles,facecolors='white',edgecolors=color,linewidths=.5,alpha=.6))
            ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),zlim=(-2.1,2.1))
            ax.set_box_aspect((1,1,2));ax.view_init(elev=17,azim=-55);ax.set_axis_off()
            ax.set_title(f'({chr(97+i)}) {title}\n{len(triangles)} facets',fontsize=8,pad=0)
        for ext in ('pdf','png'):fig.savefig(f'figures/s-bvh-layout.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
        contract=root/'scene-inputs-01/two-contract.json';c=json.loads(contract.read_text());sources[str(contract)]=sha256(contract)
        reference=root/'scene-ref-two-direct-q32/response.npz';candidate=root/'scene-accuracy-two-cylinder-hull-G3-q8/response.npz'
        ref=np.load(reference);out=np.load(candidate);sources.update({str(p):sha256(p) for p in (reference,candidate)})
        time=ref['time']*1e6 if 'time' in ref else np.asarray(c['time_s'])*1e6
        scale=np.max(abs(ref['D_sc']))
        fig,axes=plt.subplots(1,3,figsize=(5.45,2.0),layout='constrained',gridspec_kw={'width_ratios':[1.4,1,1]})
        ax=axes[0]
        for center in np.asarray(c['geometry']['centers_m'])*1e3:
            ax.add_patch(Circle((center[2],center[0]),1,facecolor='#D55E0025',edgecolor='#D55E00',linewidth=1))
        centers=np.asarray(c['array']['centers_m'])*1e3
        ax.scatter(centers[:,2],centers[:,0],marker='s',s=18,color='#0072B2')
        for i,p in enumerate(centers):ax.annotate(str(i+1),(p[2],p[0]),xytext=(7,0),textcoords='offset points',ha='left',va='center')
        # Illustrative smooth-sidewall point, not an asserted production node.
        endpoint=np.array([-.8,9.4]);occluder=np.array([.6,6.])
        for i,(color,style) in enumerate([('#009E73','-'),('#CC79A7','--')]):
            start=centers[i,[0,2]]
            assert bool(blocked(start,endpoint[None,:],occluder,1.)[0])==bool(i)
            ax.plot([start[1],endpoint[1]],[start[0],endpoint[0]],color=color,linestyle=style,linewidth=.8,zorder=0)
        ax.scatter([endpoint[1]],[endpoint[0]],s=9,color='black',zorder=4)
        ax.text(2.8,-1.8,'clear',fontsize=8,color='#007D5B')
        ax.text(2.8,1.3,'blocked',fontsize=8,color='#9D427B')
        ax.set(xlim=(-.7,11.3),ylim=(-2.1,2.1),xlabel='z (mm)',ylabel='x (mm)');ax.set_aspect('equal')
        ax.set_title('(a) Scene geometry',loc='left',fontsize=8)
        for i,ax in enumerate(axes[1:]):
            ax.plot(time,ref['D_sc'][i]/scale,color='black',linewidth=1,label='Original surface S')
            ax.plot(time,out['D_sc'][i]/scale,color='#D55E00',linestyle='--',linewidth=.8,label='1,016 facets, q = 8')
            ax.set(xlim=(time[0],time[-1]),ylim=(-1.08,1.08),ylabel='Signed RF\n(normalized)')
            ax.set_title(f'({chr(98+i)}) Receive channel {i+1}',loc='left',fontsize=8)
            ax.axhline(0,color='.7',linewidth=.5,zorder=-1)
            if i==0:ax.legend(loc='upper right',frameon=False)
            ax.set_xlabel('Time (microseconds)')
        for ax in axes:ax.spines[['top','right']].set_visible(False)
        for ext in ('pdf','png'):fig.savefig(f'figures/s-bvh-scene.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    Path('data/provenance/s-bvh-context-figures.json').write_text(json.dumps(dict(
        sources=sources,script_sha256=sha256(__file__),font=font_provenance(),
        figure_sizes={'s-bvh-layout': [3.375, 1.65], 's-bvh-scene': [5.45, 2.0]},
        scene_normalization='All channels use one max absolute value of the complete original-surface reference RF',
        scene_window='Full 256-sample signed records; no alignment, envelope, smoothing, trimming or per-channel normalization',
        geometry='Actual canonical G1 meshes; scene shows x,z projection and aperture centers; two illustrative center-port rays to smooth-sidewall point x=-0.8,z=9.4 mm, independently checked against the foreground circle',
        illustrative_ray_source_sha256=sha256(Path(__file__).with_name('scene_reference.py'))),indent=2)+'\n')


if __name__=='__main__':main()
