"""Reconcile exterior-field controls and compare the six events against final receive channels."""
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from fields import C, PULSE_CENTER, delays, digest, seal, verify, write_json


SHAPES={'sphere':(960,1152,'channels-mesh-final-sphere'),
        'cylinder':(720,864,'channels-fp64-a24'),'ovoid':(960,1152,'channels-mesh-final-ovoid')}


def rel(a,b,axis=None):
    return np.sqrt(np.sum(abs(a-b)**2,axis=axis)/np.maximum(np.sum(abs(b)**2,axis=axis),1e-300))


def port_check(base,shape):
    q,fine,chan=SHAPES[shape]
    p0=base/f'fields-finalprobe-{shape}-{q}'
    p1=base/f'fields-finalprobe-{shape}-{fine}'
    verify(p0);verify(p1)
    portdir=base/chan/shape
    sample=np.load(p0/'probe.npz')
    finer=np.load(p1/'probe.npz')
    h=np.load(portdir/'H.npy',mmap_mode='r')[:,63]
    f=np.load(portdir/'frequencies_hz.npy')
    if not np.array_equal(f,sample['f_common']):
        raise ValueError('Port comparison requires identical frequency coordinates')
    drive=np.exp(2j*np.pi*delays()[:,None]*f)/128
    expected=np.stack([h[63],np.sum(h*drive,axis=0)])
    actual=sample['aperture63_common']
    w=sample['port_weights']
    # Rephase each signed observer waveform onto the receive-record clock before averaging.
    fs=20.e6
    freq=np.fft.rfftfreq(4096,1/fs)
    t0=.00124
    starts=sample['start_samples'][-len(w):]/40.e6
    rf_at_port=(np.fft.rfft(sample['RF_S'][-len(w):])*
                np.exp(-2j*np.pi*(starts-t0)[:,None,None]*freq))
    actual_rf=np.fft.irfft(np.einsum('o,oes->es',w,rf_at_port))
    rf=np.load(portdir/'rf.npy')[:,63,:].copy()
    actual_net=np.fft.rfft(np.asarray(rf),axis=0)
    signed=np.stack([rf[:,63],np.fft.irfft(np.sum(actual_net*np.exp(
        -2j*np.pi*freq[:,None]*delays()),axis=1)/128)])
    mpath=base/f'fields-meshprobe-{shape}-{"02" if shape=="sphere" else "01"}'
    verify(mpath)
    mesh=np.load(mpath/'probe.npz')
    return dict(probe_ids=['axial z=0.95','(x,z)=(0.01,0.96)','axial z=0.75','axial z=0.25',
            'front minus 2 mm','front plus 2 mm lateral, minus 1 mm depth',
            '(x,z)=(0.30,0.80)','(x,z)=(-0.75,0.85)','(x,z)=(0.20,1.35)'],
        observer_xyz_m=sample['observers'][:9].tolist(),events=['element 63','focused beam 180'],
        production_surface_order=q,refined_surface_order=fine,
        probe_RF_change=rel(sample['RF_S'][:9],finer['RF_S'][:9],axis=-1).tolist(),
        final_mesh_to_smooth_probe_RF=rel(mesh['RF_S'][:9],sample['RF_S'][:9],axis=-1).tolist(),
        final_mesh_field_manifest=digest(mpath/'manifest.json'),
        receive_port63_unweighted_spectrum=rel(actual,expected,axis=-1).tolist(),
        receive_port63_signed_RF=rel(actual_rf,signed,axis=-1).tolist(),
        probe_manifest=digest(p0/'manifest.json'),refined_manifest=digest(p1/'manifest.json'),
        channel_folder=chan+'/'+shape,channel_manifest=digest(portdir/'manifest.json'))


def maps(base,shape):
    sc=base/f'fields-scene-{shape}-01'
    source=np.load(sc/'axes.npz')
    scene_local=np.load(sc/'detail.npy',mmap_mode='r')
    scene_global=np.load(sc/'overview.npy',mmap_mode='r')
    res={}
    samples={}
    for variant in ('baseline','time','aperture','surface'):
        p=base/f'fields-sampling-{shape}-{variant}'
        verify(p)
        samples[variant]=np.load(p/'samples.npz')
    baseline=samples['baseline']
    for variant in ('time','aperture','surface'):
        res[variant]={k:rel(baseline[k],samples[variant][k],axis=(0,3)).tolist()
                      for k in ('overview','detail')}
    idx=baseline['detail_pairs']
    n=len(idx)
    nz,nx=len(source['z_detail_m']),len(source['x_detail_m'])
    full=scene_local.reshape((nz,nx)+scene_local.shape[1:])
    mid=idx+.5
    local_mid=baseline['detail'][n:,:,:,::2]
    arrival=np.linalg.norm(source['front_m'])/C+PULSE_CENTER
    pick=[int(np.argmin(abs(source['detail_time_s']-arrival-offset))) for offset in (-2e-6,2e-6)]
    for method in ('linear','cubic'):
        if method=='linear':
            estimate=(full[idx[:,0],idx[:,1]]+full[idx[:,0]+1,idx[:,1]]+
                      full[idx[:,0],idx[:,1]+1]+full[idx[:,0]+1,idx[:,1]+1])/4
        else:
            # Centered four-point cubic for each offset; avoids a global multi-RHS spline solve.
            weights=np.array([-1.,9.,9.,-1.])/16
            estimate=np.zeros_like(local_mid)
            for i,wi in enumerate(weights):
                for j,wj in enumerate(weights):
                    estimate+=wi*wj*full[idx[:,0]+i-1,idx[:,1]+j-1]
        res['local_spatial_'+method]=rel(estimate,local_mid,axis=(0,3)).tolist()
        res['local_spatial_'+method+'_published_snapshots']=[
            float(rel(estimate[:,0,q,pick[q]],local_mid[:,0,q,pick[q]])) for q in range(2)]
    local_orig=baseline['detail'][:n]
    fine=resample_poly(local_orig[:,:,:,::2],2,1,axis=-1,window=('kaiser',9.))
    # Edge samples depend on finite record padding in the interpolator.
    res['20_to_40MHz_bandlimited_interpolation_interior']=rel(
        fine[:,:,:,16:-16],local_orig[:,:,:,16:-16],axis=(0,3)).tolist()
    idx=baseline['overview_pairs'];n=len(idx)
    v=source['overview_valid']
    lookup=np.full(v.shape,-1,int);lookup[v]=np.arange(np.count_nonzero(v))
    pred=sum(scene_global[lookup[idx[:,0]+i,idx[:,1]+j]]*.25 for i in (0,1) for j in (0,1))
    res['overview_spatial_linear']=rel(pred,baseline['overview'][n:],axis=(0,3)).tolist()
    gate=int(np.searchsorted(source['time_gate_edges_s'],.803e-3)-1)
    res['overview_spatial_linear_published_gate']=rel(
        pred[:,1,:,gate],baseline['overview'][n:,1,:,gate],axis=0).tolist()
    for variant in ('time','aperture','surface'):
        original=baseline['detail'][:len(mid)]
        refined=samples[variant]['detail'][:len(mid)]
        res[variant]['local_published_samples']=[float(rel(original[:,0,q,2*pick[q]],
                        refined[:,0,q,2*pick[q]])) for q in range(2)]
        res[variant]['global_published_samples']=rel(baseline['overview'][:n,1,:,gate],
                samples[variant]['overview'][:n,1,:,gate],axis=0).tolist()
    res['spatial_samples']=dict(overview_midpoints=n,local_midpoints=len(mid))
    return res


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    rows={}
    for shape in SHAPES:
        rows[shape]=port_check(args.base,shape)
        if not args.ports_only:
            rows[shape]['sampling']=maps(args.base,shape)
    write_json(args.out/'controls.json',dict(shapes=rows,ratios='relative L2, not percentages',
        sampling_matrix_axes='event (element63,beam180) by quantity (total,S)',
        source_sha256=digest(__file__),scope='sampled point checks, not an entire-volume accuracy bound'))
    seal(args.out)
    for shape,row in rows.items():
        print(shape,row['receive_port63_unweighted_spectrum'],row['receive_port63_signed_RF'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--ports-only',action='store_true')
    run(p.parse_args())
