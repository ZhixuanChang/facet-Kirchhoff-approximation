"""Broadband evaluation of the homogeneous, isolated-convex muss surface S.

This campaign adapter handles finite two-dimensional port quadrature, a
frequency-independent lag deposition, and optional port-coordinate interpolation.
Native and direct-frequency checks are needed before assigning qualification.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.fft import rfft, irfft
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre

from geometry import target_mesh, surface_rule

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s_bvh_campaign.core import json_write, manifest, sha256


FS, T0, NFFT = 20e6, .00124, 4096
ELEMENT_X = (np.arange(128)-63.5)*.0003


def spectrum(nfft, cutoff):
    f = np.fft.rfftfreq(nfft, 1/FS)
    sigma = 1.2e6/(2*np.sqrt(2*np.log(2)))
    center = 6/(2*np.pi*sigma)
    envelope = np.exp(-.5*((f-2e6)/sigma)**2) + np.exp(-.5*((f+2e6)/sigma)**2)
    bins = np.flatnonzero((envelope>=cutoff*envelope.max()) & (f>0) & (f<FS/2))
    pulse = FS/(2*sigma*np.sqrt(2*np.pi))*envelope*np.exp(-2j*np.pi*f*(center-T0))
    return bins, f[bins], pulse[bins], center, float(np.sum(envelope[np.setdiff1d(np.arange(len(f)),bins)]**2)/np.sum(envelope**2))


def aperture(x, order):
    u, wu = roots_legendre(order[0])
    v, wv = roots_legendre(order[1])
    xy = np.stack(np.meshgrid(.000125*u,.005*v,indexing="ij"),axis=-1).reshape(-1,2)
    points = np.zeros((len(x),len(xy),3))
    points[:,:,:2] = xy
    points[:,:,0] += x[:,None]
    return points, (wu[:,None]*wv[None,:]).ravel()/4


def facet_rule(shape, level, order):
    vertices, faces = target_mesh(shape, level)
    triangles = vertices[faces]
    # Match the installed V2 canonical orientation and Duffy rule.
    raw_normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    canon = np.lexsort((triangles[:,:,2],triangles[:,:,1],triangles[:,:,0]),axis=1)
    tri = np.take_along_axis(triangles,canon[:,:,None],axis=1)
    cross = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    flipped = np.sum(cross*raw_normals,axis=1)<0
    tri[flipped] = tri[flipped][:,[0,2,1]]
    area2 = np.linalg.norm(raw_normals,axis=1)
    q,w = roots_legendre(order)
    u,v = np.meshgrid((q+1)/2,(q+1)/2,indexing="ij")
    wu,wv = np.meshgrid(w/2,w/2,indexing="ij")
    b = np.stack((1-u-(1-u)*v,u,(1-u)*v),axis=-1).reshape(-1,3)
    return (np.einsum("bv,tvc->tbc",b,tri).reshape(-1,3),
            np.repeat(raw_normals/area2[:,None],order**2,axis=0),
            (area2[:,None]*(wu*wv*(1-u)).ravel()).ravel())


def grouped_rule(rule, fsh):
    xyz,normals,areas = rule
    # Exact rejection for an entire back-facing node across the outer rectangle.
    numerator = (xyz*normals).sum(axis=1)
    keep = numerator < .019175*np.abs(normals[:,0])+.005*np.abs(normals[:,1])
    order = np.flatnonzero(keep)
    order = order[np.argsort(xyz[order,2],kind="stable")]
    surface = np.ascontiguousarray(np.c_[xyz[order],normals[order],areas[order]])
    # Break sorted layers in both spatial extent and work per CUDA block.
    slab = np.floor(surface[:,2]/.00065).astype(np.int64)
    splits = np.r_[0,np.flatnonzero(np.diff(slab))+1,len(slab)]
    starts = np.array([i for lo,hi in zip(splits[:-1],splits[1:])
                       for i in range(lo,hi,1024)] + [len(slab)],dtype=np.int32)
    bases = np.floor((surface[starts[:-1],2]*2/1500-T0)*fsh).astype(np.int32)-5
    return surface,starts,bases


def histogram(dll, rule, ports, weights, oversample, nfft, source_only=False):
    fsh = FS*oversample
    surface,starts,bases = grouped_rule(rule,fsh)
    n = len(ports)
    # The full pulse is periodic on the requested FFT interval. Integrate the
    # finite geometrical response into the same absolute time interval.
    lib = ct.CDLL(str(dll.resolve()))
    dtype=np.float64 if hasattr(lib,"scalar_bytes") and lib.scalar_bytes()==8 else np.float32
    hist = np.empty((1 if source_only else n,n,2,nfft*oversample),dtype=dtype)
    peak = ct.c_size_t()
    native = lib.integrate
    native.argtypes = ([ct.c_void_p]*5 + [ct.c_int]*4 + [ct.c_double]*2 +
                       [ct.c_void_p,ct.POINTER(ct.c_size_t),ct.c_int])
    native.restype = ct.c_int
    status = native(surface.ctypes.data, ports.ctypes.data, weights.ctypes.data,
                    starts.ctypes.data, bases.ctypes.data, len(bases), n, len(weights),
                    nfft*oversample, fsh,T0,hist.ctypes.data,ct.byref(peak),int(source_only))
    if status:
        raise RuntimeError(f"CUDA S integration failed with code {status}")
    return hist,len(surface),peak.value


def split_response(shape, order, ports, weights, args, bins, frequencies):
    from split_reference import lit_nodes
    n, na = ports.shape[:2]
    out=np.zeros((n,n,len(bins)),dtype=np.complex128)
    restore=np.exp(2j*np.pi*frequencies*T0)
    support=[args.nfft*args.oversample,0]
    xyzshape=0
    total=0
    peak=0
    for i in range(n):
        row=np.zeros((n,2,args.nfft*args.oversample),dtype=np.float64)
        # y reflection is an exact symmetry of each target and all rectangles.
        # Both +/- Gauss points for this incident leg have identical integrals
        # after summing all receiver y nodes.
        for a,source in enumerate(ports[i]):
            if source[1]<0: continue
            rule=lit_nodes(shape,source,order)
            xyzshape+=len(rule[0])
            all_ports=np.concatenate((np.tile(source,(1,na,1)),ports))
            h,used,gpu=histogram(args.dll,rule,all_ports,weights,args.oversample,args.nfft,True)
            row+=h[0,1:]*(weights[a]*(2 if source[1]>0 else 1))
            peak=max(peak,gpu)
            total+=used
        used=np.flatnonzero(np.any(row!=0,axis=(0,1)))
        support=[min(support[0],used[0]),max(support[1],used[-1])]
        h0=rfft(row[:,0],axis=-1)[:,bins].conj()
        h1=rfft(row[:,1],axis=-1)[:,bins].conj()
        out[i]=(h0+2j*np.pi*frequencies/1500*h1)*restore
        if n==128 and (i+1)%16==0:
            print(shape,"direct transmit elements",i+1,flush=True)
    return (out+out.transpose(1,0,2)).astype(np.complex64),total,peak,xyzshape,np.array(support)


def prism_rule(level, order):
    """Flat side strips and plane polygon sector fans on the exact target mesh.

    axial/radial GL order resolves the long sloping generator and cap radius.
    Short polygon edges have separate GL order set by the actual maximum phase.
    """
    from geometry import case
    v,faces=target_mesh("cylinder",level)
    count=(len(v)-2)//2
    centers=v[-2:]
    q,w=roots_legendre(order)
    q,w=(q+1)/2,w/2
    edge=max(4,int(np.ceil(1.1*2*np.pi*5.2e6/1500*np.linalg.norm(v[1]-v[0]))))
    e,we=roots_legendre(edge)
    e,we=(e+1)/2,we/2
    all_pts=[];all_n=[];all_w=[]
    for j in range(count):
        k=(j+1)%count
        p=v[j]+e[:,None]*(v[k]-v[j])
        dz=v[j+count]-v[j]
        xyz=p[:,None]+q[None,:,None]*dz
        cross=np.cross(v[k]-v[j],dz)
        cross*=np.sign(np.dot(cross,p[0]-centers[0]))
        size=np.linalg.norm(cross)
        all_pts.append(xyz.reshape(-1,3))
        all_n.append(np.broadcast_to(cross/size,(xyz.size//3,3)))
        all_w.append((we[:,None]*w*size).ravel())
        for ring,c in [(0,centers[0]),(count,centers[1])]:
            chord=v[j+ring]+e[:,None]*(v[k+ring]-v[j+ring])
            xyz=c+q[None,:,None]*(chord[:,None]-c)
            normal=np.cross(v[j+ring]-c,v[k+ring]-c)
            size=np.linalg.norm(normal)
            normal*=np.sign(np.dot(normal,c-centers.mean(axis=0)))/size
            all_pts.append(xyz.reshape(-1,3))
            all_n.append(np.broadcast_to(normal,(xyz.size//3,3)))
            all_w.append((we[:,None]*w*q*size).ravel())
    return np.concatenate(all_pts),np.concatenate(all_n),np.concatenate(all_w)


def evaluate_hist(hist, bins, frequencies, oversample):
    h = np.empty((*hist.shape[:2],len(bins)),dtype=np.complex64)
    restore = np.exp(2j*np.pi*frequencies*T0)
    for i in range(len(hist)):
        h0 = rfft(hist[i,i:,0].astype(np.float64),axis=-1)[:,bins].conj()
        h1 = rfft(hist[i,i:,1].astype(np.float64),axis=-1)[:,bins].conj()
        h[i,i:] = (h0+2j*np.pi*frequencies/1500*h1)*restore
        h[i:,i] = h[i,i:]
    return h


def expand(base, coordinates, f, folder):
    interp = BarycentricInterpolator(coordinates,np.eye(len(coordinates)),axis=0)(ELEMENT_X)
    distances = np.sqrt(1+coordinates**2)-1
    distances_dense = np.sqrt(1+ELEMENT_X**2)-1
    dense = np.lib.format.open_memmap(folder/"H.npy",mode="w+",dtype=np.complex64,
                                      shape=(128,128,len(f)))
    for start in range(0,len(f),16):
        stop=min(start+16,len(f))
        k=2*np.pi*f[start:stop,None]/1500
        remove=np.exp(-1j*k*distances)
        add=np.exp(1j*k*distances_dense)
        part=base[:,:,start:stop].transpose(2,0,1)*remove[:,:,None]*remove[:,None,:]
        result=(interp @ part @ interp.T)*add[:,:,None]*add[:,None,:]
        dense[:,:,start:stop]=result.transpose(1,2,0)
    dense.flush()
    return dense


def save_rf(h, bins, pulse, folder, nfft):
    out = np.lib.format.open_memmap(folder/"rf.npy",mode="w+",dtype=np.float32,
                                    shape=(nfft,h.shape[1],h.shape[0]))
    for i in range(h.shape[0]):
        digital=np.zeros((h.shape[1],nfft//2+1),dtype=np.complex128)
        digital[:,bins]=h[i].conj()*pulse
        out[:,:,i]=irfft(digital,n=nfft,axis=-1).T
    out.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--dll",type=Path,default=Path("tmp/meter-scale-broadband-02/broadband.dll"))
    parser.add_argument("--shapes",nargs="+",default=["sphere","cylinder","ovoid"])
    parser.add_argument("--rule",choices=["facet","original","split","prism"],required=True)
    parser.add_argument("--level",type=int,default=1)
    parser.add_argument("--order",type=int,required=True)
    parser.add_argument("--aperture",type=int,nargs=2,default=[1,3])
    parser.add_argument("--basis",type=int,default=17)
    parser.add_argument("--ports",type=int,nargs="+")
    parser.add_argument("--physical",action="store_true",help="evaluate all 128 actual element positions without interpolation")
    parser.add_argument("--oversample",type=int,default=4)
    parser.add_argument("--nfft",type=int,default=NFFT)
    parser.add_argument("--cutoff",type=float,default=1e-8)
    parser.add_argument("--dense",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    bins,f,pulse,center,tail=spectrum(args.nfft,args.cutoff)
    coordinates=(ELEMENT_X if args.physical else ELEMENT_X[np.asarray(args.ports)] if args.ports else
                 np.sort(ELEMENT_X[-1]*np.cos(np.pi*np.arange(args.basis)/(args.basis-1))))
    ports,weights=aperture(coordinates,args.aperture)
    print("active bins",len(bins),flush=True)
    for shape in args.shapes:
        folder=args.output/shape
        folder.mkdir()
        started=time.perf_counter()
        if args.rule=="split":
            geometry_time=0.
            base,nodes,peak,total,occupied=split_response(shape,args.order,ports,weights,args,bins,f)
        else:
            if args.rule=="prism" and shape!="cylinder": raise ValueError("prism rule requires cylinder")
            rule=(facet_rule(shape,args.level,args.order) if args.rule=="facet" else
                  prism_rule(args.level,args.order) if args.rule=="prism" else surface_rule(shape,args.order))
            geometry_time=time.perf_counter()-started
            total=len(rule[0])
            hist,nodes,peak=histogram(args.dll,rule,ports,weights,args.oversample,args.nfft)
            del rule
            base=evaluate_hist(hist,bins,f,args.oversample)
            occupied=np.flatnonzero(np.any(hist!=0,axis=(0,1,2)))
            del hist
        kernel_finished=time.perf_counter()
        np.save(folder/"basis-H.npy",base)
        np.save(folder/"basis_x_m.npy",coordinates)
        np.save(folder/"frequencies_hz.npy",f)
        if args.dense:
            if args.ports:
                raise ValueError("dense interpolation requires the full array extent on Chebyshev nodes")
            if args.physical:
                dense=base
                np.save(folder/"H.npy",dense)
            else:
                dense=expand(base,coordinates,f,folder)
            save_rf(dense,bins,pulse,folder,args.nfft)
        info=dict(shape=shape, surface_rule=args.rule,level=args.level if args.rule in ("facet","prism") else None,
                  order=args.order,nodes_total=total,nodes_possibly_illuminated=nodes,
                  aperture_order=args.aperture,source="equal-area-averaged 0.25 mm x 10 mm rectangular ports, unit active FMC drive",
                  H_axes=["TX","RX","frequency"],RF_axes=["time","RX","TX"],
                  H_phase="absolute acoustic exp(+ikR); no pulse or receive response",
                  t0_s=T0,fs_hz=FS,nfft=args.nfft,pulse_center_s=center,cutoff=args.cutoff,
                  excluded_spectral_energy_fraction_including_DC_and_Nyquist=tail,
                  dc_included=False,nyquist_included=False,retained_bins=[int(bins[0]),int(bins[-1])],
                  spectral_threshold_relative_to_peak=True,clock_oversample=args.oversample,
                  lag_stencil="six-point centered Lagrange on oversampled clock; unwrapped physical delay",
                  nonzero_lag_range_s=(T0+occupied[[0,-1]]/(FS*args.oversample)).tolist(),
                  basis_x_m=coordinates.tolist(),dense=args.dense,physical_ports_direct=args.physical,geometry_seconds=geometry_time,
                  kernel_and_preprocessing_seconds=kernel_finished-started-geometry_time,
                  seconds_through_arrays=time.perf_counter()-started,
                  adapter_allocated_device_bytes=peak,dll_sha256=sha256(args.dll),host=platform.node(),
                  sources={p.name:sha256(p) for p in [Path(__file__),Path(__file__).with_name("geometry.py"),
                           Path(__file__).with_name("historical_geometry.py"),Path(__file__).with_name("split_reference.py"),Path(__file__).with_name("native_broadband.cu")]},
                  qualification="candidate, use independent and convergence comparisons", finite_basis=bool(np.isfinite(base).all()))
        if not info["finite_basis"]:
            raise ArithmeticError("nonfinite response")
        json_write(folder/"metadata.json",info)
        manifest(folder)
        print(shape, info["seconds_through_arrays"], nodes, flush=True)
    manifest(args.output)

if __name__=="__main__":
    main()
