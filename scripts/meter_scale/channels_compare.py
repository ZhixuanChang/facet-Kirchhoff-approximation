"""Check every complex spectral and signed RF channel, including weak beams."""
import argparse
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="3"

import numpy as np
from scipy.interpolate import BarycentricInterpolator

from channels import ELEMENT_X, FS, T0, json_write, manifest, sha256, spectrum


class ChannelBlocks:
    def __init__(self, folder):
        self.folder=folder
        self.metadata=json.loads((folder/"metadata.json").read_text())
        self.f=np.load(folder/"frequencies_hz.npy")
        if (folder/"H.npy").exists():
            # The disk tensor is frequency-last. One sequential read avoids
            # repeatedly faulting every file page for narrow frequency blocks.
            self.dense=np.ascontiguousarray(np.load(folder/"H.npy").transpose(2,0,1))
        else:
            self.dense=None
            self.base=np.load(folder/"basis-H.npy",mmap_mode="r")
            x=np.load(folder/"basis_x_m.npy")
            self.trans=BarycentricInterpolator(x,np.eye(len(x)),axis=0)(ELEMENT_X)
            self.offset=np.sqrt(1.+x*x)-1
            self.offset_dense=np.sqrt(1.+ELEMENT_X*ELEMENT_X)-1

    def block(self,start,stop):
        if self.dense is not None:
            return np.asarray(self.dense[start:stop],dtype=np.complex128,order="C")
        k=2*np.pi*self.f[start:stop,None]/1500
        remove=np.exp(-1j*k*self.offset)
        restore=np.exp(1j*k*self.offset_dense)
        base=self.base[:,:,start:stop].transpose(2,0,1)*remove[:,:,None]*remove[:,None,:]
        return (self.trans@base@self.trans.T)*restore[:,:,None]*restore[:,None,:]


def compare(left,right,out):
    a,b=ChannelBlocks(left),ChannelBlocks(right)
    if not np.array_equal(a.f,b.f): raise ValueError("Expected identical retained bins")
    if a.metadata["shape"]!=b.metadata["shape"]: raise ValueError("Target mismatch")
    theta=np.deg2rad(np.linspace(-45,45,361))[:,None]
    dist=np.hypot(np.sin(theta)-ELEMENT_X,np.cos(theta))
    delays=(dist.max(axis=1,keepdims=True)-dist)/1500
    bins,f,pulse,_,_=spectrum(a.metadata["nfft"],a.metadata["cutoff"])
    if not np.array_equal(f,a.f): raise ValueError("Pulse mismatch")
    metrics={}
    arrays={f"{name}_{domain}":np.zeros((2,rows,128)) for name,rows in [("FMC",128),("focused",361)]
            for domain in ("spectrum","RF")}
    for start in range(0,len(f),16):
        stop=min(start+16,len(f))
        ref=b.block(start,stop)
        delta=a.block(start,stop)-ref
        weight=np.exp(2j*np.pi*f[start:stop,None,None]*delays[None,:,:])/128
        for name,ac,ar in [("FMC",delta,ref),("focused",weight@delta,weight@ref)]:
            for ix,part in enumerate((ac,ar)):
                energy=abs(part)**2
                arrays[name+"_spectrum"][ix]+=energy.sum(axis=0)
                # Parseval for the real irFFT with conjugate H and the same pulse,
                # positive interior bins only: signed sample squared error exactly.
                arrays[name+"_RF"][ix]+=(energy*abs(pulse[start:stop,None,None])**2).sum(axis=0)*2/a.metadata["nfft"]
    for name,values in arrays.items():
        error,norm=np.sqrt(values)
        ratios=np.divide(error,norm,out=np.zeros_like(error),where=norm!=0)
        worst=np.unravel_index(ratios.argmax(),ratios.shape)
        overall=float(np.sqrt(values[0].sum()/values[1].sum()))
        maximum=float(ratios.max())
        zero=norm==0
        metrics[name]=dict(overall_l2=overall,max_channel_l2=maximum,
             max_error_index=[int(x) for x in worst],nonzero=int(np.count_nonzero(norm)),zero=int(zero.sum()),
             max_absolute_zero_reference_error=float(error[zero].max(initial=0.)),
             pass_1pct_2pct=bool(overall<=.01 and maximum<=.02 and np.all(error[zero]==0)),
             pass_both_0p1pct=bool(overall<.001 and maximum<.001 and np.all(error[zero]==0)))
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"squared_norms.npz",**arrays)
    json_write(out/"comparison.json",dict(candidate=str(left),reference=str(right),
               candidate_manifest_sha256=sha256(left/"manifest.json"),reference_manifest_sha256=sha256(right/"manifest.json"),
               axes="rows are TX or beam, columns RX; no channel exclusions",
               signed_rf_metric="Parseval-equivalent norm on the signed 4096 sample window; extension by zero preserves norm",
               metrics=metrics,program_sha256=sha256(__file__)))
    manifest(out)
    print(json.dumps(metrics),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path);p.add_argument("reference",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    compare(a.candidate,a.reference,a.out)
