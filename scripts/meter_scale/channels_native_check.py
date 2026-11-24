"""Reconcile the full-band adapter against the installed CUDA muss operator."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.fft import irfft

from channels import spectrum, json_write, manifest, sha256


def main(native, adapter, output):
    output.mkdir(parents=True,exist_ok=False)
    bins,f,pulse,_,_=spectrum(4096,1e-8)
    rows={}
    for shape in ("sphere","cylinder","ovoid"):
        gold=np.load(native/(shape+"-H.npy")).astype(np.complex128)
        test=np.load(adapter/shape/"basis-H.npy").astype(np.complex128)
        meta=json.loads((native/(shape+".json")).read_text())
        if not np.array_equal(np.array(meta["frequencies_hz"]),f):
            raise ValueError("frequency mismatch")
        def rf(h):
            frame=np.zeros((*h.shape[:2],2049),dtype=np.complex128)
            frame[:,:,bins]=h.conj()*pulse
            return irfft(frame,n=4096,axis=-1)
        metrics={}
        for domain,a,b in [("unweighted_spectrum",test,gold),("signed_rf",rf(test),rf(gold))]:
            err=np.linalg.norm(a-b,axis=-1)
            norm=np.linalg.norm(b,axis=-1)
            metrics[domain]=dict(overall_relative_l2=float(np.linalg.norm(err)/np.linalg.norm(norm)),
                    maximum_relative_l2=float((err/norm).max()),nonzero_reference=int(np.count_nonzero(norm)))
        rows[shape]=dict(metrics=metrics,ports=meta["ports"],order=meta["order"],level=meta["level"],
                        aperture=meta["aperture"],bins=len(bins),native_seconds=meta["response_seconds"])
    json_write(output/"report.json",dict(rows=rows,program_sha256=sha256(__file__),
               native_manifest_sha256=sha256(native/"manifest.json"),adapter_manifest_sha256=sha256(adapter/"manifest.json")))
    manifest(output)
    print(json.dumps(rows))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native","adapter","out"): p.add_argument(name,type=Path)
    a=p.parse_args()
    main(a.native,a.adapter,a.out)
