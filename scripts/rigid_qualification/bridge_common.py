"""Identity, axes, and signal output shared by the three independent lanes."""
from pathlib import Path
import hashlib
import os
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("BRIDGE_SOURCE", HERE.parents[1])).resolve()
sys.path[:0] = [str(SOURCE), str(SOURCE/"src")]
PILOT = Path(os.environ["BRIDGE_PILOT_ASSETS"]).resolve()
DATA = Path(os.environ.get("BRIDGE_DATA", HERE/"data")).resolve()
from tools.facet_v2_validation.contracts import make_cases, qualification_case
from tools.facet_v2_validation.rf import make_pulse, synthesize


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def case_pulse(case_key):
    if case_key == "cyl":
        case = qualification_case()
    elif case_key in ("p2","p5"):
        case = next(c for c in make_cases() if c.case_id == f"B-polyhedron-ka{case_key[1:]}")
    else:
        raise ValueError("Unknown case identity")
    pulse = make_pulse(case)
    freq = pulse["frequencies"][pulse["active_bins"]]
    np.testing.assert_array_equal(freq, np.arange(1,150)*(6e6/512))
    np.testing.assert_array_equal(case.source_weights, np.full(32,1/32))
    return case,pulse,freq


def emit(path, case_key, **parts):
    """Atomically store raw directed channels, coherent H, and physically timed RF."""
    path = Path(path)
    if not path.is_absolute():
        path = DATA/path
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    case,pulse,freq = case_pulse(case_key)
    result = dict(case=np.array(case_key), tx=np.arange(32), rx=np.arange(32),
                  frequencies=freq, time=pulse["time"], source_weights=case.source_weights,
                  pulse=pulse["samples"], bins=pulse["active_bins"], fft_size=pulse["transform_size"])
    if "S" not in parts:
        raise ValueError("Missing reciprocal surface matrix")
    if "E" in parts:
        total = np.asarray(parts["S"],complex) + np.asarray(parts["E"],complex)
        if "T" in parts:
            np.testing.assert_allclose(parts["T"],total,rtol=1e-10,atol=1e-12)
        parts["T"] = total
    for label, raw in parts.items():
        value = np.asarray(raw)
        if value.shape != (32,32,149) or not np.iscomplexobj(value) or not np.isfinite(value).all():
            raise ValueError("Invalid directed matrix "+label)
        h = np.einsum("t,trf->rf",case.source_weights,value,dtype=np.complex128)
        result["K_"+label] = value
        result["H_"+label] = h
        result["D_"+label] = synthesize(h,pulse,pulse["time"])
    pending = path.with_name(path.name+"."+uuid.uuid4().hex+".part")
    try:
        with pending.open("xb") as f:
            np.savez_compressed(f, **result)
        pending.rename(path)
    finally:
        pending.unlink(missing_ok=True)
    return path
