"""Check time wrapping and spectral truncation at the nine selected port pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from channels import FS, T0, spectrum
from array_control import digest


def signed(folder, cutoff):
    f = np.load(folder/'frequencies_hz.npy')
    h = np.load(folder/'basis-H.npy')
    meta = json.loads((folder/'metadata.json').read_text())
    nfft = meta['nfft']
    bins, requested, pulse, _, _ = spectrum(nfft, cutoff)
    ix = np.searchsorted(f, requested)
    if not np.array_equal(f[ix], requested):
        raise ValueError('Incompatible frequency grid')
    values = np.zeros((*h.shape[:2], nfft//2+1), complex)
    values[:, :, bins] = h[:, :, ix].conj()*pulse
    return np.fft.irfft(values, n=nfft), h, f, meta


def relative(difference, reference):
    n = np.linalg.norm(difference, axis=-1)
    d = np.linalg.norm(reference, axis=-1)
    return dict(global_fraction=float(np.linalg.norm(n)/np.linalg.norm(d)),
                maximum_channel_fraction=float((n/d).max()))


def main(short, long, output):
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for shape in ['sphere', 'cylinder', 'ovoid']:
        low, _, _, _ = signed(short/shape, 1e-8)
        mid, hs, fs, ms = signed(short/shape, 1e-10)
        fine, hl, fl, ml = signed(long/shape, 1e-10)
        ix = np.searchsorted(fl, fs)
        if not np.array_equal(fl[ix], fs):
            raise ValueError('No common frequencies')
        n = mid.shape[-1]
        results[shape] = dict(cutoff_change=relative(mid-low, mid),
            first_window_change=relative(fine[:, :, :n]-mid, fine[:, :, :n]),
            second_window_tail=relative(fine[:, :, n:], fine[:, :, :n]),
            common_frequencies_H=relative(hl[:, :, ix]-hs, hl[:, :, ix]),
            integration_lags_s=ms['nonzero_lag_range_s'],
            short_manifest=digest(short/shape/'manifest.json'),
            long_manifest=digest(long/shape/'manifest.json'))
    report = dict(shape_results=results, ports=[0, 63, 127], fs_hz=FS, t0_s=T0,
                  samples=[ms['nfft'], ml['nfft']], source_sha256=digest(Path(__file__)))
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    file = output/'report.json'
    (output/'manifest.json').write_text(json.dumps({file.name: dict(bytes=file.stat().st_size,
        sha256=digest(file))}, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('short', 'long', 'output'):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    main(a.short, a.long, a.output)
