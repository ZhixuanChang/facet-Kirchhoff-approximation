"""Common phase, acceptance and immutable-archive operations."""
from pathlib import Path
import hashlib
import json
import numpy as np


def metrics(actual, reference, overall=.01, channel=.02):
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != reference.shape or actual.ndim != 2:
        raise ValueError('Expected matching channel-by-sample arrays')
    if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
        raise ValueError('Expected finite arrays')
    delta = actual-reference
    denominator = np.linalg.norm(reference, axis=1)
    errors = np.linalg.norm(delta, axis=1)
    ratios = [float(e/d) if d else (0. if e==0 else None)
              for e, d in zip(errors, denominator)]
    total = np.linalg.norm(reference)
    relative = float(np.linalg.norm(delta)/total) if total else (0. if not np.any(delta) else None)
    zero_mismatch = any(r is None for r in ratios)
    maximum = max((r for r in ratios if r is not None), default=0.)
    return dict(relative_l2=relative, channel_relative_l2=ratios,
                max_channel_relative_l2=None if zero_mismatch else maximum,
                maximum_absolute_error=float(np.max(abs(delta), initial=0.)),
                zero_reference_mismatch=zero_mismatch,
                passed=relative is not None and relative<=overall and
                not zero_mismatch and maximum<=channel)


def signed_rf(h, contract):
    bins = np.asarray(contract['active_bins'], dtype=int)
    pulse = np.asarray(contract['pulse_spectrum_real'])+1j*np.asarray(contract['pulse_spectrum_imag'])
    h = np.asarray(h)
    if h.ndim!=2 or h.shape[1]!=len(bins) or not np.isfinite(h).all():
        raise ValueError('Response must cover all retained frequencies')
    spectrum = np.zeros((len(h), len(pulse)), dtype=complex)
    spectrum[:, bins] = h.conj()*pulse[bins]
    return np.fft.irfft(spectrum, n=contract['fft_size'], axis=-1)[:, :len(contract['time_s'])]


def reciprocal_farfield(directed, incidence, observers):
    forward = np.asarray(directed(incidence, observers))
    reverse = np.concatenate([directed(-r, -incidence[None, :]) for r in observers], axis=0)
    return (forward+reverse)/2


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def manifest(directory):
    directory = Path(directory)
    rows = {p.relative_to(directory).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p))
            for p in sorted(directory.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    json_write(directory/'manifest.json', rows)
    assert len(rows)==len([p for p in directory.rglob('*') if p.is_file() and p.name!='manifest.json'])
    for name, row in rows.items():
        assert sha256(directory/name)==row['sha256'], name
    return len(rows)
