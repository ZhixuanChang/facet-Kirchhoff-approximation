"""One physical observation contract shared by solvers and references (SI)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = 'matched-sphere-rf-v1'


def settings_digest(settings):
    payload = json.dumps(settings, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def contract_digest(contract):
    return settings_digest({k: v for k, v in contract.items() if k != 'case_sha256'})


def _ports(centers, width, height, order):
    x, wx = np.polynomial.legendre.leggauss(order[0])
    y, wy = np.polynomial.legendre.leggauss(order[1])
    offsets = np.array([[a*width/2, b*height/2, 0.] for a in x for b in y])
    weights = np.array([a*b/4 for a in wx for b in wy])
    return np.asarray(centers)[:, None, :]+offsets[None, :, :], weights


def build_contract(case=None, aperture_order=(2, 4)):
    case = dict(case or {})
    allowed = {'ka', 'c0_m_s', 'rho0_kg_m3', 'center_m'}
    if set(case)-allowed:
        raise ValueError(f'Unknown physical case options: {set(case)-allowed}')
    ka, c0, rho0 = (float(case.get(k, v)) for k, v in
                    [('ka', 5), ('c0_m_s', 1500), ('rho0_kg_m3', 1000)])
    if not all(np.isfinite(v) and v > 0 for v in (ka, c0, rho0)):
        raise ValueError('Positive finite physical parameters required')
    center = np.asarray(case.get('center_m', [0., 0., .012]), float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('Sphere center must have three finite coordinates')
    if len(aperture_order) != 2 or any(type(n) is not int or n < 1 for n in aperture_order):
        raise ValueError('Aperture order needs two positive integers')
    fc, fs, samples, fft_size = 750000., 6000000., 256, 512
    radius = ka*c0/(2*np.pi*fc)
    if center[2] <= radius:
        raise ValueError('Sphere must be separated from the array plane')
    centers = np.zeros((32, 3))
    centers[:, 0] = (np.arange(32)-15.5)*.0006
    nodes, weights = _ports(centers, .0004, .0008, aperture_order)
    time = np.arange(samples)/fs
    sigma_f = fc*.6/(2*np.sqrt(2*np.log(2)))
    sigma_t = 1/(2*np.pi*sigma_f)
    far_port = np.sqrt((abs(center[0])+.0095)**2 + (abs(center[1])+.0004)**2+center[2]**2)
    if time[-1] < 12*sigma_t+2*(far_port+radius)/c0:
        raise ValueError('Record does not contain the geometric echo')
    offset = time-6*sigma_t
    envelope = np.where(abs(offset) <= 6*sigma_t, np.exp(-.5*(offset/sigma_t)**2), 0.)
    pulse = envelope*(np.cos(2*np.pi*fc*offset)-np.exp(-.5*(2*np.pi*fc*sigma_t)**2))
    pulse /= np.max(abs(pulse))
    spectrum = np.fft.rfft(pulse, n=fft_size)
    frequencies = np.fft.rfftfreq(fft_size, 1/fs)
    bins = np.flatnonzero(abs(spectrum) >= np.max(abs(spectrum))*1e-6)
    bins = bins[(bins > 0) & (bins < len(frequencies)-1)]
    result = dict(schema_version=SCHEMA,
        geometry=dict(kind='sphere', boundary='rigid', ka=ka, radius_m=radius, center_m=center.tolist()),
        medium=dict(c0_m_s=c0, rho0_kg_m3=rho0),
        array=dict(elements=32, pitch_m=.0006, width_m=.0004, height_m=.0008,
                   centers_m=centers.tolist(), aperture_order=list(aperture_order)),
        tx_nodes_m=nodes.tolist(), rx_nodes_m=nodes.tolist(), aperture_weights=weights.tolist(),
        source_weights=np.full(32, 1/32).tolist(), frequencies_hz=frequencies[bins].tolist(),
        active_bins=bins.tolist(), time_s=time.tolist(), sampling_hz=fs,
        center_frequency_hz=fc, fft_size=fft_size, pulse_time=pulse.tolist(),
        pulse_spectrum_real=spectrum.real.tolist(), pulse_spectrum_imag=spectrum.imag.tolist(),
        source_normalization='rho0*exp(ikr)/(4*pi*r)', time_convention='exp(-i*omega*t)',
        observation='aperture_average_scattered_pressure')
    result['case_sha256'] = contract_digest(result)
    validate_contract(result)
    return result


def validate_contract(contract):
    if contract.get('schema_version') != SCHEMA:
        raise ValueError('Unknown contract schema')
    if contract.get('case_sha256') != contract_digest(contract):
        raise ValueError('Contract SHA mismatch')
    if contract.get('source_normalization') != 'rho0*exp(ikr)/(4*pi*r)' or \
       contract.get('time_convention') != 'exp(-i*omega*t)' or \
       contract.get('observation') != 'aperture_average_scattered_pressure':
        raise ValueError('Unsupported source, phase, or observation convention')
    n = contract['array']['elements']
    q = int(np.prod(contract['array']['aperture_order']))
    shapes = {'tx_nodes_m': (n,q,3), 'rx_nodes_m': (n,q,3), 'aperture_weights': (q,),
              'source_weights': (n,), 'frequencies_hz': (149,), 'active_bins': (149,),
              'time_s': (256,), 'pulse_time': (256,),
              'pulse_spectrum_real': (257,), 'pulse_spectrum_imag': (257,)}
    for name, shape in shapes.items():
        value = np.asarray(contract[name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'Invalid complete finite array: {name}')
    if n != 32 or contract['fft_size'] != 512 or contract['sampling_hz'] != 6e6:
        raise ValueError('Unsupported acquisition dimensions')
    if not np.isclose(np.sum(contract['aperture_weights']), 1., rtol=0, atol=1e-14):
        raise ValueError('Receive weights must be normalized')
    bins = np.asarray(contract['active_bins'])
    if not np.array_equal(bins, np.arange(1,150)):
        raise ValueError('Retained bins must cover the frozen complete spectrum')
    if not np.array_equal(contract['frequencies_hz'], bins*6e6/512):
        raise ValueError('Frequency/bin mapping mismatch')
    if not np.array_equal(contract['time_s'], np.arange(256)/6e6):
        raise ValueError('Time axis mismatch')
    return contract


def load_contract(path):
    return validate_contract(json.loads(Path(path).read_text(encoding='utf-8')))


def port_nodes(contract):
    return np.asarray(contract['tx_nodes_m'], float), np.asarray(contract['aperture_weights'], float)


def receive_average(node_values, weights):
    values, weights = np.asarray(node_values), np.asarray(weights, float)
    if values.ndim < 2 or values.shape[1] != len(weights) or not np.isfinite(values).all():
        raise ValueError('Receive values must be finite with axes [channel,node,...]')
    if not np.isfinite(weights).all() or not np.isclose(weights.sum(), 1., rtol=0, atol=1e-14):
        raise ValueError('Receive weights must be finite and normalized')
    return np.einsum('rq...,q->r...', values, weights)


def synthesize_scattered(H_sc, contract):
    h = np.asarray(H_sc)
    if h.shape != (32,149) or not np.isfinite(h).all():
        raise ValueError('Expected complete finite H_sc [32,149]')
    spectrum = np.asarray(contract['pulse_spectrum_real'])+1j*np.asarray(contract['pulse_spectrum_imag'])
    bins = np.asarray(contract['active_bins'], int)
    y = np.zeros((32,257), complex)
    y[:, bins] = h.conj()*spectrum[bins]
    return np.fft.irfft(y, n=512, axis=-1)[:, :256]
