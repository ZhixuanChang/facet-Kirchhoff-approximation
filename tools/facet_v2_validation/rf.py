"""A causal sampled excitation and explicit physical-phasor to rFFT conversion."""
import numpy as np


def point_green(distance, frequency, rho):
    distance = np.asarray(distance)
    if np.any(distance <= 0):
        raise ValueError('Green evaluation must be away from its source')
    return rho*np.exp(2j*np.pi*np.asarray(frequency)*distance/1500)/(4*np.pi*distance)


def pulse_parameters(record):
    sigma_f = record.fc*.6/(2*np.sqrt(2*np.log(2)))
    sigma_t = 1/(2*np.pi*sigma_f)
    return dict(fc=record.fc, sigma_t=sigma_t, center=6*sigma_t)


def evaluate_pulse(time, parameters):
    offset = np.asarray(time)-parameters['center']
    envelope = np.exp(-.5*(offset/parameters['sigma_t'])**2)
    envelope = np.where(abs(offset) <= 6*parameters['sigma_t'], envelope, 0.)
    correction = np.exp(-.5*(2*np.pi*parameters['fc']*parameters['sigma_t'])**2)
    return envelope*(np.cos(2*np.pi*parameters['fc']*offset)-correction)


def make_pulse(case):
    record = case.record
    time = record.t0+np.arange(record.nfft)/record.fs
    parameters = pulse_parameters(record)
    center = case.target_transform[:3, 3]
    half_width = ((case.array.elements-1)*case.array.pitch+case.array.width)/2
    far_port = np.sqrt((abs(center[0])+half_width)**2
                       +(abs(center[1])+case.array.height/2)**2+center[2]**2)
    if case.shape == 'sphere':
        target_bound = case.radius
    elif case.shape == 'cylinder':
        target_bound = np.sqrt(5)*case.radius
    elif case.shape == 'egg':
        target_bound = 2*case.radius
    else:
        from .geometry import target_mesh
        vertices, _ = target_mesh(case, 0)
        target_bound = np.max(np.linalg.norm(vertices-center, axis=1))
    required_end = 12*parameters['sigma_t']+2*(far_port+target_bound)/case.c0
    if time[-1] < required_end:
        raise ValueError('RF record is too short to include the complete geometric echo')
    samples = evaluate_pulse(time, parameters)
    scale = np.max(abs(samples))
    samples /= scale
    parameters['amplitude_scale'] = float(scale)
    transform_size = 2*record.nfft
    spectrum = np.fft.rfft(samples, n=transform_size)
    frequencies = np.fft.rfftfreq(transform_size, 1/record.fs)
    active = np.flatnonzero(abs(spectrum) >= np.max(abs(spectrum))*1e-6)
    active = active[(active > 0)&(active < len(frequencies)-1)]
    return dict(time=time, samples=samples, frequencies=frequencies, spectrum=spectrum,
                active_bins=active, fs=record.fs, transform_size=transform_size, parameters=parameters)


def synthesize(response, pulse, time):
    response = np.asarray(response)
    full = np.zeros(response.shape[:-1]+(len(pulse['frequencies']),), dtype=np.complex128)
    if response.shape[-1] == full.shape[-1]:
        full[:] = np.conj(response)*pulse['spectrum']
    elif response.shape[-1] == len(pulse['active_bins']):
        bins = pulse['active_bins']
        full[..., bins] = np.conj(response)*pulse['spectrum'][bins]
    else:
        raise ValueError('Response frequency coverage does not match the frozen pulse')
    return np.fft.irfft(full, n=pulse['transform_size'], axis=-1)[..., :len(time)]


def rf_metrics(candidate, reference):
    candidate, reference = np.asarray(candidate, float), np.asarray(reference, float)
    if candidate.shape != reference.shape or candidate.ndim != 2:
        raise ValueError('RF arrays must have matching channel/time dimensions')
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all():
        raise ValueError('RF metrics require finite actual samples')
    error = candidate-reference
    energy = np.linalg.norm(reference, axis=1)
    absolute = np.linalg.norm(error, axis=1)
    relative = [float(a/b) if b else None for a, b in zip(absolute, energy)]
    finite_relative = [value for value in relative if value is not None]
    total = np.linalg.norm(reference)
    return dict(global_relative_l2=float(np.linalg.norm(error)/total) if total else None,
                per_channel_relative_l2=relative,
                per_channel_absolute_rms=np.sqrt(np.mean(error**2, axis=1)).tolist(),
                reference_channel_energy=(energy**2).tolist(),
                relative_quantiles=dict(zip(('q50', 'q90', 'q100'),
                    np.quantile(finite_relative, [.5, .9, 1.]).tolist())) if finite_relative else None)
