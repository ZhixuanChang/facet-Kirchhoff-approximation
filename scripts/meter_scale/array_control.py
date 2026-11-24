"""Independent finite-aperture point-target controls for the registered array."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import socket
import time

import numpy as np
from numpy.polynomial.legendre import leggauss

from geometry import case, surface_rule, target_mesh


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def area_nodes(qx, qy):
    x, wx = leggauss(qx)
    y, wy = leggauss(qy)
    offsets = np.stack(np.meshgrid(x*.000125, y*.005, indexing="ij"), axis=-1).reshape(-1, 2)
    return offsets, np.outer(wx, wy).ravel()/4


def response(angles, steering, frequencies, order):
    """Exact spherical paths; remove only the common travel time to the commanded focus."""
    centers = (np.arange(128)-63.5)*.0003
    offsets, weights = area_nodes(*order)
    px = (centers[:, None]+offsets[:, 0]).ravel()
    py = np.tile(offsets[:, 1], len(centers))
    weights = np.tile(weights/128, len(centers))
    direction = np.deg2rad(steering)
    focus_distance = np.hypot(np.sin(direction)-centers, np.cos(direction))
    origin = np.repeat(focus_distance, len(offsets))
    result = np.empty((len(angles), len(frequencies)), complex)
    # Frequencies are uniformly spaced; exponentiate each delay only twice.
    w0 = 2j*np.pi*frequencies[0]/1500
    dw = 2j*np.pi*(frequencies[1]-frequencies[0])/1500
    for start in range(0,len(angles),12):
        radians = np.deg2rad(angles[start:start+12])[:,None]
        distances = np.sqrt((np.sin(radians)-px)**2+py**2+np.cos(radians)**2)
        residual = distances-origin
        v = weights / distances * np.exp(w0*residual)
        step = np.exp(dw*residual)
        for fi in range(len(frequencies)):
            result[start:start+len(v),fi] = v.sum(axis=1)
            v *= step
    return result


def half_width(angles, magnitude):
    peak = magnitude.argmax()
    threshold = magnitude[peak]/2
    lo = np.flatnonzero(magnitude[:peak]<threshold)[-1]
    hi = peak+np.flatnonzero(magnitude[peak:]<threshold)[0]
    left = np.interp(threshold,magnitude[lo:lo+2],angles[lo:lo+2])
    right = np.interp(threshold,magnitude[hi-1:hi+1][::-1],angles[hi-1:hi+1][::-1])
    return float(right-left)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    contract = dict(elements=128,pitch_m=.0003,width_m=.00025,height_m=.010,
                    sound_speed_m_s=1500,density_kg_m3=1000,center_frequency_hz=2e6,
                    sampling_hz=20e6,gaussian_amplitude_fwhm_fraction=.6,
                    focal_radius_m=1.,steering_degrees=np.linspace(-45,45,361).tolist(),
                    center_x_m=((np.arange(128)-63.5)*.0003).tolist(),
                    scan_range_m=[.4,1.5],target_centers_m=[0,0,1])
    (out/'contract.json').write_text(json.dumps(contract,indent=2))
    geo = {}
    for name in ('sphere','cylinder','ovoid'):
        xyz,norm,area = surface_rule(name,48)
        local = xyz-[0,0,1]
        volume = np.sum((local*norm).sum(axis=1)*area)/3
        centroid = np.sum(local**2*norm*area[:,None],axis=0)/(2*volume)
        expected = 4*np.pi*.020**3/3
        assert abs(volume/expected-1)<1e-9 and max(abs(centroid))<1e-9
        mesh = []
        for level in (2,3,4):
            vertices,faces = target_mesh(name,level)
            facets = vertices[faces]-[0,0,1]
            cross = np.cross(facets[:,1]-facets[:,0],facets[:,2]-facets[:,0])
            assert np.min((cross*facets[:,0]).sum(axis=1))>0
            edges = np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
            assert np.all(np.unique(edges,axis=0,return_counts=True)[1]==2)
            mesh.append(dict(level=level,faces=len(faces),
                             volume_rel_error=float(abs((cross*facets[:,0]).sum()/(6*expected)-1))))
            np.savez_compressed(out/f'{name}-mesh-{level}.npz',vertices=vertices,faces=faces)
        geo[name]=dict(volume_m3=volume,centroid_relative_to_center_m=centroid.tolist(),
                       transform=case(name).target_transform.tolist(),mesh=mesh)
    f = np.arange(0,5.01e6,25000.)
    sigma = 1.2e6/(2*np.sqrt(2*np.log(2)))
    pulse = np.exp(-.5*((f-2e6)/sigma)**2)+np.exp(-.5*((f+2e6)/sigma)**2)
    pulse[0] = 0.
    checks=[]
    for steer in (0,30,45):
        angles = np.linspace(steer-3,steer+3,301)
        result = response(angles,steer,f,(4,6))
        coarse = response(angles,steer,f,(2,4))
        difference = np.linalg.norm((result-coarse)*pulse)/np.linalg.norm(result*pulse)
        # Point-target echo under equal Tx/Rx steering; analytic-signal envelope.
        # IFFT common delay is removed, peak over a whole residual-delay period.
        waveform = np.abs(np.fft.ifft(result**2*pulse,n=2048,axis=1))
        peaks = waveform.max(axis=1)
        fine_peaks = np.abs(np.fft.ifft(result**2*pulse,n=4096,axis=1)).max(axis=1)
        mono = abs(result[:,80])**2
        assert f[80] == 2e6
        outputs=dict(steer_deg=steer,mono_width_deg=half_width(angles,mono),
                     broadband_peak_envelope_width_deg=half_width(angles,fine_peaks),
                     aperture_refine_relative_error=float(difference),
                     peak_sampling_change_deg=abs(half_width(angles,peaks)-half_width(angles,fine_peaks)),
                     peak_bearing_deg=float(angles[np.argmax(fine_peaks)]))
        np.savez_compressed(out/f'angular-{steer}.npz',angles_deg=angles,frequencies_hz=f,one_way_response=result,pulse=pulse)
        checks.append(outputs)
    report=dict(host=socket.gethostname(),python=platform.python_version(),numpy=np.__version__,
                runtime_seconds=time.perf_counter()-start,geometry=geo,point_controls=checks,
                symmetry='Uniform centered rectangular aperture has identical mirrored response at negative angles.',
                first_grating_order_threshold_at_45_hz=1500/(.00030*(1+np.sin(np.pi/4))),
                source_hashes={p.name:digest(p) for p in map(lambda name:Path(__file__).with_name(name),
                                  ('array_control.py','geometry.py','historical_geometry.py'))})
    (out/'control.json').write_text(json.dumps(report,indent=2))
    files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(out.iterdir())}
    (out/'manifest.json').write_text(json.dumps(files,indent=2))
    print(json.dumps(checks))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
