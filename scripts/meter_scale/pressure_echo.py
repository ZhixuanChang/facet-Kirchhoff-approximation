"""Draw the paired instantaneous pressure and single-firing receive maps in Figure 2."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize
import numpy as np

from animations import Scene, SHAPES, clock_indices, mid_edges, style
from fields import digest


RF_WINDOW_US = (1302, 1312)
FIRINGS = ((1, "focused_signed", "Broadside focused firing"),
           (0, "fmc_signed", "FMC firing from element 63"))


def load_records(root, index):
    scenes, records, sources = [], [], {}
    for shape in SHAPES:
        stages = index["formal_outputs"][shape]
        paths = {}
        for role in ("transient_fields", "RF_and_images"):
            entry = stages[role]
            path = root / entry["path"]
            if digest(path) != entry["sha256"]:
                raise ValueError(f"Unrecognized {role} manifest: {path}")
            paths[role] = path.parent
        scene = Scene(paths["transient_fields"])
        run = json.loads((scene.path / "run.json").read_text())
        if scene.shape != shape or run["events"] != ["element-63", "beam-180"]:
            raise ValueError(f"Unexpected field layout for {shape}")
        folder = paths["RF_and_images"]
        rf = folder / "representative_rf.npz"
        entries = json.loads((folder / "manifest.json").read_text())
        expected = next(item for item in entries if item["path"] == rf.name)
        if digest(rf) != expected["sha256"]:
            raise ValueError(f"Receive record differs from its manifest: {rf}")
        with np.load(rf) as archive:
            record = {k: archive[k] for k in archive.files}
        time = record["local_time_s"]
        if (record["focused_beam_deg"].item() != 0 or record["fmc_tx"].item() != 63
                or not np.allclose(np.diff(time), 1 / 20e6, atol=1e-15, rtol=0)
                or any(record[key].shape != (len(time), 128) for _, key, _ in FIRINGS)):
            raise ValueError(f"Unexpected firing, sampling clock or receiver layout: {rf}")
        sources[shape] = {role: stages[role] for role in paths}
        scenes.append(scene)
        records.append(record)
    return scenes, records, sources


def draw(scenes, records, output):
    style()
    # One reference per physical quantity, over both firings and all three targets.
    pressure_peak = np.max([np.max(np.abs(s.detail), axis=(0, 1, 3)) for s in scenes], axis=0)
    rf_peak = float(max(np.abs(r[key]).max() for r in records for _, key, _ in FIRINGS))
    frames = [clock_indices(s)[-2:] for s in scenes]
    width, height = 5.45, 7.00
    fig = plt.figure(figsize=(width, height))

    def axes(x, top, w, h):
        return fig.add_axes([x/width, 1-(top+h)/height, w/width, h/height])

    def label(x, top, value, **kwargs):
        return fig.text(x/width, 1-top/height, value, va="top", **kwargs)

    columns = (1.194, 2.569, 3.945)
    panel_w, panel_h = 1.09, .727
    for left, name in zip(columns, ("Sphere", "Tilted cylinder", "Asymmetric ovoid")):
        label(left+panel_w/2, .026, name, ha="center", fontsize=10, fontweight="bold")
    norms = (Normalize(-1, 1), AsinhNorm(linear_width=.01, vmin=-1, vmax=1))
    cmap = "RdBu_r"
    row_labels = ("Total\npressure", "Scattered\npressure", "Received\necho")
    for block, (event, key, title) in enumerate(FIRINGS):
        offset = 3.233*block
        label(.035, .233+offset, title, fontsize=10, fontweight="bold")
        tops = np.array([.597, 1.583, 2.595]) + offset
        for row, top in enumerate(tops):
            label(.035, top+.147, f"({chr(97+3*block+row)})", fontweight="bold")
            label(.035, top+.303, row_labels[row], linespacing=1.05)
        for col, (scene, record, pair) in enumerate(zip(scenes, records, frames)):
            for q, frame in enumerate(pair):
                ax = axes(columns[col], tops[q], panel_w, panel_h)
                x, z = mid_edges(scene.x*1000), mid_edges(scene.z*1000)
                data = scene.snap("detail", event, q, frame, pressure_peak[q])
                ax.imshow(data, origin="lower", extent=(x[0], x[-1], z[0], z[-1]),
                          cmap=cmap, norm=norms[0], interpolation="nearest", aspect="equal")
                ax.set(xlim=(-3, 3), ylim=(-1, -5), xticks=[-3, 0, 3], yticks=[-5, -3, -1])
                ax.set_title(f"{scene.times[frame]*1e6:.3f}".rstrip("0").rstrip(".")+" µs",
                             fontsize=8.6, pad=1.5)
                ax.tick_params(length=2, pad=1, labelleft=(col == 0), labelbottom=(q == 1))
                if col == 0:
                    ax.set_ylabel("Δz (mm)", labelpad=1)
                if q == 1:
                    ax.set_xlabel("Δx (mm)", labelpad=0)
            ax = axes(columns[col], tops[2], panel_w, .61)
            t = record["local_time_s"]*1e6
            lo, hi = RF_WINDOW_US
            keep = (t >= lo-.001) & (t <= hi+.001)
            edges = mid_edges(t[keep])
            ax.imshow(record[key][keep]/rf_peak, origin="lower", aspect="auto",
                      extent=(-.5, 127.5, edges[0], edges[-1]), cmap=cmap, norm=norms[1],
                      interpolation="nearest", interpolation_stage="data")
            ax.set(ylim=(hi, lo), xticks=[0, 63, 127], yticks=[lo, (lo+hi)//2, hi])
            ax.tick_params(length=2, pad=1, labelleft=(col == 0))
            if col == 0:
                ax.set_ylabel("Time (µs)", labelpad=1)
            ax.set_xlabel("Receive element", labelpad=0)
    for i, (norm, title, ticks) in enumerate(zip(
            norms, ("Pressure (linear)", "RF (asinh)"),
            ((-1, 0, 1), (-1, -.1, 0, .1, 1)))):
        # Two legends serve all six rows; their tick labels give actual relative amplitudes.
        x = (1.133, 3.659)[i]
        label(x-.087, 6.782, title, ha="right", fontsize=8.5)
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                           cax=axes(x, 6.782, 1.367, .065), orientation="horizontal", ticks=ticks)
        bar.set_ticklabels([str(tick).replace("-", "−") for tick in ticks])
        bar.ax.tick_params(length=2, pad=1, labelsize=8.5)
        bar.ax.minorticks_off()
    fig.savefig(output, dpi=400, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return dict(snapshot_times_us={s.shape: (s.times[f]*1e6).tolist()
                                   for s, f in zip(scenes, frames)},
                front_xyz_m={s.shape: s.front.tolist() for s in scenes},
                rf_trigger_window_us=RF_WINDOW_US, rf_receivers_zero_based=[0, 127],
                pressure_total_scattered_peaks=pressure_peak.tolist(), signed_rf_peak=rf_peak,
                reference_domain="all stored local times, all targets and both firings per quantity",
                rf_color_map="symmetric asinh, linear_width=0.01 of the signed RF peak")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/evidence/meter-scale-array-2026-11-18"))
    p.add_argument("--index", type=Path, default=Path("data/provenance/meter-scale-array-2026-11-18.json"))
    p.add_argument("--output", type=Path, default=Path("figures/meter-scale-pressure-echo.pdf"))
    p.add_argument("--record", type=Path, default=Path("data/provenance/meter-scale-pressure-echo.json"))
    args = p.parse_args()
    scenes, records, sources = load_records(args.root, json.loads(args.index.read_text()))
    settings = draw(scenes, records, args.output)
    identity = dict(figure=args.output.name, figure_sha256=digest(args.output),
                    generator_sha256=digest(Path(__file__)), sources=sources, **settings)
    args.record.write_text(json.dumps(identity, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
