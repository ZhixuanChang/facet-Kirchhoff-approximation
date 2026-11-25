"""Reproduce the Letter's rigid-operator figures from archived deterministic data.

Run with the manuscript environment:
    .venv/Scripts/python.exe -B scripts/plot_rigid_qualification.py
Use --refresh-data only to re-extract the archived, unmodified signal arrays.
The full directed matrices remain in the research archive; local arrays retain
all 32 contracted channels, all 149 frequencies, and all 256 signed RF samples.
No fitting, filtering, interpolation, smoothing, or channel exclusion is used.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np
from PIL import Image
from s_bvh_campaign.figure_style import font_settings, font_provenance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rigid-qualification"
FIGURES = ROOT / "figures"
REPORT = "2026-11-01-04-facet-v2-rigid-operator-qualification"
DEFAULT_ARCHIVE = ROOT / "data/evidence/reports"
TABLES = ("candidate_levels", "qualification", "comsol", "convergence",
          "directed", "reconstruction", "channels", "full-wave-identity")
BLUE, ORANGE, BLACK = "#006899", "#ac4800", "#252525"
STYLE = {
    **font_settings(),
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_path(path):
    """Resolve an original report name to its deduplicated physical file."""
    archive = ROOT / "data/evidence/reports"
    if path.is_relative_to(archive):
        logical = "docs/report/" + path.relative_to(archive).as_posix()
        layout = json.loads((ROOT / "data/provenance/compact-layout.json").read_text(encoding="utf-8"))
        if logical in layout["bindings"]:
            return ROOT / "data" / layout["bindings"][logical]
    return path


def read_table(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def extract(archive):
    bundle = archive / (REPORT + "-assets")
    inventory = json.loads(archive_path(bundle / "inventory.json").read_text(encoding="utf-8"))
    DATA.mkdir(parents=True, exist_ok=True)
    sources, arrays, mapping = {}, {}, {}

    def record(path):
        digest = sha(archive_path(path))
        if path.is_relative_to(bundle):
            expected = inventory["files"][path.relative_to(bundle).as_posix()]
            if digest != expected:
                raise ValueError(f"Archive hash mismatch: {path}")
        sources[str(archive_path(path))] = digest

    for name in TABLES:
        source = bundle / f"results/{name}.csv"
        record(source)
        shutil.copyfile(archive_path(source), DATA / source.name)
    for source, dest in ((archive / (REPORT + ".md"), "source-report.md"),
                         (bundle / "results/summary.json", "summary.json")):
        record(source)
        shutil.copyfile(archive_path(source), DATA / dest)

    for case in ("p2", "p5", "cyl"):
        names = {"candidate": f"{case}-native-s24-e{8 if case == 'cyl' else 16}.npz",
                 "primary": f"{case}-ref-q40.npz",
                 "cross": f"{case}-cross-q{40 if case == 'cyl' else 32}.npz"}
        for role, name in names.items():
            source = bundle / "data" / name
            record(source)
            with np.load(archive_path(source), allow_pickle=False) as signals:
                keep = [k for k in signals.files if not k.startswith("K_")]
                for key in keep:
                    local = f"{case}_{role}_{key}"
                    arrays[local] = signals[key]
                    mapping[local] = {"file": str(archive_path(source)), "key": key,
                                      "logical_file": source.relative_to(archive).as_posix()}
    source = archive / "2026-10-31-05-facet-v2-physical-edge-mask-assets/rf.npz"
    record(source)
    with np.load(archive_path(source), allow_pickle=False) as signals:
        for case in ("p2", "p5"):
            key = f"B_polyhedron_ka{case[1:]}_G1_BEM"
            arrays[f"{case}_COMSOL"] = signals[key]
            mapping[f"{case}_COMSOL"] = {"file": str(archive_path(source)), "key": key,
                                          "logical_file": source.relative_to(archive).as_posix()}
    np.savez_compressed(DATA / "signals.npz", **arrays)
    manifest = {
        "report": REPORT, "source_files_sha256": sources,
        "array_sources": mapping,
        "local_files_sha256": {p.name: sha(p) for p in sorted(DATA.iterdir())
                               if p.is_file() and p.name != "provenance.json"},
        "extraction": "Exact named-array copies; full directed K matrices stay in the archive.",
    }
    (DATA / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def error(candidate, reference):
    if candidate.shape != reference.shape or not np.isfinite(candidate).all():
        raise ValueError("Misaligned/nonfinite signal")
    norms = np.linalg.norm(reference, axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero-reference channel needs explicit treatment")
    residual = candidate - reference
    return (100 * np.linalg.norm(residual) / np.linalg.norm(reference),
            max(100 * np.linalg.norm(residual, axis=1) / norms))


def verify(signals):
    manifest = json.loads((DATA / "provenance.json").read_text(encoding="utf-8"))
    for name, digest in manifest["local_files_sha256"].items():
        if sha(DATA / name) != digest:
            raise ValueError(f"Local source hash mismatch: {name}")
    for row in read_table("qualification"):
        case, part = row["case"], row["component"]
        if row["status"] != "pass":
            raise ValueError("Unexpected archived decision")
        for prefix, shape in (("H", (32, 149)), ("D", (32, 256))):
            candidate = signals[f"{case}_candidate_{prefix}_{part}"]
            assert candidate.shape == shape
            for role, column in (("primary", ""), ("cross", "cross_")):
                observed = error(candidate, signals[f"{case}_{role}_{prefix}_{part}"])
                expected = [float(row[f"{column}{prefix}_pct"]),
                            float(row[f"{column}{prefix}_worst_pct"])]
                np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-12)
                assert observed[0] <= 1 and observed[1] <= 2
    for row in read_table("comsol"):
        case, part = row["case"], row["component"]
        key = f"{case}_primary_D_forward" if part == "K" else f"{case}_candidate_D_{part}"
        observed = error(signals[key], signals[f"{case}_COMSOL"])
        np.testing.assert_allclose(observed, [float(row["overall_rf_pct"]), float(row["worst_rf_pct"])],
                                   rtol=1e-8, atol=1e-12)
    for case in ("p2", "p5", "cyl"):
        for role in ("candidate", "primary", "cross"):
            prefix = f"{case}_{role}_"
            np.testing.assert_array_equal(signals[prefix + "rx"], np.arange(32))
            np.testing.assert_array_equal(signals[prefix + "frequencies"], np.arange(1, 150) * 6e6 / 512)
            np.testing.assert_array_equal(signals[prefix + "time"], signals[f"{case}_primary_time"])
            if case != "cyl":
                np.testing.assert_allclose(signals[prefix + "D_T"],
                                           signals[prefix + "D_S"] + signals[prefix + "D_E"],
                                           atol=1e-10, rtol=1e-11)
    print("Verified: 5 dual-reference qualifications and 6 full-array COMSOL comparisons.")


def export(fig, stem, description):
    FIGURES.mkdir(exist_ok=True)
    # Resolve constrained layout on the canvas before each backend export,
    # as in the typography audit of the archived supplemental figures.
    fig.canvas.draw()
    fig.savefig(FIGURES / f"{stem}.pdf", transparent=False)
    fig.canvas.draw()
    fig.savefig(FIGURES / f"{stem}.png", dpi=600, transparent=False)
    width, height = fig.get_size_inches()
    with Image.open(FIGURES / f"{stem}.png") as raster:
        assert raster.size == (round(width * 600), round(height * 600))
        if "A" in raster.getbands():
            assert raster.getchannel("A").getextrema() == (255, 255)
        opaque = raster.convert("RGB")
    opaque.save(FIGURES / f"{stem}.png", dpi=(600, 600))
    text_artist_count = sum(1 for artist in fig.findobj(mpl.text.Text)
                            if artist.get_visible() and artist.get_text().strip())
    return {"stem": stem, "size_in": [width, height], "raster_dpi": 600,
            "alt_text": description, "text_artist_count": text_artist_count,
            "outputs_sha256": {ext: sha(FIGURES / f"{stem}.{ext}") for ext in ("pdf", "png")}}


def convergence_figure():
    rows = read_table("candidate_levels")
    fig, axes = plt.subplots(3, 2, figsize=(3.37, 4.8), sharex=True, sharey=True,
                             layout="constrained")
    fig.get_layout_engine().set(h_pad=0.035, w_pad=0.025, hspace=0.035, wspace=0.02)
    names = ("Polyhedron, $k_0a=2$", "Polyhedron, $k_0a=5$", "Cylinder, $k_0a=5$")
    for i, (case, name) in enumerate(zip(("p2", "p5", "cyl"), names, strict=True)):
        part = "S" if case == "cyl" else "T"
        selected = sorted((r for r in rows if r["case"] == case and r["component"] == part),
                          key=lambda r: int(r["order"]))
        q = [int(r["order"]) for r in selected]
        for j, metric in enumerate(("H", "D")):
            ax = axes[i, j]
            for suffix, color, marker, ls in (("_pct", BLUE, "o", "-"),
                                               ("_worst_pct", ORANGE, "s", "--")):
                values = [float(r[metric + suffix]) for r in selected]
                if not all(v > 0 and np.isfinite(v) for v in values):
                    raise ValueError("Nonpositive/missing log-axis observation")
                ax.plot(q, values, color=color, marker=marker, ls=ls, markersize=3,
                        markerfacecolor="white", markeredgewidth=0.8)
            ax.axhline(1, color=BLACK, ls=":", lw=0.8)
            ax.axhline(2, color=BLACK, ls="-.", lw=0.8)
            ax.set(yscale="log", ylim=(4e-7, 500), xlim=(3, 25))
            ax.set_title(f"({chr(97 + i * 2 + j)}) {'Spectrum' if j == 0 else 'RF'}", loc="left", pad=3)
            ax.yaxis.set_major_locator(FixedLocator([1e-6, 1e-3, 1, 1e2]))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks([4, 12, 24])
            ax.grid(axis="y", color="#dddddd", lw=0.5)
            ax.tick_params(pad=2)
            if j == 0:
                ax.set_ylabel("Error (%)", labelpad=1)
        axes[i, 0].annotate(name, xy=(0, 1.40), xycoords="axes fraction", fontsize=8,
                            annotation_clip=False)
    for ax in axes[-1]:
        ax.set_xlabel("Face order $q$", labelpad=2)
    handles = [Line2D([], [], color=BLUE, marker="o", ls="-", markerfacecolor="white", label="Overall"),
               Line2D([], [], color=ORANGE, marker="s", ls="--", markerfacecolor="white", label="Worst RX"),
               Line2D([], [], color=BLACK, ls=":", label="1%"),
               Line2D([], [], color=BLACK, ls="-.", label="2%")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False,
               handlelength=1.8, columnspacing=1.4, borderaxespad=0.1)
    result = export(fig, "rigid-convergence",
                    "Six log-scale panels show spectrum and signed RF errors versus face quadrature order. "
                    "Polyhedron total fields at size parameters 2 and 5 and cylinder surface at 5 all converge. "
                    "At cylinder order 12 RF passes while spectrum fails. Both overall and worst-channel errors are shown.")
    plt.close(fig)
    return result


def waveform_figure(signals):
    fig, axes = plt.subplots(1, 2, figsize=(4.875, 2.65), sharex=True, sharey=True,
                             layout="constrained")
    styles = (("COMSOL", BLACK, "-", "COMSOL"),
              ("K", BLUE, "--", "Single-sided $K$"),
              ("S", ORANGE, ":", "Reciprocal $S$"),
              ("T", "#785091", "-.", "Total $S+E$"))
    wave_data = []
    for case in ("p2", "p5"):
        wave_data.append((signals[f"{case}_COMSOL"][15],
                          signals[f"{case}_primary_D_forward"][15],
                          signals[f"{case}_candidate_D_S"][15],
                          signals[f"{case}_candidate_D_T"][15]))
    limit = 1.08 * max(np.max(np.abs(w)) / np.max(np.abs(waves[0]))
                       for waves in wave_data for w in waves)
    for i, (ax, case, waves) in enumerate(zip(axes, ("p2", "p5"), wave_data, strict=True)):
        t = signals[f"{case}_candidate_time"] * 1e6
        peak = np.max(np.abs(waves[0]))
        for wave, (_, color, ls, label) in zip(waves, styles, strict=True):
            ax.plot(t, wave / peak, color=color, ls=ls, lw=1.0, label=label)
        ax.set(xlim=(t[0], t[-1]), ylim=(-limit, limit))
        ax.set_title(f"({chr(97 + i)}) Polyhedron, $k_0a={case[1:]}$", loc="left", pad=3)
        ax.set_yticks([-1, 0, 1])
        ax.grid(color="#dddddd", lw=0.5)
        ax.tick_params(pad=2)
        ax.set_xlabel("Time (µs)", labelpad=2)
    axes[0].set_ylabel("RF / COMSOL peak", labelpad=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False,
               handlelength=2.3, columnspacing=1.2)
    result = export(fig, "rigid-polyhedron-rf",
                     "Two side-by-side panels show every recorded signed RF sample at receiver 16 for the polyhedron at "
                     "size parameters 2 and 5. COMSOL, single-sided KA, reciprocal surface, and matched-edge total "
                     "use one COMSOL peak normalization per panel and shared symmetric vertical limits.")
    plt.close(fig)
    return result


def main():
    global FIGURES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    FIGURES = args.output_dir.resolve()
    if args.refresh_data:
        extract(args.archive)
    with np.load(DATA / "signals.npz", allow_pickle=False) as signals, mpl.rc_context(STYLE):
        verify(signals)
        figures = [convergence_figure(), waveform_figure(signals)]
    report = {"matplotlib": mpl.__version__, "numpy": np.__version__, "font": font_provenance(),
              "data_manifest_sha256": sha(DATA / "provenance.json"),
              "uncertainty": "Deterministic evaluations, no statistical replicates or error bars.",
              "transformations": ["Convergence: archived percent errors, positive base-10 log axis; "
                                  "straight segments guide the eye between observed orders, edge order fixed at 8.",
                                  "Waveforms: all 256 signed samples from channel 16, divided by that channel's "
                                  "COMSOL absolute peak; no time shift, gain fitting, or exclusions."],
              "figures": figures}
    (FIGURES / "rigid-figures-manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Exported rigid-convergence and rigid-polyhedron-rf as vector PDF and 600 dpi PNG.")


if __name__ == "__main__":
    main()
