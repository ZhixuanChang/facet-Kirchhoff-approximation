"""Explicit manuscript typography, including Matplotlib mathtext ticks."""
from pathlib import Path
from matplotlib import font_manager
from s_bvh_campaign.core import sha256


FAMILY = 'Times New Roman'


def font_files():
    return {name: Path(font_manager.findfont(
                font_manager.FontProperties(family=FAMILY, style=style, weight=weight),
                fallback_to_default=False))
            for name, style, weight in (
                ('regular', 'normal', 'normal'), ('italic', 'italic', 'normal'),
                ('bold', 'normal', 'bold'), ('bold_italic', 'italic', 'bold'))}


def font_settings():
    font_files()  # Fail before exporting if the required family is unavailable.
    return {'font.family': FAMILY, 'font.serif': [FAMILY],
            'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
            'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
            'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
            'xtick.minor.width': .6, 'ytick.minor.width': .6,
            'mathtext.fontset': 'custom', 'mathtext.rm': FAMILY,
            'mathtext.it': FAMILY + ':italic', 'mathtext.bf': FAMILY + ':bold',
            'mathtext.bfit': FAMILY + ':italic:bold', 'mathtext.cal': FAMILY + ':italic',
            'mathtext.sf': FAMILY, 'mathtext.tt': FAMILY, 'mathtext.fallback': None,
            'pdf.fonttype': 42, 'ps.fonttype': 42}


def font_provenance():
    return dict(family=FAMILY, mathtext_family=FAMILY, fallback=None,
                minimum_label_size_pt=8, minimum_visible_linewidth_pt=.5,
                style_script_sha256=sha256(__file__),
                files={name: dict(path=str(path), sha256=sha256(path))
                       for name, path in font_files().items()})
