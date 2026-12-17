"""Figure style for the seminar slides, shared by all notebooks.

    from twa.plotstyle import setup_style, savefig, COLORS, EXACT, BAND_ALPHA, FULL, HALF
    setup_style()                       # once, at the top of a notebook
    fig, ax = plt.subplots(figsize=HALF, layout="constrained")
    ...
    savefig(fig, "fig2_single_spin")    # -> presentation/figures/fig2_single_spin.pdf

Text is set with LaTeX (as in the group's slides) when LaTeX and dvipng are available;
otherwise matplotlib's built-in Computer Modern fonts are used, which look almost the same.
For real LaTeX text, run once in Terminal:
    tlmgr install type1cm type1ec cm-super dvipng underscore
"""
import io
import os
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

# Series colors, always in this order. Checked: adjacent pairs stay distinct for colorblind
# readers and every color has at least 3:1 contrast on white.
BLUE, ORANGE, TEAL, PURPLE = "#2B6CB0", "#D97706", "#2A9D8F", "#7B61C9"
COLORS = [BLUE, ORANGE, TEAL, PURPLE]
EXACT = "#1F1F1F"      # exact solutions: dashed lines or open dots
NAVY = "#1A365D"       # the slides' title color, for text accents only
BAND_ALPHA = 0.22      # statistical-error bands

FULL = (5, 2.5)        # a figure across the whole slide (the group's default size)
HALF = (3.3, 2.3)      # a figure in a half-width column of a slide

FIG_DIR = Path(__file__).resolve().parents[1] / "presentation" / "figures"

TEX_FONTS = {
    "font.family": "serif",
    "axes.labelsize": 10,
    "font.size": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
}


def _add_tinytex_to_path():
    # A Jupyter kernel started before TinyTeX was installed may not have it on PATH
    for bin_dir in sorted((Path.home() / "Library" / "TinyTeX" / "bin").glob("*")):
        if str(bin_dir) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def _usetex_works():
    # Render a test label to PNG (notebook display) and PDF (slides); any failure means no
    if not (shutil.which("latex") and shutil.which("dvipng")):
        return False
    try:
        with mpl.rc_context({"text.usetex": True}):
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, r"$\langle\sigma^z\rangle$ test")
            fig.savefig(io.BytesIO(), format="png")
            fig.savefig(io.BytesIO(), format="pdf")
            plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False


def setup_style(usetex=None):
    """Apply the slide style. usetex=None: use LaTeX if it works, else Computer Modern fonts."""
    _add_tinytex_to_path()
    if usetex is None:
        usetex = _usetex_works()
        if not usetex:
            print("LaTeX text not available; using matplotlib's Computer Modern fonts. "
                  "For LaTeX text: tlmgr install type1cm type1ec cm-super dvipng underscore")
    plt.style.use("seaborn-v0_8-white")
    rc = dict(TEX_FONTS)
    rc.update({
        "text.usetex": usetex,
        "figure.figsize": FULL,
        "figure.dpi": 150,
        "axes.prop_cycle": cycler(color=COLORS),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#444444",
        "axes.labelcolor": EXACT,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.bottom": True,
        "ytick.left": True,
        "lines.linewidth": 1.3,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })
    if not usetex:
        rc.update({
            "font.serif": ["cmr10", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,   # cmr10 has no minus sign glyph
        })
    plt.rcParams.update(rc)
    return usetex


def savefig(fig, name):
    """Save fig as presentation/figures/<name>.pdf, where the slides look for it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.pdf"
    fig.savefig(path)
    print(f"saved {path.relative_to(FIG_DIR.parents[1])}")
    return path
