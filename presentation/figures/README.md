# Figures for the slides

Each slide that shows a figure looks for a PDF in this folder. Until the file exists, the
slide shows a labelled placeholder, so the deck always compiles.

The notebooks save these files themselves: run the notebook and the plotting cell calls
`savefig(fig, "<name>")` from `twa/plotstyle.py`, which writes `presentation/figures/<name>.pdf`
in the slide style (fonts, sizes and colors shared by all figures).

| File | Notebook | Plot |
| --- | --- | --- |
| `numerics_length.pdf` | `Toy-Model.ipynb` (last cell) | Euler vs midpoint: drift of the length |
| `fig2_single_spin.pdf` | `Spin-Bosons.ipynb` | Fig. 2: single driven spin, TWA vs exact |
| `two_spins.pdf` | `Spin-Bosons.ipynb` | Two spins with correlated decay vs exact |
| `tc_fig3.pdf` | `Tavis-Cummings.ipynb` | Fig. 3: photon population, N = 15 |
| `tc_exact_N4.pdf` | `Tavis-Cummings.ipynb` | N = 4, TWA vs exact |

Style: `setup_style()` at the top of each notebook. Series colors in fixed order
(`COLORS`: blue, orange, teal, purple), exact results in near-black (`EXACT`), dashed or
open dots. Sizes: `HALF` for a half-width column, `FULL` across the slide.
