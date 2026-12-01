# Paper draft (TACL 2021 v1 submission format)

Files:
- `main.tex` — full paper, English, built on the official TACL style file.
- `tacl2021v1.sty` — official TACL style, used as `\usepackage[]{tacl2021v1}` (submission mode:
  anonymised author block, confidentiality header, line-number rulers, page numbers).
- `acl_natbib.bst` — official ACL/TACL bibliography style (author-year, unlabelled list, DOIs as
  hyperlinks).
- `refs.bib` — 20 references with full author lists and DOIs where available.
- `main.pdf` — compiled draft, 10 pages; references start on p. 9 and do not count toward the
  7--10 page content limit.
- `fig1_positions_test.png`, `fig2_name_miss_test.png`, `fig3_compression_test.png` — figures from
  `scripts/33_figures.py`, numbers in `results/figures/figure_numbers_test.json`.

Compile (TeX Live 2026 via TinyTeX, unpacked in the Hermes scratch dir):

```
export PATH="/c/Users/Azim/AppData/Local/hermes/cache/scratch/TinyTeX/bin/windows:$PATH"
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Packages installed on top of the base scheme: setspace (required by the style file), booktabs,
microtype, url, graphicx, array, amsmath. `natbib`, `hyperref`, `xcolor`, `psnfss` and `times` come
in through the style file.

Notes:
- The header "Confidential TACL submission. DO NOT DISTRIBUTE." and the line-number rulers are the
  style file's submission mode. For another venue, use `\usepackage[acceptedWithA]{tacl2021v1}`
  (drops header/rulers, prints the author block) or redefine `\confidential` in the preamble.
- No figure or table appears on page 1 (MIT Press requirement).
- `results/human_check/sheet_test.md` is prepared but unrated; §9 of the paper says so.

Every number comes from `results/summary_test.csv`, `results/summary_validation.csv`,
`results/error_analysis/`, `results/figures/figure_numbers_test.json`,
`results/coverage_slices_*.json` and `scripts/41_corr_check.py` (partial correlations controlling
for compression). Claims → evidence mapping: `docs/PAPER_PLAN_EN.md`.
