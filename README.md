# Chaos and Mixing Detector — Sinaí Billiard

A practical detector that classifies a billiard trajectory as **regular**,
**chaotic**, or **chaotic and mixed** from two measured quantities
(F and R), without integration — collision counting only.

**Published result:** zeros of the correlated-ensemble phasor follow a
Poisson-like distribution (KS D = 0.0344 against Poisson,
D = 0.2701 against GUE), confirmed at large N with 3.6 million spacings.

Paper: `articulo-arxiv.pdf` (16 pages, compiled from LaTeX in `arxiv/`)  
Code and data: this repository (MIT license)  
GPU validation: `kaggle/detector-tiempo-correlacion-espaciado-gpu-v3-ejecutado.ipynb`

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/detector.py --angulo 0.4321 --n 20000
```

Run all 74 tests:

```bash
python3 -m pytest tests/ -q
```

Integer counts (emitted vectors, number of zeros) are deterministic:
the step function uses plain Python floats for dot products and norms,
not BLAS, because different BLAS builds round the last bit differently
and chaos amplifies that into different counts (an earlier version gave
1,389 emitted vectors with the PyPI NumPy wheel instead of 1,404).
`requirements.txt` pins the exact versions the 74 tests were run with.

Browser demo (no install): open `app/index.html`.

---

## Results at a glance

| Test | Measured | Poisson | GUE |
|------|----------|---------|-----|
| Spacing variance | 0.9957 | 1.000 | 0.178 |
| KS D | 0.0344 (p = 1.7 × 10⁻⁶) | 0 | 0.2701 |
| Fraction s < 0.2 | 0.1653 | 0.181 | 0.009 |
| Pythagoras 2D | −0.31 σ from control | — | — |
| Pythagoras 3D | +0.24 σ from control | — | — |
| GPU (N = 3,641,807) | D = 0.0358 | 0 | D = 0.3108 |

**Verdict:** Poisson-like, not GUE. No hidden memory in time, radius, or phase.

---

## Reproducing the paper

```bash
python3 src/detector.py          # F, R, phase coherence, |Z_Nic|
python3 src/espiral.py           # zeta spiral, zeros, tamed spiral
python3 src/gue.py               # GUE fire test + bootstrap + threshold sensitivity
python3 src/pitagoras.py         # Pythagoras 2D: Δk vs Δz
python3 src/pitagoras3d.py       # Pythagoras 3D: Δk, Δr, Δθ
python3 src/nicomaco.py          # Nicómaco phase check
python3 src/barrido.py           # 53-seed sweep
python3 src/formalizacion.py     # definitions and reference comparison
```

GPU timescale validation (Tesla T4, seed 20261205, 1 000 independent
beams × 8 trajectories × 200 000 collisions):
`kaggle/detector-tiempo-correlacion-espaciado-gpu-v3-ejecutado.ipynb`

---

## Repository structure

```
README.md
LICENSE                 # MIT
requirements.txt        # pinned versions (74/74 tests)
articulo-arxiv.pdf      # official paper, compiled from arxiv/ (LaTeX), 16 pages
arxiv-submission.zip    # arXiv submission: .tex + .bbl + .bib + 7 figures
src/                    # source modules (sinai, detector, spiral, GUE, Pythagoras, Nicomachus)
tests/                  # 74 automated tests (74/74)
arxiv/                  # paper source (LaTeX, BibTeX, figures) and compiled PDF
kaggle/                 # GPU validation notebook, executed notebook and full run log
app/                    # browser demo (vanilla JS, no dependencies)
docs/                   # measurements audit, formalization, GUE reinforcement
informe/                # burst-effect and Pythagoras report + figures + HTML source
historico/              # Spanish paper version and earlier HTML source of the article
barrido.csv             # 53-seed sweep data
```

---

## Parameters (paper defaults)

| Parameter | Value |
|-----------|-------|
| M (trajectories) | 8 |
| δ (Lyapunov scale) | 10⁻⁸ |
| σ (spiral weight) | 0.5 |
| r (scatterer radius) | 0.35 |
| Base angle | 0.4321 rad |
| n (collisions) | 20 000 |

---

## Citing

```bibtex
@misc{balderas2026chaos,
  author = {Balderas Hern\'{a}ndez, Arturo Salvador},
  title  = {A chaos and mixing detector in the Sina\'{\i} billiard:
             correlated trajectory ensemble, zeta spiral,
             and the Poisson confirmation},
  year   = {2026},
  note   = {arXiv preprint}
}
```

---

## License

MIT — see `LICENSE`.
