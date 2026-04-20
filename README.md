# eXplainable AI (XAI) and Effector

**Seminar presentation** — Global Explainability Techniques on Tabular Data

Presented by Vasilis Gkolemis, April 2026.

## Contents

| File | Description |
|---|---|
| `presentation.tex` | LaTeX/Beamer source for the slides |
| `bibliography.bib` | BibTeX references |
| `01_bike_sharing_dataset.py` | Bike-sharing dataset analysis and figure generation |
| `efficiency_comparison.py` | Efficiency comparison experiments and figure generation |
| `figures/` | All figures used in the presentation |
| `requirements.txt` | Python dependencies |

## Build the presentation

```bash
pdflatex presentation.tex
bibtex presentation
pdflatex presentation.tex
pdflatex presentation.tex
```

Or with `latexmk`:

```bash
latexmk -pdf presentation.tex
```

## Python environment

```bash
pip install -r requirements.txt
python 01_bike_sharing_dataset.py
python efficiency_comparison.py
```
