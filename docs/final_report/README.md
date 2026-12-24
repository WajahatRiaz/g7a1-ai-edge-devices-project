# Final report (Deliverable 4)

The report is [`docs/final_report/report.pdf`](report.pdf). The source is [`docs/final_report/report.tex`](report.tex). It uses the IEEE conference format (`IEEEtran.cls`, `IEEEtran.bst`).

| Path | Content |
|---|---|
| `scripts/build_assets.py` | Reads `docs/data/**` and `docs/plots/pareto_12test.json` and rebuilds everything in `data/`, `tables/` and `figures/` |
| `data/` | The numbers behind the tables and figures, as CSV |
| `tables/`, `figures/` | Generated. Do not edit by hand |
| `slides/final_presentation.pptx` | Final presentation, 22 slides and 8 backup slides. Edited by hand, not generated |
| `references.bib` | Bibliography for this report |

Rebuild from the repository root:

```bash
python docs/final_report/scripts/build_assets.py     # needs matplotlib
cd docs/final_report && tectonic report.tex          # or: latexmk -pdf report.tex
```

Typed by hand in `report.tex`, so check them if the data changes: numbers inside sentences, Fig. 1 (lineage), and the coverage, machines, missed-turn causes, dropped and optional-task tables.
