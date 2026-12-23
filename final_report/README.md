# Final report (Deliverable 4)

`report.pdf` is the report; `report.tex` is its source (NeurIPS 2025 style, `neurips_2025.sty`).

| Path | Content |
|---|---|
| `scripts/build_assets.py` | Reads `docs/data/**` and rebuilds everything in `data/`, `tables/` and `figures/` |
| `data/` | The numbers behind the tables and figures, as CSV |
| `tables/`, `figures/` | Generated. Do not edit by hand |

Rebuild from the repository root:

```bash
python final_report/scripts/build_assets.py     # needs matplotlib
cd final_report && tectonic report.tex          # or: latexmk -pdf report.tex
```

Numbers inside sentences, and the coverage, lineage and dropped tables, are typed in `report.tex`. Check them if the data changes.
