# Reproduction package — Timing conventions and estimated effects of Chinese health finance

**Article.** Timing conventions and estimated effects of Chinese health finance: commitment dating versus implementation dating.

**Authors.** Kong Deyu (ORCID 0009-0002-3621-5719); Huang Minghao (ORCID 0000-0001-9129-1744); Dong Jige (ORCID 0009-0006-5606-8305). Affiliations: Wangjing Hospital, China Academy of Chinese Medical Sciences, Beijing, China; aSSIST University (Seoul School of Integrated Sciences and Technologies), Seoul, Republic of Korea.

**Contents.**
- `code/` — analysis scripts. `reident_*` scripts implement the project-level commitment-to-start design and the cross-country replication; the remaining scripts implement the identification diagnostics (BJS bootstrap, Callaway-Sant'Anna via `cs26.R`, wild cluster bootstrap, HonestDiD via `honest_did_main.R`, never-treated variants, LMIC re-estimation, mechanism/heterogeneity), figure generation, and DOCX export.
- `results/` — derived result tables (CSV): project-level event study and dose-response, cross-country nine-period TWFE and static DiD, BJS bootstrap, two Callaway-Sant'Anna control pools plus overall, wild bootstrap, HonestDiD inputs and output, never-treated variants, LMIC re-estimation, mechanism and heterogeneity, original exact replication, and the bundled analysis panels.
- `figures/` — the two published figures (Figure A1: cross-country nine-period event study; Figure A2: comparison of designs at k=0 and k=+4).
- `docs/SAP.md` — statistical analysis plan v3.0 (English). `docs/data_dictionary.csv` — panel variable dictionary.

**Reproduction order.** 1) From the bundled panels, run `project_design_estimates.py` and `project_dose_response.py` for the project-level Tables 1-2; these read the bundled `panel_project_level.csv` and are cold-start safe. 2) Run `replicate_main_design.py`, `bjs_bootstrap.py`, and `cs26.R` for the parallel cross-country results (Tables 3-5). 3) Run `wild_bootstrap_main.py`, `honest_did_main.R`, `never_treated_variants.py`, `reestimate_lmic_only.py`, and `estimate_mechanism.py` for the diagnostic tables (Table 6 and appendix). 4) `make_figures.py` regenerates the figures; `export_docx.py` rebuilds the manuscript DOCX from the Markdown source.

**Path dependencies.** Scripts were run on the authors' local machine and some contain absolute input/output paths (for example `D:/...`) or expect a source-data root via the environment variable `P2_DATA_ROOT`. Replace these with your local data/output directories before re-running. Relative structure and all numeric settings are unchanged. The bundled derived panels allow Tables 1-2 to be reproduced without the raw source files; rebuilding the panels from the original xlsx requires the source data described below.

**Restricted data — not redistributed.** The raw AidData GCDF 3.0 xlsx, World Bank WDI/Comtrade extracts, and the country-code mapping are not included. They are publicly available and must be obtained independently; see the article's Data availability statement for source URLs and access dates. Derived panels and all result tables are included.

**Licence.** CC BY 3.0 IGO, consistent with the article.
