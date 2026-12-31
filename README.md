# RAISE-M
**Intervention Selection under Missingness Shift via Target-Mask Replay**

Research reproducibility repository. The 31 December 2026 revision is prepared for IJMLC; the older integrated KAIS manuscript is retained for historical provenance. Authors: Badampudi Agasthya Anirudh (first and corresponding), Duddu Satya Sai Vishnuvardhan. Both authors confirmed manuscript approval on 27 December 2026. This is a research artifact, not an acceptance or journal submission announcement.

## Current audit and revision
- [Historical evidence audit and updated aggregate results](paper/ijmlc-audit/README.md): corrected featurewise versus joint-mask replay, partial auxiliary coverage, and reproduced action-risk and forecasting panel statistics. The previous manuscript is a historical artifact, not the version recommended for submission.
- [Reaggregation script](paper/ijmlc-audit/decision_contrast_audit.py) and [audit results](paper/ijmlc-audit/decision_contrast_audit.json).

## Evidence
- [Historical KAIS manuscript](paper/RAISE-M_KAIS_Final_Manuscript.pdf) — 24 pages, 44 references, 19 tables, 9 figures; LaTeX and bibliography in `paper/`.
- `paper/evidence/`: frozen 2,000-environment classification experiment and 1,368 complete AirGuard settings, 23,256 setting-method records and 714 panel-method summaries.
- `results/historical/`: retained earlier confirmatory, NB06/NB09, external Q1, V4/V5 and supporting evidence. Historical partial and staging artifacts are not additional confirmation.
- `results/recovery/`: V4/V5 and natural-recovery exports and protocol records; `results/summary/` contains audited aggregate results, including negative results.
- `notebooks/`: historical notebook collections (outputs cleared for public distribution), and AirGuard rerun notebooks.
- `code/`: historical, recovery, and audit scripts; `provenance/`: source references and dataset/runtime provenance where verified.
- `third_party/missingfps/`: upstream MIT-licensed components; see included license. These components are not a claim of full baseline replication.

## Verify and reproduce summaries
```sh
sha256sum -c SHA256SUMS.txt
python restore_results.py
pip install -r requirements-audit.txt
python paper/numeric_audit.py
```
For the manuscript source: from `paper/` run pdflatex main.tex; bibtex main; pdflatex main.tex twice. See `paper/reference_audit.md` for reference verification. Archive contents are organized by protocol and version; do not pool heterogeneous losses or duplicate environments.

## Main results
The frozen classification test reported 46.48% reduction in mean oracle regret relative to source-static selection (Holm-adjusted p=2.48e-10), while 181 settings were harmed. The AirGuard benchmark completed all 1,368 planned Beijing settings. Replay performed worse in the natural one-hour endpoint, did not win against static at 24 hours, and the maximum relative MAE gain under severe injected missingness was 22.24%. See the paper for exact conditioning, denominators, and limitations.

## Scope and availability
This public repository shares derived experimental results and source materials, not raw third-party data, the private Drive migration ledger, full raw hourly prediction traces, credentials or private administrative documents. The historic original data snapshots and exact original runtime are not established. Raw trace access and any further redistribution depend on dataset/software terms and author review. Summary recalculation is not independent refitting or validation of every raw trace. No global license for third-party datasets is granted here. Source and dataset licenses apply individually; the authors should confirm their intended licensing and institutional/declaration requirements before journal submission. Historical scripts may require their original input layout or locally configured paths.
