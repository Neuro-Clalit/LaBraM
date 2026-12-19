# Technical report as of 4 Dec 2026 (P4 + REVE), kept for reference

Branch `worktree-bridge-cse_01CjxPE2KJ4wmAhdpp6usLNM` (commit `5419d1b`) extended the technical report
of 4 Dec 2026, before the journal restructure of 9 Dec and before the window-feature model P4F became
the report's LaBraM model. Its main additions, all for the P4 + REVE ensemble (10 fold models):

* Section 6.8 "Other EEG foundation models: REVE and CBraMod", Figure 13 with P4 + REVE bars
  (`fig_cohort_mae.png`);
* Table 34: a 20 % rejected column (total score over the 10 fold models) next to the corrections;
* Table 35: eleven age-bias correction variants of P4 + REVE (line / quadratic on test, out-of-fold or
  the cohort's own healthy people, cross-fitted by person, Eq. (42));
* Table 36: selective prediction per ensemble and score;
* Table 39: P4 + REVE as predicted / 20 % rejected / after quad-norm against the best published result
  per cohort.

When the branch was merged into main (19 Dec 2026), main's restructured report (best model
P4F + REVE, its own corrections in Tables 32 / 33, rejection in Section 6.2, published comparison in
Table 2) was kept, so these tables are not in the current report. Files here:
`brain_age_tech_report.pdf` (the branch's built report), `brain_age_tech_report.src.md` (its source;
figure links point to the report folder of that commit), `fm_tables.md` (the generated Tables 31–39 as
pasted), `fig_cohort_mae.png`. Their data are in `docs/data/external_eval/tech_report/fm_encoders/`
(`C_delta.csv`, `band_reject.csv`, `cohort_table.csv`, `rejection_scores.csv`,
`rejection_scores_by_group.csv`, `variants.csv`); the scripts that wrote them are in that commit
(`scripts/tech_report_fm_tables.py prepare` / tables, step `fm` of `scripts/external_runs/tech_report.sh`).
