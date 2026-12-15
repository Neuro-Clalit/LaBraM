"""scripts/ahepa_severity.py: the gap against a cognitive score in a small clinic cohort (synthetic data)."""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = str(pathlib.Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FS, WIN, WINDOWS, TRIM = 200, 400, 6, 2
STEP, SLOPE, SHIFT = 2.0, 0.5, 1.0


def _cohort(tmp_path, seed=0):
    """60 people: the gap of P4Fens = STEP for a patient + SLOPE per point lost; REVEens = P4Fens + SHIFT for a patient.
    The theta amplitude of a recording grows with the points lost."""
    rng = np.random.default_rng(seed)
    cohort = tmp_path / "cohort"
    (cohort / "recordings").mkdir(parents=True)
    groups = ["control"] * 20 + ["alzheimer"] * 25 + ["ftd"] * 15
    t = np.arange(WINDOWS * WIN) / FS
    recordings, preds = [], {"P4Fens": {}, "REVEens": {}}
    for k, group in enumerate(groups):
        mmse = 30.0 if group == "control" else float(rng.integers(5, 25) if group == "alzheimer" else rng.integers(18, 28))
        age, patient, lost = float(rng.integers(55, 80)), float(group != "control"), 30.0 - mmse
        stem = f"sub-{k:03d}"
        phase = rng.uniform(0, 2 * np.pi, (2, 4))
        x = (np.sin(2 * np.pi * 10 * t[:, None] + phase[0]) + np.exp(0.05 * lost) * np.sin(2 * np.pi * 6 * t[:, None] + phase[1])
             + 0.1 * rng.standard_normal((len(t), 4)))
        np.save(cohort / "recordings" / f"{stem}.npy", np.column_stack([x, np.zeros(len(t))]).astype(np.float16))
        recordings.append({"stem": stem, "subject": stem, "age": age, "sex": "MF"[k % 2], "clinical_group": group,
                           "healthy": group == "control", "mmse": mmse, "n_windows": WINDOWS,
                           "channel_mask": [True] * 4 + [False]})
        preds["P4Fens"][stem] = age - 8.0 + STEP * patient + SLOPE * lost + 0.3 * rng.standard_normal()
        preds["REVEens"][stem] = preds["P4Fens"][stem] + SHIFT * patient
    json.dump({"sample_rate": FS, "window_samples": WIN, "recordings": recordings}, open(cohort / "manifest.json", "w"))
    eval_json = tmp_path / "eval.json"
    json.dump({m: {"splits": {"test": {"predictions": p}}} for m, p in preds.items()}, open(eval_json, "w"))
    return str(cohort), str(eval_json)


def test_slope_step_and_paired_difference_are_recovered(tmp_path):
    import ahepa_severity as sev

    cohort, eval_json = _cohort(tmp_path)
    pairs = [("REVEens", "P4Fens", "REVEens − P4Fens (encoder)")]
    d, tables = sev.build(cohort, eval_json, ["P4Fens", "REVEens"], pairs, trim_windows=TRIM, primary="P4Fens")
    assert len(d) == 60 and (d.loc[d["group"] == "control", "lost"] == 0).all()

    slope = tables["severity_slope"].set_index(["model", "group"])
    for group in sev.GROUPS:                                   # planted: SLOPE years per point lost in every group
        row = slope.loc[("P4Fens", group)]
        assert row["lo"] < SLOPE < row["hi"] and abs(row["est"] - SLOPE) < 0.1
        assert row["partial_r"] > 0.9 and row["partial_rho"] > 0.8
        assert row["detectable_slope"] > 0 and 0 < row["detectable_r"] < 1
    joint = tables["step_or_slope"].set_index("model").loc["P4Fens"]
    assert abs(joint["step_est"] - STEP) < 1.0 and abs(joint["slope_est"] - SLOPE) < 0.1
    assert joint["proportional_slope"] > SLOPE                 # a step on top of the slope: proportional reads steeper

    gap = tables["group_gap"].set_index(["model", "group"])
    lost = d.loc[d["group"] != "control", "lost"].mean()
    assert abs(gap.loc[("P4Fens", "patients"), "est"] - (STEP + SLOPE * lost)) < 1.0
    assert gap.loc[("P4Fens", "patients"), "n"] == 40 and gap.loc[("P4Fens", "patients"), "controls"] == 20
    tiers = tables["tiers"].set_index(["model", "group", "contrast"])
    assert tiers.loc[("P4Fens", "patients", "more severe − milder"), "lo"] > 0

    # the difference of two models is the same estimate on the difference of their predictions
    paired = tables["paired_group_gap"].set_index("group")
    assert paired.loc["patients", "est"] == pytest.approx(SHIFT, abs=1e-6)
    assert tables["paired_severity_slope"].set_index("group").loc["patients", "est"] == pytest.approx(0.0, abs=1e-6)
    for group in sev.GROUPS:
        assert paired.loc[group, "est"] == pytest.approx(
            gap.loc[("REVEens", group), "est"] - gap.loc[("P4Fens", group), "est"], abs=1e-6)

    # the slowing marker: theta grows with the points lost, in units of the controls' standard deviation
    marker = tables["marker_severity_slope"].set_index(["marker", "group"])
    assert marker.loc[("theta_alpha", "patients"), "lo"] > 0 and marker.loc[("theta_alpha", "patients"), "partial_r"] > 0.4
    assert tables["marker_group_gap"].set_index(["marker", "group"]).loc[("theta_alpha", "patients"), "lo"] > 0
    controls = d.loc[d["group"] == "control", "z_theta_alpha"]
    assert controls.mean() == pytest.approx(0.0, abs=1e-9) and controls.std() == pytest.approx(1.0)
    sens = tables["sensitivity"].set_index("variant")
    assert sens.loc["without the people below an MMSE of 10", "n"] < sens.loc["as Eq. (2.3)", "n"] == 40
    assert set(tables["gap_marker"]["set"]) == {"controls", "patients", "everyone"}
    centre = tables["marker_severity_slope"].set_index(["marker", "group"]).loc[("centre_freq", "patients")]
    assert centre["hi"] < 0                                    # more theta = a lower centre frequency


def test_band_powers_read_the_bands_of_a_sine():
    import ahepa_severity as sev

    t = np.arange(20 * FS) / FS
    rng = np.random.default_rng(1)
    x = np.column_stack([np.sin(2 * np.pi * 6 * t + p) for p in rng.uniform(0, 6, 4)])     # theta only
    p = sev.band_powers(x.astype(np.float32), FS)
    assert p["theta"] > 100 * max(p["delta"], p["alpha"], p["beta"]) and abs(p["centre"] - 6.0) < 0.1


def test_cli_writes_tables_markdown_and_figures(tmp_path, monkeypatch, capsys):
    import ahepa_severity as sev

    cohort, eval_json = _cohort(tmp_path)
    out, fig = tmp_path / "out", tmp_path / "fig" / "gap_against_mmse.png"
    monkeypatch.setattr(sys, "argv", ["ahepa_severity.py", "--cohort", cohort, "--eval", eval_json, "--models", "P4Fens",
                                      "REVEens", "--primary", "P4Fens", "--trim-windows", str(TRIM), "--out", str(out),
                                      "--figure", str(fig), "--markdown", str(out / "tables.md")])
    sev.main()
    text = (out / "tables.md").read_text()
    for name in ["cohort", "levels", "group_gap", "severity_slope", "tiers", "step_or_slope", "sensitivity",
                 "paired_group_gap", "paired_severity_slope", "marker_group_gap", "marker_severity_slope", "gap_marker"]:
        assert (out / f"{name}.csv").exists(), name
    assert "step or slope" in text and "REVEens − P4Fens (encoder)" in text and "|---|---:" in text
    assert "-0." not in text and "−" in text                    # a true minus sign in every number
    assert fig.exists() and (fig.parent / "gap_and_slope_per_model.png").exists()
    assert not pd.read_csv(out / "group_gap.csv").isna().any().any()


def test_a_recording_without_a_prediction_is_an_error(tmp_path):
    import ahepa_severity as sev

    cohort, eval_json = _cohort(tmp_path)
    res = json.load(open(eval_json))
    res["P4Fens"]["splits"]["test"]["predictions"].pop("sub-003")
    json.dump(res, open(eval_json, "w"))
    with pytest.raises(ValueError, match="without a prediction"):
        sev.cohort_frame(cohort, eval_json, ["P4Fens"])
