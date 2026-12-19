"""Training on healthy-like recordings only (data.train_filter_targets) and the report that
compares such a run with the same recipe trained on every recording."""
import glob
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
NAN = float("nan")
NAMES = ["status_abnormal", "pathology/epilepsy", "pathology/headache_disorders", "reference/outside"]
STEMS = ["aaa_s001_t000", "bbb_s001_t000", "ccc_s001_t000", "ddd_s001_t000", "eee_s001_t000"]


def _targets(path, rows, stems=STEMS, names=NAMES):
    np.savez(path, stems=np.array(stems), targets=np.array(rows, dtype=np.float32), names=np.array(names))
    return str(path)


def test_healthy_like_rule(tmp_path):
    from labram.data.window_selection import healthy_like_stems
    path = _targets(tmp_path / "t.npz", [
        [1, 0, 0, 1],            # abnormal report
        [0, 0, 0, 0],            # normal report, no diagnosis
        [NAN, NAN, 1, 1],        # no report, headache only
        [NAN, NAN, NAN, NAN],    # nothing known
        [0, 1, 0, 1]])           # normal report, epilepsy
    assert healthy_like_stems(path) == {STEMS[1], STEMS[3]}
    assert healthy_like_stems(path, ["headache_disorders"]) == {STEMS[1], STEMS[2], STEMS[3]}
    with pytest.raises(ValueError, match="not among"):
        healthy_like_stems(path, ["migraine"])


def _selected(tmp_path, **over):
    from labram.data import get_dataset_bundle
    from labram.data.window_selection import WindowSelection, _leaves, apply_window_selection, recording_stem
    from test_mil_e2e import _cfg
    cfg, out = _cfg(tmp_path, **over)
    root = pathlib.Path(cfg.data.data_path)

    def stems(split):
        return {recording_stem(f) for leaf in _leaves(split) for f in leaf.files}

    def build(strict=False):
        bundle = get_dataset_bundle(cfg.data.dataset, str(root), data_format=cfg.data.data_format)
        return apply_window_selection(bundle, WindowSelection.from_data_config(cfg.data), strict_train_filter=strict)
    return cfg, out, root, build, stems


def test_filter_narrows_the_training_split_only_and_refits_the_target_statistics(tmp_path):
    cfg, _, root, build, stems = _selected(tmp_path, **{
        "data.train_filter_targets": "targets.npz", "data.train_filter_allow": ["headache_disorders"]})
    with pytest.raises(FileNotFoundError):                    # training needs the file
        build(strict=True)
    unfiltered = build()                                      # a cohort without the file: warning, no filter
    assert stems(unfiltered.train) == set(STEMS[:3])
    _targets(root / "targets.npz", [[1, 0, 0, 1], [0, 0, 0, 0], [NAN, NAN, 1, 1], [1, 1, 0, 1], [1, 0, 0, 1]])
    bundle = build(strict=True)
    assert stems(bundle.train) == {STEMS[1], STEMS[2]}
    assert stems(bundle.val) == {STEMS[3]} and stems(bundle.test) == {STEMS[4]}      # abnormal, kept
    assert len(bundle.train) == sum(len(leaf.files) for leaf in __import__(
        "labram.data.window_selection", fromlist=["_leaves"])._leaves(bundle.train))
    assert bundle.target_stats != unfiltered.target_stats    # refitted on the kept recordings
    cfg.data.train_filter_allow = []
    assert stems(build().train) == {STEMS[1]}
    _targets(root / "targets.npz", [[0, 0, 0, 0]], stems=STEMS[:1])
    with pytest.raises(ValueError, match="not in"):
        build()


def test_p4_schedule_trains_on_the_filtered_split(tmp_path):
    from labram.runs import run_finetune
    cfg, out, root, build, stems = _selected(tmp_path, **{
        "mil.pool": "gated", "mil.gated": False, "mil.score_input": "h", "trainer.epochs": 3,
        "mil.window_epochs": 1, "mil.window_minutes_per_epoch": 0.3334, "mil.window_bag_repeats": 2,
        "mil.window_batch_size": 4, "mil.freeze_encoder_epochs": 1, "mil.freeze_head": True,
        "mil.head_lr_scale": 5.0, "mil.window_loss_weight": 0.5, "mil.bag_repeats": 2,
        "mixup.enabled": True, "channel_drop.enabled": True, "channel_drop.prob": 0.0,
        "channel_drop.consistency_weight": 0.0, "model.use_mean_pooling": False,
        "data.train_filter_targets": "targets.npz", "data.train_filter_allow": ["headache_disorders"]})
    _targets(root / "targets.npz", [[1, 0, 0, 1], [0, 0, 0, 0], [NAN, NAN, 1, 1], [1, 1, 0, 1], [1, 0, 0, 1]])
    summary = run_finetune.main(cfg)
    assert np.isfinite(summary["best_val_stats"]["mae"])
    run_dir = [d for d in glob.glob(str(out) + "*") if os.path.exists(os.path.join(d, "run_config.yaml"))][0]
    val = glob.glob(os.path.join(run_dir, "analysis", "val_bag_weights_epoch*.parquet"))
    assert val and set(pd.read_parquet(val[0])["recording"]) == {STEMS[3]}          # the abnormal val recording is scored
    from labram.eval.loading import load_run_config
    saved = load_run_config(os.path.join(run_dir, "run_config.yaml"))
    assert saved.data.train_filter_targets == "targets.npz" and saved.data.train_filter_allow == ["headache_disorders"]


# ------------------------------------------------------------------ report
def _cohort(tmp_path, n=1600, seed=0):
    """A cohort folder (cohort.parquet + targets) and three run folders: the reference predicts
    the age pulled towards 50; the healthy-trained run also adds 3 years to dementia, the control 1 year."""
    rng = np.random.default_rng(seed)
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    stems = [f"r{i:05d}" for i in range(n)]
    age = rng.uniform(20, 85, n)
    kind = rng.choice(["normal", "unknown", "headache", "dementia", "epilepsy", "stroke"], n,
                      p=[0.3, 0.2, 0.1, 0.15, 0.15, 0.1])
    pd.DataFrame({"stem": stems, "age": age, "sex": rng.choice(["M", "F"], n), "subject": [f"s{i}" for i in range(n)],
                  "corpus": rng.choice(["heedb", "tuh"], n)}).to_parquet(cohort / "cohort.parquet")
    t = np.zeros((n, 5), np.float32)                        # status, dementia, epilepsy, stroke, headache
    t[:, 0] = np.where(kind == "normal", 0, np.where(np.isin(kind, ["unknown", "headache"]), NAN, 1))
    t[:, 1], t[:, 2], t[:, 3], t[:, 4] = kind == "dementia", kind == "epilepsy", kind == "stroke", kind == "headache"
    np.savez(cohort / "targets.npz", stems=np.array(stems), targets=t, names=np.array(
        ["status_abnormal", "pathology/dementia", "pathology/epilepsy", "pathology/stroke",
         "pathology/headache_disorders"]))
    base = 50 + 0.8 * (age - 50) + rng.normal(0, 3, n)
    runs = {"REF": base, "RUN": base + 3.0 * (kind == "dementia"), "CTRL": base + 1.0 * (kind == "dementia")}
    for name, pred in runs.items():
        (tmp_path / name / "analysis").mkdir(parents=True)
        for split, rows in (("val", slice(0, n // 2)), ("test", slice(n // 2, n))):
            for epoch, noise in ((3, 4.0), (5, 0.0)):                 # epoch 5 is the better one
                p = pred[rows] + noise * rng.normal(0, 1, len(pred[rows]))
                pd.DataFrame({"recording": np.repeat(stems[rows], 2), "alpha": 0.5, "window_pred": np.repeat(p, 2),
                              "age": np.repeat(age[rows], 2)}).to_parquet(
                    tmp_path / name / "analysis" / f"{split}_bag_weights_epoch{epoch:02d}.parquet")
    return cohort, kind, stems


def test_report_tables(tmp_path, monkeypatch, capsys):
    import healthy_trained_report as ht
    cohort, kind, stems = _cohort(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--run", f"RUN={tmp_path / 'RUN'}", "--reference", f"REF={tmp_path / 'REF'}",
                                      "--cohort", str(cohort), "--targets", "targets.npz", "--n-boot", "100",
                                      "--out", str(out)])
    ht.main()
    assert "epochs {'REF': '05', 'RUN': '05'}" in capsys.readouterr().out
    mae = pd.read_csv(out / "mae_val.csv")
    row = mae[(mae["family"] == "all")].set_index("subset")
    n_val = len(stems) // 2
    like = np.isin(kind[:n_val], ["normal", "unknown", "headache"])
    assert row.loc["healthy-like (as trained)", "n"] == like.sum()
    assert row.loc["outside (not trained on)", "n"] == (~like).sum()
    assert row.loc["  allowed diagnosis only", "n"] == (kind[:n_val] == "headache").sum()
    assert abs(row.loc["healthy-like (as trained)", "mae_diff"]) < 1e-9          # the models agree there
    outside = row.loc["outside (not trained on)"]
    assert outside["gap_RUN"] - outside["gap_REF"] > 0.5                          # and differ on patients
    g = pd.read_csv(out / "groups_test.csv")
    g = g[g["family"] == "harvard"].set_index(["model", "group"])
    assert abs(g.loc[("RUN - REF", "dementia"), "adj"] - 3.0) < 1e-6              # the added gap, paired
    assert abs(g.loc[("RUN - REF", "epilepsy"), "adj"]) < 1e-6
    assert g.loc[("RUN", "dementia"), "adj"] - g.loc[("REF", "dementia"), "adj"] == pytest.approx(3.0, abs=1e-6)
    assert g.loc[("RUN", "dementia"), "adj_lo"] > 0 and abs(g.loc[("REF", "reference"), "adj"]) < 1e-6
    bands = pd.read_csv(out / "bands_test.csv")
    young = bands[(bands["subset"] == "healthy-like") & (bands["band"] == "18-29")]
    assert (young["gap_REF"] > 2).all()                                           # pulled towards 50
    assert (out / "contrasts_val.csv").exists()


def test_tables_of_the_doc(tmp_path, monkeypatch):
    """scripts/healthy_trained_tables.py: the report's CSVs plus the paired contrasts, written as Markdown."""
    import healthy_trained_tables as tables
    cohort, kind, stems = _cohort(tmp_path)
    for name in ("REF", "RUN"):                               # a two-epoch log per run
        with open(tmp_path / name / "log.txt", "w") as f:
            for epoch, mae in ((3, 9.0), (5, 7.0)):
                f.write('{"epoch": %d, "val_mae": %.1f, "test_mae": %.1f}\n' % (epoch, mae, mae - 0.5))
    out = tmp_path / "tables"
    monkeypatch.setattr(sys, "argv", ["x", "--run", f"RUN={tmp_path / 'RUN'}", "--reference", f"REF={tmp_path / 'REF'}",
                                      "--cohort", str(cohort), "--targets", "targets.npz", "--n-boot", "100",
                                      "--pool", "--out", str(out), "--markdown", str(out / "tables.md")])
    tables.main()
    assert len(pd.read_csv(out / "epochs.csv")) == 4
    pooled, parts = pd.read_csv(out / "mae_pooled.csv"), [pd.read_csv(out / f"mae_{k}.csv") for k in ("val", "test")]
    assert pooled.loc[0, "n"] == sum(p.loc[0, "n"] for p in parts) == len(stems)        # the two splits together
    diff = pd.read_csv(out / "contrasts_diff_test.csv").set_index(["target", "contrast", "family"])
    row = diff.loc[("dementia", "any other patient", "harvard")]
    assert row["diff"] == pytest.approx(3.0, abs=1e-6) and row["diff_lo"] > 2.9      # the added 3 years, paired
    std = pd.read_csv(out / "contrasts_std_test.csv").set_index(["model", "target", "contrast", "family"])
    a, b = std.loc[("REF", "dementia", "any other patient", "harvard")], std.loc[("RUN", "dementia", "any other patient", "harvard")]
    assert b["diff"] - a["diff"] == pytest.approx(3.0, abs=1e-6)
    assert b["std_vs_plain"] > 0.5 and b["std_vs_plain_lo"] > 0 and abs(a["std_vs_plain"]) < 1e-9
    status = pd.read_csv(out / "report_status_test.csv").set_index(["model", "family", "group"])
    shift = status.loc[("RUN - REF", "harvard", "abnormal report, a diagnosis"), "adj"]       # dementia / epilepsy / stroke
    assert 0.5 < shift < 2.0 and abs(status.loc[("RUN - REF", "harvard", "normal report, no diagnosis"), "adj"]) < 1e-6
    slopes = pd.read_csv(out / "slopes_test.csv")
    assert (slopes["slope"] < -0.1).all()                     # predictions pulled towards 50
    text = (out / "tables.md").read_text()
    assert "### contrasts, test" in text and "| harvard | dementia | any other patient |" in text


def test_control_draw_matches_the_healthy_like_set_per_source_and_age_band(tmp_path):
    """scripts/healthy_trained_control.py: the random control training set has the healthy-like set's
    size in every source x age band, holds training recordings only, and the filter file it writes
    makes the train filter keep exactly the draw."""
    import json

    import healthy_trained_control as control
    from labram.data.window_selection import healthy_like_stems
    rng = np.random.default_rng(0)
    n = 600
    subjects = [f"p{i // 2:04d}" for i in range(n)]                       # two recordings per person
    stems = [f"{s}_s{i % 2:03d}_t000" for i, s in enumerate(subjects)]
    cohort = pd.DataFrame({
        "stem": stems, "subject": subjects, "age": rng.integers(18, 95, n).astype(float),
        "corpus": np.where(np.arange(n) % 3 == 0, "tuh", "heedb"),
        "split": np.where(np.arange(n) % 10 == 9, "test", "train")})
    cohort.to_parquet(tmp_path / "cohort.parquet")
    abnormal = rng.random(n) < 0.6
    _targets(tmp_path / "multitask_targets_v2.npz", np.c_[abnormal, np.zeros(n), np.zeros(n), np.ones(n)], stems=stems)
    groups = sorted({control.subject_of(s) for s in stems})
    folds = [{"fold": k, "groups": groups[k::3]} for k in range(3)]
    (tmp_path / "cv_split.json").write_text(json.dumps({"folds": folds}))

    train = control.fold_training_frame(str(tmp_path), str(tmp_path / "cv_split.json"), 0)
    val_groups = set(folds[0]["groups"])
    assert not {control.subject_of(s) for s in train["stem"]} & val_groups      # the validation fold is left out
    assert not set(train["stem"]) & set(cohort["stem"][cohort["split"] == "test"])
    kept = train["stem"].isin(healthy_like_stems(str(tmp_path / "multitask_targets_v2.npz"))).to_numpy()
    drawn = control.draw_matched(train, kept, seed=0)
    table = control.summary(train, kept, drawn)
    assert (table["drawn"] == table["healthy_like"]).all() and drawn.sum() == kept.sum() > 0
    assert 0 < (kept & drawn).sum() < kept.sum()                          # a draw from all, not the healthy-like set again
    assert (drawn == control.draw_matched(train, kept, seed=0)).all()     # reproducible
    assert (drawn != control.draw_matched(train, kept, seed=1)).any()

    who = control.population(train, {"all": np.ones(len(train), bool), "healthy-like": kept, "control": drawn},
                             str(tmp_path / "multitask_targets_v2.npz"), allow=["headache_disorders"]).set_index(["set", "family"])
    assert who.loc[("healthy-like", "both"), "abnormal_report"] == 0 < who.loc[("control", "both"), "abnormal_report"]
    assert who.loc[("control", "both"), "n"] == who.loc[("healthy-like", "both"), "n"] == kept.sum()
    assert (who["normal_report"] + who["abnormal_report"] + who["no_report"] == who["n"]).all()

    out = tmp_path / "control" / "filter.npz"
    control.write_filter_file(str(out), cohort["stem"], train["stem"][~drawn])
    back = healthy_like_stems(str(out))
    assert back & set(train["stem"]) == set(train["stem"][drawn])
    assert set(cohort["stem"]) - set(train["stem"]) <= back               # validation and test recordings are never marked


def test_control_tables_split_the_difference_into_amount_and_population(tmp_path, monkeypatch):
    """scripts/healthy_trained_control_tables.py: with a control run every paired difference between the
    healthy-trained run and the reference is the control's difference to the reference (amount) plus the
    healthy-trained run's difference to the control (population)."""
    import healthy_trained_control_tables as ct
    import healthy_trained_tables as tables
    cohort, kind, stems = _cohort(tmp_path)
    for name in ("REF", "RUN", "CTRL"):
        with open(tmp_path / name / "log.txt", "w") as f:
            f.write('{"epoch": 5, "val_mae": 7.0, "test_mae": 6.5}\n')
    folders = {"total": ("RUN", "REF"), "population": ("RUN", "CTRL"), "amount": ("CTRL", "REF")}
    for part, (run, ref) in folders.items():
        monkeypatch.setattr(sys, "argv", ["x", "--run", f"{run}={tmp_path / run}", "--reference", f"{ref}={tmp_path / ref}",
                                          "--cohort", str(cohort), "--targets", "targets.npz", "--n-boot", "50",
                                          "--pool", "--out", str(tmp_path / part)])
        tables.main()
    out = tmp_path / "decomposition"
    monkeypatch.setattr(sys, "argv", ["x", "--healthy", f"RUN={tmp_path / 'RUN'}", "--control", f"CTRL={tmp_path / 'CTRL'}",
                                      "--reference", f"REF={tmp_path / 'REF'}", *(a for part in folders for a in (
                                          f"--{part}", str(tmp_path / part))),
                                      "--cohort", str(cohort), "--targets", "targets.npz", "--n-boot", "50",
                                      "--first-epoch", "0", "--out", str(out), "--markdown", str(out / "tables.md")])
    ct.main()
    for split in ("val", "test", "pooled"):
        for name in ("mae", "groups", "report_status", "contrasts"):
            t = pd.read_csv(out / f"decomposition_{name}_{split}.csv").dropna(subset=["amount", "population", "total"])
            assert len(t) and np.allclose(t["amount"] + t["population"], t["total"], atol=1e-6), (name, split)
    g = pd.read_csv(out / "decomposition_groups_pooled.csv").set_index(["family", "group"]).loc[("harvard", "dementia")]
    assert (g["amount"], g["population"], g["total"]) == pytest.approx((1.0, 2.0, 3.0), abs=1e-6)
    assert g["adj_CTRL"] - g["adj_REF"] == pytest.approx(1.0, abs=1e-6)
    c = pd.read_csv(out / "decomposition_contrasts_pooled.csv").set_index(["target", "contrast", "family"])
    row = c.loc[("dementia", "any other patient", "harvard")]
    assert row["population"] == pytest.approx(2.0, abs=1e-6) and row["population_std"] > 0.3
    assert row["years_RUN"] - row["years_CTRL"] == pytest.approx(2.0, abs=1e-6)
    s = pd.read_csv(out / "status_contrasts_pooled.csv").set_index(["model", "target", "contrast", "family"])
    key = ("abnormal report", "normal report", "harvard")                 # a third of the abnormal reports is dementia
    assert 0.3 < s.loc[("population", *key), "diff"] < 1.2
    assert s.loc[("amount", *key), "diff"] + s.loc[("population", *key), "diff"] == pytest.approx(s.loc[("total", *key), "diff"], abs=1e-6)
    assert s.loc[("RUN", *key), "diff"] - s.loc[("CTRL", *key), "diff"] == pytest.approx(s.loc[("population", *key), "diff"], abs=1e-6)
    by_age = pd.read_csv(out / "age_contrasts_pooled.csv").set_index(["model", "target", "contrast", "family"])
    for target in ("dementia 18-69", "dementia 70+"):                     # the added years do not depend on the age
        assert by_age.loc[("population", target, "any other patient", "harvard"), "diff"] == pytest.approx(2.0, abs=1e-6)
        assert by_age.loc[("amount", target, "any other patient", "harvard"), "diff"] == pytest.approx(1.0, abs=1e-6)
    assert abs(by_age.loc[("population", "stroke 18-69", "any other patient", "harvard"), "diff"]) < 1e-6
    levels = pd.read_csv(out / "levels.csv")
    assert set(levels["run"]) == {"REF", "CTRL", "RUN"} and set(levels["family"]) == {"harvard", "temple"}
    assert levels.groupby("family")["n"].nunique().eq(1).all()            # every run on the same adult recordings
    bands = pd.read_csv(out / "bands_pooled.csv")
    assert {"gap_REF", "gap_CTRL", "gap_RUN"} <= set(bands.columns) and (bands["n"] >= 30).all()
    text = (out / "tables.md").read_text()
    assert "### report-status contrasts, pooled" in text and "| harvard | dementia | any other patient |" in text
