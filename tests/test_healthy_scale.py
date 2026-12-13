"""Measurement against a healthy curve, matched contrasts and the read-outs on pooled features
(``labram/eval/healthy_scale.py``, ``scripts/healthy_scale_report.py``)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

from labram.eval import healthy_scale as hs

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))


def _cohort(n=6000, seed=0, offset=2.0, slope=-0.3):
    """A source whose gap falls with the age (``slope`` years per year) and is 1 y higher in men; the
    ``patient`` recordings are older than the ``reference`` ones and have ``offset`` years on top."""
    rng = np.random.default_rng(seed)
    patient = rng.uniform(size=n) < 0.4
    age = np.round(np.where(patient, rng.uniform(55, 90, n), rng.uniform(18, 90, n)))
    sex = np.where(rng.uniform(size=n) < 0.5, "M", "F")
    gap = slope * (age - 50) + (sex == "M") + offset * patient + rng.normal(0, 3, n)
    return pd.DataFrame({"age": age, "sex": sex, "pred": age + gap, "family": "a",
                         "subject": [f"s{i // 2}" for i in range(n)], "patient": patient})


def test_natural_spline_is_linear_outside_the_outer_knots():
    low, high = np.array([5.0, 10.0, 15.0, 20.0]), np.array([80.0, 90.0, 100.0, 110.0])
    for ages in (low, high):
        basis = hs.natural_spline(ages)
        assert basis.shape == (4, len(hs.KNOTS) - 1)
        assert np.allclose(np.diff(basis, n=2, axis=0), 0.0, atol=1e-9)        # no curvature
    inside = hs.natural_spline(np.array([40.0, 50.0, 60.0]))
    assert not np.allclose(np.diff(inside, n=2, axis=0), 0.0, atol=1e-9)


def test_curve_adjusted_gap_recovers_the_offset_of_an_older_group():
    x = _cohort()
    ref = ~x["patient"].to_numpy()
    t = hs.curve_adjusted_gap(x, "pred", {"reference": ref, "patient": x["patient"].to_numpy()}, ref, n_boot=200)
    t = t.set_index("group")
    assert abs(t.loc["reference", "adj"]) < 1e-9                               # zero by construction
    assert abs(t.loc["patient", "adj"] - 2.0) < 0.3
    assert t.loc["patient", "adj_lo"] < 2.0 < t.loc["patient", "adj_hi"]
    assert abs(t.loc["patient", "d"] - t.loc["patient", "adj"] / t.loc["patient", "sd_ref"]) < 1e-12
    assert abs(t.loc["patient", "sd_ref"] - 3.0) < 0.2
    # the mean gap as it is mixes the offset with the patients' higher age
    assert t.loc["patient", "gap"] < 0


def test_curve_adjusted_gap_suppresses_small_cells_and_takes_values_that_are_not_ages():
    x = _cohort()
    ref = ~x["patient"].to_numpy()
    few = np.zeros(len(x), bool)
    few[:6] = True
    t = hs.curve_adjusted_gap(x, "pred", {"few": few}, ref, n_boot=50)
    assert bool(t.iloc[0]["suppressed"]) and "adj" not in t.columns
    x["score"] = x["patient"] * 1.5 + 0.01 * x["age"]
    s = hs.curve_adjusted_gap(x, "score", {"patient": x["patient"].to_numpy()}, ref, n_boot=50, subtract_age=False)
    assert abs(s.iloc[0]["adj"] - 1.5) < 1e-6


def test_matched_contrast_compares_at_the_same_age_and_sex():
    x = _cohort(offset=2.0)
    target, contrast = x["patient"].to_numpy(), ~x["patient"].to_numpy()
    r = hs.matched_contrast(x, "pred", target, contrast, n_boot=200).iloc[0]
    raw = (x["pred"] - x["age"])[target].mean() - (x["pred"] - x["age"])[contrast].mean()
    assert abs(r["diff"] - 2.0) < 0.35 and r["diff_lo"] < 2.0 < r["diff_hi"]
    assert raw < 0                                                              # the age difference hides it
    assert r["covered"] > 0.99 and r["n_target"] == target.sum()


def test_matched_contrast_leaves_out_ages_without_a_contrast_recording():
    x = _cohort()
    target = x["patient"].to_numpy()
    contrast = ~target & (x["age"] < 70).to_numpy()
    r = hs.matched_contrast(x, "pred", target, contrast, n_boot=50).iloc[0]
    assert abs(r["covered"] - (target & (x["age"] < 70).to_numpy()).sum() / target.sum()) < 1e-9
    few = np.zeros(len(x), bool)
    few[:5] = True
    assert bool(hs.matched_contrast(x, "pred", few, contrast, n_boot=50).iloc[0]["suppressed"])


def test_bootstrap_samples_are_paired_between_calls():
    a, b = hs._multiplicity(50, 20, 0), hs._multiplicity(50, 20, 0)
    assert a is b and np.all(a.sum(1) == 50)
    assert not np.array_equal(a, hs._multiplicity(50, 20, 1))


def test_balance_weights_give_every_band_the_same_share():
    rng = np.random.default_rng(0)
    age = rng.uniform(20, 90, 8000)
    band = np.digitize(age, [40, 60, 80])
    attr = np.column_stack([rng.uniform(size=8000) < (age / 100) ** 2, rng.uniform(size=8000) < 0.3 - age / 400])
    w = hs.balance_weights(band, attr)
    assert abs(w.mean() - 1) < 1e-9
    for j in range(2):
        share = [(w * attr[:, j])[band == k].sum() / w[band == k].sum() for k in range(4)]
        assert np.ptp(share) < 1e-3 and abs(share[0] - attr[:, j].mean()) < 1e-3
    tight = hs.balance_weights(band, attr, clip=1.5)
    assert tight.max() / tight.min() <= 1.5 ** 2 + 1e-9


def test_readout_drops_the_labelled_inputs_at_prediction_and_keeps_the_others():
    rng = np.random.default_rng(1)
    n = 4000
    z = rng.normal(size=(n, 6))
    label = (rng.uniform(size=n) < 0.3).astype(float)
    source = (rng.uniform(size=n) < 0.5).astype(float)
    age = 50 + 4 * z[:, 0] - 2 * z[:, 1] + 5 * label + 3 * source + rng.normal(0, 0.5, n)
    m = hs.fit_readout(z, age, covariates=label[:, None], keep=source[:, None], alpha=1e-6)
    assert abs(m["cov_coef"][0] - 5) < 0.1 and abs(m["keep_coef"][0] - 3) < 0.1
    pred = hs.apply_readout(m, z, source[:, None])
    assert abs((pred - age)[label == 0].mean()) < 0.1                           # the label set to zero
    assert abs((pred - age)[label == 1].mean() + 5) < 0.1
    plain = hs.fit_readout(z, age, alpha=1e-6)
    assert plain["cov_coef"].size == 0 and plain["keep_coef"].size == 0
    assert hs.apply_readout(plain, z).shape == (n,)


def test_person_parts_and_cross_fit():
    subjects = np.array([f"s{i // 3}" for i in range(300)])
    parts = hs.person_parts(subjects, folds=5, seed=0)
    assert set(parts) == set(range(5))
    assert all(len(set(parts[subjects == s])) == 1 for s in np.unique(subjects))
    values = np.arange(300.0)
    out = hs.cross_fit(lambda fit: values[fit].mean(), lambda mean, rows: np.full(rows.sum(), mean), parts)
    for j in range(5):
        assert np.allclose(out[parts == j], values[parts != j].mean())


def test_trajectory_age_is_not_shrunk_and_the_distance_sees_what_the_age_does_not():
    rng = np.random.default_rng(2)
    n, d = 5000, 30
    age = rng.uniform(20, 90, n)
    a = (age - 50) / 20
    m1, m2 = rng.normal(size=d), 0.2 * rng.normal(size=d)
    source = np.where(rng.uniform(size=n) < 0.5, "h", "t")
    z = a[:, None] * m1 + (a * a)[:, None] * m2 + (source == "h")[:, None] * 2.0 + rng.normal(size=(n, d)) * 1.5
    fit, new = slice(0, 4000), slice(4000, n)
    t = hs.HealthyTrajectory(n_components=20).fit(z[fit], age[fit], source[fit])
    est, dist = t.locate(z[new], source[new])
    slope = np.polyfit(age[new], est - age[new], 1)[0]
    ridge = hs.fit_readout(z[fit], age[fit], keep=(source[fit] == "h")[:, None].astype(float), alpha=1.0)
    shrunk = np.polyfit(age[new], hs.apply_readout(ridge, z[new], (source[new] == "h")[:, None].astype(float)) - age[new], 1)[0]
    assert abs(slope) < 0.05 < abs(shrunk)                                      # no pull towards the mean age
    off = rng.normal(size=d)
    off -= (off @ m1) / (m1 @ m1) * m1                                          # a direction the age does not use
    est_off, dist_off = t.locate(z[new] + 8.0 * off / np.linalg.norm(off), source[new])
    assert dist_off.mean() > dist.mean() + 0.3
    assert abs((est_off - est).mean()) < 2.0
    older, _ = t.locate(z[new] + 0.5 * m1, source[new])                         # 10 years along the trajectory
    assert 6.0 < (older - est).mean() < 14.0


@pytest.fixture
def labelled():
    rng = np.random.default_rng(3)
    n = 3000
    age = np.round(rng.uniform(18, 90, n))
    dementia = (rng.uniform(size=n) < np.clip((age - 55) / 80, 0, 1)).astype(float)
    abnormal = (rng.uniform(size=n) < 0.3 + 0.3 * dementia).astype(float)
    x = pd.DataFrame({"recording": [f"r{i}" for i in range(n)], "age": age,
                      "sex": np.where(rng.uniform(size=n) < 0.5, "M", "F"),
                      "subject": [f"s{i // 2}" for i in range(n)],
                      "family": np.where(rng.uniform(size=n) < 0.6, "harvard", "temple"),
                      "true_status_abnormal": abnormal, "true_epilepsy": 0.0, "true_dementia": dementia,
                      "true_stroke": (rng.uniform(size=n) < 0.1).astype(float), "true_outside": np.nan})
    x["ref"] = ((abnormal == 0) & (dementia == 0) & (x["true_stroke"] == 0)).astype(float)
    z = rng.normal(size=(n, 12))
    z[:, 0] += (age - 50) / 10 + 0.3 * dementia                                 # dementia looks 3 years older
    z[:, 1] += 1.0 * dementia                                                   # and differs off the age axis
    return x, z


def test_fold_readouts_columns_and_what_each_reads(labelled):
    import healthy_scale_report as report
    x, z = labelled
    r = report.fold_readouts(x, z, components=8)
    assert list(r.columns) == ["refit", "cascade", "balanced", "healthy", "healthy_own", "trajectory", "distance",
                               "score_dementia", "score_stroke"]
    assert not np.allclose(r["healthy"], r["healthy_own"])
    assert np.isfinite(r.to_numpy()).all() and len(r) == len(x)
    dem, ref = (x["true_dementia"] == 1).to_numpy(), (x["ref"] == 1).to_numpy()
    assert np.abs(r["refit"] - x["age"]).mean() < 12
    assert r["score_dementia"][dem].mean() > r["score_dementia"][ref].mean() + 0.1
    new = report.fold_readouts(x, z, x.iloc[:50], z[:50], components=8)
    assert new.shape == (50, 9) and list(new.index) == list(x.index[:50])
    few = report.fold_readouts(x, z, components=8, min_own=10 ** 6)             # falls back to the pooled fit
    assert np.allclose(few["healthy"], few["healthy_own"])


def test_age_balance_and_status_inputs(labelled):
    import healthy_scale_report as report
    x, _ = labelled
    w = report.age_balance(x)
    band = np.digitize(x["age"].to_numpy(), report.BANDS[1:-1])
    for source in ("harvard", "temple"):
        s = (x["family"] == source).to_numpy()
        share = [np.average(x["true_dementia"][s & (band == k)], weights=w[s & (band == k)]) for k in range(3, 7)]
        assert np.ptp(share) < 0.02                                             # bands with dementia recordings
    inputs = report.status_inputs(x)
    assert inputs.shape == (len(x), 1 + 3 + 2) and np.isfinite(inputs).all()


def test_scale_table_and_standardised_contrasts(labelled):
    import healthy_scale_report as report
    x, z = labelled
    y = pd.concat([x.assign(plain=x["age"] + np.random.default_rng(0).normal(0, 5, len(x))),
                   report.fold_readouts(x, z, components=8)], axis=1)
    scale = report.scale_table(y, ["plain", "refit"], 50)
    row = scale[(scale["family"] == "all") & (scale["subset"] == "all") & (scale["readout"] == "plain")].iloc[0]
    assert row["mae_vs_plain"] == 0 and abs(row["mae"] - np.abs(y["plain"] - y["age"]).mean()) < 1e-9
    groups = pd.concat([report.group_table(y, ["plain", "refit"], 50),
                        report.group_table(y, ["distance"], 50, subtract_age=False)])
    con = report.standardised_contrasts(y, ["plain", "refit", "distance"], groups, 50, {("dementia", "reference")})
    plain = con[con["model"] == "plain"]
    assert np.allclose(plain["std_vs_plain"], 0) and set(con["model"]) == {"plain", "refit", "distance"}
    sd = groups[(groups["model"] == "refit") & (groups["group"] == "reference")].set_index("family")["sd_ref"]
    for _, r in con[con["model"] == "refit"].iterrows():
        assert abs(r["std"] - r["diff"] / sd[r["family"]]) < 1e-9             # Eq. (3.9)


def test_gap_correlation_takes_the_age_out_of_both_sides():
    import healthy_scale_report as report
    rng = np.random.default_rng(3)
    n = 4000
    age = rng.uniform(18, 90, n)
    e = rng.normal(0, 5, n)
    x = pd.DataFrame({"family": np.where(np.arange(n) % 2, "harvard", "temple"), "subject": np.arange(n), "age": age,
                      "plain": age + e - 0.2 * (age - 50),                      # pulled towards the mean age
                      "refit": age + e + rng.normal(0, 1, n) - 0.3 * (age - 50),
                      "distance": 0.05 * age + rng.normal(0, 1, n)})            # follows the age, not the gap
    t = report.gap_correlation(x, ["plain", "refit", "distance"]).set_index(["family", "readout"])["r_plain"]
    for family in ("harvard", "temple"):
        assert abs(t[(family, "plain")] - 1) < 1e-9                             # Eq. (3.11) of a column with itself
        assert t[(family, "refit")] > 0.95 and abs(t[(family, "distance")]) < 0.08
