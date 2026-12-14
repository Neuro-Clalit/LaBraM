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


def _repeated(people=600, seed=5):
    """People with three recordings over up to ten years. Feature 0 is a trait of the person that
    follows the person's age and does not move; feature 1 moves with the time since the person's
    first recording (one unit in ten years; half that in the ``slow`` people) and says nothing
    about who is old."""
    rng = np.random.default_rng(seed)
    first = rng.uniform(20, 80, people)
    slow = rng.uniform(size=people) < 0.4
    since = np.column_stack([np.zeros(people), rng.uniform(1, 5, people), rng.uniform(5, 10, people)])
    age = (first[:, None] + since).ravel()
    sub = np.repeat([f"s{i}" for i in range(people)], 3)
    z = rng.normal(0, 0.3, (people * 3, 6))
    z[:, 0] += np.repeat((first - 50) / 10 + rng.normal(0, 0.3, people), 3)
    z[:, 1] += (since * np.where(slow, 0.5, 1.0)[:, None] / 10).ravel() + np.repeat(rng.normal(0, 1, people), 3)
    return z, age, sub, np.repeat(slow, 3)


def test_fit_within_reads_the_change_inside_a_person_not_the_difference_between_people():
    z, age, sub, _ = _repeated()
    between = hs.fit_readout(z, age, alpha=0.01)
    within = hs.fit_within(z, age, sub, alpha=1e-3)
    assert abs(between["coef"][0]) > 5 * abs(between["coef"][1])                # the trait carries the age
    assert within["coef"][1] > 5 * np.abs(np.delete(within["coef"], 1)).max()   # only the moving feature is left
    assert within["intercept"] == 0.0
    slope = lambda v: hs.within_rate(v, age, sub, {"all": np.ones(len(age), bool)}, n_boot=50)["slope"][0]   # noqa: E731
    assert slope(hs.apply_readout(within, z)) > 3 * abs(slope(hs.apply_readout(between, z)))
    single = hs.fit_within(z, age, np.arange(len(age)))                         # nobody has two recordings
    assert np.allclose(single["coef"], 0)


def test_within_rate_gives_the_change_per_year_of_each_group_and_their_difference():
    z, age, sub, slow = _repeated()
    value = 10 * z[:, 1]                                                         # 1 y per year, 0.5 in the slow people
    few = np.isin(sub, [f"s{i}" for i in range(5)])
    t = hs.within_rate(value, age, sub, {"fast": ~slow, "slow": slow, "few": few}, [("slow", "fast"), ("few", "fast")],
                       n_boot=200).set_index("group")
    assert "few" not in t.index and "few - fast" not in t.index                 # under ten people
    assert abs(t.loc["fast", "slope"] - 1.0) < 0.12 and abs(t.loc["slow", "slope"] - 0.5) < 0.12
    assert t.loc["slow - fast", "slope_hi"] < 0 and abs(t.loc["slow - fast", "slope"] + 0.5) < 0.2
    assert t.loc["fast", "people"] == len(np.unique(sub[~slow])) and t.loc["fast", "n"] == (~slow).sum()
    assert 0 < t.loc["fast", "r"] <= 1 and 5 < t.loc["fast", "years"] < 10
    short = hs.within_rate(value, age, sub, {"all": np.ones(len(age), bool)}, n_boot=20, min_span=100.0)
    assert short.empty                                                           # nobody was followed that long
    one = hs.within_rate(value, age, sub, {"one": np.arange(len(age)) % 3 == 0}, n_boot=20)
    assert one["people"][0] == len(np.unique(sub))                               # a person is in with one recording


@pytest.fixture
def followed():
    z, age, sub, slow = _repeated(people=900)
    rng = np.random.default_rng(1)
    n = len(age)
    person = np.repeat(np.arange(n // 3), 3)
    dementia = (slow & np.repeat(rng.uniform(size=n // 3) < 0.5, 3)).astype(float)
    family = np.where(person % 3 == 0, "temple", "harvard")
    x = pd.DataFrame({"recording": [f"r{i}" for i in range(n)], "age": np.floor(age), "sex": np.where(person % 2, "M", "F"),
                      "subject": sub, "family": family, "true_status_abnormal": dementia, "true_epilepsy": 0.0,
                      "true_dementia": dementia, "true_stroke": 0.0, "true_headache_disorders": (person % 5 == 0).astype(float),
                      "true_sleep_disorders": 0.0, "true_outside": np.nan,
                      "start_time": pd.Timestamp("2100-01-01") + pd.to_timedelta(age * 365.25, unit="D")})
    x["ref"] = np.where((dementia == 0) & (x["true_headache_disorders"] == 0), 1.0, 0.0)
    return x, z, age


def test_recording_time_uses_the_date_for_harvard_and_the_age_for_temple(followed):
    import healthy_scale_report as report
    x, _, age = followed
    t = report.recording_time(x)
    harvard = (x["family"] == "harvard").to_numpy()
    assert np.allclose(t[~harvard], x["age"][~harvard])                         # whole years
    d = t[harvard] - age[harvard]
    assert np.ptp(d) < 1e-6 and abs(d[0] - 100.0) < 0.01                        # the date, up to a constant


def test_fold_within_reads_as_an_age_and_follows_the_time_inside_a_person(followed):
    import healthy_scale_report as report
    x, z, _ = followed
    t = report.recording_time(x)
    value, info = report.fold_within(x, z, t)
    assert list(value.columns) == ["within", "within_healthy"] and len(value) == len(x)
    assert np.isfinite(value.to_numpy()).all() and len(info) == 10
    assert all(i["people"] > 100 and i["alpha"] in report.WITHIN_ALPHAS for i in info)
    by = pd.DataFrame(info).groupby("readout")["people"].mean()
    assert by["within_healthy"] < by["within"]                                  # fewer people are healthy throughout
    ref = (x["ref"] == 1).to_numpy()
    for c in value:
        assert abs((value[c] - x["age"])[ref].mean()) < 1.5                     # set on the reference, Eq. (5.2)
    y = pd.concat([x.assign(plain=50 + 10 * z[:, 0]), value], axis=1)           # plain: the trait alone
    support = report.follow_up_support(y, t).set_index("family")
    assert support["people"].sum() == y["subject"].nunique() and (support["people_followed"] == support["people"]).all()
    assert (support["recordings_repeat"] == 3 * support["people"]).all() and (support["span_median"] > 5).all()
    track = report.tracking_table(y, t, ["plain", "within"], 50)
    k = track[(track["family"] == "all") & (track["ages"] == "all")].set_index("readout")
    assert k.loc["plain", "r_vs"] == 0 and k.loc["within", "r_vs_lo"] > 0.3     # paired difference to plain
    assert abs(k.loc["within", "r_vs"] - (k.loc["within", "r"] - k.loc["plain", "r"])) < 1e-12
    rates = report.rate_table(y, t, ["plain", "within"], 50)
    assert {"family", "ages", "readout", "group", "slope", "slope_lo", "slope_hi", "people"} <= set(rates.columns)
    r = rates[(rates["family"] == "all") & (rates["ages"] == "all")].set_index(["readout", "group"])
    assert r.loc[("within", "all"), "r"] > r.loc[("plain", "all"), "r"] + 0.3  # the trait does not move
    assert r.loc[("within", "dementia - reference"), "slope"] < 0               # the slow people
    new, whole = report.fold_within(x, z, t, x.iloc[:40], z[:40])
    assert new.shape == (40, 2) and len(whole) == 2 and list(new.index) == list(x.index[:40])


def test_strict_sets_read_the_code_lists():
    import healthy_scale_report as report
    n = 8
    x = pd.DataFrame({"age": 70.0, "ref": [0, 0, 0, 0, 0, 1, 1, 1], "true_dementia": [1, 1, 1, 0, 0, 0, 0, 0],
                      "true_stroke": [0, 1, 0, 0, 0, 0, 0, 0], "true_epilepsy": [0.0] * 7 + [np.nan],
                      "true_status_abnormal": 0.0, "true_outside": np.nan,
                      "true_headache_disorders": [0, 0, 0, 0, 1, 0, 0, 0], "true_sleep_disorders": 0.0,
                      "icd_codes": ["F03.9 G30.9", "F03.9 I63.9", "G31.0", "G31.8 R41.3", "G43.9 R41.3", "", "Z00.0", None],
                      "atc_codes": ["N06DA N05BA", "", "N06DX", "N06DA", "N02BE", "A02BC", "N05BA", None],
                      "deceased": pd.array([True, False, None, False, False, False, False, None], dtype="boolean"),
                      **{c: pd.array([False] * 5 + [False, c == "med_benzodiazepine", None], dtype="boolean")
                         for c in report.MED_FLAGS}})
    assert len(x) == n
    t, c = report.strict_sets(x)
    is_ = lambda m: list(np.flatnonzero(m))                                      # noqa: E731
    assert is_(t["Alzheimer's code"]) == [0] and is_(t["frontotemporal code"]) == [2]
    assert is_(t["unspecified dementia code only"]) == [1]
    assert is_(t["dementia, anti-dementia drug"]) == [0, 2] and is_(t["dementia, no anti-dementia drug"]) == []
    assert is_(t["dementia, two or more codes"]) == [0] and is_(t["dementia, one code"]) == [1, 2]
    assert is_(t["dementia, no other major diagnosis"]) == [0, 2]
    assert is_(t["anti-dementia drug, no dementia code"]) == [3]
    assert is_(t["other degenerative code, no dementia code"]) == [3]
    assert is_(t["memory-loss code, no dementia or degenerative code"]) == [4]
    assert is_(t["deceased"]) == [0] and is_(c["not deceased"]) == [1, 3, 4, 5, 6]
    assert is_(t["dementia, deceased"]) == [0] and is_(t["dementia, not deceased"]) == [1]
    assert is_(t["Alzheimer's code 70-79"]) == [0] and is_(t["Alzheimer's code 80+"]) == []
    assert is_(c["headache or sleep"]) == [4] and is_(c["reference"]) == [5, 6, 7]
    assert is_(c["strict reference"]) == [5]                                     # all six flags known and false
    assert is_(t["reference, CNS-active drug on record"]) == [6] and is_(t["reference, no medication record"]) == [7]
    assert is_(t["reference, benzodiazepine"]) == [6] and is_(c["reference, no benzodiazepine"]) == [5]
    for name, pair in report.STRICT_PAIRS.items():
        assert name in t and all(p in c for p in pair)


def test_within_tracking_compares_columns_on_the_same_samples():
    z, age, sub, _ = _repeated()
    rng = np.random.default_rng(2)
    good, noisy = 10 * z[:, 1], 10 * z[:, 1] + rng.normal(0, 8, len(age))
    t = hs.within_tracking({"noisy": noisy, "good": good}, age, sub, "noisy", n_boot=200).set_index("readout")
    assert t.loc["noisy", "r_vs"] == 0 and t.loc["noisy", "r_vs_lo"] == 0 and t.loc["noisy", "slope_vs_hi"] == 0
    assert t.loc["good", "r_vs_lo"] > 0 and t.loc["good", "r"] > t.loc["noisy", "r"]
    assert t.loc["good", "slope_vs_lo"] < 0 < t.loc["good", "slope_vs_hi"]      # the noise leaves the slope as it is
    assert t.loc["good", "people"] == len(np.unique(sub)) and t.loc["good", "n"] == len(age)
    assert hs.within_tracking({"good": good}, age, sub, "good", n_boot=20, min_span=100.0).empty
