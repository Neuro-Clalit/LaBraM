"""Measuring a brain-age gap against healthy people, and read-outs on a healthy scale
(``docs/healthy_scale_followup.md``).

Measurement (Section 2 of the doc), on a frame with one row per recording (``age``, ``sex``,
a source column, a person column and prediction columns in years):

* :func:`curve_adjusted_gap`: a group's mean gap minus a smooth curve of the gap over age and
  sex fitted on the healthy reference recordings of the same source (Eqs. (2.1)-(2.3));
* :func:`matched_contrast`: a group's mean gap minus the mean gap of a contrast group at the
  same age (in years), sex and source (Eq. (2.4)), which needs no healthy reference.

Both resample people for their intervals, the reference and the contrast group included.

Read-outs fitted on pooled recording features of a trained model (Section 3):

* :func:`fit_readout` / :func:`cross_fit`: a ridge read-out of the age, optionally with
  recording weights and with the diagnosis labels as extra inputs that are set to zero at
  prediction (the age-balanced cascade, with :func:`balance_weights`), or fitted on the
  healthy reference only;
* :class:`HealthyTrajectory`: the features as a function of age among healthy people; a
  recording's age on that trajectory without shrinkage towards the mean age, and its distance
  from the trajectory.

Change within a person (Section 5):

* :func:`fit_within`: a read-out fitted only on how the features of the same person change
  between that person's recordings;
* :func:`within_rate`: how much a value changes per year within a person, per group of people;
* :func:`within_tracking`: the same for several read-outs over all people followed, with the
  paired differences to one of them.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

KNOTS = (30.0, 45.0, 60.0, 75.0)     # years: knots of the healthy curve; linear outside 30-75
MIN_N, MIN_SUBJECTS = 10, 10         # small-cell suppression (data-use agreements)


# ------------------------------------------------------------------ measurement
def natural_spline(age, knots=KNOTS) -> np.ndarray:
    """Natural cubic spline basis of the age without the constant: ``[N, len(knots) - 1]``
    columns, the first is the age itself in units of 20 years around 50; the curve they span is
    cubic between the knots and linear below the first and above the last one."""
    a, k = np.asarray(age, float), np.asarray(knots, float)

    def d(j):
        return (np.clip(a - k[j], 0, None) ** 3 - np.clip(a - k[-1], 0, None) ** 3) / (k[-1] - k[j])
    last = d(len(k) - 2)
    return np.column_stack([(a - 50.0) / 20.0] + [(d(j) - last) / 1000.0 for j in range(len(k) - 2)])


def _is(values, value) -> np.ndarray:
    """Boolean array: ``values == value``; a missing entry is False."""
    return np.array([v == value if isinstance(v, str) else False for v in np.asarray(values, dtype=object)], bool)


def curve_design(age, sex, knots=KNOTS) -> np.ndarray:
    """Design matrix of the healthy curve, Eq. (2.2): constant, spline of the age, male, and
    male x age. ``sex``: "M" / "F"; anything else counts as half of each."""
    male = np.where(_is(sex, "M"), 1.0, np.where(_is(sex, "F"), 0.0, 0.5))
    b = natural_spline(age, knots)
    return np.column_stack([np.ones(len(b)), b, male, male * b[:, 0]])


def _subject_index(subjects):
    _, inv = np.unique(np.asarray(subjects).astype(str), return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


@functools.lru_cache(maxsize=4)
def _multiplicity(n_sub: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, n_sub] how often each person is drawn in each bootstrap sample. The same people
    and seed give the same samples, so two calls on one frame are paired."""
    rng = np.random.default_rng(seed)
    mult = np.empty((n_boot, n_sub), np.float32)
    for b in range(n_boot):
        mult[b] = np.bincount(rng.integers(0, n_sub, n_sub), minlength=n_sub)
    return mult


def _sums(index, n_sub, values):
    """Per-person sums of the rows of ``values`` ([n] or [n, k])."""
    v = np.asarray(values, float)
    out = np.zeros((n_sub,) + v.shape[1:])
    np.add.at(out, index, v)
    return out


def curve_adjusted_gap(df: pd.DataFrame, col: str, groups: dict, ref, by: str = "family",
                       cluster: str = "subject", n_boot: int = 1000, seed: int = 0, knots=KNOTS,
                       min_n: int = MIN_N, min_subjects: int = MIN_SUBJECTS,
                       subtract_age: bool = True) -> pd.DataFrame:
    """Gap of the prediction ``col`` per source and group, against the healthy curve of the source.

    ``groups``: name -> boolean mask on ``df``; ``ref``: boolean mask of the healthy reference.
    Per source (``by``) the curve of Eq. (2.2) is fitted by least squares on the reference
    recordings; a group's ``adj`` is the mean of gap minus curve over its recordings (Eq. (2.3)),
    ``gap`` the mean gap as it is, ``sd_ref`` the standard deviation of gap minus curve among the
    reference recordings and ``d`` = ``adj`` / ``sd_ref``. ``adj_lo`` / ``adj_hi``: 95 % interval
    from resampling people, the curve refitted in every sample. Small cells are suppressed.
    ``subtract_age=False`` takes ``col`` as it is instead of its difference to the age (a value
    that is not an age, such as the distance of Eq. (3.6))."""
    ref = np.asarray(ref, bool)
    rows = []
    for source in sorted(df[by].dropna().unique()):
        s = (df[by] == source).to_numpy()
        x = df[s]
        gap = (x[col] - x["age"] * subtract_age).to_numpy(float)
        X = curve_design(x["age"], x["sex"], knots)
        r = ref[s] & np.isfinite(gap)
        sub, n_sub = _subject_index(x[cluster])
        if r.sum() < X.shape[1] * 10:
            continue                                               # no curve for this source
        mult = _multiplicity(n_sub, n_boot, seed)
        p = X.shape[1]
        xtx = _sums(sub[r], n_sub, (X[r][:, :, None] * X[r][:, None, :]).reshape(-1, p * p))
        xty = _sums(sub[r], n_sub, X[r] * gap[r][:, None])
        beta = np.linalg.solve(xtx.sum(0).reshape(p, p), xty.sum(0))
        B = np.linalg.solve((mult.astype(np.float64) @ xtx).reshape(n_boot, p, p),
                            (mult.astype(np.float64) @ xty)[:, :, None])[:, :, 0]
        resid = gap - X @ beta
        sd_ref = float(resid[r].std(ddof=p))
        for name, mask in groups.items():
            g = np.asarray(mask, bool)[s] & np.isfinite(gap)
            row = {by: source, "group": name}
            if g.sum() < min_n or len(np.unique(sub[g])) < min_subjects:
                rows.append({**row, "suppressed": True})
                continue
            both = np.column_stack([np.ones(g.sum()), gap[g], X[g]])     # per-person sums in one product
            tot = (mult @ _sums(sub[g], n_sub, both).astype(np.float32)).astype(np.float64)
            boot = (tot[:, 1] - np.einsum("bp,bp->b", tot[:, 2:], B)) / np.maximum(tot[:, 0], 1e-9)
            adj = float(resid[g].mean())
            rows.append({**row, "n": int(g.sum()), "people": int(len(np.unique(sub[g]))),
                         "age": float(x["age"].to_numpy()[g].mean()), "gap": float(gap[g].mean()),
                         "adj": adj, "adj_lo": float(np.quantile(boot, 0.025)),
                         "adj_hi": float(np.quantile(boot, 0.975)), "sd_ref": sd_ref,
                         "d": adj / sd_ref if sd_ref > 0 else float("nan"),
                         "n_ref": int(r.sum())})
    return pd.DataFrame(rows)


def matched_contrast(df: pd.DataFrame, col: str, target, contrast, by: str = "family",
                     cluster: str = "subject", n_boot: int = 1000, seed: int = 0,
                     min_n: int = MIN_N, min_subjects: int = MIN_SUBJECTS,
                     subtract_age: bool = True) -> pd.DataFrame:
    """Mean gap of the ``target`` recordings minus that of the ``contrast`` recordings of the same
    source, sex and age in whole years (Eq. (2.4)). ``subtract_age=False`` contrasts ``col`` as it
    is instead of its difference to the age.

    Strata (age x sex) without a contrast recording are left out; ``covered`` is the share of the
    target recordings in the strata used. ``diff_lo`` / ``diff_hi``: 95 % interval from resampling
    people (both groups together). One row per source; small cells are suppressed."""
    from scipy import sparse
    target, contrast = np.asarray(target, bool), np.asarray(contrast, bool)
    rows = []
    for source in sorted(df[by].dropna().unique()):
        s = (df[by] == source).to_numpy()
        x = df[s]
        gap = (x[col] - x["age"] * subtract_age).to_numpy(float)
        male = _is(x["sex"], "M")
        ok = np.isfinite(gap) & (male | _is(x["sex"], "F"))
        t, c = target[s] & ok, contrast[s] & ok & ~target[s]
        sub, n_sub = _subject_index(x[cluster])
        row = {by: source}
        if min(t.sum(), c.sum()) < min_n or min(len(np.unique(sub[t])), len(np.unique(sub[c]))) < min_subjects:
            rows.append({**row, "suppressed": True})
            continue
        strata = np.round(np.asarray(x["age"], float)).astype(int) * 2 + male
        _, h = np.unique(strata, return_inverse=True)
        nh = h.max() + 1

        def per(mask, values):                                      # [n_sub, strata] sums, sparse
            return sparse.csr_matrix((values[mask], (sub[mask], h[mask])), shape=(n_sub, nh))
        one = np.ones(len(x))
        tc, ts, cc, cs = per(t, one), per(t, gap), per(c, one), per(c, gap)

        def estimate(w):                                            # w: [samples, n_sub]
            a, b, e, f = ((m.T @ w.T).T for m in (tc, ts, cc, cs))
            use = (a > 0) & (e > 0)
            diff = np.where(use, b - a * f / np.maximum(e, 1e-12), 0.0).sum(-1)
            return diff / np.maximum(np.where(use, a, 0.0).sum(-1), 1e-12), np.where(use, a, 0.0).sum(-1)
        point, used = (float(v[0]) for v in estimate(np.ones((1, n_sub))))
        boot, _ = estimate(_multiplicity(n_sub, n_boot, seed))
        rows.append({**row, "n_target": int(t.sum()), "people_target": int(len(np.unique(sub[t]))),
                     "n_contrast": int(c.sum()), "people_contrast": int(len(np.unique(sub[c]))),
                     "age_target": float(x["age"].to_numpy()[t].mean()), "covered": float(used / t.sum()),
                     "diff": float(point), "diff_lo": float(np.quantile(boot, 0.025)),
                     "diff_hi": float(np.quantile(boot, 0.975))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ read-outs on pooled features
def balance_weights(band, attributes: np.ndarray, clip: float = 10.0, sweeps: int = 50) -> np.ndarray:
    """Recording weights under which every age band has the same share of each attribute.

    ``band`` [n]: age band per recording; ``attributes`` [n, k] 0/1 (NaN counts as 0). Raking:
    for each attribute in turn, the recordings with and without it are re-weighted inside every
    band so that the band's weighted share equals the attribute's share in the whole sample;
    repeated ``sweeps`` times. Weights are kept within [1 / clip, clip] and have mean 1. A band
    without recordings of an attribute cannot be balanced for it and is left as it is."""
    a = np.nan_to_num(np.asarray(attributes, float)) > 0
    _, b = np.unique(np.asarray(band), return_inverse=True)
    nb = b.max() + 1
    w = np.ones(len(b))
    share = a.mean(0)
    for _ in range(sweeps):
        for j in range(a.shape[1]):
            has = a[:, j]
            tot, pos = np.bincount(b, w, nb), np.bincount(b[has], w[has], nb)
            ok = (pos > 0) & (tot - pos > 0)
            up = np.where(ok, share[j] * tot / np.maximum(pos, 1e-12), 1.0)
            down = np.where(ok, (1 - share[j]) * tot / np.maximum(tot - pos, 1e-12), 1.0)
            w = np.clip(w * np.where(has, up[b], down[b]), 1.0 / clip, clip)
    return w / w.mean()


def fit_readout(z, age, weights=None, covariates=None, keep=None, alpha: float = 0.01) -> dict:
    """Ridge read-out of the age from the features ``z`` [n, d], Eq. (3.1). The features are
    standardised with the fit sample's weighted statistics; the penalty, ``alpha`` times the
    weight sum, acts on the feature coefficients only. ``keep`` [n, m] are further inputs that
    are used at prediction too (the source); ``covariates`` [n, k] are inputs of the fit that
    :func:`apply_readout` sets to zero (the diagnosis labels of the cascade read-out, Eq. (3.2))."""
    z, age = np.asarray(z, float), np.asarray(age, float)
    w = np.ones(len(z)) if weights is None else np.asarray(weights, float)
    mu = (w[:, None] * z).sum(0) / w.sum()
    sd = np.sqrt((w[:, None] * (z - mu) ** 2).sum(0) / w.sum()) + 1e-8
    blocks = [np.zeros((len(z), 0)) if b is None else np.nan_to_num(np.asarray(b, float)).reshape(len(z), -1)
              for b in (keep, covariates)]
    d, m = z.shape[1], blocks[0].shape[1]
    X = np.column_stack([np.ones(len(z)), (z - mu) / sd] + blocks)
    pen = np.zeros(X.shape[1])
    pen[1:1 + d] = alpha * w.sum()
    pen[1 + d:] = 1e-8 * w.sum()                                    # keeps an all-zero column solvable
    beta = np.linalg.solve((X * w[:, None]).T @ X + np.diag(pen), (X * w[:, None]).T @ age)
    return {"mu": mu, "sd": sd, "intercept": float(beta[0]), "coef": beta[1:1 + d],
            "keep_coef": beta[1 + d:1 + d + m], "cov_coef": beta[1 + d + m:]}


def apply_readout(model: dict, z, keep=None) -> np.ndarray:
    out = model["intercept"] + ((np.asarray(z, float) - model["mu"]) / model["sd"]) @ model["coef"]
    if keep is not None and len(model["keep_coef"]):
        out = out + np.nan_to_num(np.asarray(keep, float)).reshape(len(out), -1) @ model["keep_coef"]
    return out


def fit_within(z, time, subjects, alpha: float = 1.0) -> dict:
    """Ridge read-out of the time within a person, Eq. (5.1): the features (standardised on the
    fit sample) and the time are centred on each person's own mean, so only the change between a
    person's recordings is fitted; people with one recording drop out. The returned model is
    applied with :func:`apply_readout` and gives the projection ``w . z`` (no intercept: the
    level of a within-person axis is not identified and is set by a calibration)."""
    z, t = np.asarray(z, float), np.asarray(time, float)
    mu, sd = z.mean(0), z.std(0) + 1e-8
    zs = (z - mu) / sd
    idx, n_sub = _subject_index(subjects)
    count = np.bincount(idx, minlength=n_sub)
    zc = zs - (_sums(idx, n_sub, zs) / count[:, None])[idx]
    tc = t - (np.bincount(idx, t, n_sub) / count)[idx]
    use = count[idx] >= 2
    gram = zc[use].T @ zc[use] + alpha * max(int(use.sum()), 1) * np.eye(z.shape[1])
    return {"mu": mu, "sd": sd, "intercept": 0.0, "coef": np.linalg.solve(gram, zc[use].T @ tc[use]),
            "keep_coef": np.zeros(0), "cov_coef": np.zeros(0)}


def within_sums(values, time, subjects):
    """Per person: sums of ``(v - mean v)(t - mean t)``, ``(t - mean t)^2`` and ``(v - mean v)^2``
    over the person's recordings, and the person index of every recording. The sums of a group of
    people give its within-person slope and correlation of ``values`` on ``time`` (Eq. (5.3))."""
    v, t = np.asarray(values, float), np.asarray(time, float)
    idx, n_sub = _subject_index(subjects)
    count = np.maximum(np.bincount(idx, minlength=n_sub), 1)
    vc = v - (np.bincount(idx, v, n_sub) / count)[idx]
    tc = t - (np.bincount(idx, t, n_sub) / count)[idx]
    return np.bincount(idx, vc * tc, n_sub), np.bincount(idx, tc * tc, n_sub), np.bincount(idx, vc * vc, n_sub), idx


def within_rate(values, time, subjects, groups: dict, compare=(), n_boot: int = 1000, seed: int = 0,
                min_span: float = 1.0, min_subjects: int = MIN_SUBJECTS) -> pd.DataFrame:
    """Within-person slope of ``values`` on ``time`` per group of people, Eq. (5.3): how much the
    value changes per year between the recordings of the same person.

    ``groups``: name -> boolean mask on recordings; a person is in a group when one of the
    person's recordings is. Only people whose recordings span at least ``min_span`` years count
    (``people``; ``n`` their recordings, ``years`` their mean span; ``r`` the correlation of the
    two centred quantities over those recordings). ``compare``: pairs of group
    names whose difference of slopes is added as a row ``a - b``. 95 % intervals from resampling
    people, the same samples for every group; groups under ``min_subjects`` people are left out."""
    svt, stt, svv, idx = within_sums(values, time, subjects)
    t = np.asarray(time, float)
    n_sub = len(svt)
    lo = np.full(n_sub, np.inf)
    hi = np.full(n_sub, -np.inf)
    np.minimum.at(lo, idx, t)
    np.maximum.at(hi, idx, t)
    span = hi - lo
    mult = _multiplicity(n_sub, n_boot, seed).astype(np.float64)
    rows, draws = [], {}
    for name, mask in groups.items():
        member = np.zeros(n_sub, bool)
        member[idx[np.asarray(mask, bool)]] = True
        member &= span >= min_span
        if member.sum() < min_subjects:
            continue
        boot = (mult[:, member] @ svt[member]) / np.maximum(mult[:, member] @ stt[member], 1e-12)
        draws[name] = boot
        rows.append({"group": name, "people": int(member.sum()), "n": int(member[idx].sum()),
                     "years": float(span[member].mean()), "slope": float(svt[member].sum() / stt[member].sum()),
                     "r": float(svt[member].sum() / np.sqrt(max(svv[member].sum() * stt[member].sum(), 1e-12))),
                     "slope_lo": float(np.quantile(boot, 0.025)), "slope_hi": float(np.quantile(boot, 0.975))})
    out = pd.DataFrame(rows)
    for a, b in compare:
        if a in draws and b in draws:
            point = out.set_index("group")["slope"]
            d = draws[a] - draws[b]
            rows.append({"group": f"{a} - {b}", "slope": float(point[a] - point[b]),
                         "slope_lo": float(np.quantile(d, 0.025)), "slope_hi": float(np.quantile(d, 0.975))})
    return pd.DataFrame(rows)


def within_tracking(values: dict, time, subjects, baseline: str, n_boot: int = 1000, seed: int = 0,
                    min_span: float = 1.0, min_subjects: int = MIN_SUBJECTS) -> pd.DataFrame:
    """How well each column of ``values`` (name -> [n]) follows the time within a person: the slope
    and the correlation of Eq. (5.3) over the people whose recordings span at least ``min_span``
    years, and their differences to the column ``baseline`` (``slope_vs``, ``r_vs``). 95 % intervals
    from resampling people, the same samples for every column, so the differences are paired."""
    t = np.asarray(time, float)
    idx, n_sub = _subject_index(subjects)
    lo, hi = np.full(n_sub, np.inf), np.full(n_sub, -np.inf)
    np.minimum.at(lo, idx, t)
    np.maximum.at(hi, idx, t)
    member = (hi - lo) >= min_span
    if member.sum() < min_subjects:
        return pd.DataFrame()
    mult = _multiplicity(n_sub, n_boot, seed).astype(np.float64)[:, member]
    stat = {}
    for name, v in values.items():
        svt, stt, svv, _ = within_sums(v, t, subjects)
        svt, stt, svv = svt[member], stt[member], svv[member]
        b_vt, b_tt, b_vv = mult @ svt, mult @ stt, mult @ svv
        stat[name] = (svt.sum() / stt.sum(), svt.sum() / np.sqrt(max(svv.sum() * stt.sum(), 1e-12)),
                      b_vt / np.maximum(b_tt, 1e-12), b_vt / np.sqrt(np.maximum(b_vv * b_tt, 1e-12)))
    q = lambda d: (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))   # noqa: E731
    rows = []
    for name, (slope, r, bs, br) in stat.items():
        base = stat[baseline]
        (s_lo, s_hi), (r_lo, r_hi) = q(bs), q(br)
        (ds_lo, ds_hi), (dr_lo, dr_hi) = q(bs - base[2]), q(br - base[3])
        rows.append({"readout": name, "people": int(member.sum()), "n": int(member[idx].sum()),
                     "slope": float(slope), "slope_lo": s_lo, "slope_hi": s_hi, "r": float(r), "r_lo": r_lo, "r_hi": r_hi,
                     "slope_vs": float(slope - base[0]), "slope_vs_lo": ds_lo, "slope_vs_hi": ds_hi,
                     "r_vs": float(r - base[1]), "r_vs_lo": dr_lo, "r_vs_hi": dr_hi})
    return pd.DataFrame(rows)


def person_parts(subjects, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Part 0..folds-1 of every row; all rows of a person are in one part."""
    people = np.unique(np.asarray(subjects).astype(str))
    part = pd.Series(np.random.default_rng(seed).permutation(len(people)) % folds, index=people)
    return part.reindex(np.asarray(subjects).astype(str)).to_numpy()


def cross_fit(fit, predict, parts: np.ndarray) -> np.ndarray:
    """Out-of-part values: for each part ``j``, ``predict(fit(rows not in j), rows in j)``.
    ``fit`` and ``predict`` take boolean row masks."""
    out = None
    for j in np.unique(parts):
        test = parts == j
        v = np.asarray(predict(fit(~test), test), float)
        if out is None:
            out = np.full((len(parts),) + v.shape[1:], np.nan)
        out[test] = v
    return out


class HealthyTrajectory:
    """The features as a function of the age among healthy people, Eq. (3.4):
    ``z = c_s + m1 a' + m2 a'^2 + e``, ``a' = (age - 50) / 20``, ``e ~ N(0, S)``, with one constant
    ``c_s`` per source, fitted on reference recordings after a projection of ``z`` onto its first
    ``n_components`` principal directions (of the fit sample); ``S`` is the residual covariance
    with ``shrink`` of its mean variance added to the diagonal.

    :meth:`locate` gives, per recording, the age whose trajectory point is closest in the metric
    of ``S`` (Eq. (3.5); a grid search over ``grid``) and the squared distance to that point
    divided by the number of components (Eq. (3.6); about 1 for a healthy recording)."""

    def __init__(self, n_components: int = 32, shrink: float = 0.1, grid=(0.0, 120.0, 0.25)):
        self.n_components, self.shrink, self.grid = n_components, shrink, grid

    def _sources(self, source, n):
        s = np.zeros(n, int) if source is None else np.searchsorted(self.sources_, np.asarray(source).astype(str))
        return np.eye(len(self.sources_))[s]

    def fit(self, z, age, source=None):
        z, age = np.asarray(z, float), np.asarray(age, float)
        self.sources_ = np.array(["all"]) if source is None else np.unique(np.asarray(source).astype(str))
        self.mu_ = z.mean(0)
        _, _, vt = np.linalg.svd(z - self.mu_, full_matrices=False)
        self.basis_ = vt[: self.n_components].T
        y = (z - self.mu_) @ self.basis_
        a = (age - 50.0) / 20.0
        A = np.column_stack([self._sources(source, len(a)), a, a * a])
        self.coef_, *_ = np.linalg.lstsq(A, y, rcond=None)              # [sources + 2, k]
        r = y - A @ self.coef_
        S = r.T @ r / max(len(r) - A.shape[1], 1)
        S = S + self.shrink * np.trace(S) / len(S) * np.eye(len(S))
        vals, vecs = np.linalg.eigh(S)
        self.whiten_ = vecs / np.sqrt(vals)                             # y @ whiten_ has unit covariance
        return self

    def locate(self, z, source=None):
        z = np.asarray(z, float)
        y = ((z - self.mu_) @ self.basis_ - self._sources(source, len(z)) @ self.coef_[:-2]) @ self.whiten_
        ages = np.arange(*self.grid)
        a = (ages - 50.0) / 20.0
        path = (a[:, None] * self.coef_[-2] + (a * a)[:, None] * self.coef_[-1]) @ self.whiten_   # [G, k]
        d2 = (y * y).sum(1)[:, None] - 2.0 * y @ path.T + (path * path).sum(1)[None, :]
        best = d2.argmin(1)
        return ages[best], d2[np.arange(len(y)), best] / y.shape[1]
