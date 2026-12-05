# %% [markdown]
# # Machine-Learning Sector Rotation: Can Gradient Boosting Beat Momentum?
# **AI for Finance - Final Capstone (Type A: Free Application)**
#
# **Question.** Every month, choose which 3 of 10 US industries to hold. Does a gradient-boosting
# model, trained only on information available at the time, deliver a higher *net-of-cost* Sharpe
# ratio than passive investing, a classic momentum rule, and a simple linear model?
#
# **Data.** Kenneth R. French Data Library: 10 Industry Portfolios (value-weighted, monthly) and the
# Fama/French 3 factors (for the risk-free rate). July 1926 - September 2026.
#
# **Design choices were fixed before looking at any out-of-sample result** (see `CFG` below).
# Nothing in this notebook was tuned on the out-of-sample period.
#
# **How to run:** `Runtime > Run all`. Takes roughly 5-10 minutes. All tables go to `outputs/tables`,
# all figures to `outputs/figures`, and every headline number to `outputs/results.json`.

# %% Setup
import io
import json
import time
import urllib.request
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
T_START = time.time()

# ---------------------------------------------------------------------------------------------
# Configuration. Every choice that could affect the results lives here, in one place.
# ---------------------------------------------------------------------------------------------
CFG = dict(
    end_data="2026-09",          # data vintage used in the manuscript (CRSP 202609 release)
    oos_start="1950-01",         # first month we trade; everything before is training history
    top_n=3,                     # hold the 3 industries with the highest predicted return
    cost_bps=10,                 # one-way trading cost, basis points of value traded
    cost_grid_bps=[0, 10, 25, 50, 100],
    top_n_grid=[2, 3, 4, 5],
    cv_block_months=48,          # inner time-series CV: 3 validation blocks of 4 years each
    cv_folds=3,
    hgb_grid=dict(max_depth=[2, 3], max_iter=[40, 120]),
    ridge_grid=[10, 100, 1000, 10000],   # penalty strengths tried for the regularised linear benchmark
    hgb_fixed=dict(learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0,
                   early_stopping=False,   # IMPORTANT: sklearn's default would use a RANDOM validation split
                   random_state=0),
    boot_B=5000, boot_block=12,  # circular block bootstrap for Sharpe-ratio differences
    nw_lags=6,                   # Newey-West lags for factor-regression alphas
    n_random=1000,               # random top-3 portfolios for the "no skill" placebo
    perm_repeats=3,
    seed=42,
    refresh_from_web=False,      # False = use the pinned snapshot in data/ (recommended for reproducibility)
)
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
IND_ZIP, FAC_ZIP = "10_Industry_Portfolios_CSV.zip", "F-F_Research_Data_Factors_CSV.zip"
SNAPSHOT_URL = "https://raw.githubusercontent.com/nmouawadIE/ml-sector-rotation/main/data/"   # pinned snapshot in the public repository

DATA, OUT = Path("data"), Path("outputs")
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
RESULTS = {}   # headline numbers, written to outputs/results.json at the end

# %% [markdown]
# ## 1. Data
# The French library revises and extends its files every month, so re-downloading later would change
# the results. We therefore ship a **pinned snapshot** (`data/*.csv`, CRSP 202609 vintage) and cap the
# sample at `end_data`. Set `refresh_from_web=True` to re-download from the original source instead.

# %% Data loading
def _parse_block(lines, header_idx):
    """Read one French-library table: a header line followed by rows 'YYYYMM, v1, v2, ...'."""
    cols = [c.strip() for c in lines[header_idx].split(",")][1:]
    rows = []
    for ln in lines[header_idx + 1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts[0]) != 6 or not parts[0].isdigit():
            break                                   # blank line or next section ends the block
        rows.append([int(parts[0])] + [float(x) for x in parts[1:1 + len(cols)]])
    df = pd.DataFrame(rows, columns=["date"] + cols)
    df[cols] = df[cols].where(df[cols] > -99)       # -99.99 / -999 are the library's missing flags
    return df


def parse_french_csv(text, kind):
    lines = text.splitlines()
    if kind == "industry":
        h = next(i for i, l in enumerate(lines) if "Average Value Weighted Returns -- Monthly" in l) + 1
    else:
        h = next(i for i, l in enumerate(lines) if l.replace(" ", "").startswith(",Mkt-RF"))
    return _parse_block(lines, h)


def download_french():
    out = []
    for name, kind in [(IND_ZIP, "industry"), (FAC_ZIP, "factors")]:
        raw = urllib.request.urlopen(FRENCH + name, timeout=60).read()
        zf = zipfile.ZipFile(io.BytesIO(raw))
        text = zf.read(zf.namelist()[0]).decode("latin-1")
        out.append(parse_french_csv(text, kind))
    return out


def load_data():
    ind_p, fac_p = DATA / "ind10_vw_monthly.csv", DATA / "ff3_monthly.csv"
    if not CFG["refresh_from_web"] and not (ind_p.exists() and fac_p.exists()):
        # Notebook opened without the repository's data/ folder (for example straight from GitHub into Colab):
        # fetch the same pinned snapshot from the public repository, so the results stay identical.
        print("data/ not found next to the notebook: fetching the pinned snapshot from GitHub ...")
        try:
            DATA.mkdir(exist_ok=True)
            for p in (ind_p, fac_p):
                p.write_bytes(urllib.request.urlopen(SNAPSHOT_URL + p.name, timeout=60).read())
        except Exception as err:
            print("Could not fetch the snapshot from GitHub:", err)
            for p in (ind_p, fac_p):
                if p.exists():
                    p.unlink()
    if CFG["refresh_from_web"] or not (ind_p.exists() and fac_p.exists()):
        print("Downloading from Kenneth French's data library ...")
        try:
            ind, fac = download_french()
        except Exception as err:
            raise RuntimeError("Could not download the data. Upload the repository's data/ folder "
                               "(ind10_vw_monthly.csv and ff3_monthly.csv) next to this notebook and run again.") from err
    else:
        print("Using pinned snapshot in data/ (CRSP 202609 vintage)")
        ind, fac = pd.read_csv(ind_p), pd.read_csv(fac_p)
    for df in (ind, fac):
        df.index = pd.PeriodIndex(df.pop("date").astype(str), freq="M")
    end = pd.Period(CFG["end_data"], "M")
    ind, fac = ind.loc[:end], fac.loc[:end]
    # ---- data-quality checks (fail loudly rather than silently) ----
    assert ind.shape[1] == 10 and not ind.isna().any().any() and not fac.isna().any().any()
    assert (ind.index == fac.index).all(), "industry and factor dates differ"
    assert len(pd.period_range(ind.index[0], ind.index[-1], freq="M")) == len(ind), "gaps in monthly index"
    return ind / 100.0, fac / 100.0     # percent -> decimal


ind, fac = load_data()
N_IND = ind.shape[1]
mkt_tot = fac["Mkt-RF"] + fac["RF"]     # total return on the US market (value-weighted)
print(f"{ind.shape[0]} months, {ind.index[0]} to {ind.index[-1]}, {N_IND} industries: {list(ind.columns)}")

# %% [markdown]
# ## 2. Features and target (no look-ahead)
# At the end of month *t* we know returns up to *t*. Features use only those. The **target** is the
# *next* month's return minus the cross-sectional average of that month, i.e. how much better or
# worse than the average industry. This removes market timing and focuses the model on the question
# that matters for rotation: *which industries beat the others?*
#
# | Feature | Meaning |
# |---|---|
# | `mom_1` | last month's return (short-term reversal) |
# | `mom_3`, `mom_6` | cumulative return over 3 and 6 months |
# | `mom_12_1` | return over months t-11..t-1, skipping the latest month (classic momentum) |
# | `vol_12` | standard deviation of the last 12 monthly returns |
# | `xs_rank_mom_12_1` | industry's momentum rank among the 10 industries (0-1) |
# | `mkt_ret_12`, `mkt_vol_12` | market's 12-month return and volatility (regime context) |

# %% Features
def build_features(ret, mkt):
    lr = np.log1p(ret)
    f = {
        "mom_1": ret,
        "mom_3": np.expm1(lr.rolling(3).sum()),
        "mom_6": np.expm1(lr.rolling(6).sum()),
    }
    mom121 = np.expm1(lr.shift(1).rolling(11).sum())
    f["mom_12_1"] = mom121
    f["vol_12"] = ret.rolling(12).std()
    f["xs_rank_mom_12_1"] = mom121.rank(axis=1, pct=True)
    lm = np.log1p(mkt)
    for name, s in [("mkt_ret_12", np.expm1(lm.rolling(12).sum())), ("mkt_vol_12", mkt.rolling(12).std())]:
        f[name] = pd.DataFrame(np.repeat(s.values[:, None], ret.shape[1], axis=1), index=ret.index, columns=ret.columns)
    names = list(f)
    return np.stack([f[k].values for k in names], axis=2), names      # (T, N, F)


F, FEAT = build_features(ind, mkt_tot)
nxt = ind.shift(-1)
Y = nxt.sub(nxt.mean(axis=1), axis=0).values                          # relative next-month return
T = len(ind)
valid_t = (~np.isnan(F).any(axis=(1, 2))) & (~np.isnan(Y).any(axis=1))
print("features:", FEAT)
print(f"usable formation months: {valid_t.sum()} (first {ind.index[np.argmax(valid_t)]}, last {ind.index[np.where(valid_t)[0][-1]]})")


# ---- unit test: features at time t must not change if the future is altered ----
def test_no_lookahead():
    t0 = ind.index.get_loc(pd.Period("1985-06", "M"))
    ret_alt, mkt_alt = ind.copy(), mkt_tot.copy()
    rng = np.random.default_rng(0)
    ret_alt.iloc[t0 + 1:] = rng.normal(0.0, 0.1, ret_alt.iloc[t0 + 1:].shape)   # scramble the entire future
    mkt_alt.iloc[t0 + 1:] = rng.normal(0.0, 0.1, len(mkt_alt) - t0 - 1)
    F_alt, _ = build_features(ret_alt, mkt_alt)
    assert np.allclose(F[: t0 + 1], F_alt[: t0 + 1], equal_nan=True), "LOOK-AHEAD LEAK in features"
    print("PASS  no-look-ahead test: scrambling all data after 1985-06 leaves every feature up to 1985-06 unchanged")


test_no_lookahead()

# %% [markdown]
# ## 3. Models and walk-forward validation
# * **Gradient boosting** (`HistGradientBoostingRegressor`): many small decision trees, each correcting the
#   errors of the previous ones. Captures non-linear effects and interactions (e.g. momentum matters
#   differently in calm vs. volatile markets).
# * **Linear regression (OLS)**: same features, same training windows - the "simpler model" the rubric asks for.
# * **Momentum 12-1**: a rule with no estimation - hold the 3 industries with the best past return.
# * **Last-month winners**: hold the 3 industries with the best return last month (added after a first run showed
#   `mom_1` is the strongest single signal; it only makes the benchmark set *harder* for the ML model).
#
# **Walk-forward protocol.** Each January we re-train on *all* data whose outcome was already known
# (expanding window) and use that model for the next 12 months. Inside each training window the
# hyper-parameters are chosen by **time-series cross-validation** (3 blocks of 4 years, always training on
# the past and validating on the future, scored by rank correlation between prediction and outcome).
# `early_stopping=False` matters: scikit-learn's default would otherwise carve out a *random* validation set.

# %% Walk-forward engine
def rank_ic(pred, real):
    """Monthly Spearman rank correlation across industries (the 'information coefficient')."""
    rp, rr = rankdata(pred, axis=1), rankdata(real, axis=1)
    rp = rp - rp.mean(1, keepdims=True)
    rr = rr - rr.mean(1, keepdims=True)
    return (rp * rr).sum(1) / np.sqrt((rp ** 2).sum(1) * (rr ** 2).sum(1))


def rows(ts):
    """Stack the (industry x feature) panel for formation months `ts` into a flat design matrix."""
    return F[ts].reshape(-1, F.shape[2]), Y[ts].reshape(-1)


def make_hgb(depth, iters):
    return HistGradientBoostingRegressor(max_depth=depth, max_iter=iters, **CFG["hgb_fixed"])


def make_ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def cv_score(train_ts, make_model, v_end):
    """Mean rank-IC over 3 expanding-window validation blocks that all lie inside the training window."""
    B, K = CFG["cv_block_months"], CFG["cv_folds"]
    scores = []
    for k in range(K):
        v_first = v_end + 1 - (K - k) * B
        val_ts = train_ts[(train_ts >= v_first) & (train_ts < v_first + B)]
        fit_ts = train_ts[train_ts <= v_first - 1]            # only rows whose outcome was known at v_first
        Xf, yf = rows(fit_ts)
        m = make_model().fit(Xf, yf)
        Xv = F[val_ts].reshape(-1, F.shape[2])
        pv = m.predict(Xv).reshape(len(val_ts), N_IND)
        scores.append(rank_ic(pv, Y[val_ts]).mean())
    return float(np.mean(scores))


oos_first_t = ind.index.get_loc(pd.Period(CFG["oos_start"], "M")) - 1       # formation month Dec-1949
pred_gbm = np.full((T, N_IND), np.nan)
pred_ols = np.full((T, N_IND), np.nan)
pred_ridge = np.full((T, N_IND), np.nan)
chosen_ridge = []
chosen, perm_imp, perm_n = [], np.zeros(len(FEAT)), 0
rng_perm = np.random.default_rng(CFG["seed"])
years = range(pd.Period(CFG["oos_start"], "M").year, ind.index[-1].year + 1)

print(f"Walk-forward: {len(years)} annual refits ({years[0]}-{years[-1]}) ...")
t0 = time.time()
for Yr in years:
    j = ind.index.get_loc(pd.Period(f"{Yr}-01", "M"))       # first holding month of the year
    v_end = j - 2                                           # last formation month whose outcome is known on Dec 31 of Yr-1
    train_ts = np.where(valid_t & (np.arange(T) <= v_end))[0]
    test_ts = np.array([t for t in range(j - 1, min(j + 11, T - 1)) if valid_t[t]])
    if len(test_ts) == 0:
        continue
    # leakage guard: the outcome month of every training row must be strictly before the first month this model trades
    assert train_ts.max() + 1 < j, "training window overlaps the test year"
    assert test_ts.min() + 1 >= j, "test rows must hold in the test year"
    # --- hyper-parameter selection by inner time-series CV (uses ONLY the training window) ---
    grid = [(d, it) for d in CFG["hgb_grid"]["max_depth"] for it in CFG["hgb_grid"]["max_iter"]]
    sc = [cv_score(train_ts, lambda d=d, it=it: make_hgb(d, it), v_end) for d, it in grid]
    d_best, it_best = grid[int(np.argmax(sc))]
    chosen.append((Yr, d_best, it_best))
    # --- final fit on the whole training window, predict the next 12 months ---
    Xtr, ytr = rows(train_ts)
    gbm = make_hgb(d_best, it_best).fit(Xtr, ytr)
    ols = LinearRegression().fit(Xtr, ytr)
    r_sc = [cv_score(train_ts, lambda a=a: make_ridge(a), v_end) for a in CFG["ridge_grid"]]   # same inner time-series CV
    a_best = CFG["ridge_grid"][int(np.argmax(r_sc))]
    chosen_ridge.append(a_best)
    ridge = make_ridge(a_best).fit(Xtr, ytr)
    Xte = F[test_ts].reshape(-1, F.shape[2])
    pg = gbm.predict(Xte).reshape(len(test_ts), N_IND)
    pred_gbm[test_ts] = pg
    pred_ols[test_ts] = ols.predict(Xte).reshape(len(test_ts), N_IND)
    pred_ridge[test_ts] = ridge.predict(Xte).reshape(len(test_ts), N_IND)
    # --- permutation importance on this year's out-of-sample rows (drop in rank-IC when a feature is shuffled) ---
    base = rank_ic(pg, Y[test_ts]).mean()
    for fi in range(len(FEAT)):
        drops = []
        for _ in range(CFG["perm_repeats"]):
            Xp = Xte.copy()
            Xp[:, fi] = Xp[rng_perm.permutation(len(Xp)), fi]
            drops.append(base - rank_ic(gbm.predict(Xp).reshape(len(test_ts), N_IND), Y[test_ts]).mean())
        perm_imp[fi] += np.mean(drops)
    perm_n += 1
    if Yr % 10 == 0:
        print(f"  {Yr}: train rows={len(Xtr):6d}  chosen depth={d_best} iters={it_best}  ({time.time() - t0:.0f}s)")
perm_imp /= perm_n

print(f"Done in {time.time() - t0:.0f}s. Chosen GBM configs: {Counter((d, i) for _, d, i in chosen)}; chosen ridge penalties: {Counter(chosen_ridge)}")

# %% [markdown]
# ## 4. Portfolios, costs and benchmarks
# Each month the strategy holds the top-3 industries with equal weights. **Transaction costs** are charged on
# the value actually traded at each rebalance: `cost = c x sum|w_new - w_drifted|`, where `w_drifted` are last
# month's weights after price changes. Default `c` = 10 bps per unit traded (stress-tested up to 100 bps).
# The first month carries no cost for any strategy. Benchmarks bear the same cost model.

# %% Portfolio construction
oos_t = np.arange(oos_first_t, T - 1)                    # formation months; holding month is t+1
hold_idx = oos_t + 1
hold_dates = ind.index[hold_idx]
R = ind.values[hold_idx]                                  # realised returns of the 10 industries in the holding month
RF = fac["RF"].values[hold_idx]
MKT = mkt_tot.values[hold_idx]
assert not np.isnan(pred_gbm[oos_t]).any() and not np.isnan(pred_ols[oos_t]).any() and not np.isnan(pred_ridge[oos_t]).any()


def topn_weights(score, n):
    idx = np.argsort(-score, axis=-1, kind="stable")[..., :n]
    W = np.zeros_like(score)
    np.put_along_axis(W, idx, 1.0 / n, axis=-1)
    return W


def net_returns(W, R, c):
    """Works on (T,N) or (S,T,N). Returns net return, gross return, turnover (sum of |trades|)."""
    gross = (W * R).sum(-1)
    drift = W * (1 + R) / (1 + gross)[..., None]
    turn = np.zeros_like(gross)
    turn[..., 1:] = np.abs(W[..., 1:, :] - drift[..., :-1, :]).sum(-1)
    return gross - c * turn, gross, turn


def weights_for(name, n=None):
    n = n or CFG["top_n"]
    if name == "GBM (ML)":
        return topn_weights(pred_gbm[oos_t], n)
    if name == "OLS (linear)":
        return topn_weights(pred_ols[oos_t], n)
    if name == "Ridge (linear)":
        return topn_weights(pred_ridge[oos_t], n)
    if name == "Momentum 12-1":
        return topn_weights(F[oos_t][:, :, FEAT.index("mom_12_1")], n)
    if name == "Last-month winners":
        return topn_weights(F[oos_t][:, :, FEAT.index("mom_1")], n)
    if name == "Equal-weight":
        return np.full((len(oos_t), N_IND), 1.0 / N_IND)
    raise KeyError(name)


STRATS = ["GBM (ML)", "Ridge (linear)", "OLS (linear)", "Momentum 12-1", "Last-month winners", "Equal-weight"]
ALL = STRATS + ["Market (VW)"]


def run_all(c, n=None):
    out = {}
    for s in STRATS:
        out[s] = net_returns(weights_for(s, n), R, c)
    out["Market (VW)"] = (MKT.copy(), MKT.copy(), np.zeros_like(MKT))   # buy-and-hold index, no trading
    return out


c_base = CFG["cost_bps"] / 1e4
runs = run_all(c_base)


def perf(net, gross, turn):
    ex = net - RF
    wealth = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    return {
        "CAGR (net)": wealth[-1] ** (12 / len(net)) - 1,
        "Volatility": ex.std(ddof=1) * np.sqrt(12),
        "Sharpe (net)": ex.mean() / ex.std(ddof=1) * np.sqrt(12),
        "Sharpe (gross)": (gross - RF).mean() / (gross - RF).std(ddof=1) * np.sqrt(12),
        "Max drawdown": (wealth / peak - 1).min(),
        "Worst month": net.min(),
        "Turnover (1-way, p.a.)": turn.mean() * 12 / 2,
        "Cost drag (p.a.)": (gross - net).mean() * 12,
    }


tab_main = pd.DataFrame({s: perf(*runs[s]) for s in ALL}).T
print(f"\nOut-of-sample {hold_dates[0]} to {hold_dates[-1]} ({len(hold_dates)} months), net of {CFG['cost_bps']} bps one-way costs\n")
print(tab_main.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_main.to_csv(OUT / "tables" / "table1_main_performance.csv")
RESULTS["main"] = tab_main.round(5).to_dict("index")
RESULTS["oos"] = dict(first=str(hold_dates[0]), last=str(hold_dates[-1]), months=int(len(hold_dates)))

# %% [markdown]
# ## 5. Is the difference real? Statistical checks
# 1. **Bootstrap**: resample months in blocks of 12 (keeps volatility clustering) 5,000 times and recompute the
#    *difference* in net Sharpe ratios between GBM and each benchmark.
# 2. **Factor alpha**: regress net excess returns on the Fama-French market, size and value factors
#    (Newey-West standard errors). Concentrated top-3 portfolios tilt towards risk, so we check whether
#    anything is left after paying for that. (The 3 factors do not include a momentum factor, so a momentum-based strategy is *expected* to show alpha here.)
# 3. **Information coefficient (IC)**: how well does each model rank industries, regardless of trading?
# 4. **Placebo**: 1,000 portfolios that pick 3 random industries each month, under the same costs.

# %% Statistical checks
rng = np.random.default_rng(CFG["seed"])


def sharpe(ex, axis=-1):
    return ex.mean(axis) / ex.std(axis, ddof=1) * np.sqrt(12)


def boot_diff(a_ex, b_ex, B, L, rng):
    n = len(a_ex)
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(B, nb))
    idx = ((starts[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(B, -1)[:, :n]
    d = sharpe(a_ex[idx]) - sharpe(b_ex[idx])
    return d


ml_ex = runs["GBM (ML)"][0] - RF
boot_rows = {}
for b in ["Ridge (linear)", "OLS (linear)", "Momentum 12-1", "Last-month winners", "Equal-weight", "Market (VW)"]:
    b_ex = runs[b][0] - RF
    d = boot_diff(ml_ex, b_ex, CFG["boot_B"], CFG["boot_block"], rng)
    boot_rows[b] = {"Sharpe diff (GBM - bench)": sharpe(ml_ex) - sharpe(b_ex),
                    "95% CI low": np.percentile(d, 2.5), "95% CI high": np.percentile(d, 97.5),
                    "Boot P(diff<=0)": (d <= 0).mean()}
tab_boot = pd.DataFrame(boot_rows).T
print("\nBlock-bootstrap of net Sharpe differences (GBM minus benchmark):\n")
print(tab_boot.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_boot.to_csv(OUT / "tables" / "table2_bootstrap_sharpe_diff.csv")
RESULTS["bootstrap"] = tab_boot.round(5).to_dict("index")


def ols_nw(y, X, lags):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X1, y, rcond=None)[0]
    e = y - X1 @ beta
    Xe = X1 * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        G = Xe[l:].T @ Xe[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X1.T @ X1)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    return beta, se


fac_o = fac.iloc[hold_idx]
Xf = fac_o[["Mkt-RF", "SMB", "HML"]].values
alpha_rows = {}
for s in STRATS:          # the market itself is excluded: regressing it on its own factor is degenerate (zero residual)
    beta, se = ols_nw(runs[s][0] - RF, Xf, CFG["nw_lags"])
    alpha_rows[s] = {"Alpha (% p.a.)": beta[0] * 12 * 100, "t-stat": beta[0] / se[0],
                     "Beta Mkt": beta[1], "Beta SMB": beta[2], "Beta HML": beta[3]}
tab_alpha = pd.DataFrame(alpha_rows).T
print("\nFama-French 3-factor regression of net excess returns (Newey-West t-stats):\n")
print(tab_alpha.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_alpha.to_csv(OUT / "tables" / "table3_factor_alpha.csv")
RESULTS["alpha"] = tab_alpha.round(5).to_dict("index")

ic = {"GBM (ML)": rank_ic(pred_gbm[oos_t], Y[oos_t]), "Ridge (linear)": rank_ic(pred_ridge[oos_t], Y[oos_t]),
      "OLS (linear)": rank_ic(pred_ols[oos_t], Y[oos_t]),
      "Momentum 12-1": rank_ic(F[oos_t][:, :, FEAT.index("mom_12_1")], Y[oos_t]),
      "Last-month winners": rank_ic(F[oos_t][:, :, FEAT.index("mom_1")], Y[oos_t])}
tab_ic = pd.DataFrame({k: {"Mean IC": v.mean(), "IC t-stat": v.mean() / (v.std(ddof=1) / np.sqrt(len(v))),
                           "% months IC>0": (v > 0).mean() * 100} for k, v in ic.items()}).T
print("\nInformation coefficient (rank correlation of prediction vs. next-month relative return):\n")
print(tab_ic.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_ic.to_csv(OUT / "tables" / "table4_information_coefficient.csv")
RESULTS["ic"] = tab_ic.round(5).to_dict("index")

# --- forecast accuracy, in the course's own terms: out-of-sample R-squared and Diebold-Mariano tests (Sessions 3 and 5) ---
# Benchmark forecast = the expanding historical mean of each industry's relative return, i.e. the "simple forecast available at the time".
Yv = np.where(valid_t[:, None], Y, 0.0)
cum_sum, cum_cnt = np.cumsum(Yv, axis=0), np.cumsum(valid_t)
hist_mean = np.full_like(Y, np.nan)
hist_mean[1:] = cum_sum[:-1] / np.maximum(cum_cnt[:-1], 1)[:, None]      # uses only outcomes already known at month t
sq_err = lambda pred: (Y[oos_t] - pred[oos_t]) ** 2                         # (months, industries)
sse_hist = sq_err(hist_mean)


def dm_stat(d, lags):
    """Diebold-Mariano: t-statistic of the mean loss differential d (>0 = first forecast more accurate), HAC standard error."""
    d = d - 0.0
    n, mu = len(d), d.mean()
    u = d - mu
    var = (u @ u) / n + 2 * sum((1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n for l in range(1, lags + 1))
    return mu / np.sqrt(var / n)


preds = {"GBM (ML)": pred_gbm, "Ridge (linear)": pred_ridge, "OLS (linear)": pred_ols}
acc = {}
for k, pr in preds.items():
    acc[k] = {"OOS R2 vs hist. mean (%)": (1 - sq_err(pr).sum() / sse_hist.sum()) * 100,
              "DM t-stat vs hist. mean": dm_stat(sse_hist.mean(1) - sq_err(pr).mean(1), CFG["nw_lags"]),
              "DM t-stat vs GBM (>0 = GBM better)": dm_stat(sq_err(pr).mean(1) - sq_err(pred_gbm).mean(1), CFG["nw_lags"]) if k != "GBM (ML)" else np.nan}
tab_acc = pd.DataFrame(acc).T
print("\nForecast accuracy of next-month relative returns (out-of-sample R-squared and Diebold-Mariano tests):\n")
print(tab_acc.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_acc.to_csv(OUT / "tables" / "table11_forecast_accuracy.csv")
RESULTS["forecast_accuracy"] = tab_acc.round(5).to_dict("index")

# placebo: random top-3 each month, same costs
rand_net, rand_gross = [], []
for _ in range(CFG["n_random"] // 250):
    Wr = topn_weights(rng.random((250, len(oos_t), N_IND)), CFG["top_n"])
    net_r, gross_r, _ = net_returns(Wr, R, c_base)
    rand_net.append(sharpe(net_r - RF[None, :]))
    rand_gross.append(sharpe(gross_r - RF[None, :]))
rand_net, rand_gross = np.concatenate(rand_net), np.concatenate(rand_gross)
ml_sh_net, ml_sh_gross = sharpe(ml_ex), sharpe(runs["GBM (ML)"][1] - RF)
RESULTS["placebo"] = dict(
    net=dict(mean_random=float(rand_net.mean()), p95=float(np.percentile(rand_net, 95)), ml=float(ml_sh_net),
             ml_percentile=float((rand_net < ml_sh_net).mean() * 100)),
    gross=dict(mean_random=float(rand_gross.mean()), p95=float(np.percentile(rand_gross, 95)), ml=float(ml_sh_gross),
               ml_percentile=float((rand_gross < ml_sh_gross).mean() * 100)))
print(f"\nPlacebo (1,000 random top-3 portfolios):")
print(f"  net of costs : random mean Sharpe {rand_net.mean():.3f}, 95th pct {np.percentile(rand_net, 95):.3f}; GBM {ml_sh_net:.3f} beats {(rand_net < ml_sh_net).mean() * 100:.1f}%")
print(f"  before costs : random mean Sharpe {rand_gross.mean():.3f}, 95th pct {np.percentile(rand_gross, 95):.3f}; GBM {ml_sh_gross:.3f} beats {(rand_gross < ml_sh_gross).mean() * 100:.1f}%")

# %% [markdown]
# ## 6. Robustness: time periods, crises, costs, portfolio size

# %% Robustness
def period_table(masks):
    out = {}
    for label, m in masks.items():
        row = {}
        for s in ALL:
            net = runs[s][0][m]
            ex = net - RF[m]
            row[s] = sharpe(ex) if m.sum() > 12 else np.nan
        out[label] = row
    return pd.DataFrame(out).T


yr = np.array([p.year for p in hold_dates])
decades = {f"{d}s": (yr >= d) & (yr < d + 10) for d in range(1950, 2030, 10)}
halves = {"1950-1987": yr <= 1987, "1988-2026": yr >= 1988}
# "Excl. 2020s" was added after the first run, when the growth chart showed the ML line separating only late in the sample
tab_dec = period_table({**decades, **halves, "Excl. 2020s": yr < 2020, "Full OOS": np.ones(len(yr), bool)})
print("\nNet Sharpe ratio by sub-period:\n")
print(tab_dec.to_string(float_format=lambda v: f"{v:7.2f}"))
tab_dec.to_csv(OUT / "tables" / "table5_sharpe_by_period.csv")
RESULTS["by_period"] = tab_dec.round(4).to_dict("index")

CRISES = {
    "1973-74 bear market": ("1973-01", "1974-12"),
    "Oct-1987 crash (Aug-Dec)": ("1987-08", "1987-12"),
    "Dot-com bust": ("2000-03", "2002-09"),
    "Global financial crisis": ("2007-10", "2009-03"),
    "COVID crash (Feb-Apr 2020)": ("2020-02", "2020-04"),
    "2022 rate shock": ("2022-01", "2022-12"),
}
crisis_rows = {}
for label, (a, b) in CRISES.items():
    m = (hold_dates >= pd.Period(a, "M")) & (hold_dates <= pd.Period(b, "M"))
    crisis_rows[label] = {s: np.prod(1 + runs[s][0][m]) - 1 for s in ALL}
tab_cris = pd.DataFrame(crisis_rows).T
print("\nCumulative net return during crisis windows (windows fixed in advance):\n")
print(tab_cris.to_string(float_format=lambda v: f"{v * 100:8.1f}%"))
tab_cris.to_csv(OUT / "tables" / "table6_crisis_returns.csv")
RESULTS["crises"] = tab_cris.round(4).to_dict("index")

# cost sensitivity + break-even cost vs momentum
cost_curve = {}
fine = np.arange(0, 151, 1)
for s in STRATS:
    W = weights_for(s)
    cost_curve[s] = np.array([sharpe(net_returns(W, R, cb / 1e4)[0] - RF) for cb in fine])
cost_curve["Market (VW)"] = np.full(len(fine), sharpe(MKT - RF))
tab_cost = pd.DataFrame({s: {f"{cb} bps": cost_curve[s][cb] for cb in CFG["cost_grid_bps"]} for s in ALL}).T
print("\nNet Sharpe ratio vs. one-way trading cost:\n")
print(tab_cost.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_cost.to_csv(OUT / "tables" / "table7_cost_sensitivity.csv")
RESULTS["cost_sensitivity"] = tab_cost.round(4).to_dict("index")


def breakeven(a, b):
    d = a - b
    sign_change = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    return float(fine[sign_change[0]]) if len(sign_change) else None


RESULTS["breakeven_bps"] = {b: breakeven(cost_curve["GBM (ML)"], cost_curve[b])
                            for b in ["Momentum 12-1", "Last-month winners", "Ridge (linear)", "OLS (linear)", "Equal-weight", "Market (VW)"]}
print("Cost (bps, one-way) at which the GBM's and the benchmark's net Sharpe ratios cross, i.e. where their ranking flips (None = no crossing in 0-150).")
print("Which of the two is ahead on each side of the crossing is shown by the cost-sensitivity table above:", RESULTS["breakeven_bps"])

# portfolio-size sensitivity
topn_rows = {}
for n in CFG["top_n_grid"]:
    topn_rows[f"top-{n}"] = {s: sharpe(net_returns(weights_for(s, n), R, c_base)[0] - RF) for s in ["GBM (ML)", "Ridge (linear)", "OLS (linear)", "Momentum 12-1", "Last-month winners"]}
tab_topn = pd.DataFrame(topn_rows).T
print("\nNet Sharpe ratio vs. number of industries held:\n")
print(tab_topn.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_topn.to_csv(OUT / "tables" / "table8_topn_sensitivity.csv")
RESULTS["topn_sensitivity"] = tab_topn.round(4).to_dict("index")

# direction of each single signal: rank-IC of the raw feature on its own (positive = higher value -> higher next-month relative return)
single = {}
for fi, name in enumerate(FEAT):
    if name.startswith("mkt_"):
        continue                                        # market-wide features are identical across industries: no ranking content
    v = rank_ic(F[oos_t][:, :, fi], Y[oos_t])
    single[name] = {"Mean IC": v.mean(), "IC t-stat": v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))}
tab_single = pd.DataFrame(single).T
print("\nSingle-signal rank-IC (out-of-sample, descriptive; sign shows direction of the effect):\n")
print(tab_single.to_string(float_format=lambda v: f"{v:8.3f}"))
tab_single.to_csv(OUT / "tables" / "table10_single_signal_ic.csv")
RESULTS["single_signal_ic"] = tab_single.round(5).to_dict("index")

# feature importance
imp = pd.Series(perm_imp, index=FEAT).sort_values(ascending=False)
print("\nPermutation importance (mean drop in rank-IC when the feature is shuffled; averaged over all annual refits):\n")
print(imp.to_string(float_format=lambda v: f"{v:9.5f}"))
imp.to_csv(OUT / "tables" / "table9_feature_importance.csv", header=["importance"])
RESULTS["importance"] = imp.round(6).to_dict()

# partial dependence of the final model (Sessions 3 and 5): HOW does the forecast respond to each key input?
rng_pd = np.random.default_rng(CFG["seed"])
X_all = F[valid_t].reshape(-1, F.shape[2])
X_pd = X_all[rng_pd.choice(len(X_all), 4000, replace=False)]
pdp = {}
for fname in ["xs_rank_mom_12_1", "mom_1"]:
    fi = FEAT.index(fname)
    grid_vals = np.unique(np.percentile(X_all[:, fi], np.linspace(2, 98, 25)))
    curve = []
    for gv in grid_vals:
        Xg = X_pd.copy()
        Xg[:, fi] = gv                                           # fix one input, keep all others as observed
        curve.append(gbm.predict(Xg).mean() * 1e4)             # average forecast, in basis points per month
    pdp[fname] = (grid_vals, np.array(curve))
RESULTS["partial_dependence"] = {k: dict(x=[round(float(v), 4) for v in g], bps=[round(float(c), 3) for c in cv]) for k, (g, cv) in pdp.items()}
for k, (g, cv) in pdp.items():
    print(f"\nPartial dependence of the final model on {k}: forecast moves from {cv[0]:.1f} to {cv[-1]:.1f} bps/month across the 2nd-98th percentile")
    pd.DataFrame({k: g, "avg_forecast_bps": cv}).to_csv(OUT / "tables" / f"table12_partial_dependence_{k}.csv", index=False)
RESULTS["chosen_hyperparams"] = {f"depth={d},iters={i}": c for (d, i), c in Counter((d, i) for _, d, i in chosen).items()}
RESULTS["chosen_ridge_penalty"] = {str(a): c for a, c in Counter(chosen_ridge).items()}

# %% [markdown]
# ## 7. Figures
# Colour code: **blue = GBM (ML)**, orange = momentum 12-1, yellow = last-month winners, aqua = OLS, grays = passive benchmarks.

# %% Figures
BLUE, ORANGE, AQUA, GRAY_D, GRAY_L = "#257de0", "#f47230", "#00b894", "#666666", "#9c9c9c"
STYLE = {"GBM (ML)": dict(color=BLUE, lw=2.2, ls="-"), "Momentum 12-1": dict(color=ORANGE, lw=1.6, ls="-"),
         "OLS (linear)": dict(color="#ee7fac", lw=1.6, ls="-"), "Ridge (linear)": dict(color=AQUA, lw=1.6, ls="-"), "Last-month winners": dict(color="#f2a600", lw=1.6, ls="-"), "Equal-weight": dict(color=GRAY_L, lw=1.6, ls="--"),
         "Market (VW)": dict(color=GRAY_D, lw=1.6, ls="-")}
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ebebeb", "grid.linewidth": 0.8, "font.size": 10,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
                     "legend.frameon": False})
x = hold_dates.to_timestamp()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / name, dpi=200)
    plt.show()


# Fig 1: growth of $1
fig, ax = plt.subplots(figsize=(8, 4.6))
for s in ["Market (VW)", "Equal-weight", "Ridge (linear)", "Momentum 12-1", "GBM (ML)"]:      # other strategies: see Table 1 and Fig. 4
    ax.plot(x, np.cumprod(1 + runs[s][0]), label=s, **STYLE[s])
ax.set_yscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
ax.set_title(f"Growth of $1 invested in {hold_dates[0].year}, net of {CFG['cost_bps']} bps trading costs (log scale)")
ax.legend(loc="upper left")
save(fig, "fig1_growth_of_dollar.png")

# Fig 2: drawdowns
fig, ax = plt.subplots(figsize=(8, 3.6))
for s in ["Market (VW)", "Momentum 12-1", "GBM (ML)"]:
    w = np.cumprod(1 + runs[s][0])
    dd = w / np.maximum.accumulate(w) - 1
    ax.plot(x, dd * 100, label=s, **{**STYLE[s], "lw": STYLE[s]["lw"] * 0.8})
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_title("Drawdown from previous peak, net of costs")
ax.legend(loc="lower left")
save(fig, "fig2_drawdowns.png")

# Fig 3: rolling 10-year Sharpe
fig, ax = plt.subplots(figsize=(8, 3.8))
for s in ["Equal-weight", "Momentum 12-1", "GBM (ML)"]:
    ex = pd.Series(runs[s][0] - RF, index=x)
    rs = ex.rolling(120).mean() / ex.rolling(120).std() * np.sqrt(12)
    ax.plot(x, rs, label=s, **STYLE[s])
ax.axhline(0, color="#cccccc", lw=1)
ax.set_title("Rolling 10-year Sharpe ratio (net of costs)")
ax.set_ylim(top=1.95)
ax.legend(loc="upper right", ncol=3)
save(fig, "fig3_rolling_sharpe.png")

# Fig 4: cost sensitivity
fig, ax = plt.subplots(figsize=(8, 3.8))
for s in ALL:
    ax.plot(fine, cost_curve[s], label=s, **STYLE[s])
ax.set_xlabel("One-way trading cost (basis points)")
ax.set_ylabel("Net Sharpe ratio")
ax.set_title("Net Sharpe ratio as trading costs rise")
ax.legend(loc="lower left", ncol=2)
save(fig, "fig4_cost_sensitivity.png")

# Fig 5: feature importance
fig, ax = plt.subplots(figsize=(7, 3.6))
imp_plot = imp.sort_values()
ax.barh(imp_plot.index, imp_plot.values, color=BLUE, height=0.6)
ax.set_xlabel("Drop in rank-IC when feature is shuffled")
ax.set_title("What drives the GBM's industry rankings")
ax.grid(axis="y", visible=False)
save(fig, "fig5_feature_importance.png")

# monthly return series of every strategy (net, gross, turnover) so every table can be re-derived independently
monthly = pd.DataFrame({"RF": RF}, index=hold_dates.astype(str))
for k in ALL:
    monthly[f"{k} | net"], monthly[f"{k} | gross"], monthly[f"{k} | turnover"] = runs[k]
monthly.to_csv(OUT / "tables" / "monthly_returns_all_strategies.csv", index_label="holding_month")

# Fig 6: partial dependence
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
for ax, (fname, title) in zip(axes, [("xs_rank_mom_12_1", "Momentum rank among the 10 industries (0 = worst, 1 = best)"), ("mom_1", "Industry's return last month")]):
    g, cv = pdp[fname]
    ax.plot(g, cv, color=BLUE, lw=2.2)
    ax.set_xlabel(title, fontsize=8.5)
    if fname == "mom_1":
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
axes[0].set_ylabel("Average forecast (bps / month)")
fig.suptitle("How the ML model's forecast responds to its two main inputs", x=0.01, ha="left", fontsize=11, fontweight="bold")
save(fig, "fig6_partial_dependence.png")

# %% [markdown]
# ## 8. Save headline numbers
# `outputs/results.json` contains every number quoted in the manuscript.

# %% Save
RESULTS["config"] = {k: v for k, v in CFG.items()}
RESULTS["data"] = dict(first_month=str(ind.index[0]), last_month=str(ind.index[-1]), n_months=int(T), industries=list(ind.columns))
RESULTS["runtime_seconds"] = round(time.time() - T_START)
with open(OUT / "results.json", "w") as fh:
    json.dump(RESULTS, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# %% [markdown]
# ## 9. Environment record
# The gradient-boosting results depend on the scikit-learn version (see the README), so the library versions that produced
# `outputs/results.json` are written to `outputs/environment.txt`.
# In Colab, set `DOWNLOAD_OUTPUTS_ZIP = True` to download the whole `outputs` folder as one zip file.

# %% Environment record
import sys, os, shutil
import sklearn, scipy, matplotlib

DOWNLOAD_OUTPUTS_ZIP = False

env = (f"python {sys.version.split()[0]}\nscikit-learn {sklearn.__version__}\npandas {pd.__version__}\n"
       f"numpy {np.__version__}\nscipy {scipy.__version__}\nmatplotlib {matplotlib.__version__}\ncpus {os.cpu_count()}\n")
print(env)
(OUT / "environment.txt").write_text(env)
if DOWNLOAD_OUTPUTS_ZIP and "google.colab" in sys.modules:
    shutil.make_archive("outputs", "zip", str(OUT))
    from google.colab import files
    files.download("outputs.zip")
print(f"All done in {time.time() - T_START:.0f}s. Tables, figures, results.json and environment.txt are in the 'outputs' folder.")
