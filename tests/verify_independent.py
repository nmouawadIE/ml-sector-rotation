import pandas as pd, numpy as np, json
ind = pd.read_csv("data/ind10_vw_monthly.csv", index_col=0)/100
fac = pd.read_csv("data/ff3_monthly.csv", index_col=0)/100
R = ind.values; RF = fac["RF"].values; dates = ind.index.values; T=len(ind); N=10
res = json.load(open("outputs/results.json"))["main"]

# ---- independent rebuild of Momentum 12-1 (top-3) and Equal-weight with plain Python loops ----
def run(select, c=0.001, start="195001"):
    w_prev=None; rets=[]; turns=[]
    first = list(dates).index(int(start))
    for h in range(first, T):
        t = h-1                                   # formation month
        w = np.zeros(N); w[select(t)] = 1/ len(select(t))
        gross = float(w@R[h])
        if w_prev is None: turn=0.0
        else:
            drift = w_prev*(1+R[h-1])/(1+float(w_prev@R[h-1]))
            turn = float(np.abs(w-drift).sum())
        rets.append(gross-c*turn); turns.append(turn); w_prev=w
    return np.array(rets), np.array(turns)

# careful explicit definition: months t-11 ... t-1  (11 months), skipping month t
def mom121(t):
    return np.prod(1+R[t-11:t], axis=0)-1          # rows t-11..t-1
sel_mom = lambda t: list(np.argsort(-mom121(t))[:3])
sel_ew  = lambda t: list(range(N))

for name, sel, key in [("Momentum 12-1", sel_mom, "Momentum 12-1"), ("Equal-weight", sel_ew, "Equal-weight")]:
    r, tu = run(sel)
    rf = RF[list(dates).index(195001):]
    ex = r-rf
    sharpe = ex.mean()/ex.std(ddof=1)*np.sqrt(12)
    cagr = np.prod(1+r)**(12/len(r))-1
    wealth=np.cumprod(1+r); mdd=(wealth/np.maximum.accumulate(wealth)-1).min()
    print(f"{name:14s} independent: Sharpe {sharpe:.4f} CAGR {cagr:.4f} MDD {mdd:.4f} turnover {tu.mean()*6:.3f} | pipeline: Sharpe {res[key]['Sharpe (net)']:.4f} CAGR {res[key]['CAGR (net)']:.4f} MDD {res[key]['Max drawdown']:.4f} turnover {res[key]['Turnover (1-way, p.a.)']:.3f}")
    assert abs(sharpe-res[key]['Sharpe (net)'])<5e-4 and abs(cagr-res[key]['CAGR (net)'])<5e-4 and abs(mdd-res[key]['Max drawdown'])<5e-4 and abs(tu.mean()*6-res[key]['Turnover (1-way, p.a.)'])<5e-3
print("PASS independent rebuild matches pipeline for Momentum 12-1 and Equal-weight")

# ---- sanity on the saved monthly file: net == gross - 0.001*turnover for every strategy ----
m = pd.read_csv("outputs/tables/monthly_returns_all_strategies.csv", index_col=0)
strategies = [c[:-6] for c in m.columns if c.endswith(" | net")]
for k in strategies:
    assert np.allclose(m[f"{k} | net"], m[f"{k} | gross"]-0.001*m[f"{k} | turnover"], atol=1e-12), k
print("PASS net = gross - 10bps x turnover for all", len(strategies), "strategies;", len(m), "months", m.index[0], "->", m.index[-1])

# ---- does the late sample carry GBM's edge? Sharpe with the 2020s removed, and by dropping the best/worst decade ----
def sh(col, mask):
    ex = (m[col]-m["RF"])[mask]; return ex.mean()/ex.std(ddof=1)*np.sqrt(12)
yr = np.array([int(str(i)[:4]) for i in m.index])
print("\nNet Sharpe, GBM vs Momentum 12-1 vs OLS, under different sample cuts:")
for lab, mask in [("Full 1950-2026", yr>=1950), ("Excluding 2020s", yr<2020), ("Excluding 2020-2026 and 1990s", (yr<2020)&((yr<1990)|(yr>=2000))), ("Only 1950-2019 second half 1985-2019", (yr>=1985)&(yr<2020))]:
    print(f"  {lab:38s} GBM {sh('GBM (ML) | net',mask):.3f}  Mom {sh('Momentum 12-1 | net',mask):.3f}  OLS {sh('OLS (linear) | net',mask):.3f}  LastMo {sh('Last-month winners | net',mask):.3f}  EW {sh('Equal-weight | net',mask):.3f}  Mkt {sh('Market (VW) | net',mask):.3f}")
