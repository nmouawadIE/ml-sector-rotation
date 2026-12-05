import re, io, zipfile, urllib.request, pandas as pd, numpy as np
src = open("capstone_sector_rotation.py").read()
seg = src.split("# %% Data loading")[1].split("ind, fac = load_data()")[0]
ns = {"pd":pd,"np":np,"io":io,"zipfile":zipfile,"urllib":urllib,"Path":__import__("pathlib").Path,
      "CFG":{"end_data":"2026-09","refresh_from_web":False},"FRENCH":"","IND_ZIP":"","FAC_ZIP":"","DATA":__import__("pathlib").Path("data")}
exec(seg, ns)
ind = pd.read_csv("data/ind10_vw_monthly.csv"); fac = pd.read_csv("data/ff3_monthly.csv")
# Build text in Ken French's CSV layout: preamble, section title, header, rows, blank line, next section (annual) etc.
def fmt(df): 
    return "\n".join(",".join([str(int(r[0]))]+[f"{v:8.2f}" for v in r[1:]]) for r in df.itertuples(index=False))
ind_txt = ("This file was created using the 202609 CRSP database.\nIt contains value- and equal-weighted returns for 10 industry portfolios.\n\n"
  "  Average Value Weighted Returns -- Monthly\n," + ",".join(ind.columns[1:]) + "\n" + fmt(ind) + "\n\n  Average Equal Weighted Returns -- Monthly\n," + ",".join(ind.columns[1:]) + "\n192607,  9.99,9,9,9,9,9,9,9,9,9\n")
fac_txt = ("This file was created using the 202609 CRSP database.\nThe 1-month TBill rate data until 202405 are from Ibbotson.\n\n,Mkt-RF,SMB,HML,RF\n" + fmt(fac) + "\n\n Annual Factors: January-December \n,Mkt-RF,SMB,HML,RF\n1927,29.47,-2.46,-3.75,3.12\n")
pi = ns["parse_french_csv"](ind_txt,"industry"); pf = ns["parse_french_csv"](fac_txt,"factors")
print(pi.shape, pf.shape)
assert np.allclose(pi.values, ind.values) and np.allclose(pf.values, fac.values)
# missing flag
bad = ind_txt.replace("  1.44","-99.99",1); pb = ns["parse_french_csv"](bad,"industry"); assert pb.isna().sum().sum()==1
print("PASS parser: monthly blocks parsed exactly, annual/EW sections ignored, -99.99 -> NaN")
