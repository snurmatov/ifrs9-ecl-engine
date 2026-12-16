"""Forward-looking information: from unemployment scenarios to a multiplier on default odds.

1. Satellite model. The bank charge-off rate on consumer loans (FRED, 1985 to 2018)
   is regressed on the change in unemployment over four quarters and on its own lag:
       logit(C_t) = a + b (U_t - U_{t-4}) + r logit(C_{t-1}) + e_t
   This borrows the recessions of 1990-91, 2001 and 2008-09, which the Lending Club
   file does not contain. The level of unemployment is left out: its coefficient
   changes sign between sub-samples, while the coefficient on the change is stable.
2. Scenario paths. Unemployment follows the Federal Reserve's 2019 supervisory
   baseline, adverse and severely adverse scenarios (published February 2019) to
   2022 Q1, then returns in a straight line to the baseline's final level. I add an
   upside in which unemployment keeps falling.
3. Weights. Each scenario is placed in the distribution of the largest rise in
   unemployment over 13 quarters, measured on every starting quarter since 1948.
   A scenario's weight is the share of history that lies closer to it than to its
   neighbours, so the weights are measured, not chosen.
4. The shift. A scenario moves the log-odds of default in quarter t by
       sensitivity x sum over j of r^j b (U_{t-j} - U_{t-j-4}),
   the model's response to the scenario's unemployment path from the reporting
   date. Unemployment that stays where it is gives a shift of zero.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
logit = lambda p: np.log(p / (1 - p))
expit = lambda x: 1 / (1 + np.exp(-x))
UPSIDE = [3.7, 3.6, 3.5, 3.4, 3.4, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3]
REVERSION_QUARTERS = 12


def load_macro() -> pd.DataFrame:
    m = pd.read_csv(DATA / "fred_quarterly.csv")
    m["quarter"] = pd.PeriodIndex(m.quarter, freq="Q")
    return m.set_index("quarter")


def fit_satellite(m: pd.DataFrame, series: str = "chargeoff_all_consumer", start: str = "1986Q1", end: str = "2018Q4") -> dict:
    d = pd.DataFrame({"y": logit(m[series] / 100), "du": m.unemployment_rate - m.unemployment_rate.shift(4)})
    d["ylag"] = d.y.shift(1)
    d = d.loc[start:end].dropna()
    x = np.column_stack([np.ones(len(d)), d.du, d.ylag])
    beta, *_ = np.linalg.lstsq(x, d.y.to_numpy(), rcond=None)
    resid = d.y.to_numpy() - x @ beta
    n, k = x.shape
    cov = resid @ resid / (n - k) * np.linalg.inv(x.T @ x)
    return {"series": series, "beta": beta, "t": beta / np.sqrt(np.diag(cov)), "n": n,
            "r2": float(1 - resid.var() / d.y.var()), "sigma": float(np.sqrt(resid @ resid / (n - k))),
            "durbin_watson": float((np.diff(resid) ** 2).sum() / (resid ** 2).sum()),
            "names": ["constant", "change_in_unemployment_4q", "lagged_logit"]}


def scenario_paths(horizon_quarters: int = 21) -> pd.DataFrame:
    """Quarterly unemployment by scenario from 2019 Q1, extended by reversion to the baseline's end level."""
    s = pd.read_csv(DATA / "fed_2019_scenarios_unemployment.csv")
    s.insert(1, "upside", UPSIDE)
    s = s.rename(columns={"baseline": "Baseline", "upside": "Upside", "adverse": "Adverse",
                          "severely_adverse": "Severely adverse"}).set_index("quarter")
    target = s["Baseline"].iloc[-1]
    rows = []
    for j in range(1, horizon_quarters - len(s) + 1):
        w = min(j / REVERSION_QUARTERS, 1.0)
        rows.append(s.iloc[-1] * (1 - w) + target * w)
    ext = pd.DataFrame(rows, index=pd.period_range("2022Q2", periods=len(rows), freq="Q").astype(str))
    return pd.concat([s, ext])[["Upside", "Baseline", "Adverse", "Severely adverse"]]


def quarterly_shift(model: dict, m: pd.DataFrame, path: pd.Series, start: str = "2019Q1") -> np.ndarray:
    """Shift in the log-odds of default by quarter, from `start`, along an unemployment path."""
    first = pd.Period(start, freq="Q")
    u = pd.concat([m.unemployment_rate.loc[:first - 1],
                   pd.Series(path.to_numpy(), index=pd.period_range(start, periods=len(path), freq="Q"))])
    du = (u - u.shift(4)).loc[first:].to_numpy()
    b, r = model["beta"][1], model["beta"][2]
    out, acc = [], 0.0
    for x in du:
        acc = r * acc + b * x
        out.append(acc)
    return np.array(out)


def scenario_weights(m: pd.DataFrame, paths: pd.DataFrame, start_level: float, window: int = 13, end: str = "2019Q1"):
    """Weights from the historical distribution of the largest rise in unemployment over `window` quarters."""
    u = m.unemployment_rate.loc[:end].to_numpy()
    rises = np.array([u[i + 1:i + 1 + window].max() - u[i] for i in range(len(u) - window)])
    sev = (paths.iloc[:window].max() - start_level).sort_values()
    cuts = (sev.to_numpy()[:-1] + sev.to_numpy()[1:]) / 2
    edges = np.r_[-np.inf, cuts, np.inf]
    w = pd.Series([((rises > lo) & (rises <= hi)).mean() for lo, hi in zip(edges[:-1], edges[1:])], index=sev.index)
    pct = pd.Series([(rises <= s).mean() for s in sev], index=sev.index)
    return w, sev, pct, rises


def odds_shift_by_month(model: dict, m: pd.DataFrame, paths: pd.DataFrame, sensitivity: float = 1.0) -> pd.DataFrame:
    """Monthly shift in the log-odds of default for each scenario; row 0 = April 2019."""
    return pd.DataFrame({name: sensitivity * np.repeat(quarterly_shift(model, m, paths[name])[1:], 3) for name in paths})
