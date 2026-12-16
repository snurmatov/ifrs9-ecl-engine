"""Application scorecard: weight of evidence with monotone bands, fitted by logistic regression.

Each numeric input starts in 20 equal-sized bands. Neighbouring bands are merged
until the default rate moves in one direction across them, so the scorecard never
says that a better value of an input means more risk. A band's weight of
evidence is log(share of good loans in the band / share of bad loans in the band).
Missing values keep a band of their own.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FINE_BINS = 20
MIN_IV = 0.005


def monotone_edges(x: np.ndarray, y: np.ndarray, fine_bins: int = FINE_BINS) -> np.ndarray:
    """Band edges for one numeric input such that the default rate is monotone across bands."""
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, fine_bins + 1)))
    if len(edges) < 3:
        return np.array([-np.inf, np.inf])
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    n = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    b = np.bincount(idx, weights=y, minlength=len(edges) - 1)
    keep = n > 0
    n, b, uppers = n[keep], b[keep], edges[1:][keep]
    centre = np.arange(len(n))
    sign = 1.0 if np.corrcoef(centre, b / n)[0, 1] >= 0 else -1.0
    blocks = [[n[i], b[i], uppers[i]] for i in range(len(n))]
    i = 0
    while i < len(blocks) - 1:                       # pool adjacent violators
        if sign * (blocks[i + 1][1] / blocks[i + 1][0] - blocks[i][1] / blocks[i][0]) < 0:
            blocks[i] = [blocks[i][0] + blocks[i + 1][0], blocks[i][1] + blocks[i + 1][1], blocks[i + 1][2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.r_[-np.inf, [blk[2] for blk in blocks[:-1]], np.inf]


class Scorecard:
    def fit(self, x: pd.DataFrame, y: pd.Series) -> "Scorecard":
        self.bins_, self.woe_, self.iv_ = {}, {}, {}
        yv = np.asarray(y)
        good_total, bad_total = (yv == 0).sum(), (yv == 1).sum()
        for col in x.columns:
            if pd.api.types.is_numeric_dtype(x[col]) and x[col].nunique() > 2:
                self.bins_[col] = monotone_edges(x[col].to_numpy(float), yv)
            band = self._band(x, col)
            g = pd.DataFrame({"band": band, "y": yv}).groupby("band").y.agg(["sum", "count"])
            bad = (g["sum"] + 0.5) / bad_total
            good = (g["count"] - g["sum"] + 0.5) / good_total
            self.woe_[col] = np.log(good / bad)
            self.iv_[col] = float(((good - bad) * self.woe_[col]).sum())
        self.features_ = [c for c in x.columns if self.iv_[c] >= MIN_IV]
        self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(self.transform(x), yv)
        return self

    def _band(self, x: pd.DataFrame, col: str) -> np.ndarray:
        if col in self.bins_:
            v = x[col].to_numpy(float)
            band = np.clip(np.searchsorted(self.bins_[col], v, side="right") - 1, 0, len(self.bins_[col]) - 2)
            return np.where(np.isnan(v), -1, band)
        return x[col].to_numpy()

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(x), len(self.features_)))
        for j, col in enumerate(self.features_):
            out[:, j] = pd.Series(self._band(x, col)).map(self.woe_[col]).fillna(0.0).to_numpy()
        return out

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self.transform(x))[:, 1]

    def score(self, x: pd.DataFrame) -> np.ndarray:
        """Log-odds of default within 12 months of issue; higher means riskier."""
        return self.model_.decision_function(self.transform(x))

    def is_monotone(self, col: str) -> bool:
        w = self.woe_[col]
        w = w[w.index != -1].to_numpy()
        return bool(np.all(np.diff(w) >= -1e-9) or np.all(np.diff(w) <= 1e-9))


def gini(y, p) -> float:
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p) -> float:
    order = np.argsort(p)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / y.sum()
    cum_good = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def psi(expected, actual, bands: int = 10) -> float:
    """Population stability index of a score between two samples; below 0.10 is usually read as stable."""
    edges = np.quantile(expected, np.linspace(0, 1, bands + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(((a - e) * np.log(a / e)).sum())


def calibration_table(y, p, bands: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["band"] = pd.qcut(d.p, bands, labels=False, duplicates="drop") + 1
    return d.groupby("band").agg(loans=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
