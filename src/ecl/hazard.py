"""Monthly hazards of default and of early repayment, with loans still open treated as censored.

A loan can leave the book in two ways that matter: it defaults or the borrower
repays early. For each month of a loan's life the model gives the chance of each,
given that the loan is still open:

    logit h(age) = baseline for the loan's term at that age
                   + b x application score + effect of the calendar year

The loan-month data are never built row by row. Loans are grouped by issue month,
term and score band, and the number at risk in each month of life follows from the
group's exits, so 2.26 million loans reduce to about 200,000 cells.

The calendar-year effect measures how far each past year sat above or below the
latest 12 months. Projections use the latest 12 months, so the hazards describe
conditions at the reporting date and not an average of the past.
"""
import numpy as np
import pandas as pd

N_BANDS = 20
TERMS = (36, 60)
MAX_PERIODS_BACK = 6


def score_bands(score: np.ndarray, n: int = N_BANDS) -> np.ndarray:
    edges = np.quantile(score, np.linspace(0, 1, n + 1))[1:-1]
    return edges


def build_cells(issue_month: np.ndarray, term: np.ndarray, band: np.ndarray, score: np.ndarray,
                age: np.ndarray, event: np.ndarray, asof_month: int) -> pd.DataFrame:
    """One row per (issue month, term, score band, month of life) with loans at risk, defaults and prepayments.

    `issue_month` and `asof_month` are month counts (year x 12 + month). A loan that
    exits at age a was at risk in months 1 to a.
    """
    ok = age >= 1
    issue_month, term, band, score, age, event = (v[ok] for v in (issue_month, term, band, score, age, event))
    g_key = (issue_month.astype(np.int64) * 2 + (term == 60)) * N_BANDS + band
    groups, g = np.unique(g_key, return_inverse=True)
    amax = 61
    size = len(groups) * amax
    exits_all = np.bincount(g * amax + age, minlength=size).reshape(len(groups), amax)
    d = np.bincount((g * amax + age)[event == "default"], minlength=size).reshape(len(groups), amax)
    p = np.bincount((g * amax + age)[event == "prepay"], minlength=size).reshape(len(groups), amax)
    n_group = exits_all.sum(1, keepdims=True)
    at_risk = n_group - np.cumsum(exits_all, 1) + exits_all          # still open at the start of the month
    mean_score = np.bincount(g, weights=score) / np.bincount(g)
    gi, ai = np.nonzero(at_risk[:, 1:] > 0)
    ai = ai + 1
    issue_g = groups // (2 * N_BANDS)
    cells = pd.DataFrame({
        "term": np.where((groups // N_BANDS) % 2 == 1, 60, 36)[gi], "band": (groups % N_BANDS)[gi],
        "score": mean_score[gi], "age": ai, "n": at_risk[gi, ai], "d": d[gi, ai], "p": p[gi, ai],
        "periods_back": np.clip((asof_month - (issue_g[gi] + ai)) // 12, 0, MAX_PERIODS_BACK)})
    return cells[cells.age <= cells.term]


def fit_logit(x: np.ndarray, events: np.ndarray, at_risk: np.ndarray, iterations: int = 40, ridge: float = 1e-6) -> np.ndarray:
    """Logistic regression on grouped counts by Newton's method."""
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(events.sum() / (at_risk.sum() - events.sum()))
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-(x @ beta)))
        w = at_risk * p * (1 - p)
        step = np.linalg.solve(x.T @ (x * w[:, None]) + ridge * np.eye(x.shape[1]), x.T @ (events - at_risk * p))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


class HazardModel:
    """Baseline: one free level for every month of life, separately for 36- and 60-month loans."""

    def fit(self, cells: pd.DataFrame) -> "HazardModel":
        self.score_mean_ = float(np.average(cells.score, weights=cells.n))
        centred = np.repeat(cells.score.to_numpy() - self.score_mean_, 1)
        self.knots_ = (float(np.quantile(centred, 0.15)), float(np.quantile(centred, 0.85)))
        x = self._design(cells.term.to_numpy(), cells.age.to_numpy(), cells.score.to_numpy(), cells.periods_back.to_numpy())
        n = cells.n.to_numpy(float)
        self.beta_ = {cause: fit_logit(x, cells[cause].to_numpy(float), n) for cause in ("d", "p")}
        return self

    def _design(self, term, age, score, periods_back) -> np.ndarray:
        """Columns: constant, age dummies by term, score and score x log(age) by term, two score hinges, calendar-year effects."""
        k = len(term)
        s = score - self.score_mean_
        cols = [np.ones((k, 1))]
        for t in TERMS:
            is_t = term == t
            a = np.clip(age, 1, t)
            dummies = np.zeros((k, t))
            dummies[np.arange(k)[is_t], a[is_t] - 1] = 1.0
            # the first three months share one level: default needs three missed payments
            dummies[:, 2] = dummies[:, :3].sum(1)
            dummies = dummies[:, 2:] if t == TERMS[0] else dummies[:, 2:]
            if t == TERMS[0]:
                dummies = dummies[:, 1:]                       # reference level: 36-month loans, months 1 to 3
            cols += [dummies, (s * is_t)[:, None], (s * np.log(a) * is_t)[:, None]]
        # the score effect may bend at the safe and risky ends
        cols += [np.minimum(s - self.knots_[0], 0.0)[:, None], np.maximum(s - self.knots_[1], 0.0)[:, None]]
        cols.append((periods_back[:, None] == np.arange(1, MAX_PERIODS_BACK + 1)[None, :]).astype(float))
        return np.hstack(cols)

    def linear(self, cause: str, term: int, ages: np.ndarray, score: np.ndarray) -> np.ndarray:
        """Log-odds of the monthly hazard for loans of one term at current conditions: array (loans, len(ages))."""
        k = len(ages)
        beta = self.beta_[cause]
        step = min(-self.knots_[0], self.knots_[1]) / 2             # inside the hinges, so the slope is the linear part
        base = self._design(np.full(k, term), ages, np.full(k, self.score_mean_), np.zeros(k, int)) @ beta
        up = self._design(np.full(k, term), ages, np.full(k, self.score_mean_ + step), np.zeros(k, int)) @ beta
        sc = np.asarray(score, float) - self.score_mean_
        c_low, c_high = beta[-MAX_PERIODS_BACK - 2], beta[-MAX_PERIODS_BACK - 1]
        bend = c_low * np.minimum(sc - self.knots_[0], 0.0) + c_high * np.maximum(sc - self.knots_[1], 0.0)
        return base[None, :] + sc[:, None] * ((up - base) / step)[None, :] + bend[:, None]

    def fitted(self, cause: str, cells: pd.DataFrame) -> np.ndarray:
        x = self._design(cells.term.to_numpy(), cells.age.to_numpy(), cells.score.to_numpy(), cells.periods_back.to_numpy())
        return cells.n.to_numpy(float) / (1 + np.exp(-(x @ self.beta_[cause])))

    def period_effects(self, cause: str = "d") -> np.ndarray:
        return self.beta_[cause][-MAX_PERIODS_BACK:]
