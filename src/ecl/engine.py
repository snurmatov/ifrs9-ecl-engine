"""IFRS 9 expected credit loss from monthly hazards.

For a loan that is open today, month k ahead:
    survival S(k)      = product over j <= k of [1 - h_default(j) - h_prepay(j)]
    marginal PD(k)     = S(k-1) x h_default(k)
    ECL                = sum over k of marginal PD(k) x LGD x EAD(k) x discount(k)

Early repayment enters through survival: a loan that may be repaid next month has
less time in which to default. Default means three missed payments, so EAD(k) is
the scheduled balance when the payments stopped, three months before month k,
plus the interest that went unpaid. Losses are discounted at the loan's contract rate. Stage 1 sums the
first 12 months; Stage 2 sums the remaining life.

A scenario adds `shift[k]` to the log-odds of default in month k.

`first_default_month` conditions on what is known today. A borrower who paid this
month cannot be three payments behind until month 3, so the default hazard is
zero before then. The loans that will default in the next two months are already
behind, and they are measured separately from their arrears status.
"""
import numpy as np

from .hazard import HazardModel, TERMS

expit = lambda x: 1 / (1 + np.exp(-x))


def balance_path(balance, annual_rate, installment, months: int) -> np.ndarray:
    """Scheduled balance at the start of each future month (loans x months)."""
    bal = np.asarray(balance, np.float64).copy()
    r = np.asarray(annual_rate, np.float64) / 1200.0
    pay = np.asarray(installment, np.float64)
    out = np.empty((len(bal), months), np.float32)
    for m in range(months):
        out[:, m] = bal
        bal = np.maximum(bal * (1 + r) - pay, 0.0)
    return out


def project(model: HazardModel, term, age, score, balance, annual_rate, installment, lgd, shift=None,
            prepayment: bool = True, accrued_months: int = 3, first_default_month=None, chunk: int = 150_000) -> dict:
    """12-month and lifetime PD and ECL per loan. `age` = months on book today."""
    term, age = np.asarray(term, int), np.asarray(age, int)
    score = np.asarray(score, float)
    n = len(term)
    out = {k: np.zeros(n) for k in ("pd_12m", "pd_life", "ecl_12m", "ecl_life")}
    lgd = np.broadcast_to(np.asarray(lgd, float), (n,))
    for t in TERMS:
        idx_all = np.where(term == t)[0]
        ages = np.arange(1, t + 1)
        for start in range(0, len(idx_all), chunk):
            idx = idx_all[start:start + chunk]
            a0 = np.minimum(age[idx], t - 1)                      # at least one month left
            steps = int((t - a0).max())
            col = np.minimum(a0[:, None] + np.arange(1, steps + 1)[None, :], t) - 1      # index into ages
            live = (a0[:, None] + np.arange(1, steps + 1)[None, :]) <= t
            lin_d = np.take_along_axis(model.linear("d", t, ages, score[idx]), col, 1)
            if shift is not None:
                sh = np.zeros(steps)
                sh[:min(steps, len(shift))] = np.asarray(shift)[:steps]
                lin_d = lin_d + sh[None, :]
            h_d = expit(lin_d) * live
            if first_default_month is not None:
                h_d = h_d * (np.arange(1, steps + 1)[None, :] >= np.asarray(first_default_month)[idx][:, None])
            h_p = expit(np.take_along_axis(model.linear("p", t, ages, score[idx]), col, 1)) * live if prepayment else 0.0
            stay = np.clip(1 - h_d - h_p, 0.0, 1.0)
            surv_before = np.concatenate([np.ones((len(idx), 1)), np.cumprod(stay, 1)[:, :-1]], 1)
            marginal = surv_before * h_d
            r = np.asarray(annual_rate, float)[idx] / 1200.0
            path = balance_path(np.asarray(balance, float)[idx], np.asarray(annual_rate, float)[idx],
                                np.asarray(installment, float)[idx], steps)
            ead = path[:, np.maximum(np.arange(steps) - 2, 0)] * ((1 + r) ** accrued_months)[:, None]
            disc = (1 + r)[:, None] ** -np.arange(1, steps + 1)[None, :]
            loss = marginal * ead * disc * lgd[idx][:, None]
            first = min(12, steps)
            out["pd_12m"][idx] = marginal[:, :first].sum(1)
            out["pd_life"][idx] = marginal.sum(1)
            out["ecl_12m"][idx] = loss[:, :first].sum(1)
            out["ecl_life"][idx] = loss.sum(1)
    return out
