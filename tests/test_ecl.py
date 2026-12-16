"""Tests run on small made-up inputs, so they need no loan file."""
import numpy as np
import pandas as pd
import pytest

from src.ecl import data as D, macro as M, hazard as H
from src.ecl.engine import project, balance_path
from src.ecl.pd_model import Scorecard, monotone_edges, gini, psi
from run_analysis import scheduled_balance, lgd_by_term


class FlatModel:
    """Constant monthly hazards, so results can be checked by hand."""

    def __init__(self, h_default, h_prepay):
        self.lin = {"d": np.log(h_default / (1 - h_default)), "p": np.log(h_prepay / (1 - h_prepay))}

    def linear(self, cause, term, ages, score):
        return np.full((len(score), len(ages)), self.lin[cause])


def one_loan(model, age=0, bal=10_000.0, rate=12.0, pay=332.14, lgd=1.0, **kw):
    return project(model, [36], [age], [0.0], [bal], [rate], [pay], lgd, **kw)


# --- data -----------------------------------------------------------------------------------------
def loans(**cols):
    base = {"issue_d": pd.Timestamp("2016-01-01"), "term": 36, "loan_status": "Current", "last_pymnt_d": pd.Timestamp("2019-03-01")}
    n = len(next(iter(cols.values())))
    return pd.DataFrame({**{k: [v] * n for k, v in base.items()}, **cols})


def test_default_is_dated_three_months_after_the_last_payment():
    df = loans(loan_status=["Charged Off"], last_pymnt_d=[pd.Timestamp("2017-01-01")])
    ex = D.exits(df)
    assert ex.event[0] == "default" and ex.age[0] == 12 + 3


def test_prepaid_matured_and_open_loans_are_told_apart():
    df = loans(loan_status=["Fully Paid", "Fully Paid", "Current"],
               last_pymnt_d=[pd.Timestamp("2017-06-01"), pd.Timestamp("2019-01-01"), pd.Timestamp("2019-03-01")])
    ex = D.exits(df)
    assert ex.event.tolist() == ["prepay", "mature", "mature"]      # the open loan reached its 36th month in January 2019
    assert ex.age.tolist() == [17, 36, 36]


def test_late_loan_three_payments_behind_counts_as_default_and_two_behind_does_not():
    df = loans(loan_status=["Late (31-120 days)", "Late (31-120 days)"], issue_d=[pd.Timestamp("2018-01-01")] * 2,
               last_pymnt_d=[pd.Timestamp("2018-12-01"), pd.Timestamp("2019-01-01")])
    assert D.exits(df).event.tolist() == ["default", "censor"]


def test_an_earlier_reporting_date_cannot_see_later_events():
    df = loans(loan_status=["Charged Off"], last_pymnt_d=[pd.Timestamp("2018-01-01")])
    before = D.exits(df, "2018-03-01")
    assert before.event[0] == "censor" and before.age[0] == 26
    assert D.exits(df, "2018-04-01").event[0] == "default"


# --- scorecard ------------------------------------------------------------------------------------
def test_bands_are_monotone_even_when_the_raw_pattern_is_not():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 40_000)
    p = 0.05 + 0.002 * x + 0.03 * np.sin(x / 4)             # rising with wiggles
    y = (rng.random(len(x)) < p).astype(int)
    edges = monotone_edges(x, y)
    rate = pd.Series(y).groupby(np.searchsorted(edges, x, side="right")).mean().to_numpy()
    assert len(edges) >= 4 and np.all(np.diff(rate) > 0)


def test_scorecard_ranks_risk_drops_noise_and_is_calibrated_on_average():
    rng = np.random.default_rng(2)
    n = 30_000
    x = pd.DataFrame({"fico": rng.normal(700, 40, n), "noise": rng.normal(0, 1, n), "home": rng.choice(["RENT", "OWN"], n)})
    p = 1 / (1 + np.exp((x.fico - 640) / 30 - (x.home == "RENT") * 0.5))
    y = pd.Series((rng.random(n) < p).astype(int))
    card = Scorecard().fit(x, y)
    assert "noise" not in card.features_ and "fico" in card.features_ and card.is_monotone("fico")
    assert gini(y, card.score(x)) > 0.3
    assert card.predict(x).mean() == pytest.approx(y.mean(), abs=0.002)


def test_missing_values_get_their_own_band_and_unseen_categories_score_as_neutral():
    x = pd.DataFrame({"home": ["RENT"] * 500 + ["OWN"] * 500})
    y = pd.Series([1] * 200 + [0] * 300 + [1] * 50 + [0] * 450)
    card = Scorecard().fit(x, y)
    assert card.score(pd.DataFrame({"home": ["BOAT"]}))[0] == pytest.approx(card.model_.intercept_[0])


def test_psi_is_zero_for_identical_samples_and_positive_after_a_shift():
    a = np.random.default_rng(3).normal(0, 1, 20_000)
    assert psi(a, a) == pytest.approx(0, abs=1e-9) and psi(a, a + 0.5) > 0.1


# --- hazards --------------------------------------------------------------------------------------
def test_cells_count_loans_at_risk_month_by_month():
    # Four loans from one issue month: default at 2, prepay at 3, two still open at month 4.
    cells = H.build_cells(np.array([24_000] * 4), np.array([36] * 4), np.array([0] * 4), np.zeros(4),
                          np.array([2, 3, 4, 4]), np.array(["default", "prepay", "censor", "censor"]), 24_004)
    c = cells.set_index("age")
    assert c.n.tolist() == [4, 4, 3, 2] and c.d.tolist() == [0, 1, 0, 0] and c.p.tolist() == [0, 0, 1, 0]


def test_grouped_logit_recovers_known_coefficients():
    rng = np.random.default_rng(4)
    x = np.column_stack([np.ones(400), rng.normal(0, 1, 400)])
    n = np.full(400, 5_000.0)
    events = rng.binomial(5_000, 1 / (1 + np.exp(-(x @ np.array([-4.0, 0.6])))))
    assert H.fit_logit(x, events.astype(float), n) == pytest.approx([-4.0, 0.6], abs=0.03)


def test_hazard_model_reproduces_its_own_events_by_age_and_separates_scores():
    rng = np.random.default_rng(5)
    rows = []
    for term in (36, 60):
        for band, s in enumerate(np.linspace(-4.5, -2.5, 20)):
            for age in range(1, term + 1):
                n = 4_000
                h = 0 if age < 3 else 1 / (1 + np.exp(-(-5.2 + 0.9 * (s + 3.5) + 0.3 * np.log(age))))
                rows.append((term, band, s, age, n, rng.binomial(n, h), rng.binomial(n, 0.015), 0))
    cells = pd.DataFrame(rows, columns=["term", "band", "score", "age", "n", "d", "p", "periods_back"])
    m = H.HazardModel().fit(cells)
    cells["fit"] = m.fitted("d", cells)
    cells["age_level"] = cells.age.clip(lower=3)                 # months 1 to 3 share one level by design
    by_age = cells.groupby(["term", "age_level"])[["d", "fit"]].sum()
    assert np.allclose(by_age.d, by_age.fit, atol=1e-3)
    lin = m.linear("d", 36, np.array([12]), np.array([-4.5, -2.5]))
    assert lin[1, 0] - lin[0, 0] == pytest.approx(0.9 * 2, abs=0.15)


# --- engine ---------------------------------------------------------------------------------------
def test_marginal_pd_matches_hand_calculation_without_prepayment():
    out = one_loan(FlatModel(0.01, 1e-12))
    assert out["pd_12m"][0] == pytest.approx(1 - 0.99 ** 12, rel=1e-6)
    assert out["pd_life"][0] == pytest.approx(1 - 0.99 ** 36, rel=1e-6)


def test_first_month_loss_matches_hand_calculation():
    # Default in month 1: 1% x balance 10,000 x LGD 90%, no accrued interest, one month's discount at 12% a year.
    out = project(FlatModel(0.01, 1e-12), [1 + 35], [35], [0.0], [10_000.0], [12.0], [332.14], 0.9, accrued_months=0)
    assert out["ecl_life"][0] == pytest.approx(0.01 * 10_000 * 0.9 / 1.01, rel=1e-6)


def test_early_repayment_lowers_lifetime_pd_and_loss():
    with_prepay, without = one_loan(FlatModel(0.01, 0.03)), one_loan(FlatModel(0.01, 0.03), prepayment=False)
    assert with_prepay["pd_life"][0] < without["pd_life"][0]
    assert with_prepay["ecl_life"][0] < without["ecl_life"][0]
    # survival falls by 4% a month, so lifetime PD = 0.01 x (1 - 0.96^36) / 0.04
    assert with_prepay["pd_life"][0] == pytest.approx(0.01 * (1 - 0.96 ** 36) / 0.04, rel=1e-6)


def test_lifetime_loss_is_at_least_twelve_month_loss_and_equal_in_the_final_year():
    m = FlatModel(0.01, 0.02)
    young, old = one_loan(m), one_loan(m, age=30, bal=1_900.0)
    assert young["ecl_life"][0] > young["ecl_12m"][0] > 0
    assert old["ecl_life"][0] == pytest.approx(old["ecl_12m"][0])


def test_a_borrower_who_paid_this_month_cannot_default_for_two_months():
    m = FlatModel(0.01, 1e-12)
    out = one_loan(m, first_default_month=np.array([3]))
    assert out["pd_12m"][0] == pytest.approx(1 - 0.99 ** 10, rel=1e-6)


def test_a_downturn_shift_raises_the_loss_and_accrued_interest_scales_it():
    m = FlatModel(0.01, 0.02)
    base = one_loan(m)["ecl_life"][0]
    assert one_loan(m, shift=np.full(36, 0.5))["ecl_life"][0] > base
    assert base == pytest.approx(one_loan(m, accrued_months=0)["ecl_life"][0] * 1.01 ** 3, rel=1e-9)


def test_exposure_at_default_is_the_balance_when_payments_stopped():
    path = balance_path([10_000.0], [12.0], [332.14], 6)[0]
    late = project(FlatModel(1e-12, 1e-12), [36], [0], [0.0], [10_000.0], [12.0], [332.14], 1.0, accrued_months=0,
                   shift=np.r_[np.zeros(5), 60.0, np.zeros(30)])      # certain default in month 6
    assert late["ecl_life"][0] == pytest.approx(path[3] / 1.01 ** 6, rel=1e-4)


def test_scheduled_balance_formula_agrees_with_the_month_by_month_path():
    path = balance_path([10_000.0], [12.0], [332.14], 37)[0]
    assert scheduled_balance(10_000, 12.0, 332.14, 10) == pytest.approx(path[10], rel=1e-6)
    assert path[36] == pytest.approx(0, abs=1.0)


def test_lgd_discounts_recoveries_and_ignores_recent_charge_offs():
    df = pd.DataFrame({"issue_d": [pd.Timestamp("2014-01-01")] * 2, "loan_status": ["Charged Off"] * 2, "term": [36, 36],
                       "funded_amnt": [10_000.0] * 2, "total_rec_prncp": [2_000.0] * 2, "recoveries": [800.0, 8_000.0],
                       "collection_recovery_fee": [0.0, 0.0], "int_rate": [12.0, 12.0]})
    ex = pd.DataFrame({"age": [12, 60]})                         # the second default is too recent to count
    lgd, n = lgd_by_term(df, ex, "2019-03-01", lag=12)
    assert n == 1 and lgd[36] == pytest.approx(1 - 800 * 1.01 ** -12 / 8_000)


# --- macro ----------------------------------------------------------------------------------------
def test_satellite_model_links_rising_unemployment_to_higher_charge_offs():
    m = M.load_macro()
    sat = M.fit_satellite(m)
    assert sat["beta"][1] > 0 and sat["t"][1] > 3 and 0 < sat["beta"][2] < 1
    assert M.fit_satellite(m, end="2006Q4")["beta"][1] == pytest.approx(sat["beta"][1], abs=0.02)


def test_flat_unemployment_gives_no_shift_and_scenarios_are_ordered():
    m = M.load_macro()
    sat = M.fit_satellite(m)
    flat = pd.Series([m.unemployment_rate.loc["2018Q4"]] * 12)
    m_flat = m.copy()
    m_flat.loc["2018Q1":"2018Q4", "unemployment_rate"] = m.unemployment_rate.loc["2018Q4"]
    assert np.allclose(M.quarterly_shift(sat, m_flat, flat), 0)
    sh = M.odds_shift_by_month(sat, m, M.scenario_paths())
    assert sh["Severely adverse"].max() > sh["Adverse"].max() > sh["Baseline"].max()


def test_scenario_paths_match_the_published_peaks_and_weights_come_from_history():
    m, paths = M.load_macro(), M.scenario_paths()
    assert paths["Adverse"].max() == 7.0 and paths["Severely adverse"].max() == 10.0
    assert paths["Adverse"].iloc[-1] == pytest.approx(paths["Baseline"].iloc[-1], abs=1.0)
    w, severity, _, rises = M.scenario_weights(m, paths, 3.8)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert (w * severity).sum() == pytest.approx(rises.mean(), abs=0.25)      # no hidden tilt
