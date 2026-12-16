"""IFRS 9 expected credit loss on the Lending Club book at 31 March 2019 (version 2).

1. Application scorecard: default within 12 months of issue; developed on 2012-2015
   loans, tested on 2016-2017 loans.
2. Monthly hazards of default and early repayment, with open loans censored.
3. Loss given default from charged-off loans, recoveries discounted.
4. Scenarios: Federal Reserve 2019 unemployment paths through a satellite model
   fitted on 1986-2018 charge-off rates; weights from unemployment history.
5. Staging at the reporting date and ECL by scenario.
6. Back-test: the same method run as at March 2017 and March 2018, using only what
   was known then, against the losses of the following 12 months.

Usage: python run_analysis.py /path/to/accepted_2007_to_2018Q4.csv.gz
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from src.ecl import data as D, macro as M, hazard as H
from src.ecl.engine import project
from src.ecl.pd_model import Scorecard, gini, ks, psi, calibration_table

ROOT = Path(__file__).parent
OUT = ROOT / "output"
PANEL_START = "2012-07-01"          # the bureau fields used by the scorecard start here
SICR_RATIO, SICR_ABS = 1.7, 0.03    # Stage 2 if residual lifetime PD is 1.7x and 3 points above the PD expected at origination
FICO_FLOOR, FICO_DROP = 640, 40     # Stage 2 if the refreshed score is below 640 (the lender's entry bar was 660) and has fallen 40 points
RECOVERY_LAG = 12                   # months from default to recovery cash; the file has no recovery dates
LGD_SEASONING = 24                  # use only charge-offs at least this old, so recoveries are complete
CURE_SHARE_PAID_THIS_MONTH = 0.5    # judgement: delinquent loans that paid something this month roll at half the one-missed rate
MACRO_SENSITIVITY = 1.0             # Lending Club default odds move one-for-one with the industry's (assumption)
BACKTEST_DATES = ["2017-03-01", "2018-03-01"]
SUBGRADE = {g + str(i): k * 5 + i for k, g in enumerate("ABCDEFG") for i in range(1, 6)}


def month_no(d) -> np.ndarray:
    if isinstance(d, pd.Series):
        return (d.dt.year * 12 + d.dt.month).to_numpy()
    d = pd.Timestamp(d)
    return d.year * 12 + d.month


def scheduled_balance(principal, annual_rate, installment, age):
    r = np.asarray(annual_rate, float) / 1200.0
    g = (1 + r) ** np.asarray(age, float)
    return np.maximum(np.asarray(principal, float) * g - np.asarray(installment, float) * (g - 1) / r, 0.0)


def lgd_by_term(df, ex, asof, lag=RECOVERY_LAG):
    """Exposure-weighted LGD on charged-off loans that defaulted at least LGD_SEASONING months before `asof`."""
    default_month = month_no(df.issue_d) + ex.age.to_numpy()
    old = (df.loan_status.astype(str) == "Charged Off").to_numpy() & (default_month <= month_no(asof) - LGD_SEASONING)
    co = df[old]
    ead = (co.funded_amnt - co.total_rec_prncp).astype(float)
    rec = (co.recoveries - co.collection_recovery_fee).astype(float).clip(lower=0) * (1 + co.int_rate.astype(float) / 1200) ** -lag
    keep = ead > 0
    out = (ead[keep] - rec[keep]).clip(lower=0).groupby(co.term[keep]).sum() / ead[keep].groupby(co.term[keep]).sum()
    return {int(k): float(v) for k, v in out.items()}, int(keep.sum())


def fit_hazard(df, ex, score, band, asof):
    use = (df.issue_d >= PANEL_START).to_numpy() & (ex.max_age >= 1).to_numpy()
    cells = H.build_cells(month_no(df.issue_d)[use], df.term.to_numpy()[use], band[use], score[use],
                          ex.age.to_numpy()[use], ex.event.to_numpy()[use], int(month_no(asof)))
    return H.HazardModel().fit(cells), cells


def backtest(df, score, band, final_ex, asof):
    """Run the model as at `asof` and compare its 12-month expected loss with what happened next."""
    asof = pd.Timestamp(asof)
    ex_t = D.exits(df, asof)
    model, _ = fit_hazard(df, ex_t, score, band, asof)
    lgd_t, _ = lgd_by_term(df, ex_t, asof)
    live = ((ex_t.event == "censor") & (ex_t.max_age >= 1) & (df.issue_d >= PANEL_START)).to_numpy()
    b = df[live]
    age = ex_t.max_age.to_numpy()[live]
    bal = scheduled_balance(b.funded_amnt, b.int_rate, b.installment, age)
    lgd = b.term.map(lgd_t).to_numpy(float)
    p = project(model, b.term, age, score[live], bal, b.int_rate, b.installment, lgd, accrued_months=0)   # principal only, like the realised loss
    fin = final_ex[live]
    months_to_default = fin.age.to_numpy() - age
    hit = (fin.event == "default").to_numpy() & (months_to_default >= 1) & (months_to_default <= 12)
    ead = (b.funded_amnt - b.total_rec_prncp).astype(float).to_numpy()
    charged = (b.loan_status.astype(str) == "Charged Off").to_numpy()
    rec = np.where(charged, (b.recoveries - b.collection_recovery_fee).astype(float).clip(lower=0).to_numpy(), ead * (1 - lgd))
    loss = np.where(hit, np.maximum(ead - rec, 0) * (1 + b.int_rate.astype(float).to_numpy() / 1200) ** -np.clip(months_to_default, 1, 12), 0.0)
    d = pd.DataFrame({"band": pd.qcut(p["pd_12m"], 10, labels=False) + 1, "exposure": bal, "predicted_pd": p["pd_12m"],
                      "defaulted": hit.astype(float), "predicted_loss": p["ecl_12m"], "realised_loss": loss})
    by_band = d.groupby("band").agg(loans=("exposure", "size"), exposure=("exposure", "sum"), predicted_pd=("predicted_pd", "mean"),
                                    observed_default_rate=("defaulted", "mean"), predicted_loss=("predicted_loss", "sum"),
                                    realised_loss=("realised_loss", "sum"))
    summary = {"as_at": str((asof + pd.offsets.MonthEnd(0)).date()), "loans": int(live.sum()), "exposure": float(bal.sum()),
               "predicted_defaults": float(p["pd_12m"].sum()), "actual_defaults": int(hit.sum()),
               "predicted_loss": float(p["ecl_12m"].sum()), "realised_loss": float(loss.sum()),
               "loss_ratio_predicted_to_realised": float(p["ecl_12m"].sum() / loss.sum()),
               "gini_12m": float(gini(hit, p["pd_12m"])), "lgd_used": lgd_t}
    return summary, by_band


def main(path):
    cache = ROOT / "ecl_raw2.pkl"                       # optional local cache of the parsed file
    df = D.clean(pd.read_pickle(cache) if cache.exists() else D.load_raw(path))
    ex = D.exits(df)
    X = D.add_features(df)
    log = {}

    # 1. Scorecard ------------------------------------------------------------------------------
    dev, oot, y = D.scorecard_samples(df, ex)
    card = Scorecard().fit(X[dev], y[dev])
    score = card.score(X)
    sub = df.sub_grade.astype(str).map(SUBGRADE).astype(float)
    challenger = Scorecard().fit(X[dev].assign(sub_grade=sub[dev]), y[dev])
    from sklearn.ensemble import HistGradientBoostingClassifier
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(X.loc[dev, num], y[dev])
    p_oot = card.predict(X[oot])
    validation = pd.DataFrame({
        "loans": [int(dev.sum()), int(oot.sum())],
        "default_rate_12m": [y[dev].mean(), y[oot].mean()],
        "mean_predicted": [card.predict(X[dev]).mean(), p_oot.mean()],
        "gini": [gini(y[dev], score[dev]), gini(y[oot], score[oot])],
        "ks": [ks(y[dev], score[dev]), ks(y[oot], score[oot])],
    }, index=["Development: issued Jul 2012 to Dec 2015", "Out-of-time test: issued 2016 to 2017"])
    benchmarks = pd.Series({
        "Scorecard (champion, no lender grade)": gini(y[oot], score[oot]),
        "Lending Club sub-grade alone": gini(y[oot], sub[oot]),
        "Scorecard plus sub-grade (challenger)": gini(y[oot], challenger.score(X[oot].assign(sub_grade=sub[oot]))),
        "Gradient boosting on the same inputs (challenger)": gini(y[oot], gbm.predict_proba(X.loc[oot, num])[:, 1]),
        "Scorecard, 36-month loans": gini(y[oot & (df.term == 36)], score[(oot & (df.term == 36)).to_numpy()]),
        "Scorecard, 60-month loans": gini(y[oot & (df.term == 60)], score[(oot & (df.term == 60)).to_numpy()]),
    }, name="out_of_time_gini").to_frame()
    iv = pd.Series(card.iv_, name="information_value").sort_values(ascending=False).to_frame()
    iv["used"] = iv.index.isin(card.features_)
    iv["bands"] = [len(card.bins_[c]) - 1 if c in card.bins_ else X[c].nunique() for c in iv.index]
    iv["monotone"] = [card.is_monotone(c) if c in card.bins_ else None for c in iv.index]
    calib = calibration_table(y[oot], p_oot)
    band = np.searchsorted(H.score_bands(score[dev.to_numpy()]), score)

    # 2. Hazards --------------------------------------------------------------------------------
    model, cells = fit_hazard(df, ex, score, band, D.REPORTING_MONTH)
    cells["fitted_d"], cells["fitted_p"] = model.fitted("d", cells), model.fitted("p", cells)
    fit_by_band = cells.groupby("band")[["n", "d", "fitted_d", "p", "fitted_p"]].sum()
    resolved = ex[(df.issue_d >= PANEL_START) & (df.issue_d <= "2014-03-01") & (df.term == 36)].event.value_counts(normalize=True)
    hz = {}
    for t in H.TERMS:
        ages = np.arange(1, t + 1)
        med = np.array([np.median(score[(df.term == t).to_numpy() & (df.issue_d >= PANEL_START).to_numpy()])])
        hz[t] = pd.DataFrame({"default": 1 / (1 + np.exp(-model.linear("d", t, ages, med)[0])),
                              "prepay": 1 / (1 + np.exp(-model.linear("p", t, ages, med)[0]))}, index=pd.Index(ages, name="month"))

    # 3. LGD ------------------------------------------------------------------------------------
    lgd_t, lgd_n = lgd_by_term(df, ex, D.REPORTING_MONTH)
    lgd_undiscounted, _ = lgd_by_term(df, ex, D.REPORTING_MONTH, lag=0)

    # 4. Scenarios ------------------------------------------------------------------------------
    macro = M.load_macro()
    sat = M.fit_satellite(macro)
    sat_alt = M.fit_satellite(macro, "chargeoff_other_consumer")
    sat_pre = M.fit_satellite(macro, end="2006Q4")
    paths = M.scenario_paths()
    weights, severity, percentile, rises = M.scenario_weights(macro, paths, macro.unemployment_rate.loc["2018Q4"])
    shifts = M.odds_shift_by_month(sat, macro, paths, MACRO_SENSITIVITY)
    names = list(paths.columns)

    # 5. Back-test --------------------------------------------------------------------------------
    bt_summary, bt_bands = [], {}
    for t in BACKTEST_DATES:
        s_, b_ = backtest(df, score, band, ex, t)
        bt_summary.append(s_)
        bt_bands[s_["as_at"]] = b_
    bt = pd.DataFrame(bt_summary).drop(columns="lgd_used").set_index("as_at")

    # Post-model adjustment: the model fell short of realised losses on both past dates, so the modelled
    # ECL on performing loans is scaled by the average shortfall.
    pma = float(np.mean(bt.realised_loss / bt.predicted_loss))

    # 6. The book at the reporting date -----------------------------------------------------------
    book = df[df.loan_status.isin(D.LIVE) & (df.out_prncp > 0)].copy()
    pos = df.index.get_indexer(book.index)
    status = book.loan_status.astype(str)
    book["age"] = D.months_between(book.issue_d, D.REPORTING_MONTH).clip(lower=0)
    book["score_orig"] = score[pos]
    silent = D.months_between(book.last_pymnt_d, D.REPORTING_MONTH).fillna(99)
    delinquent = status.isin(["In Grace Period", "Late (16-30 days)", "Late (31-120 days)"])
    stage3 = (status == "Default") | ((status == "Late (31-120 days)") & (silent >= D.DEFAULT_LAG)) | (book.debt_settlement_flag.astype(str) == "Y")
    performing = ~delinquent & ~stage3
    # Refreshed credit score, used only for performing loans whose score was pulled in the last three months.
    fresh = performing & (book.last_credit_pull_d >= "2019-01-01") & (book.last_fico_range_low >= 300)
    x_now = X.loc[book.index].copy()
    x_now.loc[fresh, "fico"] = book.last_fico_range_low[fresh].astype(float).clip(300, 850)
    book["score_now"] = card.score(x_now)
    lgd = book.term.map(lgd_t).to_numpy(float)
    args = (book.term, book.age, book.score_now, book.out_prncp, book.int_rate, book.installment, lgd)
    first = np.clip(D.DEFAULT_LAG - silent.to_numpy(), 1, D.DEFAULT_LAG).astype(int)      # earliest month a third payment can be missed
    kw = {"first_default_month": first}
    proj = {n: project(model, *args, shift=shifts[n].to_numpy(), **kw) for n in names}
    at_orig = project(model, book.term, book.age, book.score_orig, book.out_prncp, book.int_rate, book.installment, lgd,
                      shift=shifts["Baseline"].to_numpy(), **kw)
    book["pd_12m"] = sum(weights[n] * proj[n]["pd_12m"] for n in names)
    book["pd_residual_now"] = proj["Baseline"]["pd_life"]
    book["pd_residual_expected_at_origination"] = at_orig["pd_life"]

    # Roll rates from the cross-section: loans charge off at a steady monthly flow, so the flow divided by the
    # stock of loans one or two payments behind estimates the share of each stock that goes on to default.
    all_status = df.loan_status.astype(str)
    co_month = df.last_pymnt_d[all_status == "Charged Off"].dt.to_period("M").value_counts().sort_index()
    flow = float(co_month.loc["2018-04":"2018-10"].mean())
    stock1 = int((delinquent & (silent == 1)).sum())
    stock2 = int((delinquent & (silent == 2)).sum()) + int(((all_status == "Charged Off") & (D.months_between(df.last_pymnt_d, D.REPORTING_MONTH) == 2)).sum())
    roll = {1: min(flow / stock1, 1.0), 2: min(flow / stock2, 1.0)}

    fico_fall = (book.fico_range_low - book.last_fico_range_low).astype(float)

    def stage_and_measure(ratio=SICR_RATIO, absolute=SICR_ABS, cure_share=CURE_SHARE_PAID_THIS_MONTH, projections=proj, w=weights,
                          lgd_vec=lgd, fico_floor=FICO_FLOOR, adjustment=None):
        adjustment = pma if adjustment is None else adjustment
        sicr = performing & (book.pd_residual_now >= ratio * book.pd_residual_expected_at_origination) & \
               (book.pd_residual_now - book.pd_residual_expected_at_origination >= absolute)
        hardship = performing & (book.hardship_flag.astype(str) == "Y")
        score_fall = fresh & (book.last_fico_range_low < fico_floor) & (fico_fall >= FICO_DROP)
        stage = pd.Series(1, index=book.index)
        stage[sicr | score_fall | hardship | delinquent] = 2
        stage[stage3] = 3
        trigger = pd.Series("Stage 1", index=book.index)
        trigger[score_fall] = "Credit score has fallen"
        trigger[sicr] = "PD has risen since origination"
        trigger[hardship] = "Hardship plan"
        trigger[delinquent] = "Payment missed (1 to 89 days)"
        trigger[stage3] = "Stage 3"
        r = book.int_rate.astype(float).to_numpy() / 1200
        missed = np.where(silent.to_numpy() >= 2, 2, 1)
        pd_roll = np.where(missed == 2, roll[2], roll[1]) * np.where(silent.to_numpy() == 0, cure_share, 1.0)
        fixed = np.where(stage3.to_numpy(), book.out_prncp.to_numpy(float) * (1 + r) ** 3 * lgd_vec,
                         pd_roll * book.out_prncp.to_numpy(float) * (1 + r) ** missed * lgd_vec)
        modelled = performing.to_numpy()
        by_scn = {}
        for n in names:
            e = np.where(stage.to_numpy() == 1, projections[n]["ecl_12m"], projections[n]["ecl_life"])
            by_scn[n] = np.where(modelled, e * adjustment, fixed)
        total = sum(w[n] * by_scn[n] for n in names)
        return stage, trigger, by_scn, total, pd_roll

    book["stage"], book["trigger"], by_scn, book["ecl"], pd_roll = stage_and_measure()
    for n in names:
        book[f"ecl_{n}"] = by_scn[n]
    exposure = float(book.out_prncp.sum())
    stage_tab = book.groupby("stage").agg(loans=("out_prncp", "size"), exposure=("out_prncp", "sum"), ecl=("ecl", "sum"))
    stage_tab.loc["Total"] = stage_tab.sum()
    stage_tab["coverage"] = stage_tab.ecl / stage_tab.exposure
    stage_tab["share_of_exposure"] = stage_tab.exposure / exposure
    trig_tab = book.groupby("trigger").agg(loans=("out_prncp", "size"), exposure=("out_prncp", "sum"), ecl=("ecl", "sum"))
    trig_tab["coverage"] = trig_tab.ecl / trig_tab.exposure
    trig_tab["share_of_exposure"] = trig_tab.exposure / exposure
    scn_tab = pd.DataFrame({"weight": weights, "peak_unemployment": paths.iloc[:13].max(),
                            "percentile_of_history": percentile,
                            "ecl_if_100pct_weight": [book[f"ecl_{n}"].sum() for n in names]}).loc[names]
    scn_tab["coverage"] = scn_tab.ecl_if_100pct_weight / exposure
    scn_tab.loc["Probability-weighted"] = [1.0, float((weights * paths.iloc[:13].max()).sum()), np.nan, book.ecl.sum(), book.ecl.sum() / exposure]
    pd_bands = pd.cut(book.pd_12m.where(performing), [0, 0.02, 0.04, 0.06, 0.10, 1.0],
                      labels=["0 to 2%", "2 to 4%", "4 to 6%", "6 to 10%", "Over 10%"]).astype(object)
    pd_bands = pd_bands.where(performing, np.where(stage3, "In default", "Payment missed"))
    quality = book.groupby([pd_bands, "stage"]).out_prncp.sum().unstack(fill_value=0.0)
    quality = quality.reindex(["0 to 2%", "2 to 4%", "4 to 6%", "6 to 10%", "Over 10%", "Payment missed", "In default"])
    grade_tab = book.groupby("grade", observed=True).agg(loans=("out_prncp", "size"), exposure=("out_prncp", "sum"), ecl=("ecl", "sum"),
                                                         pd_12m=("pd_12m", "mean"), stage2_share=("stage", lambda s: (s == 2).mean()))
    grade_tab["coverage"] = grade_tab.ecl / grade_tab.exposure

    # 7. Sensitivities ----------------------------------------------------------------------------
    reported = float(book.ecl.sum())
    sens = []

    def add(label, total, stage=None):
        sens.append({"test": label, "ecl": float(np.sum(total)), "change": float(np.sum(total) / reported - 1),
                     "stage2_share": float(book.out_prncp[stage == 2].sum() / exposure) if stage is not None else np.nan})

    for k in (0.5, 1.5):
        sh = M.odds_shift_by_month(sat, macro, paths, k)
        pj = {n: project(model, *args, shift=sh[n].to_numpy(), **kw) for n in names}
        add(f"Macro sensitivity {k:g}x the industry's", stage_and_measure(projections=pj)[3])
    sh = M.odds_shift_by_month(sat_alt, macro, paths, MACRO_SENSITIVITY)
    add("Satellite model on 'other consumer loans' charge-offs", stage_and_measure(projections={n: project(model, *args, shift=sh[n].to_numpy(), **kw) for n in names})[3])
    no_prepay = {n: project(model, *args, shift=shifts[n].to_numpy(), prepayment=False, **kw) for n in names}
    add("Early repayment ignored", stage_and_measure(projections=no_prepay)[3])
    equal = pd.Series({"Upside": 0.30, "Baseline": 0.40, "Adverse": 0.25, "Severely adverse": 0.05})
    add("Weights 30/40/25/5 in place of the measured ones", stage_and_measure(w=equal)[3])
    for ratio in (1.5, 2.0):
        st, _, _, tot, _ = stage_and_measure(ratio=ratio)
        add(f"Stage 2 trigger at {ratio:g}x the PD expected at origination", tot, st)
    st, _, _, tot, _ = stage_and_measure(ratio=1.0, absolute=0.01)
    add("Stage 2 trigger at any rise of 1 point", tot, st)
    for c in (0.25, 1.0):
        add(f"Delinquent loans that paid this month roll at {c:g}x the one-missed rate", stage_and_measure(cure_share=c)[3])
    for lag in (6, 24):
        lt, _ = lgd_by_term(df, ex, D.REPORTING_MONTH, lag=lag)
        add(f"Recoveries received {lag} months after default", stage_and_measure(lgd_vec=book.term.map(lt).to_numpy(float))[3] * np.where(performing, book.term.map(lt).to_numpy(float) / lgd, 1.0))
    for floor in (620, 660):
        st, _, _, tot, _ = stage_and_measure(fico_floor=floor)
        add(f"Score-fall trigger at {floor} in place of {FICO_FLOOR}", tot, st)
    add("No post-model adjustment", stage_and_measure(adjustment=1.0)[3])

    sens = pd.DataFrame(sens).set_index("test")
    # Controls ------------------------------------------------------------------------------------
    assert abs(stage_tab.loc["Total", "ecl"] - reported) < 1
    assert book.ecl.notna().all()
    assert (book.ecl <= book.out_prncp * 1.08 + 1e-6).all(), "ECL cannot exceed balance plus accrued interest"
    assert (proj["Baseline"]["ecl_life"] + 1e-6 >= proj["Baseline"]["ecl_12m"]).all()
    assert abs(weights.sum() - 1) < 1e-9

    # Outputs -------------------------------------------------------------------------------------
    OUT.mkdir(exist_ok=True)
    clean_ = lambda o: None if isinstance(o, float) and np.isnan(o) else o
    rec = lambda t, idx="index": [{k: clean_(v) for k, v in r.items()} for r in t.reset_index().rename(columns={t.index.name or "index": idx}).astype(object).to_dict("records")]
    headline = {
        "reporting_date": str(D.REPORTING_DATE.date()), "loans": int(len(book)), "exposure": exposure, "ecl": reported,
        "coverage": reported / exposure, "stages": rec(stage_tab, "stage"), "triggers": rec(trig_tab, "trigger"),
        "scenarios": rec(scn_tab, "scenario"), "sensitivity": rec(sens, "test"), "backtest": rec(bt, "as_at"),
        "validation": rec(validation, "sample"), "benchmarks": rec(benchmarks, "model"),
        "features": card.features_, "psi_dev_to_oot": psi(score[dev.to_numpy()], score[oot.to_numpy()]),
        "psi_dev_to_book": psi(score[dev.to_numpy()], book.score_orig.to_numpy()),
        "lgd_by_term": lgd_t, "lgd_undiscounted": lgd_undiscounted, "lgd_loans": lgd_n,
        "roll_rates": {"one_payment_missed": roll[1], "two_payments_missed": roll[2], "monthly_default_flow": flow,
                       "stock_one_missed": stock1, "stock_two_missed": stock2},
        "satellite": {"coefficients": dict(zip(sat["names"], map(float, sat["beta"]))), "t": dict(zip(sat["names"], map(float, sat["t"]))),
                      "r2": sat["r2"], "durbin_watson": sat["durbin_watson"], "quarters": sat["n"],
                      "change_coefficient_to_2006": float(sat_pre["beta"][1]), "change_coefficient_other_consumer": float(sat_alt["beta"][1])},
        "weights": {k: float(v) for k, v in weights.items()}, "severity": {k: float(v) for k, v in severity.items()},
        "history_mean_rise": float(rises.mean()), "weighted_scenario_rise": float((weights * severity).sum()),
        "peak_shift": {n: float(shifts[n].max()) for n in names},
        "period_effects_default": [float(v) for v in model.period_effects("d")],
        "resolved_36m_2012_14": {k: float(v) for k, v in resolved.items()},
        "uplift_weighted_vs_baseline": reported / float(book["ecl_Baseline"].sum()) - 1,
        "hazard_fit_ratio_by_band": [float(v) for v in (fit_by_band.fitted_d / fit_by_band.d)],
        "post_model_adjustment": pma, "ecl_before_adjustment": float(stage_and_measure(adjustment=1.0)[3].sum()),
        "no_conditioning_ecl": None,
        "mean_pd_12m_performing": float(book.pd_12m[performing].mean()),
        "refreshed_score_share": float(fresh.sum() / performing.sum()),
    }
    (OUT / "headline.json").write_text(json.dumps(headline, indent=2, default=float))

    sheets = [("ECL_by_stage", stage_tab), ("Stage_by_trigger", trig_tab), ("Scenarios", scn_tab), ("Unemployment_paths", paths),
              ("Credit_quality_by_PD_band", quality), ("ECL_by_grade", grade_tab), ("Sensitivity", sens), ("Backtest", bt.T),
              *[(f"Backtest_bands_{k[:4]}", v) for k, v in bt_bands.items()], ("Scorecard_validation", validation),
              ("Benchmarks", benchmarks), ("Calibration_out_of_time", calib), ("Information_value", iv),
              ("Hazard_36m", hz[36]), ("Hazard_60m", hz[60]), ("Hazard_fit_by_band", fit_by_band)]
    with pd.ExcelWriter(OUT / "ifrs9_ecl_pack.xlsx", engine="openpyxl") as xw:
        for name, t in sheets:
            t.to_excel(xw, sheet_name=name)
            ws = xw.sheets[name]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(13, max(len(str(c.value or "")) for c in col) + 2), 62)
            for row in ws.iter_rows(min_row=2):
                for c in row[1:]:
                    if isinstance(c.value, float):
                        c.number_format = "0.0000" if abs(c.value) < 5 else "#,##0"
            ws.freeze_panes = "B2"

    book["vintage"] = book.issue_d.dt.year
    book["stage_label"] = book.stage.map({1: "Stage 1", 2: "Stage 2", 3: "Stage 3"})
    long = book.melt(id_vars=["stage_label", "trigger", "grade", "term", "vintage", "out_prncp"],
                     value_vars=[f"ecl_{n}" for n in names] + ["ecl"], var_name="scenario", value_name="ecl_amount")
    long["scenario"] = long.scenario.str.replace("ecl_", "").replace({"ecl": "Probability-weighted"})
    long.groupby(["scenario", "stage_label", "trigger", "grade", "term", "vintage"], observed=True).agg(
        loans=("out_prncp", "size"), exposure=("out_prncp", "sum"), ecl=("ecl_amount", "sum")).reset_index().to_csv(OUT / "tableau_ecl_summary.csv", index=False)
    pd.concat([b.assign(as_at=k) for k, b in bt_bands.items()]).reset_index().to_csv(OUT / "tableau_backtest.csv", index=False)
    paths.rename_axis("quarter").reset_index().melt("quarter", var_name="scenario", value_name="unemployment_rate").to_csv(OUT / "tableau_scenarios.csv", index=False)

    from make_charts import charts
    charts(stage_tab, trig_tab, scn_tab, paths, weights, bt_bands, bt, hz, benchmarks)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    for t in (validation, benchmarks, stage_tab, trig_tab, scn_tab, quality, sens, bt.T):
        print(t.round(4).to_string(), "\n")
    print({k: headline[k] for k in ("lgd_by_term", "lgd_undiscounted", "roll_rates", "weights", "peak_shift", "period_effects_default",
                                    "resolved_36m_2012_14", "uplift_weighted_vs_baseline", "psi_dev_to_book", "post_model_adjustment", "ecl_before_adjustment", "mean_pd_12m_performing", "refreshed_score_share")})
    return book, headline


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "accepted_2007_to_2018Q4.csv.gz")
