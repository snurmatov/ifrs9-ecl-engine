"""Load the Lending Club accepted-loans file and prepare the fields the model needs.

One definition of default is used everywhere: three monthly payments missed,
which is the 90 days past due presumption in IFRS 9 paragraph B5.5.37. The
file gives the month of the last payment, so default is dated three months
after it.

Source: "All Lending Club loan data" on Kaggle (accepted_2007_to_2018Q4.csv.gz,
2.26 million loans, status as at March 2019). The raw file is not in the
repository because of its size; see the README for where to get it.
"""
import numpy as np
import pandas as pd

USE = ["loan_amnt", "funded_amnt", "term", "int_rate", "installment", "grade", "emp_length",
       "home_ownership", "annual_inc", "verification_status", "issue_d", "loan_status", "purpose",
       "dti", "delinq_2yrs", "fico_range_low", "inq_last_6mths", "open_acc", "pub_rec", "revol_util",
       "total_acc", "out_prncp", "total_rec_prncp", "recoveries", "collection_recovery_fee",
       "last_pymnt_d", "last_fico_range_low", "application_type",
       "sub_grade", "next_pymnt_d", "last_credit_pull_d", "hardship_flag", "debt_settlement_flag",
       "acc_open_past_24mths", "bc_util", "mort_acc", "mths_since_recent_inq", "num_actv_rev_tl",
       "percent_bc_gt_75", "tot_hi_cred_lim", "annual_inc_joint", "dti_joint"]
CATEGORICAL = ["grade", "emp_length", "home_ownership", "verification_status", "loan_status",
               "purpose", "application_type", "sub_grade", "hardship_flag", "debt_settlement_flag"]
REPORTING_DATE = pd.Timestamp("2019-03-31")
REPORTING_MONTH = pd.Timestamp("2019-03-01")
DEFAULT_LAG = 3          # months without a payment before a loan counts as defaulted (90 days past due)
DEFAULTED = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]
REPAID = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
LIVE = ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)", "Default"]


def load_raw(path, chunksize: int = 150_000) -> pd.DataFrame:
    """Read the gzip file in chunks to keep memory low."""
    parts = []
    for ch in pd.read_csv(path, compression="gzip", usecols=USE, chunksize=chunksize, low_memory=False):
        ch = ch[ch.loan_amnt.notna()].copy()
        ch["issue_d"] = pd.to_datetime(ch.issue_d, format="%b-%Y")
        for c in ("last_pymnt_d", "next_pymnt_d", "last_credit_pull_d"):
            ch[c] = pd.to_datetime(ch[c], format="%b-%Y", errors="coerce")
        ch["term"] = ch.term.str.extract(r"(\d+)")[0].astype("int8")
        for c in ch.select_dtypes("float64"):
            ch[c] = ch[c].astype("float32")
        parts.append(ch)
    df = pd.concat(parts, ignore_index=True)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def months_between(start: pd.Series, end) -> pd.Series:
    end = pd.to_datetime(end)
    if isinstance(end, pd.Timestamp):
        return (end.year - start.dt.year) * 12 + (end.month - start.dt.month)
    return (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the 2007-2010 loans that did not meet the credit policy; they are a separate legacy book."""
    return df[~df.loan_status.astype(str).str.startswith("Does not meet")].copy()


def exits(df: pd.DataFrame, asof=REPORTING_MONTH) -> pd.DataFrame:
    """How and when each loan left the book, using only what was known at `asof`.

    event: 'default' (three payments missed), 'prepay' (repaid in full more than a
    month before maturity), 'mature' (repaid on schedule) or 'censor' (still open).
    age: months on book at the event, between 1 and the loan's term.
    """
    asof = pd.Timestamp(asof)
    status = df.loan_status.astype(str)
    term = df.term.astype(int)
    max_age = months_between(df.issue_d, asof)
    age_last = months_between(df.issue_d, df.last_pymnt_d).fillna(0).clip(lower=0)
    silent = (months_between(df.last_pymnt_d, REPORTING_MONTH)).fillna(99)
    bad = status.isin(["Charged Off", "Default"]) | ((status == "Late (31-120 days)") & (silent >= DEFAULT_LAG))
    paid = status == "Fully Paid"
    event_age = pd.Series(np.where(bad, age_last + DEFAULT_LAG, np.where(paid, age_last, 10_000)), index=df.index)
    # A charge-off recorded sooner than three months after the last payment is dated at the reporting month.
    event_age = np.minimum(event_age, np.where(bad, np.maximum(months_between(df.issue_d, REPORTING_MONTH), 1), 10_000))
    event = np.where(bad, "default", np.where(paid & (age_last < term - 1), "prepay", np.where(paid, "mature", "censor")))
    known = (event_age <= max_age) & (event != "censor")
    out = pd.DataFrame({"event": np.where(known, event, "censor"),
                        "age": np.where(known, event_age, max_age)}, index=df.index)
    out.loc[(out.age >= term) & (out.event == "censor"), "event"] = "mature"
    out["age"] = np.minimum(out.age, term).clip(lower=0).astype(int)
    out.loc[out.event.isin(["default", "prepay"]) & (out.age < 1), "age"] = 1
    out["max_age"] = max_age
    return out


def add_features(df: pd.DataFrame, fico_col: str = "fico_range_low") -> pd.DataFrame:
    """Model inputs, all known at origination. `fico_col` lets the model be re-scored on the refreshed FICO."""
    joint = df.application_type.astype(str) == "Joint App"
    income = df.annual_inc.astype(float).where(~(joint & df.annual_inc_joint.notna()), df.annual_inc_joint.astype(float)).clip(5_000, 1_000_000)
    dti = df.dti.astype(float).where(~(joint & df.dti_joint.notna()), df.dti_joint.astype(float))
    x = pd.DataFrame(index=df.index)
    x["fico"] = df[fico_col].astype(float).clip(300, 850)
    x["dti"] = dti.clip(0, 60)
    x["revol_util"] = df.revol_util.astype(float).clip(0, 150)
    x["log_income"] = np.log(income)
    x["loan_to_income"] = (df.loan_amnt.astype(float) / income).clip(0, 1.5)
    x["instalment_to_income"] = (df.installment.astype(float) * 12 / income).clip(0, 0.6)
    x["inquiries"] = df.inq_last_6mths.astype(float).clip(0, 6)
    x["delinq_2yrs"] = df.delinq_2yrs.astype(float).clip(0, 4)
    x["open_acc"] = df.open_acc.astype(float).clip(0, 40)
    x["accounts_opened_24m"] = df.acc_open_past_24mths.astype(float).clip(0, 20)
    x["card_utilisation"] = df.bc_util.astype(float).clip(0, 150)
    x["mortgage_accounts"] = df.mort_acc.astype(float).clip(0, 8)
    x["months_since_inquiry"] = df.mths_since_recent_inq.astype(float).clip(0, 24)
    x["active_revolving"] = df.num_actv_rev_tl.astype(float).clip(0, 20)
    x["cards_over_75pct"] = df.percent_bc_gt_75.astype(float).clip(0, 100)
    x["log_credit_limit"] = np.log(df.tot_hi_cred_lim.astype(float).clip(1_000, 2_000_000))
    x["term_60"] = (df.term == 60).astype(float)
    x["home"] = df.home_ownership.astype(str).where(df.home_ownership.astype(str).isin(["RENT", "MORTGAGE", "OWN"]), "OTHER")
    x["purpose"] = df.purpose.astype(str).where(df.purpose.astype(str).isin(
        ["debt_consolidation", "credit_card", "home_improvement", "small_business", "major_purchase"]), "other")
    x["verified"] = df.verification_status.astype(str)
    x["emp_length"] = df.emp_length.astype(str).replace({"nan": "missing"})
    return x


def scorecard_samples(df: pd.DataFrame, ex: pd.DataFrame):
    """Target: default within 12 months of issue.

    Development: loans issued July 2012 to December 2015 (the bureau fields start in
    mid-2012, and every outcome was known by March 2017, the first back-test date).
    Out-of-time test: loans issued 2016 and 2017, untouched by any fitting.
    """
    y = ((ex.event == "default") & (ex.age <= 12)).astype(int)
    issued = df.issue_d
    dev = (issued >= "2012-07-01") & (issued <= "2015-12-01")
    oot = (issued >= "2016-01-01") & (issued <= "2017-12-01")
    return dev, oot, y
