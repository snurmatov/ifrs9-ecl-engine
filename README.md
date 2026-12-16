# IFRS 9 expected credit loss on a $9.5bn consumer loan book

I built this engine to learn how a bank arrives at its loan loss provision under IFRS 9, and then to test whether the answer holds up. It takes the public Lending Club loan file (2.26 million loans, status at March 2019), models the monthly chance that each loan defaults or is repaid early, sorts the 907,904 loans still outstanding into the three IFRS 9 stages and calculates the expected credit loss under four unemployment scenarios. It then runs the same method as at March 2017 and March 2018, using only what was known on those dates, and compares the result with the losses that followed.

The loans and their outcomes are real. Lending Club was a US marketplace lender that did not report under IFRS 9, so the provision is my own calculation and the judgements in it are mine. The work follows the standard and the practice papers I could find, but nobody has audited it.

## Results at 31 March 2019

| | Exposure | Share | Expected credit loss | Coverage |
|---|---|---|---|---|
| Stage 1: performing, 12-month loss | $8,633m | 90.8% | $545m | 6.3% |
| Stage 2: risk has risen, lifetime loss | $766m | 8.1% | $220m | 28.7% |
| Stage 3: in default (90 days past due) | $111m | 1.2% | $106m | 95.2% |
| Total | $9,510m | | $871m | 9.2% |

| Scenario | Peak unemployment | Weight | Provision at a 100% weight |
|---|---|---|---|
| Upside | 3.7% | 39% | $796m |
| Baseline | 4.1% | 24% | $804m |
| Adverse | 7.0% | 33% | $979m |
| Severely adverse | 10.0% | 3% | $1,170m |
| Probability-weighted | | | $871m |

The weighted provision is 8.4% above the baseline, because a recession adds far more to losses than a good economy removes.

## Does it work? The back-test

| Model run as at | Loans | Predicted 12-month loss | Loss that followed | Predicted / realised | Defaults predicted | Defaults that followed |
|---|---|---|---|---|---|---|
| 31 March 2017 | 806,584 | $564m | $602m | 94% | 66,587 | 69,146 |
| 31 March 2018 | 893,932 | $575m | $652m | 88% | 70,603 | 73,415 |

The model predicted the number of defaults to within 4% on both dates and ranked borrowers correctly in every risk band (the Gini on 12-month default was 36% and 35%). It was short on the amount of loss by 6% and 12%. Default rates on this book rose every year from 2014, and a model fitted to the latest 12 months lags a rising trend. I therefore scale the modelled loss on performing loans by 1.10, the average shortfall. That post-model adjustment adds $56m and is shown as its own line in the sensitivity table.

Losses over the 12 months after each date ran at 7.0% of balances. My first version of this engine put Stage 1 coverage at 4.6% and the provision at $478m. It had no back-test, so nothing told me it was too low.

![Back-test](output/chart_backtest.png)
![ECL by stage](output/chart_ecl_by_stage.png)
![Stage 2 and 3 by trigger](output/chart_stage_triggers.png)
![Scenarios](output/chart_scenarios.png)
![ECL by scenario](output/chart_ecl_by_scenario.png)
![Hazards](output/chart_hazards.png)

The two-page memo is in [`output/ECL_memo.pdf`](output/ECL_memo.pdf). The results are also on a [Tableau Public dashboard](https://public.tableau.com/views/IFRS9expectedcreditlossengine/IFRS9expectedcreditlossona9_5bnconsumerloanbookLendingClub31March2019).

## Method

**One definition of default.** A loan is in default once three monthly payments have been missed, the 90 days past due presumption in IFRS 9 paragraph B5.5.37. The file records the month of the last payment, so default is dated three months later. The same definition drives the model, the loss given default, Stage 3 and the back-test. Lending Club's own "Default" status starts at 121 days, which would leave loans 90 to 120 days late in Stage 2.

**Application scorecard.** A weight-of-evidence scorecard with monotone bands predicts default within 12 months of issue from 18 inputs known at origination. It was developed on 826,382 loans issued from July 2012 to December 2015 and tested on 877,986 loans issued in 2016 and 2017.

| Out-of-time test, loans issued 2016 to 2017 | Gini |
|---|---|
| Scorecard used in the engine (no lender grade) | 37% |
| Lending Club's sub-grade on its own | 41% |
| Scorecard with the sub-grade added | 43% |
| Gradient boosting on the same inputs | 41% |

I kept the lender's grade and interest rate out of the model. They are Lending Club's own estimate of risk, and a bank building its own model would not have them. The cost is six points of Gini against the version that includes the grade, and four against gradient boosting. The score is stable: the population stability index is 0.01 between the development and test samples and 0.06 between the development sample and the March 2019 book.

**Monthly hazards with early repayment as a competing risk.** For each month of a loan's life the model gives the chance of default and the chance of early repayment, given that the loan is still open. Each depends on the loan's age, its term, its score and the calendar year. Loans still open in March 2019 are treated as censored, so recent vintages contribute what is known about them and no more. Of the 36-month loans issued between July 2012 and March 2014, 53% were repaid early, 35% ran to term and 13% defaulted. A loan that may be repaid next month has less time in which to default, so leaving early repayment out would raise the provision by 9.3%.

**Conditions at the reporting date.** The calendar-year effect measures how far each past year sat from the latest 12 months, and projections start from the latest 12 months. A borrower who paid this month cannot be three payments behind until the third month ahead, so the default hazard is zero until then. The loans that will default sooner are already in arrears and are measured from their arrears status.

**Exposure at default** is the scheduled balance when payments stopped, plus three months of unpaid interest.

**Loss given default** is 91% for 36-month loans and 92% for 60-month loans, measured on 119,413 charge-offs at least two years old so that recoveries are complete. Recoveries are discounted at the contract rate over an assumed 12 months, because the file has no recovery dates.

**Staging.**

| Stage | Rule | Exposure |
|---|---|---|
| 3 | Three or more payments missed, Lending Club "Default" status, or a debt settlement | $111m |
| 2 | Any missed payment short of default, including the grace period | $273m |
| 2 | Refreshed credit score below 640 and at least 40 points lower than at origination | $490m |
| 2 | Residual lifetime PD at least 1.7 times, and 3 points above, the PD expected at origination for the same remaining life | $2m |
| 2 | Hardship plan | under $1m |
| 1 | Everything else | $8,633m |

Lending Club did not lend below a score of 660, so a borrower now under 640 would no longer qualify for the loan. The comparison of residual lifetime PDs is the test in paragraph B5.5.11. It rarely binds here because the only input I can refresh is the credit score, which is why the score-fall rule does most of the work.

Loans one or two payments behind carry a roll rate to default of 66% and 80%. I estimated these from the cross-section: about 6,700 loans a month go on to charge off, against 10,100 loans one payment behind and 8,400 two payments behind.

**Scenarios.** The Lending Club file starts after the 2008 recession, so it cannot show what a downturn does to these loans. I fitted a satellite model on the Federal Reserve's charge-off rate for consumer loans at commercial banks from 1986 to 2018, which covers three recessions:

logit(charge-off rate) = -0.44 + 0.056 x (change in unemployment over four quarters) + 0.88 x (last quarter's logit)

The coefficient on unemployment has a t-statistic of 6.3 and is 0.047 when the model is fitted only to 2006. The level of unemployment adds nothing stable, so I left it out. Unemployment follows the Federal Reserve's 2019 supervisory baseline, adverse and severely adverse paths, published in February 2019, plus an upside of my own. In the severely adverse path the odds of default peak at 2.5 times their starting level.

**Weights.** I measured the largest rise in unemployment over 13 quarters from every starting quarter since 1948 and gave each scenario the share of history that lies nearer to it than to its neighbours. The weighted scenarios imply an average rise of 1.30 points, against 1.25 in the history, so the weights carry no hidden tilt.

## Sensitivities

| Change | Effect on the $871m provision |
|---|---|
| Early repayment ignored | +9.3% |
| No post-model adjustment | -6.5% |
| Lending Club defaults 1.5 times as sensitive to the economy as the industry's | +3.6% |
| Half as sensitive | -2.9% |
| Delinquent loans that paid something this month roll at the full one-missed rate (base: half) | +2.8% |
| Recoveries arrive after 24 months (base: 12) | +1.4% |
| Score-fall trigger at 660 (Stage 2 share rises to 10.1%) | +1.2% |
| Score-fall trigger at 620 (Stage 2 share falls to 6.1%) | -1.0% |
| Scenario weights of 30/40/25/5 | -0.8% |
| Satellite model fitted to "other consumer loans" | -0.6% |

## Judgements and adjustments

| Item | Size | Basis | What would replace it |
|---|---|---|---|
| Post-model adjustment of 1.10 on performing loans | +$56m | Average shortfall in two back-tests | A model with a trend or macro term that closes the back-test gap |
| Roll rates of 66% and 80% for loans in arrears | $154m of provision | Steady-state estimate from one snapshot | Roll rates from monthly payment history |
| Delinquent loans that paid this month roll at half the one-missed rate | -$24m against the full rate | Judgement | The same history |
| Score-fall trigger at 640 and 40 points | Stage 2 share of 5.2% | Judgement anchored on the lender's entry score | A behavioural score fitted to payment history |
| Lending Club as sensitive to the economy as bank consumer loans | $56m between 0.5 and 1.5 times | Assumption; the file has no recession | Loan-level data through a downturn |
| Recoveries 12 months after default | 1.4 points of LGD | Assumption; no recovery dates | Dated recovery cash flows |

## What it leaves out

The contract rate stands in for the effective interest rate, because origination fees are not in the file. Cured arrears are invisible in a single snapshot, so the roll rates and the staging of past dates are approximations. Loss given default has no link to the economy. The refreshed credit score enters a model whose weights were estimated on scores at origination. There is no movement table from one reporting date to the next. The macro series are today's published values and not the vintage available in March 2019.

## How I checked it

There are 23 automated tests on small made-up inputs, so they run without the loan file. They check the dating of default, the monotone bands, the counts of loans at risk, the engine against hand calculations with constant hazards, the exposure at default, the discounting of recoveries, the published peaks of the scenarios and that the weights carry no tilt. The run stops if any loan's expected loss exceeds its balance plus interest. The hazard model reproduces the observed number of defaults at every month of age exactly and within 6% in each of 20 score bands.

## What changed after review

I had the first version reviewed against the standard and published practice, then rebuilt it.

| First version | This version |
|---|---|
| Default at charge-off, timed from the first missed payment | Default at three missed payments, one definition throughout |
| Loans 90 to 120 days late in Stage 2 | Stage 3 |
| Lifetime PD from a scorecard and a timing curve, no early repayment | Monthly hazards of default and early repayment, with censoring |
| Stage 2 test on full-life PDs | Residual-life PDs, plus arrears, hardship and a score-fall trigger |
| Scenarios of plus or minus one or two standard deviations with chosen weights | Federal Reserve unemployment paths through a satellite model, weights from history |
| Correlation borrowed from capital rules | Removed |
| Model level reset on the test sample | Separate development and test samples; level taken from the latest 12 months |
| No back-test | Back-tests at two dates and a logged adjustment |
| Provision of $478m, coverage 5.0% | $871m, coverage 9.2% |

## Run it

Download `accepted_2007_to_2018Q4.csv.gz` from the "All Lending Club loan data" dataset on Kaggle (it is too large for this repository), then:

```
pip install -r requirements.txt
python run_analysis.py /path/to/accepted_2007_to_2018Q4.csv.gz
python make_memo.py
pytest
```

The run takes about five minutes. `output/` holds the Excel pack (17 sheets), the charts, the memo and the extracts behind the Tableau dashboard. `data/` holds the macro series and the scenario paths with their sources.

Shukurullo Nurmatov, December 2026
