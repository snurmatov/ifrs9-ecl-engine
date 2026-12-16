# Data sources

`fred_quarterly.csv`: Federal Reserve Economic Data (FRED), downloaded 17 December 2026, values to 2019 Q1.
- `unemployment_rate`: UNRATE, quarterly average of the monthly rate, 1948 Q1 onwards.
- `chargeoff_other_consumer`: COROCLACBS, charge-off rate on other consumer loans, all commercial banks, seasonally adjusted, annualised, per cent.
- `chargeoff_all_consumer`: CORCACBS, the same for all consumer loans.
These are today's published values, not the vintage available in March 2019; revisions to these series are small.

`fed_2019_scenarios_unemployment.csv`: quarterly unemployment rate in the Federal Reserve's 2019 supervisory scenarios (published February 2019), tables 2.A, 3.A and 4.A.

The Lending Club loan file is not in the repository because of its size. It is `accepted_2007_to_2018Q4.csv.gz` from the "All Lending Club loan data" dataset on Kaggle.
