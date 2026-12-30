# CreditStress VA — Commercial Loan Portfolio PD/LGD & CECL Stress-Testing Engine

**Author:** Sara Elizabeth Lipscomb, M.S. Finance  
**Domain:** Commercial Banking Credit Risk · ASC 326 (CECL) Allowance Modeling · Macroeconomic Stress Testing

## Overview

`creditstress-va` is a reproducible Python and SQLite stress-testing framework evaluating a **25-borrower Virginia and Mid-Atlantic commercial loan book** (~$517M total Exposure at Default) segmented across **Commercial Real Estate (CRE)**, **Agribusiness**, **Middle-Market Manufacturing**, and **Regional Distribution**.

The engine pulls live Federal Reserve macroeconomic anchors from St. Louis Fed **FRED** (`FEDFUNDS`, Moody's `BAA10Y` corporate credit spread, and `UNRATE`) and projects borrower-level **12-month Point-in-Time Probability of Default (PD)**, **collateral-stressed Loss Given Default (LGD)**, **lifetime ASC 326 Current Expected Credit Loss (CECL) reserves**, and **Risk-Weighted Asset (RWA) capital requirements** across four stress regimes.

---

## Quantitative Risk Methodology

### 1. Single-Factor Merton / Vasicek Conditional PD Migration
Each borrower's through-the-cycle risk rating maps to an unconditional default probability $\text{PD}_{\text{TTC}, i}$. Under macroeconomic and floating-rate debt-service stress index $Z_{i,s}$ (incorporating SOFR rate-shock coverage compression on floating-rate facilities), conditional 1-year default probability is given by:

$$\text{PD}_{i,s}^{\text{PIT}} = \Phi\!\left(\frac{\Phi^{-1}(\text{PD}_{\text{TTC}, i}) - \sqrt{\rho}\, Z_{i,s}}{\sqrt{1 - \rho}}\right)$$

with commercial asset correlation $\rho = 0.18$.

### 2. Collateral Haircuts & Multi-Year ASC 326 (CECL) Allowance
Stressed LGD incorporates sector-weighted collateral valuation haircuts (elevated for office/hospitality CRE relative to industrial/equipment collateral), while lifetime CECL expected credit loss integrates survival-adjusted cumulative default probability across each facility's remaining Weighted Average Life ($\text{WAL}_i$):

$$\text{ECL}_{i,s}^{\text{CECL}} = \text{EAD}_i \times \left[1 - \left(1 - \text{PD}_{i,s}^{\text{PIT}}\right)^{\lambda \cdot \text{WAL}_i}\right] \times \text{LGD}_{i,s}$$

---

## Quick Start & Outputs

```bash
git clone [https://github.com/slipscomb-fin/creditstress-va.git](https://github.com/slipscomb-fin/creditstress-va.git)
cd creditstress-va
pip install -r requirements.txt
python creditstress_engine.py
```

### Generated Audit Files (`./output/`)
- `virginia_25firm_loan_tape.csv` — 25-firm borrower attributes, baseline DSCR, LTV, rate structure (`Floating_SOFR` vs. `Fixed`), risk grade, and WAL.
- `cecl_stress_scenario_summary.csv` — Portfolio CECL allowance ($ and bps of EAD), sector Herfindahl concentration (`HHI`), criticized/watchlist migration share, and implied CET1 capital at $10.5\%$ of RWA across all 4 stress scenarios.
- `borrower_level_stressed_ecl.csv` — Granular facility-by-scenario stressed PD, LGD, ECL, and RWA schedule.
- `creditstress_va.sqlite` — Relational SQLite database containing `commercial_loan_tape` and `cecl_scenario_summary` tables for SQL & Tableau/Power BI querying.

---

## Disclaimer
All borrower names, facility balances, DSCR/LTV ratios, and risk ratings in `virginia_25firm_loan_tape.csv` are synthetic constructs created for portfolio demonstration and contain no proprietary bank or client data.
