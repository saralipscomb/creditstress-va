"""
CreditStress VA — Commercial Loan Book PD/LGD & ASC 326 (CECL) Stress-Testing Engine
Author: Sara Elizabeth Lipscomb, MSF

1. Pulls live U.S. macroeconomic time series from St. Louis Fed FRED public CSV endpoints
   (Effective Fed Funds Rate `FEDFUNDS`, Moody's Baa Corporate Spread `BAA10Y`, Civilian Unemployment `UNRATE`)
   with deterministic offline fallback so CI pipelines run reliably.
2. Persists a 25-borrower Virginia/Mid-Atlantic commercial loan portfolio in SQLite spanning
   Commercial Real Estate (CRE), Agribusiness, Middle-Market Manufacturing, and Healthcare/Logistics.
3. Applies a Vasicek / Merton single-factor latent credit index model to project stressed 12-month
   Probability of Default (PD), collateral-haircut Loss Given Default (LGD), Expected Credit Loss (ECL),
   and Basel III standardized Risk-Weighted Asset (RWA) migration across Baseline, Rate-Shock (+225 bps),
   Severe Recession, and Ag/CRE Sector Downturn scenarios.
"""

from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from scipy.stats import norm

FRED_GRAPH_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_SERIES = ["FEDFUNDS", "BAA10Y", "UNRATE"]


def fetch_fred_macro_anchor() -> dict[str, float]:
    """Fetches latest observed Fed Funds, Baa-10Y credit spread, and Unemployment rate from FRED."""
    macro = {"FEDFUNDS": 4.35, "BAA10Y": 1.85, "UNRATE": 4.20}
    for sid in FRED_SERIES:
        try:
            df = pd.read_csv(f"{FRED_GRAPH_CSV}?id={sid}")
            vals = pd.to_numeric(df[sid], errors="coerce").dropna()
            if not vals.empty:
                macro[sid] = round(float(vals.iloc[-1]), 3)
        except Exception:
            continue
    return macro


def build_25_firm_regional_portfolio(seed: int = 2025) -> pd.DataFrame:
    """Constructs a 25-firm Virginia / Mid-Atlantic commercial loan book across 4 core sectors."""
    rng = np.random.default_rng(seed)
    templates = [
        ("Shenandoah Valley Cold Storage LLC", "Agribusiness", "Harrisonburg, VA", 14_500_000, 1.48, 0.62, "Floating_SOFR"),
        ("Blue Ridge Precision Machining Inc.", "Manufacturing", "Staunton, VA", 18_200_000, 1.62, 0.58, "Floating_SOFR"),
        ("Tidewater Multimodal Logistics Corp.", "Distribution", "Richmond, VA", 24_000_000, 1.55, 0.64, "Fixed"),
        ("Charlottesville Medical Office Partners", "CRE_Office_Med", "Charlottesville, VA", 29_500_000, 1.31, 0.71, "Floating_SOFR"),
        ("Rockingham Poultry Integrators Co-op", "Agribusiness", "Rockingham, VA", 16_800_000, 1.44, 0.60, "Floating_SOFR"),
        ("Northern Virginia Class-A Flex REIT", "CRE_Industrial", "McLean, VA", 38_000_000, 1.39, 0.67, "Floating_SOFR"),
        ("Piedmont Hardwood & Forestry Products", "Agribusiness", " Lynchburg, VA", 9_400_000, 1.36, 0.55, "Fixed"),
        ("James River Packaging & Polymers", "Manufacturing", "Richmond, VA", 21_600_000, 1.70, 0.54, "Fixed"),
        ("Augusta Dairy & Feed Milling Group", "Agribusiness", "Waynesboro, VA", 11_200_000, 1.27, 0.66, "Floating_SOFR"),
        ("Dulles Corridor Hospitality Holdings", "CRE_Hospitality", "Herndon, VA", 31_000_000, 1.22, 0.74, "Floating_SOFR"),
        ("Roanoke Specialty Alloys & Fabrication", "Manufacturing", "Roanoke, VA", 19_800_000, 1.58, 0.59, "Floating_SOFR"),
        (" Loudoun Data Center Power Systems", "Manufacturing", "Ashburn, VA", 27_500_000, 1.88, 0.51, "Fixed"),
        ("Chesapeake Grain & Export Terminal", "Agribusiness", "Norfolk, VA", 22_400_000, 1.51, 0.61, "Floating_SOFR"),
        ("Henrico Multifamily Workforce LP", "CRE_Multifamily", "Richmond, VA", 34_200_000, 1.34, 0.69, "Fixed"),
        ("Winchester Cold-Chain Distribution", "Distribution", "Winchester, VA", 15_900_000, 1.60, 0.57, "Floating_SOFR"),
        ("Albemarle Vineyard & Beverage Group", "Agribusiness", "Charlottesville, VA", 8_600_000, 1.29, 0.63, "Fixed"),
        ("Fredericksburg Retail Commons LLC", "CRE_Retail", "Fredericksburg, VA", 25_100_000, 1.25, 0.72, "Floating_SOFR"),
        ("New River Industrial Automation", "Manufacturing", "Blacksburg, VA", 13_700_000, 1.76, 0.52, "Fixed"),
        ("Shenandoah Equipment Leasing & Fleet", "Distribution", "Harrisonburg, VA", 17_300_000, 1.49, 0.65, "Floating_SOFR"),
        ("Arlington Urban Mixed-Use Plaza", "CRE_Office_Med", "Arlington, VA", 41_500_000, 1.19, 0.76, "Floating_SOFR"),
        ("Southside Row-Crop & Ginning Assoc.", "Agribusiness", "Emporia, VA", 10_500_000, 1.33, 0.64, "Floating_SOFR"),
        ("Mid-Atlantic HVAC & Mechanical Svcs", "Distribution", "Richmond, VA", 14_900_000, 1.67, 0.53, "Fixed"),
        ("Culpeper Aggregates & Ready-Mix", "Manufacturing", "Culpeper, VA", 16_400_000, 1.53, 0.58, "Floating_SOFR"),
        ("fairfax Suburban Medical Pavilion", "CRE_Office_Med", "Fairfax, VA", 26_800_000, 1.41, 0.66, "Fixed"),
        ("Valley Apple & Controlled-Atmosphere Co", "Agribusiness", "Mount Jackson, VA", 7_900_000, 1.38, 0.60, "Floating_SOFR"),
    ]

    rows = []
    for idx, (name, sector, loc, ead, dscr, ltv, rate_type) in enumerate(templates, start=1):
        # Assign internal risk grade (1=Prime to 8=Substandard) from DSCR and LTV
        raw_score = 4.8 - 2.1 * (dscr - 1.25) + 3.4 * (ltv - 0.60) + float(rng.normal(0, 0.18))
        risk_grade = int(np.clip(round(raw_score), 2, 7))
        ttc_pd = {2: 0.0045, 3: 0.0085, 4: 0.0155, 5: 0.0285, 6: 0.0520, 7: 0.0940}[risk_grade]
        base_lgd = round(float(np.clip(0.22 + 0.52 * (ltv - 0.45), 0.18, 0.62)), 4)
        rem_maturity_yrs = round(float(rng.uniform(2.0, 5.5)), 2)

        rows.append(
            {
                "loan_id": f"VA-COM-{idx:03d}",
                "borrower_name": name.strip(),
                "sector": sector,
                "location": loc.strip(),
                "ead_usd": float(ead),
                "dscr_baseline": dscr,
                "ltv_baseline": ltv,
                "rate_structure": rate_type,
                "risk_rating": risk_grade,
                "ttc_pd": ttc_pd,
                "base_lgd": base_lgd,
                "WAL_years": rem_maturity_yrs,
            }
        )
    return pd.DataFrame(rows)


def run_vasicek_cecl_scenarios(portfolio: pd.DataFrame, macro: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Projects point-in-time stressed PD, collateral-stressed LGD, lifetime CECL reserve, and RWA
    under four macro/sector regimes using a Merton-Vasicek single-factor credit migration mapping.
    """
    scenarios = {
        "1_Baseline_Macro": {"z_macro": 0.10, "rate_shock_bps": 0.0, "collateral_haircut": 0.00, "cre_extra_z": 0.00, "ag_extra_z": 0.00},
        "2_Rate_Shock_+225bps": {"z_macro": -0.65, "rate_shock_bps": 225.0, "collateral_haircut": 0.08, "cre_extra_z": -0.45, "ag_extra_z": -0.25},
        "3_Severe_Recession": {"z_macro": -1.65, "rate_shock_bps": 50.0, "collateral_haircut": 0.18, "cre_extra_z": -0.60, "ag_extra_z": -0.35},
        "4_CRE_and_Ag_Stagflation": {"z_macro": -1.15, "rate_shock_bps": 175.0, "collateral_haircut": 0.15, "cre_extra_z": -0.85, "ag_extra_z": -0.75},
    }

    # Basel asset correlation rho ~ 0.18 for commercial/CRE exposures
    rho = 0.18
    detail_rows = []
    summary_rows = []

    # Portfolio Herfindahl-Hirschman sector concentration on [0, 1] scale
    sector_shares = portfolio.groupby("sector")["ead_usd"].sum() / portfolio["ead_usd"].sum()
    sector_hhi = float((sector_shares ** 2).sum())

    for scen_name, params in scenarios.items():
        scen_ecl_total = 0.0
        scen_rwa_total = 0.0
        downgraded_watch_ead = 0.0

        for _, loan in portfolio.iterrows():
            z = params["z_macro"]
            if loan["sector"].startswith("CRE"):
                z += params["cre_extra_z"]
            elif loan["sector"] == "Agribusiness":
                z += params["ag_extra_z"]

            # Floating-rate borrowers absorb interest-coverage squeeze under rate shocks
            floating_penalty = (
                0.28 * (params["rate_shock_bps"] / 100.0) if loan["rate_structure"] == "Floating_SOFR" else 0.04 * (params["rate_shock_bps"] / 100.0)
            )
            z_eff = z - floating_penalty

            # Vasicek conditional PD: Phi((Phi^-1(PD_ttc) - sqrt(rho)*Z) / sqrt(1 - rho))
            dd = norm.ppf(loan["ttc_pd"])
            pit_pd_1yr = float(norm.cdf((dd - np.sqrt(rho) * z_eff) / np.sqrt(1.0 - rho)))
            pit_pd_1yr = float(np.clip(pit_pd_1yr, 0.001, 0.45))

            # Frye-style collateral haircut impact on stressed LGD
            collateral_bump = params["collateral_haircut"] * (1.25 if loan["sector"].startswith("CRE") else 0.90)
            stressed_lgd = float(np.clip(loan["base_lgd"] + 0.65 * collateral_bump, 0.15, 0.78))

            # Multi-year ASC 326 CECL cumulative survival default probability across Weighted Average Life (WAL)
            effective_horizon = min(float(loan["WAL_years"]), 4.5)
            cumulative_pd = 1.0 - ((1.0 - pit_pd_1yr) ** (0.72 * effective_horizon))
            lifetime_cecl_usd = float(loan["ead_usd"]) * cumulative_pd * stressed_lgd

            # Risk-weight scaling (100% standard corporate baseline; 150% for high-volatility / criticized PD > 5%)
            rw_mult = 1.50 if pit_pd_1yr >= 0.055 else (1.15 if loan["sector"].startswith("CRE") else 1.00)
            rwa_usd = float(loan["ead_usd"]) * rw_mult

            if pit_pd_1yr >= 0.050:
                downgraded_watch_ead += float(loan["ead_usd"])

            scen_ecl_total += lifetime_cecl_usd
            scen_rwa_total += rwa_usd

            detail_rows.append(
                {
                    "scenario": scen_name,
                    "loan_id": loan["loan_id"],
                    "borrower_name": loan["borrower_name"],
                    "sector": loan["sector"],
                    "ead_usd": loan["ead_usd"],
                    "pit_pd_1yr_pct": round(pit_pd_1yr * 100.0, 3),
                    "stressed_lgd_pct": round(stressed_lgd * 100.0, 2),
                    "lifetime_cecl_reserve_usd": round(lifetime_cecl_usd, 2),
                    "rwa_usd": round(rwa_usd, 2),
                }
            )

        total_ead = float(portfolio["ead_usd"].sum())
        summary_rows.append(
            {
                "Scenario": scen_name,
                "Anchor_FedFunds_Pct": macro["FEDFUNDS"],
                "Anchor_BaaSpread_Pct": macro["BAA10Y"],
                "Total_Portfolio_EAD_USD": round(total_ead, 2),
                "Sector_Concentration_HHI": round(sector_hhi, 4),
                "Lifetime_CECL_Allowance_USD": round(scen_ecl_total, 2),
                "CECL_Reserve_Coverage_Bps": round((scen_ecl_total / total_ead) * 10_000, 1),
                "Criticized_Watchlist_Share_Pct": round((downgraded_watch_ead / total_ead) * 100.0, 2),
                "Implied_CET1_Capital_At_10_5Pct_RWA_USD": round(scen_rwa_total * 0.105, 2),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def persist_sqlite_audit(portfolio: pd.DataFrame, summary: pd.DataFrame, db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        portfolio.to_sql("commercial_loan_tape", conn, if_exists="replace", index=False)
        summary.to_sql("cecl_scenario_summary", conn, if_exists="replace", index=False)


def main() -> None:
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    macro = fetch_fred_macro_anchor()
    portfolio = build_25_firm_regional_portfolio()
    summary_df, detail_df = run_vasicek_cecl_scenarios(portfolio, macro)

    portfolio.to_csv(out_dir / "virginia_25firm_loan_tape.csv", index=False)
    summary_df.to_csv(out_dir / "cecl_stress_scenario_summary.csv", index=False)
    detail_df.to_csv(out_dir / "borrower_level_stressed_ecl.csv", index=False)
    persist_sqlite_audit(portfolio, summary_df, out_dir / "creditstress_va.sqlite")

    print(f"=== CreditStress VA — 25-Firm Commercial Loan Book (FRED Anchor: FedFunds={macro['FEDFUNDS']}%, Baa10Y={macro['BAA10Y']}%) ===")
    print(summary_df[["Scenario", "Total_Portfolio_EAD_USD", "Lifetime_CECL_Allowance_USD", "CECL_Reserve_Coverage_Bps", "Criticized_Watchlist_Share_Pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
