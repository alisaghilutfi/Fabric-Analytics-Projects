# AI-readiness change list: sm_AaltoEE_Forecast

**Status:** PARTLY APPLIED, 2026-12-31. D1 (option A) and D2 are live (commit `b50c304`, PR #159), and the section 6
corrections are made. Sections 2, 4 and 5 are still drafts. Section 1 describes the state before the fix.
**Evidence:** TMDL, notebooks 01-03, report definition, and read-only DAX on the live model (2026-12-31).

Replaces the enrichment recorded on 2026-09-28, which is in neither Git nor the live model.

## Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| D1 | Fix the pipeline date relationship (section 1)? | Yes, option A, before relying on any "2026" answer |
| D2 | Hide the 41 columns in section 3? | Yes |
| D3 | Are the descriptions marked **Confirm** correct? | Needs your or Finance's knowledge |
| D4 | Skip the "Date" data categories (section 5)? | Yes, skip |

## 1. Fix first: pipeline rows don't match the date table

`gold_dim_date` has one row per month (the 1st). `gold_fact_pipeline[Est_Closing_Date]` holds actual days, so
122 of 126 opportunities match no date row. Those rows carry all EUR 828,900 of the weighted pipeline.

| Total Forecast EUR | Value |
|---|---|
| No year filter (Overview page) | 22,079,994 |
| Year = 2026 (Monthly Forecast page) | 21,251,094 |

The two pages therefore disagree by EUR 828,900. Descriptions can't fix this.

- **Option A (recommended):** add `Closing_Month_Start` (first day of the closing month) to `gold_fact_pipeline` in
  notebook 02 and point the relationship at it. Year = 2026 then gives a weighted pipeline of EUR 821,400 and a
  total of EUR 22,072,494, which matches the demo answers in CONTEXT.md. Running notebook 02 also appends a new
  snapshot version. Add `joinOnDateBehavior: datePartOnly` to the relationship, as the repo CLAUDE.md requires. On its
  own that setting would not fix this, because the days still differ.
- **Option B:** make `Weighted Pipeline EUR` ignore date filters. It always returns EUR 828,900, but repeats that
  value in every month and year.

**Question for Finance:** EUR 7,500 of "this year" value sits on opportunities closing in 2027. Option A leaves it
out of 2026. Is that right?

## 2. Table descriptions (7)

| Table | Description |
|---|---|
| `gold_fact_net_sales` | Actual net sales in EUR from Jeeves, Jan-Aug 2026. One row per source line by BU, cost centre, project and month. Includes credit notes (negative) and zero rows. Use Actual Net Sales EUR. |
| `gold_fact_accruals` | Accrued net sales forecast in EUR, Sep-Dec 2026, from project delivery. One row per source accrual line by project and month. Use Accrued Forecast EUR. Not actuals. |
| `gold_fact_pipeline` | Open CRM opportunities from Dynamics 365. One row per opportunity (126), closing 2024-2028. Not booked sales. Use Weighted Pipeline EUR for forecasts, Total Pipeline EUR for unweighted value. |
| `gold_forecast_snapshot` | Saved forecast versions, one set per pipeline run. One row per version, BU, month and component. Always filter to one version or totals double count. Not linked to the date table. |
| `gold_dim_bu` | Business units: ExEd Programs, Qualification Programs, University Programs and Unassigned. Use for any breakdown or filter by business unit. |
| `gold_dim_date` | Monthly calendar, Jan 2024 to Dec 2028. One row per month, dated the 1st. No daily detail. Use for year, quarter and month filters on actuals and accruals. |
| `_Measures` | All business measures for actuals, accrued forecast, pipeline and snapshots. Use these instead of summing columns. |

If option A is applied, change the end of the `gold_dim_date` text to "on actuals, accruals and pipeline".

## 3. Columns to hide (41)

Report visuals that already use these columns keep working.

| Table | Hide | Why |
|---|---|---|
| `gold_dim_bu` | `BU_Sort` | Sort key |
| `gold_dim_date` | `Month_Number`, `Month_Short`, `Month_Sort` | Sort keys and a duplicate label |
| `gold_fact_net_sales` | `BU`, `Date`, `Year_Month`, `Quarter`, `Month_Name`, `Period_Type` | Use the BU and date tables |
| `gold_fact_net_sales` | `Net_Sales` | Use the measure |
| `gold_fact_net_sales` | `Validation_Flag`, `Ingestion_Timestamp`, `Source_File` | Operational metadata |
| `gold_fact_accruals` | `BU`, `Date`, `Net_Sales_Year`, `Net_Sales_Month`, `Quarter`, `Month_Name`, `Period_Type` | Use the BU and date tables |
| `gold_fact_accruals` | `Accrued_Net_Sales_Forecast` | Use the measure |
| `gold_fact_accruals` | `Validation_Flag`, `Ingestion_Timestamp`, `Source_File` | Operational metadata |
| `gold_fact_pipeline` | `BU`, `BU_Sort`, `Closing_Month` | Use the BU table; helper columns |
| `gold_fact_pipeline` | `Closing_Date` | Same day as `Est_Closing_Date` in all 126 rows |
| `gold_fact_pipeline` | `Value_EUR`, `Est_Value`, `Weighted_Value`, `Weighted_Value_This_Year` | Use the measures; `Est_Value` equals `Value_EUR` in every row |
| `gold_fact_pipeline` | `Validation_Flag`, `Ingestion_Timestamp`, `Source_File` | Operational metadata |
| `gold_forecast_snapshot` | `BU`, `Date`, `Amount`, `Snapshot_Timestamp`, `Snapshot_Date` | Use the BU table, the measures and `Snapshot_Version` |

**Agent impact:** Microsoft says hidden columns can't yet be selected in a data agent's own schema settings. The
agent currently selects every column, so review its selection after this change. `Closing_Year` stays visible
because it is the only reliable year filter for pipeline until section 1 is fixed.

## 4. Visible column descriptions (25)

| Table | Column | Description | Confirm? |
|---|---|---|---|
| `gold_dim_bu` | `BU_Name` | Business unit name. "Unassigned" means the source had no business unit (4 accrual rows, EUR 42,550). | |
| `gold_dim_date` | `Date` | First day of the month. Represents the whole month, not a single day. | |
| `gold_dim_date` | `Year` | Calendar year, 2024-2028. Actuals and accruals exist only for 2026. | |
| `gold_dim_date` | `Month_Name` | Full month name, for example January. Combine with Year, because names repeat across years. | |
| `gold_dim_date` | `Quarter` | Calendar quarter, Q1 to Q4. Combine with Year. | **Confirm** fiscal year = calendar year |
| `gold_dim_date` | `Year_Month` | Year and month as text, yyyy-MM, for example 2026-09. Use for trends across years. | |
| `gold_dim_date` | `Period_Type` | Historical (before 2026), Actuals (Jan-Aug 2026), Forecast (Sep-Dec 2026) or Future (after 2026). Fixed dates, not rolling. | |
| `gold_fact_net_sales` | `Cost_Center` | Cost centre code and name from Jeeves, for example 840 ExEd BU. Available for actuals only. | |
| `gold_fact_net_sales` | `Project` | Project code from Jeeves, for example P8404040. Same code format as Project_Number in accruals, but the two tables are not linked. | |
| `gold_fact_accruals` | `Project_Number` | Project code from project delivery, for example P8404040. Same code format as Project in net sales, but the two tables are not linked. | |
| `gold_fact_accruals` | `Accrual_Type` | Method used to accrue the forecast: Project Accrual Plan, Monthly Auto-Accrual, Actual Close Date, Module Accrual or Program Start Month. | |
| `gold_fact_accruals` | `Accrual_Basis` | Detailed accrual rule from the source, for example Module 2,00/8,00 Days. Use Accrual_Type for grouping. | **Confirm** what the day ratio means |
| `gold_fact_pipeline` | `Opportunity_Name` | Name of the CRM opportunity. Unique per row. | |
| `gold_fact_pipeline` | `Est_Closing_Date` | Estimated closing date in the CRM. Some dates are in the past although the opportunity is still open. | |
| `gold_fact_pipeline` | `Closing_Year` | Year of the estimated closing date, 2024-2028. Use this to filter pipeline by year. | |
| `gold_fact_pipeline` | `Program_Start_Date` | Programme start date. Simulated in the source file, so do not use for real planning. | **Confirm** still simulated |
| `gold_fact_pipeline` | `Probability` | Probability of winning, as a fraction from 0 to 1. Blank for 2 opportunities, which count as 0 in weighted values. Average it, never sum it. | |
| `gold_fact_pipeline` | `Probability_Band` | Low (30% or less), Medium (31-60%), High (above 60%) or Unknown (no probability given). | |
| `gold_fact_pipeline` | `This_Year_Pct` | Share of the opportunity's value expected this year, 0 to 100. Drives Weighted Pipeline EUR. Never sum it. | **Confirm** this year = 2026 |
| `gold_fact_pipeline` | `Next_Year_Pct` | Share of the opportunity's value expected next year, 0 to 100. Not included in Weighted Pipeline EUR. Never sum it. | **Confirm** next year = 2027 |
| `gold_forecast_snapshot` | `Snapshot_Version` | Pipeline run ID, yyyyMMdd_HHmmss. The highest value is the latest. Filter to one version before totalling. | |
| `gold_forecast_snapshot` | `Component` | Part of the forecast: Actuals, Accruals or Pipeline. | |
| `gold_forecast_snapshot` | `Period_Type` | Actuals (Jan-Aug), Forecast (Sep-Dec) or Pipeline (full-year amount with no month). | |
| `gold_forecast_snapshot` | `Month_Name` | Month of the snapshot amount. Pipeline rows show Full Year because they have no month. | |
| `gold_forecast_snapshot` | `Quarter` | Quarter of the snapshot amount. Pipeline rows show Full Year because they have no quarter. | |

## 5. Other metadata

| Change | Objects | Why |
|---|---|---|
| Set summarization to none | `gold_dim_date`: `Year`, `Month_Number`, `Month_Sort`; `gold_dim_bu`: `BU_Sort`; `gold_fact_net_sales`: `Year_Month`; `gold_fact_accruals`: `Net_Sales_Year`, `Net_Sales_Month`; `gold_fact_pipeline`: `Closing_Year`, `Closing_Month`, `BU_Sort`, `Probability`, `This_Year_Pct`, `Next_Year_Pct` | These default to sum, which gives meaningless totals |
| Sort `gold_dim_date[Month_Name]` by `Month_Number` | 1 column | It sorts by `Month_Sort` (yyyyMM), which has 5 values per month name. Check visual order afterwards |
| Extend the `Snapshot Amount EUR` description | Add at the start: "Filter to one Snapshot_Version, otherwise versions are added together." | Unfiltered, it returns EUR 44.2M across two versions |

**Skip: "Date" data categories.** The September work set these on 7 columns. The columns already have a date type, and
the modeling standard uses categories for geography, URLs and images. `gold_dim_date` can't be marked as a date
table either, because it has one row per month and Power BI requires contiguous dates.

**Not included:** column renames (they can break the report and need separate approval) and synonyms.

## 6. Documentation to correct

- `CONTEXT.md` and `PROJECTS.md`: the 2026-09-28 enrichment is not in the model.
- `README.md`: raw columns are not hidden; the Overview page has no Year = 2026 filter; the Pipeline Analysis slicer
  uses `Est_Closing_Date`, not `Closing_Year`.

## 7. Apply and verify

1. Agree D1-D4.
2. Apply sections 2-5 through the local `powerbi-authoring` server. Needs F2 running.
3. Read the metadata back from the live model and compare it with this list.
4. **Commit in the workspace's Source control straight away**, then `git pull` and check the TMDL diff.
5. Check all four report pages, then retest the three demo questions.
