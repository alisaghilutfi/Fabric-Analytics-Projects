# CONTEXT — ws_AaltoEE_Forecast

> **How to use this file**
> ProjectPlanner reads the Instructions layer at session start to understand
> the current state and approved next steps. FabricEngineer reads it before
> acting and writes the Last Session layer at session end. Both layers are
> updated after every session.

---

## Instructions layer

*(Written by ProjectPlanner — read by FabricEngineer before acting)*

### Workspace purpose

Net sales forecasting prototype built for the Aalto EE Data Analyst/Engineer
role application. Combines three data sources — actuals (Jeeves), accruals
(project delivery system), and CRM pipeline (Dynamics 365) — into a governed
medallion pipeline with a DirectLake semantic model, Power BI report, and
Fabric Data Agent.

This is a completed prototype. The Fabric workspace is live at
`ws_AaltoEE_Forecast`. Further development should focus on productionising
the ingestion layer (Dataverse shortcut, SharePoint folder connector) and
adding the forecast adjustment input workflow.

### Architecture summary

```
Files/Bronze/      ← Excel source files (manual upload for prototype)
silver_net_sales   ← 795 rows · €14,635,067.81 · Jan–Aug 2026 actuals
silver_accruals    ← 313 rows · €6,616,025.78 · Sep–Dec 2026 forecast
silver_pipeline    ← 126 rows · €828,900.00 · weighted CRM pipeline
gold_dim_bu        ← 4 rows (ExEd, Qualification, University, Unassigned)
gold_dim_date      ← 60 rows (Jan 2024 – Dec 2028, monthly)
gold_fact_net_sales
gold_fact_accruals
gold_fact_pipeline
gold_forecast_snapshot ← appended per pipeline run, version: YYYYMMDD_HHMMSS
```

### Semantic model

- Name: `sm_AaltoEE_Forecast`
- Mode: DirectLake on Gold Delta tables
- 9 DAX measures in `_Measures` table across 4 display folders
- Relationships: Dim Date → 3 fact tables · Dim BU → 3 fact tables
- No date relationship on gold_forecast_snapshot (intentional — queried by
  version timestamp, not calendar month)
- README.md sections to keep current: intro counts, What Was Built table,
  Measure Library table, Report Pages section.

### RLS roles (live model — verified 2026-09-28)

| Role | Filter |
|---|---|
| Finance | No filter (full read) |
| Programme_Manager_ExEd | BU_Name = "ExEd Programs BU" |
| Programme_Manager_Qualification | BU_Name = "Qualification Programs BU" |
| Programme_Manager_University | BU_Name = "University Programs BU" |

Note: `Ranking_Team` role documented in previous CONTEXT.md is absent
from the live model — removed from documentation.

### Pipeline

- `pl_AaltoEE_Build` orchestrates: ingest → transform → validate
- Runtime: ~6 minutes
- Validation: 11/11 acceptance checks pass against source control totals
- Snapshot: each run appends ~43 rows to gold_forecast_snapshot

### Approved next steps (priority order)

**Step 1 — AI-readiness enrichment ⚠️ PARTIAL**
Columns hidden and pipeline date relationship fixed (2026-12-31). Table and
column descriptions, summarization and sort settings are still to do: see
`docs/ai-readiness-change-list.md`.

**Known gap — Synonyms ⚠️**
Not writable at this DirectLake compatibility level via TMDL or
translation API. Workaround: Power BI Desktop → Tools → Language
& Q&A → Manage Synonyms. Deferred — low priority until Copilot
usage is validated.

**Step 2 — Production ingestion (BLOCKED — requires Aalto EE credentials)**
- Dataverse shortcut for CRM pipeline data
- SharePoint folder connector for actuals and survey exports

**Step 3 — Forecast adjustment input**
Governed adjustment fact table with Finance input via Power Apps +
Dataverse. Approval workflow with reason codes.

**Step 4 — Root README update**
Add ws_AaltoEE_Forecast entry to repo root README.md Projects section.

### Data quality flags — do not auto-resolve

These flags are intentionally preserved for Finance review. Do not write
code that silently removes or corrects them without documented Finance approval:

- `NEGATIVE_NET_SALES` (16 rows) — credit notes, legitimate
- `ZERO_NET_SALES` (102 rows) — deferred revenue, legitimate
- `UNASSIGNED_BU` (4 rows, O7401201, €42,550) — mapping candidate: ExEd
- `MISSING_PROBABILITY` (2 rows) — treat as 0% until Finance assigns
- `ALLOCATION_EXCEEDS_100PCT` (1 row, Opp 111) — fix required in Dynamics 365

### Agent demo questions (confirmed answers from Gold layer)

- "What is the total full-year forecast for 2026?" → ~€22,072,000
- "What is the accrued forecast for September 2026?" → ~€1,866,000
- "What is the total weighted pipeline value for 2026?" → ~€821,000

---

## Last session layer

*(Written by FabricEngineer at session end — summarises what was done)*

### Session: 2026-12-31 — Pipeline date fix + hidden columns

**What was completed:**

1. Compared the live `sm_AaltoEE_Forecast` with Git: no drift. The enrichment
   recorded on 2026-09-28 (hidden columns, date categories, table descriptions)
   was in neither. Likely cause: a later Update from Git overwrote live edits
   that had not been committed.

2. Fixed the pipeline date relationship. `Est_Closing_Date` holds actual days and
   `gold_dim_date` has one row per month, so 122 of 126 opportunities matched no date.
   - `nb_AaltoEE_02_transform` adds `Closing_Month_Start` to `gold_fact_pipeline`
   - The relationship uses it, with `joinOnDateBehavior: datePartOnly`
   - Total Forecast EUR for Year = 2026: €21,251,094 → €22,072,494
   - Unfiltered total unchanged at €22,079,994

3. Hid 42 columns: 41 key, duplicate, raw amount and operational columns, plus
   `Closing_Month_Start`.

4. Checked after deployment: totals by business unit match the baseline, all 4
   report pages load, and the 3 agent demo questions pass. RLS was tested for
   `Programme_Manager_ExEd` only.

5. The notebook 02 run added snapshot version `20261231_140557` (3 versions in total).

**Commit:** `b50c304` (PR #159, merged; `test` backfilled)

**Open questions for Finance:**
- Should the €7,500 weighted opportunity closing in March 2027 count towards 2026?
- Are the April–August 2026 closing dates out of date? They carry about €175,000
  of weighted pipeline, which now adds to those months' actuals.

**What exists so far:**

| Artifact | Type | Status |
|---|---|---|
| `nb_AaltoEE_01_ingest` | Notebook | ✅ Complete |
| `nb_AaltoEE_02_transform` | Notebook | ✅ Complete |
| `nb_AaltoEE_03_validate` | Notebook | ✅ Complete — 11/11 checks pass |
| `pl_AaltoEE` | DataPipeline | ✅ Complete — ~6 min, all green |
| `sm_AaltoEE_Forecast` | Semantic model | ✅ Complete — DirectLake, 9 measures, 4 RLS roles; descriptions pending |
| `rpt_AaltoEE_Forecast` | Report | ✅ Complete — 4 pages |
| `agent_AaltoEE_Forecast` | Data Agent | ✅ Published — 3 demo questions confirmed |
| `docs/images/` | Docs | ✅ Added — architecture PNGs committed |
| Synonyms | Semantic model | ⚠️ Blocked — DirectLake compatibility level |
| Production ingestion connectors | Config | ❌ Not started — requires Aalto EE credentials |

**Blockers:**
- Production ingestion not yet implemented — Dataverse shortcut and SharePoint
  folder connector require Aalto EE credentials not available in prototype environment
- Local `powerbi-authoring` modeling server (the only write path for live models)
  did not connect on 2026-12-31
- Synonyms not writable at this DirectLake compatibility level — workaround:
  Power BI Desktop → Tools → Language & Q&A → Manage Synonyms
