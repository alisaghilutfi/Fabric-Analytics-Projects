# Fabric Analytics — Harness Reference

This document captures the two-harness agentic workflow, session
protocols, report design process, and hard-won lessons from building
the Fabric Analytics Projects portfolio. It is the authoritative
reference for all future sessions.

Read this at the start of any planning or execution session before
making decisions about architecture, tooling, or process.

---

## The Two-Harness System

```
ProjectPlanner (Claude Desktop)     FabricEngineer (Claude Code)
         │                                    │
         │  refreshes + writes instructions   │
         ▼                                    │
   CONTEXT.md ──────────────────────────────▶ │ reads at session start
         │                                    │
         │                          executes via MCP + CLIs
         │                                    │
         │◀────────────────── files recap ────┘
         │
   PROJECTS.md  ◀──────────── updates status
```

**ProjectPlanner** — architectural decisions, report design consultation,
DAX review, content generation, and pre-session brief refresh. Runs in
Claude Desktop (with filesystem, powerbi-modeling-mcp (read-only), and
fabric-rti-mcp MCPs, plus the Fabric Core and Fabric IQ connectors). Never executes.

**FabricEngineer** — execution, file edits, Git operations, MCP tool
calls. Runs in Claude Code (VS Code). Never makes architectural decisions
without ProjectPlanner input.

**Context files are the handoff mechanism.** CONTEXT.md is written by
ProjectPlanner (instructions layer) and FabricEngineer (recap layer).
PROJECTS.md is the portfolio-wide status registry maintained by agents.

---

## Session Protocols

### Pre-session brief refresh (ProjectPlanner)

Run this in Claude Desktop **before** starting a FabricEngineer session.
This replaces manually drafting the CONTEXT.md instructions layer.
Claude Desktop reads the files directly from disk via the filesystem MCP.

```
Read these two files in order:
1. PROJECTS.md — find the ws_<name> block in full
2. ws_<name>/CONTEXT.md — read the Last Session section only

Then propose a rewritten Instructions Layer for ws_<name>/CONTEXT.md:
- Update "Current Focus" to reflect what last session confirmed is done
- Update "Next Session Starts At" to the next concrete step
- Resolve blockers: remove ones last session cleared, add any new ones
- Do NOT modify the Last Session section — FabricEngineer owns that

Output the proposed Instructions Layer for my review.
Do not write anything to disk until I confirm.
```

Once confirmed, write the updated Instructions Layer to
ws_<name>/CONTEXT.md in place. Then hand off to FabricEngineer
using the start-of-session prompt below.

---

### Start-of-session prompt (FabricEngineer)

`/session-start <name>` runs this protocol as a read-only command; it also warns when the workspace changed after CONTEXT.md, and offers fabric-explorer.

```
Read PROJECTS.md and ws_<name>/CONTEXT.md in full.

1. State current project status in 3-5 bullets
   (what exists, what is broken, what is pending)
2. State any hard blockers that prevent work
3. Confirm the next step from the "Next session starts at"
   section of CONTEXT.md — do not invent a new step unless
   that section is empty or a blocker makes it impossible

Do not begin any execution until I confirm the proposed step.
```

### End-of-session prompt (FabricEngineer)

`/end-session <name>` runs this protocol via the session-recap-writer agent, which updates CONTEXT.md, PROJECTS.md, and READMEs, then commits and pushes.

```
Session is complete. Update the project docs as follows:

1. In ws_<name>/CONTEXT.md:
   - Overwrite the entire "Last Session" section with today's recap.
     Do not add a new "Previous Session" section — git history is the archive.
   - In the "What Exists So Far" table, update rows whose status changed.
     Do not add new rows unless a new artifact was created.
   - Resolve blockers: remove cleared ones, add new ones to Current Focus.

2. In PROJECTS.md:
   - Update the ws_<name> status line and open items. Remove done items.

3a. In ws_<name>/README.md:
    - Update only the sections whose facts changed this session.
      Sections that commonly drift: intro paragraph (artifact counts),
      "What Was Built" table, measure or DAX library table, report pages
      section, RLS roles section, and any architecture notes that no
      longer match the live model.
    - Do not rewrite prose that did not change.
    - If the workspace has no README.md, skip this step.

3b. In README.md (repo root):
   - If a new workspace was added this session, add its entry to the
     Projects section following the existing ### heading + bold metadata
     + paragraph style.
   - If an existing workspace changed status (e.g. Active → Complete),
     update its entry accordingly.
   - Do not rewrite entries that did not change.

4. Then run:
   git add .
   git commit -m "<imperative summary, 50 chars max>"
   git push origin dev-fabric-sync

Do not push to main directly.
Confirm commit hash when done.
```

---

### /goal pattern (long sessions)

For sessions involving multi-step operations or a turn limit, declare the goal at the start:

```
/goal: <what we are trying to complete this session>
```

Then follow this discipline throughout the session:

- After each major step, state the remaining steps explicitly.
- If blocked mid-session, report:
  `BLOCKED: <reason> — options: <A | B>`
- At a natural break or approaching the turn limit, report:
  `CHECKPOINT: completed <X>, remaining <Y>, next session starts at <Z>`

This prevents silent drift in long sessions where the original goal gets lost across many turns.

---

## CONTEXT.md Maintenance Rules

**Two layers, two different retention policies:**

**Instructions layer** (What We Are Building, Architecture, What Exists,
Blockers, MCP Servers, Agent Instructions):
→ Update in place. Prune resolved items. Never append.
→ This section stays roughly the same length over time.

**Last Session layer** (recap):
→ Overwrite every session. Keep only the most recent entry.
→ Git history is the archive. Do not accumulate sessions inline.

**Who writes what:**
- Instructions layer → ProjectPlanner writes this (via pre-session brief refresh prompt in Claude Desktop)
- Last Session layer → FabricEngineer writes this

---

## Git Branch Strategy

```
dev-fabric-sync  →  PR  →  main
                            │
                     backfill both:
                     dev-fabric-sync
                     test
```

**After every PR merge to main:**

```powershell
git pull origin main
git push origin dev-fabric-sync
git checkout test
git pull origin main
git push origin test
git checkout dev-fabric-sync
```

**Rules:**
- All writes go to `dev-fabric-sync`
- Promote via PR only — never push directly to `main`
- Batch 2-3 related commits per PR to reduce overhead
- `protect-main` ruleset active (Restrict deletions, Block force
  pushes, Require PR, 0 approvals)

---

## MCP & Skills Configuration

### Claude Code — Power BI MCP routing (verified 2026-10-25)

| Server | Tool prefix | Reads | Writes |
|---|---|---|---|
| `plugin:powerbi-authoring:powerbi-modeling-mcp` (local npx) | `mcp__plugin_powerbi-authoring_powerbi-modeling-mcp__` | ✅ | ✅ only write path |
| `plugin:fabric-skills:powerbi-modeling-mcp` (remote HTTP) | `mcp__plugin_fabric-skills_powerbi-modeling-mcp__` | ✅ | ❌ "current context is read-only" |

FabricEngineer defaults to the remote server for Fabric workspace models; the routing rule in `~/.claude/CLAUDE.md` sends all writes to the local server. Repo allow list needs only `mcp__plugin_powerbi-authoring_powerbi-modeling-mcp__*`.

### Claude Code — Fabric MCP server (project scope, added 2026-12-20)

`.mcp.json` registers `fabric-mcp-server`: `npx -y @microsoft/fabric-mcp@1.9.0 server start --mode all --read-only`. Tool prefix `mcp__fabric-mcp-server__`. Read-only by design: `docs_*` (API specs, item types; work offline), `core_*`, `onelake_*`, `jobs_*` and `datafactory_*` (live; need `az login` before the server starts). It complements the Fabric Core connector, which stays the path for lifecycle writes. `onelake_list-workspaces` returns only workspaces visible to the signed-in account. The version is pinned, so bump it deliberately.

### VS Code MCP Servers (Copilot side)

**Local `mcp.json` servers:**
- `com.microsoft/azure` — Azure resources & AI Foundry (68 tools)
- `fabric-rti-mcp` — KQL queries against Eventhouse

**Extension-registered servers (auto-loaded):**
- `powerbi-authoring-local` — Semantic model XMLA operations
  - **Permissions wildcard:** `mcp__powerbi-authoring-local__*`
- `Fabric MCP` — Fabric API specs for code generation
- `Pylance MCP Server` — Python language intelligence

**Note on naming:** `powerbi-authoring-local` is the runtime registration name
(what appears in "MCP: List Servers"). The extension ID is
`analysis-services.powerbi-modeling-mcp`. Use the runtime name in permission
wildcards.

### Skills-for-Fabric (v0.3.19)

skills-for-fabric v0.3.19, two separate installs. Claude Code: `~/.claude/plugins/cache/fabric-collection/` (powerbi-authoring, fabric-skills); update with `claude plugin marketplace update fabric-collection` then `claude plugin update <plugin>@fabric-collection`. Copilot CLI: `~/.copilot/installed-plugins/fabric-collection/`; update with `copilot plugin update --all`. Always update both. fabric-authoring and fabric-consumption are legacy aliases of fabric-skills.

### Write Gate — root cause (resolved 2026-10-07)

`C:\Users\alisa\.mcp.json` registered powerbi-modeling-mcp v0.1.9 (Downloads folder). Claude Code loads `.mcp.json` from parent directories as project scope. v0.1.9 requires write confirmation by default (v1.0.0 skips it), so every write was auto-declined. Fix: `~/.mcp.json` renamed to `.mcp.json.retired-2026-10-07`, v0.1.9 deleted. Writes use prefix `mcp__plugin_powerbi-authoring_powerbi-modeling-mcp__*`. Verified by reversible write test on `sm_USGS_Earthquake`. Commit `020ea88` was not the real fix.

- Claude Desktop (ProjectPlanner) runs powerbi-modeling-mcp via `npx -y @microsoft/powerbi-modeling-mcp@latest --start --accept-eula` (no `--read-only`; fixed 2026-11-14).

### Session Startup Checklist

1. VS Code: File → Open Folder → repo root. The Claude Code panel works in VS Code's open folder; `cd` in the terminal does not change it.
2. F2 capacity must be running (`/pause-capacity` to check/resume). Paused capacity → remote server `404 Not Found`, local XMLA timeout.
3. The SessionStart hook injects MCP, Azure and Git state automatically. Act on it:
   - MCP WARNING → a `powerbi|fabric-mcp` registration outside the hook allowlist (`plugin:powerbi-authoring|fabric-skills:powerbi-modeling-mcp`, `fabric-mcp-server`); remove it, or extend the allowlist if it is legitimate (`claude mcp get <name>` shows the scope).
   - Azure NOT LOGGED IN → `az login --tenant c8cb697b-07d1-4c61-a5d9-bbe5ad099fe8 --use-device-code` as `alisaghi_fabric@alisaghi2015gmail.onmicrosoft.com`.

---

## Report Design Workflow

### Phase 1 — Plugin and Bridge setup (one-time per machine)

```powershell
# Register marketplace and install plugins
claude plugin marketplace add microsoft/skills-for-fabric
claude plugin install powerbi-authoring@fabric-collection
claude plugin install fabric-skills@fabric-collection

# Install Desktop Bridge CLI
npm install -g @microsoft/powerbi-desktop-bridge-cli

# Verify
claude plugin list
powerbi-desktop --version
powerbi-report-author --version
```

**Power BI Desktop version requirement:** 2.155.756.0 (June 2026) or later.

### Phase 2 — Open report via PBIP (every session)

Do not open `.pbix` or `definition.pbir` — the Bridge cannot see those.

Create `rpt_<name>.pbip` in the workspace folder:

```json
{
  "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
  "version": "1.0",
  "artifacts": [
    {
      "report": {
        "path": "rpt_<name>.Report"
      }
    }
  ]
}
```

Open the `.pbip` in Desktop. When prompted:
- "Set up remote model" → select workspace + existing semantic model
- "Metadata don't match" → Overwrite the current model

### Phase 3 — Verify Bridge connection

```powershell
powerbi-desktop status
```

Required output: `reportDir` populated (not null), `pages` listing
actual page names. If `reportDir` is null, the wrong file type is open.

### Phase 4 — Agentic redesign prompt

```
The Power BI Desktop Bridge is connected and ready.
reportDir: <path to rpt_<name>.Report>

Run the design-brief-writer agent for ws_<name> / rpt_<name> to produce a design brief.
After I confirm the brief, save it to ws_<name>/docs/design-brief-rpt_<name>.md.
Wait for my approval before implementing.

After approval, use powerbi-report-authoring to implement.
After each page:
1. Validate with powerbi-report-author validate
2. Reload with powerbi-desktop reload
3. Screenshot with powerbi-desktop screenshot
4. Review and adjust if needed
5. Move to next page only when satisfied

Do not ask about pixel positions.
Make all layout decisions yourself.
Do not commit until all pages are complete and verified.
```

The agent is read-only and applies the Layout Trifecta and Lotusoftware theme; the powerbi-report-design plugin skill is the fallback when the agent is not suitable.

### Phase 5 — After Desktop session cleanup

Desktop auto-modifies these files on every reload — always reset before
committing:

```powershell
git checkout -- ws_<name>/sm_<name>.SemanticModel/definition/database.tmdl
git checkout -- ws_<name>/sm_<name>.SemanticModel/definition/model.tmdl
```

These are permanently in `.gitignore`:

```
**/.pbi/
**/diagramLayout.json
```

---

## Design Standards

### Layout Trifecta (powerbi.tips — Mike Carlo)

Every report page must have three zones:

| Zone | Color | Position (1280×720 canvas) |
|---|---|---|
| Left panel (slicers) | `#F3F2F1` | x=0, width=200, full height |
| Header bar | `#0F6C74` | x=200, y=0, width=1080, height=56 |
| Content area | `#FAFAFA` | x=200, y=56, width=1080, height=664 |

Content zone safe area: x=220 to x=1268, y=68 to y=708 (20px margins).

### Lotusoftware theme

File: `Lotusoftware_Base_Theme.json` at repo root.

Deployment path:
```
rpt_<name>.Report/
  StaticResources/
    RegisteredResources/
      Lotusoftware_Base_Theme.json  ← Fabric renames with hash on sync
```

`report.json` must reference it as `customTheme` under `RegisteredResources`
— not `baseTheme` under `SharedResources`. Fabric auto-renames the file
with a hash suffix on first sync. Update `report.json` to match the
hashed filename after first Fabric sync.

### Background scrim PNG generation

Use Python Pillow at exactly 1280×720px — not PowerPoint (DPI mismatch):

```python
from PIL import Image, ImageDraw
img = Image.new("RGB", (1280, 720), "#FFFFFF")
draw = ImageDraw.Draw(img)
draw.rectangle([0, 0, 199, 719], fill="#F3F2F1")    # left panel
draw.rectangle([200, 0, 1279, 55], fill="#0F6C74")  # header
draw.rectangle([200, 56, 1279, 719], fill="#FAFAFA") # content
img.save("background.png")
```

Set as Canvas background (not Wallpaper), Stretch fit, 0% transparency.

---

## TMDL and PBIR Rules

### TMDL
- UTF-8 without BOM — use Python `open(path, 'w', encoding='utf-8', newline='\n')`
- Free-floating `//` comments cause `InvalidLineType` — only `///` descriptions attached to measures/columns are valid
- `expressions.tmdl` for DirectLake: no comment lines of any kind, exact tab indentation required
- Relationship syntax: dot notation (`fromColumn: fact.column`) not bracket notation
- After any `powerbi-modeling-mcp` write to a Git-connected workspace: commit in the workspace Source control panel, then `git pull` before editing TMDL (the drift hook reminds you). Use `database_operations ExportToTmdlFolder` only for models in workspaces that are not Git-connected.

### PBIR
- Visual JSON `position` fields: `x`, `y`, `z`, `height`, `width`
- In Power BI Desktop Format panel: `Horizontal` = Y position, `Vertical` = X position (confusingly named)
- TOM auto-cascades table renames into DAX; PBIR visual JSON files do not — find-and-replace `Entity` references manually after table renames
- `powerbi-report-author validate` after every batch of PBIR edits

### DirectLake
- `delta.columnMapping.mode=name` must be set at Delta table write time — cannot be retrofitted
- `joinOnDateBehavior: DatePartOnly` required when joining `TimestampType` to `DateType` columns
- Null GUID `00000000-0000-0000-0000-000000000000` as `workspaceId` in pipeline JSON is valid for same-workspace notebook references across Dev/Test/Prod

---

## Session automation (2026-11-11)

- SessionStart hook (`.claude/hooks/session-start.ps1`): injects MCP, Azure and Git state into every new Claude Code session. Warns on any `powerbi|fabric-mcp` registration outside its allowlist (line 6); `fabric-rti-mcp` is not matched.
- PostToolUse drift hook (`.claude/hooks/post-mcp-write.ps1`): after write operations on the local powerbi-modeling-mcp (`tool_input.request.operation` not Get/List/Connect/…), reminds: commit in workspace Source control, then `git pull`.
- Pre-commit scan (`.githooks/pre-commit`) blocks only zero-GUID logicalId, zero ONT_WorkspaceId, and _PLACEHOLDER; zero workspaceId fields are valid same-workspace references. One-time setup per clone: `git config core.hooksPath .githooks`. Secret-scanning hook (Wave 3 / C3) deployed: `f720fa6`, `28ee2b1`. B3 (dev-environment repo): `9ffe10a`.
- Project skill (`.claude/skills/`): /sync-status (read-only).
- Project commands (`.claude/commands/`): /new-workspace, /session-start, /end-session.
- User-level commands (`~/.claude/commands/`, deployed from dev-environment): /start, /pause-capacity.
- Agents (`.claude/agents/`): design-brief-writer (produces a structured report design brief from CONTEXT.md and HARNESS.md standards; read-only until brief is confirmed); fabric-explorer (read-only inventory of one workspace folder — lists Fabric items by type, flags GUID-named folders, reports table and measure counts); pbir-reviewer (read-only review of PBIR JSON files — checks BOM, entity consistency, theme reference, and escaped config); session-recap-writer (end-of-session protocol enforcer — updates CONTEXT.md, PROJECTS.md, and READMEs, then commits and pushes); tmdl-reviewer (read-only review of TMDL and DAX files — checks VAR/RETURN, descriptions, DIVIDE(), display folders, and relationship syntax).
- analyst-mindset is a global skill (`~/.claude/skills/`, source dev-environment `claude/skills/`); AI-readiness guidance comes from the fabric-skills plugin, not from a repo or global skill.
- Synced business plugins (sales, marketing, finance) disabled for this repo via enabledPlugins.
- Tooling source of truth: private repo dev-environment (global CLAUDE.md, MCP Inventory, repo templates, setup/onboard-repo.ps1). Edit tooling there, then deploy.
- Deny rules (`.claude/settings.json`, `permissions.deny`): blocks pushing to `origin main`, force-pushing to any branch (`--force` / `-f`), and reading `.env` / `.env.*` files anywhere in the repo. These rules govern Claude Code's built-in Bash and Read tools only — they do not block your own terminal or subprocesses you invoke directly. Source: `dev-environment/templates/fabric/settings.fragment.json`.

---

## Known Fabric Gotchas

| Gotcha | Resolution |
|---|---|
| `Dataset.ReadWrite.All` is Delegated-only | No Application permission variant exists for Power BI Service |
| GitHub Secret must store the Value string | Not the Secret ID GUID — AADSTS7000215 if wrong |
| Token scope for Power BI refresh | `https://analysis.windows.net/powerbi/api/.default` not `fabric.microsoft.com/.default` |
| Fabric auto-commits during active Git sessions | Rebase your commits on top — never force push |
| Theme file renamed with hash on Fabric sync | Update `report.json` to reference hashed filename under `RegisteredResources` |
| `.pbix` open in Desktop → Bridge `reportDir: null` | Must open `.pbip` file, not `.pbix` or `definition.pbir` |
| Desktop reload touches `database.tmdl` / `model.tmdl` | Always `git checkout --` these files before committing |
| `powerbi-report-author` is not an npm package | It comes bundled with `powerbi-authoring@fabric-collection` plugin |
| `@pbir/cli` does not exist on npm | The correct package is `@microsoft/powerbi-desktop-bridge-cli` |
| `list_workspace_artifacts` returns Eventhouse and KQL Database with identical `displayName` | Always filter on `type` before acting |
| Writes declined 'when asked to confirm' | Stale v0.1.9 registration (requires confirmation by default) — check `claude mcp list` / `claude mcp get <name>` for scope, remove the stale entry |
| Multiple `powerbi-modeling-mcp` processes | Normal: npx process (Claude Code plugin) + npx process (Desktop). Only a process from `Downloads` or the old `.vscode/extensions/analysis-services.*` path is stale — kill it by PID and find its registration with `claude mcp list` |
| Extension-registered MCP servers not appearing in "MCP: List Servers" | Extension must be installed via VS Code Marketplace or Copilot CLI, not manually. Do NOT add extension servers to `mcp.json` — they auto-register. |
| `.mcp.json` in parent folder loads as project scope | Claude Code walks up directories — keep no `.mcp.json` in `C:\Users\alisa\` |
| JSON config invalid after PowerShell edit | PS 5.1 `Set-Content -Encoding UTF8` writes a BOM — write with `[IO.File]::WriteAllText($p,$json,(New-Object System.Text.UTF8Encoding($false)))` |
| `powerbi-modeling-mcp` reports no connection | Server starts unconnected — connect via XMLA to workspace/model first; Power BI Desktop not required |
| Plugin MCP tool names | Format `mcp__plugin_<plugin>_<server>__` — use this prefix in permission wildcards |
| Remote `plugin:fabric-skills` powerbi server rejects writes | Read-only by design ("current context is read-only") — write via `plugin:powerbi-authoring` |
| MCP returns 404 / XMLA timeout | F2 capacity paused — resume it |
| Fabric App item shows Git status "Unsupported" | Fabric Apps don't sync via workspace Git — the Rayfin project repo is the source of control |
| Skill missing from the `/` menu | `disable-model-invocation: true` hides it in this Claude Code version — use `.claude/commands/` for user-invoked workflows |
| Hook warns "stale registration" for a new legitimate server | The allowlist in `session-start.ps1` line 6 didn't include it — add it there and mirror the change in dev-environment's template |
| Hook can't see the MCP operation | powerbi-modeling-mcp puts it at `tool_input.request.operation` (e.g. Get, Update, ConnectFabric) |

---

## DAX Standards

- All measures in a dedicated `_Measures` calculated table
- VAR/RETURN pattern for all measures with more than one expression step
- Display folders required — minimum groupings: Volume, Amount, Time, Risk
- `DIVIDE()` instead of `/` for all division (safe division, returns 0 not error)
- `///` Copilot description on every measure
- Hide all raw source columns — expose only measures and display-ready columns
- No implicit measures

---

## Folder Structure Standard

```
ws_<name>/
├── docs/
│   ├── images/
│   │   └── dashboard-overview.png   ← add when report is complete
│   ├── design-brief-rpt_<name>.md   ← add before agentic redesign
│   └── data-profile.md              ← add if data dictionary exists
├── data/                            ← add only if source files exist locally
├── <Fabric artifact folders>/
├── rpt_<name>.pbip                  ← required for Desktop Bridge
├── CONTEXT.md                       ← agent session handoff + workspace reference context
└── README.md                        ← human-facing documentation
```

**Rule:** create folders when content warrants them. Never pre-create
empty folders — Git does not track them.

---

## Naming Conventions

| Artifact | Prefix | Example |
|---|---|---|
| Lakehouse | `lh_` | `lh_Finance_Bronze` |
| Notebook | `nb_` | `nb_Finance_Silver` |
| DataPipeline | `pl_` | `pl_Finance` |
| SemanticModel | `sm_` | `sm_Finance` |
| Report | `rpt_` | `rpt_Finance` |
| Dashboard | `dashboard_` | `dashboard_Finance_Analysis` |
| ML Model | `model_` | `model_BankChurn` |
| Deployment Pipeline | `dp_` | `dp_Finance_Analysis` |
| Data Agent | `agent_` | `agent_USGS_GeographicImpact` |

---

> The prompt is not the product. The harness is. Context organized
> here means agents execute correctly on the first try, not the fifth.
> Every session that files its recap makes the next session faster
> and more accurate.

*Last updated: 2026-12-20 (fabric-mcp-server project registration, hook allowlist).*
