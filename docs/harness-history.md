# HARNESS history and legacy reference

Moved out of HARNESS.md on 2026-12-20 to keep the live reference short.
Not needed for a normal session; read only when debugging old MCP behaviour.

---

## Write Gate - root cause (resolved 2026-10-07)

`C:\Users\alisa\.mcp.json` registered powerbi-modeling-mcp v0.1.9 (Downloads folder). Claude Code loads `.mcp.json` from parent directories as project scope. v0.1.9 requires write confirmation by default (v1.0.0 skips it), so every write was auto-declined. Fix: `~/.mcp.json` renamed to `.mcp.json.retired-2026-10-07`, v0.1.9 deleted. Writes use prefix `mcp__plugin_powerbi-authoring_powerbi-modeling-mcp__*`. Verified by reversible write test on `sm_USGS_Earthquake`. Commit `020ea88` was not the real fix.

---

## VS Code MCP Servers (Copilot side)

**Local `mcp.json` servers:**
- `com.microsoft/azure` - Azure resources & AI Foundry (68 tools)
- `fabric-rti-mcp` - KQL queries against Eventhouse

**Extension-registered servers (auto-loaded):**
- `powerbi-authoring-local` - Semantic model XMLA operations
  - **Permissions wildcard:** `mcp__powerbi-authoring-local__*`
- `Fabric MCP` - Fabric API specs for code generation
- `Pylance MCP Server` - Python language intelligence

**Note on naming:** `powerbi-authoring-local` is the runtime registration name
(what appears in "MCP: List Servers"). The extension ID is
`analysis-services.powerbi-modeling-mcp`. Use the runtime name in permission
wildcards.
