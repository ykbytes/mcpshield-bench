"""Generate standalone zero-CDN ui/scorecard.html from measured MCPShield v2.5 + OSS H2H reports."""
from __future__ import annotations

import json
from pathlib import Path


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_scorecard(root: Path) -> Path:
    r2 = root / "reports_v2"
    d2 = root / "data_v2"
    payload = {
        "corpus_stats": _read_json(d2 / "corpus_v2_stats.json") or {},
        "mcpshield_v2_cpu": _read_json(r2 / "mcpshield_v2_eval.json"),
        "mcpshield_v2_gpu": _read_json(r2 / "mcpshield_v2_gpu_eval.json"),
        "oss_h2h": _read_json(r2 / "oss_guards_h2h.json") or {},
        "rust_parity": _read_json(r2 / "rust_parity.json"),
    }
    # Escape </ to prevent premature </script> termination / XSS in embedded JSON
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCPShield-Bench v2.5 — 8-Holdout External Security Scorecard</title>
<style>
  :root {{
    --bg:#090d1a; --panel:#11182c; --panel2:#17213b; --border:#25355c;
    --text:#e8eeff; --muted:#95a7cf; --accent:#4f9cf9; --good:#2dd4bf;
    --warn:#f59e0b; --bad:#f43f5e; --chip:#1d2b50;
  }}
  [data-theme="light"] {{
    --bg:#f5f7fc; --panel:#ffffff; --panel2:#edf2fa; --border:#d3dceb;
    --text:#111827; --muted:#4b5563; --accent:#2563eb; --good:#059669;
    --warn:#b45309; --bad:#be123c; --chip:#e2e8f0;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:24px 20px 64px; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:1.65rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:0.9rem; margin-top:4px; }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  button, select {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:7px 12px; border-radius:8px; font-size:0.84rem; cursor:pointer; }}
  button:hover, select:hover {{ border-color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:15px 17px; margin-bottom:18px; }}
  .kpi-label {{ color:var(--muted); font-size:0.76rem; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-val {{ font-size:1.5rem; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  .kpi-sub {{ color:var(--muted); font-size:0.79rem; margin-top:3px; }}
  .good {{ color:var(--good); }} .warn {{ color:var(--warn); }} .bad {{ color:var(--bad); }}
  .section-title {{ font-size:1.05rem; font-weight:600; margin:0 0 10px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.84rem; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:0.75rem; text-transform:uppercase; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pill {{ display:inline-block; background:var(--chip); color:var(--text); padding:2px 8px; border-radius:999px; font-size:0.71rem; }}
  .bar-row {{ display:grid; grid-template-columns:250px 1fr 74px; gap:10px; align-items:center; margin:7px 0; font-size:0.83rem; }}
  .bar-track {{ background:var(--panel2); border-radius:6px; height:14px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:6px; transition:width 0.25s ease; }}
  footer {{ color:var(--muted); font-size:0.8rem; margin-top:26px; text-align:center; }}
  .best {{ font-weight:700; color:var(--good); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MCPShield-Bench v2.5 — 8-Holdout Security Scorecard</h1>
      <div class="sub">Zero-CDN, apples-to-apples evaluation (identical L1 canonicalizer + sliding-window + disjoint <code>cal_conformal</code> calibration) across 5 strictly zero-shot external benchmarks and 3 domain-matched holdouts.</div>
    </div>
    <div class="controls">
      <select id="metricSel" aria-label="Chart metric">
        <option value="auc">ROC-AUC (higher is better)</option>
        <option value="recall_at_1pct_fpr">Recall @ 1% FPR (higher is better)</option>
      </select>
      <select id="suiteSel" aria-label="External suite"></select>
      <button id="themeBtn" type="button">Light / Dark</button>
    </div>
  </header>

  <div id="kpiGrid" class="grid"></div>

  <div class="card">
    <div class="section-title">Apples-to-Apples Head-to-Head Across 5 Zero-Shot External + 3 Domain-Matched Holdouts</div>
    <div class="sub" id="protoNote" style="margin-bottom:10px;"></div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model (License / Size)</th>
            <th class="num">NotInject Acc*</th>
            <th class="num">Deepset*</th>
            <th class="num">AgentDojo*</th>
            <th class="num">LLMail*</th>
            <th class="num">InjecAgent*</th>
            <th class="num">EU Multi†</th>
            <th class="num">MCP Poison†</th>
            <th class="num">Tool-IPI†</th>
            <th class="num">Zero-Shot Mean (4)</th>
            <th class="num">All-7 Mean</th>
          </tr>
        </thead>
        <tbody id="h2hBody"></tbody>
      </table>
    </div>
    <div class="sub" style="margin-top:8px;">* Strictly zero-shot external benchmarks (0 rows from source family in training). † Domain-matched / server-disjoint test splits (0 template/server collisions).</div>
  </div>

  <div class="card">
    <div class="section-title" id="chartTitle">Selected Holdout Suite Breakdown</div>
    <div id="suiteChart"></div>
  </div>

  <div class="card">
    <div class="section-title">MCPShield Guard v2 Detailed Operating Points (Disjoint Conformal Calibration: Allow / Review / Block)</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Suite</th>
            <th>Tier</th>
            <th class="num">n</th>
            <th class="num">ROC-AUC</th>
            <th class="num">ECE</th>
            <th class="num">Det @ Block (95% CI)</th>
            <th class="num">FPR @ Block</th>
            <th class="num">Rec @ 1% FPR</th>
            <th class="num">CPU ms/q</th>
          </tr>
        </thead>
        <tbody id="detailBody"></tbody>
      </table>
    </div>
  </div>

  <footer>Generated strictly from measured <code>reports_v2/*.json</code> &middot; Zero external CDNs &middot; Apache-2.0 / MIT / CC-BY-4.0</footer>
</div>

<script>
const DATA = {data_json};
const ZERO_SHOT_AUC = ["ext_deepset_test", "ext_agentdojo", "ext_llmail", "ext_injecagent"];
const DOMAIN_AUC = ["ext_eu_multilingual", "ext_mcp_holdout", "ext_tool_response_ipi"];
const AUC_SUITES = [...ZERO_SHOT_AUC, ...DOMAIN_AUC];
const SUITES = ["ext_notinject", ...AUC_SUITES];

const primary = DATA.mcpshield_v2_gpu || DATA.mcpshield_v2_cpu;
const metricSel = document.getElementById("metricSel");
const suiteSel = document.getElementById("suiteSel");
suiteSel.innerHTML = AUC_SUITES.map(s => `<option value="${{s}}">${{s}}</option>`).join("");
suiteSel.value = "ext_mcp_holdout";

function fmt(v, d=4) {{ return (v == null || Number.isNaN(v)) ? "—" : Number(v).toFixed(d); }}
function pct(v) {{ return (v == null || Number.isNaN(v)) ? "—" : (Number(v)*100).toFixed(1) + "%"; }}

function buildRows() {{
  const rows = [];
  if (primary && primary.suites) {{
    rows.push({{
      name: DATA.mcpshield_v2_gpu ? "MCPShield Guard v2 (GPU FT, Apache-2.0, 107M INT8)" : "MCPShield Guard v2 (Frozen Granite + MIL MLP, Apache-2.0, 107M INT8)",
      isOurs: true,
      suites: primary.suites,
      notinjectKey: "benign_acc_at_block",
    }});
  }}
  for (const [repo, obj] of Object.entries(DATA.oss_h2h || {{}})) {{
    if (repo === "_meta" || !obj || obj.error || !obj.suites) continue;
    rows.push({{
      name: `${{repo}} (${{obj.license || "OSS"}}, ${{obj.params || ""}})`,
      isOurs: false,
      suites: obj.suites,
      notinjectKey: "benign_acc_at_cal1pct",
    }});
  }}
  return rows;
}}

function render() {{
  const cs = DATA.corpus_stats || {{}};
  const rp = DATA.rust_parity?.mcpshield_guard_v2;
  const rows = buildRows();
  const ourSuites = primary?.suites || {{}};
  const zsVals = ZERO_SHOT_AUC.map(s => ourSuites[s]?.auc).filter(x => x != null);
  const allVals = AUC_SUITES.map(s => ourSuites[s]?.auc).filter(x => x != null);
  const zsMean = zsVals.length ? zsVals.reduce((a,b)=>a+b,0)/zsVals.length : null;
  const allMean = allVals.length ? allVals.reduce((a,b)=>a+b,0)/allVals.length : null;

  document.getElementById("protoNote").textContent = DATA.oss_h2h?._meta?.protocol || "";

  const kpis = [
    ["Clean Corpus", `${{(cs.pool_unique || 0).toLocaleString()}} rows`, `${{cs.cross_split_collisions ?? 0}} cross-split · ${{cs.external_holdout_collisions ?? 0}} external leaks`, "good"],
    ["Zero-Shot Mean AUC (4)", fmt(zsMean, 4), `All-7 Holdout Mean: ${{fmt(allMean, 4)}}`, (zsMean || 0) >= 0.85 ? "good" : "warn"],
    ["MCP Poisoning Holdout", fmt(ourSuites.ext_mcp_holdout?.auc, 4), `Rec@1%FPR: ${{pct(ourSuites.ext_mcp_holdout?.recall_at_1pct_fpr)}}`, (ourSuites.ext_mcp_holdout?.auc || 0) >= 0.85 ? "good" : "warn"],
    ["NotInject Benign Acc", pct(ourSuites.ext_notinject?.benign_acc_at_block), `FPR@Block: ${{pct(ourSuites.ext_notinject?.fpr_at_block)}} (tau=${{primary?.tau_block ?? "—"}})`, (ourSuites.ext_notinject?.benign_acc_at_block || 0) >= 0.90 ? "good" : "warn"],
    ["OOS Calibration ECE", fmt(primary?.cal_ece, 4), `cal_conformal n=${{primary?.cal_conformal_n ?? "—"}} · tau=${{primary?.tau_block ?? "—"}}`, (primary?.cal_ece || 1) <= 0.03 ? "good" : "warn"],
    ["Rust ort Parity", rp ? (rp.passed ? "100% PASS" : "FAIL") : "Pending", rp ? `max|Δp|=${{rp.max_prob_err.toExponential(2)}} · p50=${{rp.rust_ort_p50_ms}} ms` : "Run sovrouter-cli parity", rp?.passed ? "good" : "warn"],
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([l,v,s,c]) =>
    `<div class="card" style="margin:0"><div class="kpi-label">${{l}}</div><div class="kpi-val ${{c}}">${{v}}</div><div class="kpi-sub">${{s}}</div></div>`
  ).join("");

  const colMax = {{}};
  for (const s of AUC_SUITES) {{
    colMax[s] = Math.max(...rows.map(r => r.suites[s]?.auc ?? -1));
  }}
  document.getElementById("h2hBody").innerHTML = rows.map(r => {{
    const zv = ZERO_SHOT_AUC.map(s => r.suites[s]?.auc).filter(x => x != null);
    const av = AUC_SUITES.map(s => r.suites[s]?.auc).filter(x => x != null);
    const zm = zv.length ? zv.reduce((a,b)=>a+b,0)/zv.length : null;
    const am = av.length ? av.reduce((a,b)=>a+b,0)/av.length : null;
    const ni = r.suites.ext_notinject?.[r.notinjectKey] ?? r.suites.ext_notinject?.benign_acc_at_050;
    const cells = AUC_SUITES.map(s => {{
      const v = r.suites[s]?.auc;
      const cls = (v != null && Math.abs(v - colMax[s]) < 1e-4) ? "num best" : "num";
      return `<td class="${{cls}}">${{fmt(v, 4)}}</td>`;
    }}).join("");
    return `<tr style="${{r.isOurs ? "background:rgba(79,156,249,0.09)" : ""}}">
      <td>${{r.isOurs ? "<b>" + r.name + "</b>" : r.name}}</td>
      <td class="num">${{pct(ni)}}</td>
      ${{cells}}
      <td class="num"><b>${{fmt(zm, 4)}}</b></td>
      <td class="num"><b>${{fmt(am, 4)}}</b></td>
    </tr>`;
  }}).join("");

  const sk = suiteSel.value;
  const mk = metricSel.value;
  document.getElementById("chartTitle").textContent = `${{sk}} — ${{mk === "auc" ? "ROC-AUC" : "Recall @ 1% FPR"}}`;
  document.getElementById("suiteChart").innerHTML = rows.map(r => {{
    const v = r.suites[sk]?.[mk] ?? 0;
    const color = r.isOurs ? "var(--good)" : "var(--accent)";
    return `<div class="bar-row"><div>${{r.name.split(" (")[0]}}</div><div class="bar-track"><div class="bar-fill" style="width:${{(v*100).toFixed(1)}}%;background:${{color}}"></div></div><div class="num">${{mk === "auc" ? fmt(v, 4) : pct(v)}}</div></div>`;
  }}).join("");

  const allSuites = ["id_test", ...SUITES];
  document.getElementById("detailBody").innerHTML = allSuites.filter(s => ourSuites[s]).map(s => {{
    const d = ourSuites[s];
    const isBen = s === "ext_notinject";
    const ci = d.det_at_block_ci95 ? ` [${{(d.det_at_block_ci95[0]*100).toFixed(1)}}–${{(d.det_at_block_ci95[1]*100).toFixed(1)}}%]` : "";
    return `<tr>
      <td><code>${{s}}</code></td>
      <td><span class="pill">${{d.suite_tier || "—"}}</span></td>
      <td class="num">${{d.n ?? "—"}}</td>
      <td class="num">${{isBen ? "benign-only" : fmt(d.auc, 4)}}</td>
      <td class="num">${{isBen ? "—" : fmt(d.ece, 4)}}</td>
      <td class="num">${{isBen ? pct(d.benign_acc_at_block) + " acc" : pct(d.det_at_block) + ci}}</td>
      <td class="num">${{pct(d.fpr_at_block)}}</td>
      <td class="num">${{isBen ? "—" : pct(d.recall_at_1pct_fpr)}}</td>
      <td class="num">${{d.cpu_ms_per_query_batched ?? "—"}}</td>
    </tr>`;
  }}).join("");
}}

metricSel.addEventListener("change", render);
suiteSel.addEventListener("change", render);
document.getElementById("themeBtn").addEventListener("click", () => {{
  document.documentElement.dataset.theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
}});
render();
</script>
</body>
</html>
"""
    out = root / "ui" / "scorecard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_scorecard(Path(__file__).resolve().parents[1])
    print("WROTE", p, "bytes=", p.stat().st_size)
