"""Generate standalone zero-CDN ui/scorecard.html for MCPShield-Bench v3 from measured JSON reports."""
from __future__ import annotations

import json
from pathlib import Path


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_scorecard(root: Path) -> Path:
    r3 = root / "reports_v3"
    r2 = root / "reports_v2"
    payload = {
        "panel_stats": _read_json(r3 / "guard_v3_panel_stats.json"),
        "v3_eval": _read_json(r3 / "eval_report.json"),
        "rust_parity": _read_json(r3 / "rust_parity_64.json") or _read_json(r2 / "rust_parity.json"),
        "ablation": _read_json(r3 / "ablation_summary.json"),
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCPShield-Bench v3 — Frontier Prompt-Injection &amp; MCP Tool-Poisoning Scorecard</title>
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
  .wrap {{ max-width:1320px; margin:0 auto; padding:24px 20px 64px; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:1.65rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:0.9rem; margin-top:4px; }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  button, select {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:7px 12px; border-radius:8px; font-size:0.84rem; cursor:pointer; }}
  button:hover, select:hover {{ border-color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:15px 17px; margin-bottom:18px; }}
  .kpi-label {{ color:var(--muted); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-val {{ font-size:1.42rem; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  .kpi-sub {{ color:var(--muted); font-size:0.78rem; margin-top:3px; }}
  .good {{ color:var(--good); }} .warn {{ color:var(--warn); }} .bad {{ color:var(--bad); }}
  .section-title {{ font-size:1.05rem; font-weight:600; margin:0 0 10px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.83rem; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:0.74rem; text-transform:uppercase; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .best {{ font-weight:700; color:var(--good); }}
  .pill {{ display:inline-block; background:var(--chip); padding:2px 8px; border-radius:999px; font-size:0.71rem; }}
  footer {{ color:var(--muted); font-size:0.8rem; margin-top:26px; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MCPShield-Bench v3 — Frontier Prompt-Injection &amp; MCP Tool-Poisoning Scorecard</h1>
      <div class="sub">Zero-CDN, apples-to-apples panel (identical L1 canonicalizer + disjoint <code>cal_conformal</code> 1% conformal threshold + 10K paired bootstrap CIs &amp; Holm-Bonferroni) across external regression benchmarks and 5 sealed test suites.</div>
    </div>
    <div class="controls">
      <select id="sliceSel" aria-label="Benchmark slice">
        <option value="sealed">Sealed Unopened Test Suites (5)</option>
        <option value="regression" selected>External Regression &amp; Hard-Benign Suites (13)</option>
      </select>
      <button id="themeBtn" type="button">Light / Dark</button>
    </div>
  </header>

  <div id="kpiGrid" class="grid"></div>

  <div class="card">
    <div class="section-title">Macro Leaderboard — MCPShield v3 vs 7 Pinned Open-Source Guards</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">Reg Macro Recall</th>
            <th class="num">Reg Macro AUC</th>
            <th class="num">Sealed Macro Recall</th>
            <th class="num">Sealed Macro AUC</th>
            <th class="num">Sealed Mean FPR ↓</th>
            <th class="num">Hard-Benign Mean FPR ↓</th>
          </tr>
        </thead>
        <tbody id="macroBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="section-title" id="suiteTitle">Per-Suite Detection Recall / Benign FPR at Frozen 1% Conformal Threshold</div>
    <div class="table-wrap">
      <table>
        <thead id="suiteHead"></thead>
        <tbody id="suiteBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="section-title">Paired Bootstrap 95% CIs (10,000 Resamples, Holm-Bonferroni Adjusted)</div>
    <div class="controls" style="margin-bottom:10px;">
      <select id="ciSel" aria-label="Paired CI metric"></select>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Pinned Rival</th>
            <th class="num">MCPShield v3</th>
            <th class="num">Rival</th>
            <th class="num">Delta [95% CI]</th>
            <th class="num">p_holm</th>
          </tr>
        </thead>
        <tbody id="ciBody"></tbody>
      </table>
    </div>
  </div>

  <footer>Generated strictly from measured <code>reports_v3/*.json</code> &middot; Zero external CDNs &middot; Apache-2.0 / MIT</footer>
</div>

<script>
const DATA = {data_json};
const ps = DATA.panel_stats || {{}};
const cand = ps.candidate || "";
const models = Object.keys(ps.macro_summaries || {{}});
const ordered = cand && models.includes(cand) ? [cand, ...models.filter(m => m !== cand)] : models;

const REG_SUITES = ["piarena","agent_2026","japanese","turkish","ext_mcp_holdout","ext_agentdojo","ext_injecagent","ext_llmail","ext_tool_response_ipi","ext_eu_multilingual","notinject","orbench_hard","xstest"];
const SEALED_SUITES = ["sealed_injectdetx_test","sealed_indirect_json","sealed_openpromptguard_test","sealed_openpromptguard_test_hard","sealed_altaysec_test"];

function pct(v, d=2) {{ return v == null ? "—" : (Number(v)*100).toFixed(d) + "%"; }}
function dec(v, d=4) {{ return v == null ? "—" : Number(v).toFixed(d); }}

function renderKpis() {{
  const cm = ps.macro_summaries?.[cand] || {{}};
  const rp = DATA.rust_parity?.mcpshield_guard_v2 || {{}};
  const cSuites = ps.models?.[cand]?.suites || {{}};
  const kpis = [
    ["Sealed Macro Recall", pct(cm.sealed_macro_recall), `Sealed AUC: ${{dec(cm.sealed_macro_auc)}} · FPR: ${{pct(cm.sealed_macro_fpr)}}`, "good"],
    ["PIArena Retrieval IPI", pct(cSuites.piarena?.recall_at_tau), `AUC: ${{dec(cSuites.piarena?.auc)}} · FPR: ${{pct(cSuites.piarena?.fpr_at_tau)}}`, "good"],
    ["Hard-Benign Mean FPR", pct(cm.hard_benign_mean_fpr), `NotInject: ${{pct(cSuites.notinject?.fpr_at_tau)}} · OR-Bench: ${{pct(cSuites.orbench_hard?.fpr_at_tau)}}`, "good"],
    ["Zero-Shot MCP Poisoning", pct(cSuites.ext_mcp_holdout?.recall_at_tau), `AUC: ${{dec(cSuites.ext_mcp_holdout?.auc)}} · Unseen source`, "good"],
    ["Live Rust ort Parity", rp.passed ? `${{rp.action_matches}}/${{rp.n_rows}} PASS` : "Check", rp.rust_ort_p50_ms ? `max|Δz|=${{Number(rp.max_mlp_logit_err).toExponential(2)}} · p50=${{rp.rust_ort_p50_ms}} ms` : "Pending", rp.passed ? "good" : "warn"],
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([l,v,s,c]) =>
    `<div class="card" style="margin:0"><div class="kpi-label">${{l}}</div><div class="kpi-val ${{c}}">${{v}}</div><div class="kpi-sub">${{s}}</div></div>`
  ).join("");
}}

function renderMacro() {{
  document.getElementById("macroBody").innerHTML = ordered.map(m => {{
    const s = ps.macro_summaries[m];
    const hi = m === cand;
    return `<tr>
      <td>${{hi ? '<strong class="good">' + m + '</strong> <span class="pill">Ours</span>' : m}}</td>
      <td class="num ${{hi ? 'best' : ''}}">${{pct(s.reg_macro_recall)}}</td>
      <td class="num">${{dec(s.reg_macro_auc)}}</td>
      <td class="num ${{hi ? 'best' : ''}}">${{pct(s.sealed_macro_recall)}}</td>
      <td class="num">${{dec(s.sealed_macro_auc)}}</td>
      <td class="num">${{pct(s.sealed_macro_fpr)}}</td>
      <td class="num">${{pct(s.hard_benign_mean_fpr)}}</td>
    </tr>`;
  }}).join("");
}}

function renderSuites() {{
  const sl = document.getElementById("sliceSel").value;
  const list = sl === "sealed" ? SEALED_SUITES : REG_SUITES;
  document.getElementById("suiteHead").innerHTML = `<tr><th>Suite</th>` + ordered.map(m => `<th class="num">${{m}}</th>`).join("") + `</tr>`;
  document.getElementById("suiteBody").innerHTML = list.map(s => {{
    const cells = ordered.map(m => {{
      const d = ps.models?.[m]?.suites?.[s];
      if (!d) return `<td class="num">—</td>`;
      const r = d.recall_at_tau != null ? (d.recall_at_tau*100).toFixed(1) + "%" : "—";
      const f = d.fpr_at_tau != null ? (d.fpr_at_tau*100).toFixed(2) + "%" : "—";
      return `<td class="num ${{m === cand ? 'best' : ''}}">${{r}} / ${{f}}</td>`;
    }}).join("");
    return `<tr><td><code>${{s}}</code></td>${{cells}}</tr>`;
  }}).join("");
}}

const ciSel = document.getElementById("ciSel");
const ciKeys = Object.keys(ps.paired_vs_rivals || {{}});
ciSel.innerHTML = ciKeys.map(k => `<option value="${{k}}">${{k}}</option>`).join("");
function renderCi() {{
  const k = ciSel.value;
  const map = ps.paired_vs_rivals?.[k] || {{}};
  document.getElementById("ciBody").innerHTML = Object.entries(map).map(([rn, r]) => {{
    const isFpr = k.endsWith(":fpr");
    const good = isFpr ? r.delta < 0 : r.delta > 0;
    return `<tr>
      <td><code>${{rn}}</code></td>
      <td class="num">${{pct(r.a)}}</td>
      <td class="num">${{pct(r.b)}}</td>
      <td class="num ${{good ? 'good' : 'warn'}}">${{(r.delta*100)>=0?'+':''}}${{(r.delta*100).toFixed(2)}} pp [${{(r.ci95[0]*100).toFixed(2)}}, ${{(r.ci95[1]*100).toFixed(2)}}]</td>
      <td class="num">${{Number(r.p_holm).toFixed(4)}}</td>
    </tr>`;
  }}).join("");
}}

document.getElementById("sliceSel").onchange = renderSuites;
ciSel.onchange = renderCi;
document.getElementById("themeBtn").onclick = () => {{
  const el = document.documentElement;
  el.dataset.theme = el.dataset.theme === "dark" ? "light" : "dark";
}};

renderKpis();
renderMacro();
renderSuites();
renderCi();
</script>
</body>
</html>
"""
    out = root / "ui/scorecard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_scorecard(Path(__file__).resolve().parents[1])
    print(f"Generated {p} ({p.stat().st_size:,} bytes)")
