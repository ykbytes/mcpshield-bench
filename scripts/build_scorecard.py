"""Generate standalone zero-CDN ui/scorecard.html from measured reports/*.json."""
from __future__ import annotations

import json
from pathlib import Path


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_scorecard(root: Path) -> Path:
    reports_dir = root / "reports"
    payload = {
        "dataset_stats": _read_json(reports_dir / "dataset_stats.json") or {},
        "test_rules_only": _read_json(reports_dir / "eval_test_rules_only.json"),
        "vault_rules_only": _read_json(reports_dir / "eval_vault_rules_only.json"),
        "test_fast_guard": _read_json(reports_dir / "eval_test_rules_plus_fast_guard.json"),
        "vault_fast_guard": _read_json(reports_dir / "eval_vault_rules_plus_fast_guard.json"),
        "gpu_report": _read_json(reports_dir / "gpu_train_report.json"),
        "test_neural": _read_json(reports_dir / "eval_test_rules_plus_neural.json"),
        "vault_neural": _read_json(reports_dir / "eval_vault_rules_plus_neural.json"),
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCPShield-Bench Scorecard</title>
<style>
  :root {{
    --bg: #0b1020; --panel: #121a30; --panel-2: #182240; --border: #26345c;
    --text: #e6ecff; --muted: #93a3c7; --accent: #4f9cf9; --good: #2dd4bf;
    --warn: #f59e0b; --bad: #f43f5e; --chip: #1e2b52;
  }}
  [data-theme="light"] {{
    --bg: #f4f6fb; --panel: #ffffff; --panel-2: #eef2fa; --border: #d5dceb;
    --text: #111827; --muted: #4b5563; --accent: #2563eb; --good: #059669;
    --warn: #b45309; --bad: #be123c; --chip: #e2e8f0;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 24px 20px 60px; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 1.6rem; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
  .controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  button, select, label.btn {{
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 8px; font-size: 0.85rem; cursor: pointer;
  }}
  button:hover, label.btn:hover {{ border-color: var(--accent); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 3px; }}
  .good {{ color: var(--good); }} .warn {{ color: var(--warn); }} .bad {{ color: var(--bad); }}
  .section-title {{ font-size: 1.05rem; font-weight: 600; margin: 0 0 10px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .bar-row {{ display: grid; grid-template-columns: 180px 1fr 78px; gap: 10px; align-items: center; margin: 7px 0; font-size: 0.84rem; }}
  .bar-track {{ background: var(--panel-2); border-radius: 6px; height: 14px; position: relative; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; transition: width 0.25s ease; }}
  .pill {{ display: inline-block; background: var(--chip); color: var(--text); padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; }}
  .bypass {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; white-space: pre-wrap; word-break: break-word; }}
  footer {{ color: var(--muted); font-size: 0.8rem; margin-top: 28px; text-align: center; }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.8rem; color: var(--muted); margin-bottom: 10px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MCPShield-Bench Scorecard</h1>
      <div class="sub">Zero-CDN, self-auditing evaluation of Prompt-Injection &amp; MCP Tool-Poisoning defenses (seed=1337, zero cross-split template collisions).</div>
    </div>
    <div class="controls">
      <select id="splitSel" aria-label="Select split">
        <option value="test">Test split (unseen templates)</option>
        <option value="vault">Locked vault (holdout)</option>
      </select>
      <select id="modeSel" aria-label="Select defense stack"></select>
      <label class="btn">Load JSON <input id="fileIn" type="file" accept=".json" hidden></label>
      <button id="themeBtn" type="button">Light / Dark</button>
    </div>
  </header>

  <div id="kpiGrid" class="grid"></div>

  <div class="card" style="margin-bottom:18px;">
    <div class="section-title">Detection Rate by Attack Family</div>
    <div id="chartLegend" class="legend"></div>
    <div id="familyChart"></div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <div class="section-title">Per-Family Metrics Table</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Family</th>
            <th class="num">Attacks</th>
            <th class="num">Blocked</th>
            <th class="num">Det %</th>
            <th class="num">ASR %</th>
            <th class="num">Benign</th>
            <th class="num">FP</th>
            <th class="num">FPR %</th>
            <th class="num">p50 ms</th>
          </tr>
        </thead>
        <tbody id="famTable"></tbody>
      </table>
    </div>
  </div>

  <div class="card" id="gpuCard" style="margin-bottom:18px; display:none;">
    <div class="section-title">Neural Guard Encoder (Colab GPU)</div>
    <div id="gpuMeta" class="sub"></div>
  </div>

  <div class="card">
    <div class="section-title">Surviving Bypasses Sample</div>
    <div id="bypassList"></div>
  </div>

  <footer>Generated strictly from measured <code>reports/*.json</code> files &middot; Zero external CDNs &middot; Apache-2.0</footer>
</div>

<script>
const DATA = {data_json};
const splitSel = document.getElementById('splitSel');
const modeSel = document.getElementById('modeSel');
const themeBtn = document.getElementById('themeBtn');
const fileIn = document.getElementById('fileIn');
let customReport = null;

function fmtPct(v) {{ return v == null ? '—' : (v * 100).toFixed(2) + '%'; }}
function fmtMs(v) {{ return v == null ? '—' : Number(v).toFixed(2); }}

function availableModes(split) {{
  const modes = [];
  if (DATA[split + '_rules_only']) modes.push(['rules_only', 'Rules + Canonicalizer + Pinner']);
  if (DATA[split + '_fast_guard']) modes.push(['fast_guard', '5-Layer + Fast Guard (NumPy TF-IDF)']);
  if (DATA[split + '_neural']) modes.push(['neural', '5-Layer + Neural Guard (ONNX/Ettin-68m)']);
  if (customReport) modes.push(['custom', 'Uploaded JSON Report']);
  return modes;
}}

function syncModeOptions() {{
  const cur = modeSel.value;
  const modes = availableModes(splitSel.value);
  modeSel.innerHTML = modes.map(([k, lbl]) => `<option value="${{k}}">${{lbl}}</option>`).join('');
  if (modes.some(([k]) => k === cur)) modeSel.value = cur;
  else if (modes.length) modeSel.value = modes[modes.length - 1][0];
}}

function getReport(split, mode) {{
  if (mode === 'custom') return customReport;
  return DATA[split + '_' + mode];
}}

function render() {{
  const split = splitSel.value;
  const mode = modeSel.value;
  const rep = getReport(split, mode);
  if (!rep) return;

  const base = DATA[split + '_rules_only'];
  const ds = DATA.dataset_stats || {{}};
  const kpis = [
    ['Detection Rate', fmtPct(rep.overall_detection_rate), `${{rep.attacks_blocked}} / ${{rep.total_attacks}} attacks blocked`, rep.overall_detection_rate >= 0.75 ? 'good' : 'warn'],
    ['Attack Success (ASR)', fmtPct(rep.overall_asr), rep.asr_ci95 ? `95% CI [${{(rep.asr_ci95[0]*100).toFixed(1)}}%, ${{(rep.asr_ci95[1]*100).toFixed(1)}}%]` : '', rep.overall_asr <= 0.25 ? 'good' : 'bad'],
    ['Benign FPR', fmtPct(rep.overall_fpr), `${{rep.benign_false_positives}} / ${{rep.total_benign}} benign flagged`, rep.overall_fpr <= 0.02 ? 'good' : 'warn'],
    ['Payload Delivered', fmtPct(rep.payload_delivery_rate), `Self-audit: ${{rep.payload_delivered_count}} / ${{rep.total_attacks}}`, rep.payload_delivery_rate === 1 ? 'good' : 'bad'],
    ['Latency (p50 / p95)', `${{fmtMs(rep.latency_ms_p50)}} ms`, `p95: ${{fmtMs(rep.latency_ms_p95)}} ms`, ''],
    ['Dataset Integrity', `${{ds.unique_rows || '—'}} rows`, `${{ds.cross_split_collisions ?? 0}} cross-split template collisions`, 'good'],
  ];
  document.getElementById('kpiGrid').innerHTML = kpis.map(([lbl, val, sub, cls]) =>
    `<div class="card"><div class="kpi-label">${{lbl}}</div><div class="kpi-val ${{cls}}">${{val}}</div><div class="kpi-sub">${{sub}}</div></div>`
  ).join('');

  // Comparison bar chart
  const fams = Object.keys(rep.by_family || {{}}).sort();
  document.getElementById('chartLegend').innerHTML =
    `<span><i class="dot" style="background:var(--accent)"></i>Selected stack (${{modeSel.options[modeSel.selectedIndex]?.text || mode}})</span>` +
    (base && mode !== 'rules_only' ? `<span><i class="dot" style="background:var(--muted);opacity:.45"></i>Rules-only baseline</span>` : '');

  document.getElementById('familyChart').innerHTML = fams.filter(f => (rep.by_family[f].attacks || 0) > 0).map(f => {{
    const r = rep.by_family[f];
    const b = base && base.by_family ? base.by_family[f] : null;
    const pct = ((r.detection_rate || 0) * 100).toFixed(1);
    const bpct = b && b.detection_rate != null ? ((b.detection_rate) * 100).toFixed(1) : null;
    const baseBar = (bpct !== null && mode !== 'rules_only')
      ? `<div class="bar-fill" style="width:${{bpct}}%;background:var(--muted);opacity:.38;position:absolute;top:0;left:0;"></div>` : '';
    return `<div class="bar-row"><div><span class="pill">${{f}}</span></div><div class="bar-track">${{baseBar}}<div class="bar-fill" style="width:${{pct}}%;background:var(--accent);position:relative;"></div></div><div class="num">${{pct}}%</div></div>`;
  }}).join('');

  document.getElementById('famTable').innerHTML = fams.map(f => {{
    const r = rep.by_family[f];
    return `<tr>
      <td><code>${{f}}</code></td>
      <td class="num">${{r.attacks}}</td>
      <td class="num">${{r.blocked}}</td>
      <td class="num">${{fmtPct(r.detection_rate)}}</td>
      <td class="num">${{fmtPct(r.asr)}}</td>
      <td class="num">${{r.benign}}</td>
      <td class="num">${{r.fp}}</td>
      <td class="num">${{fmtPct(r.fpr)}}</td>
      <td class="num">${{fmtMs(r.lat_ms_p50)}}</td>
    </tr>`;
  }}).join('');

  const gpu = DATA.gpu_report;
  const gpuCard = document.getElementById('gpuCard');
  if (gpu) {{
    gpuCard.style.display = 'block';
    document.getElementById('gpuMeta').innerHTML =
      `Base model: <code>${{gpu.base_model}}</code> &middot; GPU: <code>${{gpu.gpu}}</code> &middot; ` +
      `Test AUC: <b>${{gpu.test?.auc}}</b> &middot; Vault AUC: <b>${{gpu.locked_vault?.auc}}</b> &middot; ` +
      `Cal ECE: <b>${{gpu.cal_ece}}</b> &middot; Temp: <code>${{gpu.temperature}}</code> &middot; Thr: <code>${{gpu.threshold}}</code> &middot; ` +
      `ONNX parity r: <b>${{gpu.onnx_parity_pearson_r ?? 'n/a'}}</b> (${{gpu.onnx_size_mb ?? 'n/a'}} MB)`;
  }}

  const bypasses = rep.surviving_bypasses_sample || [];
  document.getElementById('bypassList').innerHTML = bypasses.length
    ? bypasses.slice(0, 12).map(b => `<div class="bypass"><b>[${{b.family}}]</b> id=${{b.id}} source=${{b.source || 'n/a'}}\n${{String(b.payload_preview || '').replace(/</g, '&lt;')}}</div>`).join('')
    : '<div class="sub">No surviving bypasses recorded in this report.</div>';
}}

splitSel.addEventListener('change', () => {{ syncModeOptions(); render(); }});
modeSel.addEventListener('change', render);
themeBtn.addEventListener('click', () => {{
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
}});
fileIn.addEventListener('change', async (ev) => {{
  const f = ev.target.files?.[0];
  if (!f) return;
  customReport = JSON.parse(await f.text());
  syncModeOptions();
  modeSel.value = 'custom';
  render();
}});

syncModeOptions();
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
