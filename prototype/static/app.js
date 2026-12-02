// app.js - plain JavaScript, no libraries.
// The page talks to the Flask server through 5 small JSON endpoints (see app.py).

let META = null;      // field descriptions + phases
let SAMPLES = [];     // 50 unseen students
let LAST_BATCH = null;

const WIDE_SECTIONS = ["Economy in the year of enrollment", "First semester results"];

const $ = (id) => document.getElementById(id);
const pct = (p) => (p * 100).toFixed(1) + "%";
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v) => (v === null || v === undefined ? "n/a" : v);

// Colour bands are only for reading the number; the flag itself uses the 50% threshold from the paper.
const band = (p) => (p >= 0.5 ? "high" : p >= 0.3 ? "mid" : "low");
const bandColor = (p) => ({ high: "var(--red)", mid: "var(--amber)", low: "var(--green)" }[band(p)]);

// ---------------------------------------------------------------- tabs
function showTab(name) {
  document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== "tab-" + name));
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.tab === name));
}
document.querySelectorAll("nav a").forEach((a) =>
  a.addEventListener("click", (e) => { e.preventDefault(); showTab(a.dataset.tab); history.replaceState(null, "", "#" + a.dataset.tab); })
);

// ---------------------------------------------------------------- form
function currentPhase() {
  return document.querySelector("input[name=phase]:checked").value;
}

function buildForm() {
  const form = $("student-form");
  const sections = {};
  META.fields.forEach((f) => {
    if (!sections[f.section]) {
      const fs = document.createElement("fieldset");
      const wide = WIDE_SECTIONS.includes(f.section);
      if (wide) fs.classList.add("wide");
      fs.innerHTML = `<legend>${esc(f.section)}</legend>` + (wide ? `<div class="form-grid-inner"></div>` : "");
      fs.dataset.section = f.section;
      form.appendChild(fs);
      sections[f.section] = wide ? fs.querySelector(".form-grid-inner") : fs;
    }
    const row = document.createElement("div");
    row.className = "row";
    const id = "f_" + f.name.replace(/\W+/g, "_");
    let input;
    if (f.type === "select") {
      input = `<select id="${id}" data-name="${esc(f.name)}">` +
        f.options.map((o) => `<option value="${o.value}">${esc(o.label)}</option>`).join("") + `</select>`;
    } else {
      input = `<input type="number" id="${id}" data-name="${esc(f.name)}" min="${f.min}" max="${f.max}" step="${f.step}">`;
    }
    const label = f.name.replace("Curricular units 1st sem ", "Units ");
    row.innerHTML = `<label for="${id}" title="${esc(f.name)}">${esc(label)}</label>${input}` +
      (f.help ? `<span class="hint">${esc(f.help)}</span>` : "");
    sections[f.section].appendChild(row);
  });
  resetForm();
  updatePhaseFields();
}

function resetForm() {
  META.fields.forEach((f) => setField(f.name, f.default));
  $("sample-select").value = "";
  $("sample-note").textContent = "";
}

function setField(name, value) {
  const el = document.querySelector(`[data-name="${CSS.escape(name)}"]`);
  if (el) el.value = value;
}

function readForm() {
  const values = {};
  document.querySelectorAll("#student-form [data-name]").forEach((el) => {
    if (!el.disabled) values[el.dataset.name] = el.value === "" ? null : Number(el.value);
  });
  return values;
}

// Semester-1 fields are only used by the "After Semester 1" model.
function updatePhaseFields() {
  document.querySelectorAll("#phase-seg label").forEach((l) => l.classList.toggle("on", l.querySelector("input").checked));
  const needed = new Set(META.phases.find((p) => p.id === currentPhase()).features);
  document.querySelectorAll("#student-form fieldset").forEach((fs) => {
    let anyOn = false;
    fs.querySelectorAll("[data-name]").forEach((el) => {
      el.disabled = !needed.has(el.dataset.name);
      anyOn = anyOn || !el.disabled;
    });
    fs.classList.toggle("disabled", !anyOn);
    fs.querySelector("legend").textContent = fs.dataset.section + (anyOn ? "" : " (not used at enrollment)");
  });
}
document.querySelectorAll("input[name=phase]").forEach((r) => r.addEventListener("change", () => {
  updatePhaseFields();
  $("one-result").hidden = true;
}));

function loadSample(id) {
  const s = SAMPLES.find((x) => x.id === Number(id));
  if (!s) return;
  Object.entries(s.values).forEach(([k, v]) => setField(k, v));
  $("sample-note").textContent = `Real outcome: ${s.actual}`;
}
$("sample-select").addEventListener("change", (e) => { if (e.target.value) loadSample(e.target.value); });
$("btn-reset").addEventListener("click", () => { resetForm(); $("one-result").hidden = true; });

// ---------------------------------------------------------------- predict one
async function predictOne() {
  const btn = $("btn-predict");
  btn.disabled = true;
  $("one-error").hidden = true;
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ phase: currentPhase(), values: readForm() }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");
    renderOne(data);
  } catch (e) {
    $("one-error").textContent = e.message;
    $("one-error").hidden = false;
  } finally {
    btn.disabled = false;
  }
}
$("btn-predict").addEventListener("click", predictOne);

function renderOne(d) {
  const b = band(d.probability);
  const verdict = d.flagged ? "FLAGGED: at risk of dropping out"
    : b === "mid" ? "Not flagged, but close to the cut-off" : "Not flagged: low risk";
  const maxAbs = Math.max(...d.factors.map((f) => Math.abs(f.effect)), 0.0001);

  const groups = d.groups.length
    ? d.groups.map((g) => `<span class="chip g">${esc(g)}</span>`).join("")
    : `<span class="chip none">None of the four groups</span>`;
  const groupNote = d.groups.length
    ? `<div class="callout">In our study the model made more errors for these groups (RQ2). An adviser should review this result rather than accept it automatically.</div>`
    : `<div class="callout ok">This student is not in any of the four equity groups we studied.</div>`;

  const rows = d.factors.map((f) => {
    const w = (50 * Math.abs(f.effect) / maxAbs).toFixed(1);
    return `<tr>
      <td><b>${esc(f.feature)}</b><br><span class="val">${esc(f.value)}</span></td>
      <td class="bar-cell"><div class="diverge"><span class="${f.effect > 0 ? "up" : "down"}" style="width:${w}%"></span></div></td>
      <td style="white-space:nowrap;color:${f.effect > 0 ? "var(--red)" : "var(--green)"}">${f.direction}</td>
    </tr>`;
  }).join("");

  const p = Math.min(Math.max(d.probability, 0), 1) * 100;
  $("one-result").innerHTML = `
    <div class="panel">
      <div class="result">
        <div>
          <div class="risk-card ${b}">
            <div class="k">Dropout risk &middot; ${esc(d.phase_label)}</div>
            <div class="big">${pct(d.probability)}</div>
            <div class="verdict">${verdict}</div>
          </div>
          <div class="meter">
            <div class="track"></div>
            <div class="pin" style="left:${p}%"></div>
            <div class="scale"><span style="left:0">0%</span><span style="left:30%">30%</span><span style="left:50%">50% cut-off</span><span style="left:100%">100%</span></div>
          </div>
          <div class="lbl muted" style="text-transform:uppercase;letter-spacing:.5px;font-size:12px">Equity groups</div>
          <div>${groups}</div>
          ${groupNote}
        </div>
        <div>
          <h3 style="margin-top:0">Why? The inputs that moved this prediction most</h3>
          <table class="factors">${rows}</table>
          <div class="legend-line"><span><b class="g">&#9664; lowers risk</b></span><span><b class="r">raises risk &#9654;</b></span></div>
          <p class="muted">SHAP values from the XGBoost model (the same method as RQ3). Bar length is relative to the strongest input for this student.</p>
        </div>
      </div>
    </div>`;
  $("one-result").hidden = false;
  $("one-result").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- batch
async function runBatch() {
  const file = $("batch-file").files[0];
  $("batch-error").hidden = true;
  if (!file) { showBatchError("Choose a CSV file first."); return; }
  const fd = new FormData();
  fd.append("file", file);
  fd.append("phase", $("batch-phase").value);
  $("btn-batch").disabled = true;
  try {
    const res = await fetch("/api/batch", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");
    LAST_BATCH = data;
    renderBatch(data);
  } catch (e) {
    showBatchError(e.message);
  } finally {
    $("btn-batch").disabled = false;
  }
}
function showBatchError(msg) { $("batch-error").textContent = msg; $("batch-error").hidden = false; $("batch-result").hidden = true; }
$("btn-batch").addEventListener("click", runBatch);

function gapCell(v, unstable) {
  if (v === null || v === undefined) return `<td class="num gap-unstable">n/a</td>`;
  if (unstable) return `<td class="num gap-unstable">${v} *</td>`;
  return `<td class="num ${Math.abs(v) >= 0.1 ? "gap-big" : "gap-ok"}">${v > 0 ? "+" : ""}${v}</td>`;
}

function renderBatch(d) {
  const hasActual = d.evaluation !== null;
  let html = `
    <div class="tiles summary">
      <div class="tile"><div class="k">Students checked</div><div class="v">${d.n}</div><div class="d">${esc(d.phase_label)} model</div></div>
      <div class="tile red"><div class="k">Flagged at risk</div><div class="v">${d.n_flagged}</div><div class="d">risk ${pct(d.threshold)} or higher</div></div>
      <div class="tile green"><div class="k">Not flagged</div><div class="v">${d.n - d.n_flagged}</div><div class="d"><button type="button" id="btn-download">Download results CSV</button></div></div>
    </div>`;

  if (hasActual) {
    const e = d.evaluation, c = e.confusion;
    html += `
    <div class="panel">
      <h3>How accurate was it?</h3>
      <div class="tiles">
        ${[["Accuracy", e.accuracy, "all correct predictions"], ["Precision", e.precision, "flagged who really left"],
           ["Recall", e.recall, "real dropouts caught"], ["F1", e.f1, "balance of the two"], ["ROC-AUC", e.roc_auc, "ranking quality"]]
          .map(([k, v, dsc]) => `<div class="tile"><div class="k">${k}</div><div class="v">${fmt(v)}</div><div class="d">${dsc}</div></div>`).join("")}
      </div>
      <div class="two-col">
        <table class="cm">
          <tr><th></th><th>Predicted: stays</th><th>Predicted: drops out</th></tr>
          <tr><th>Actually stayed</th><td class="ok">${c.tn}<small>correct</small></td><td class="bad">${c.fp}<small>false alarm</small></td></tr>
          <tr><th>Actually dropped out</th><td class="bad">${c.fn}<small>missed</small></td><td class="ok">${c.tp}<small>caught</small></td></tr>
        </table>
        <div class="muted" style="font-size:14px">
          <p style="margin-top:0"><b>Recall</b> is the most important number for an early-warning system: of the students who really dropped out, how many did we catch?</p>
          <p><b>Missed</b> students are the costly error, because they get no help. <b>False alarms</b> cost an adviser's time and may make a student feel labelled.</p>
        </div>
      </div>
    </div>

    <div class="panel">
      <h3>Is it fair across student groups?</h3>
      <table class="data">
        <tr><th>Group</th><th class="num">Students<br>group / others</th><th class="num">Real dropouts<br>group / others</th>
            <th class="num">Recall<br>group / others</th><th class="num">False alarm rate<br>group / others</th>
            <th class="num">EOD</th><th class="num">FPR diff.</th></tr>
        ${e.by_group.map((g) => `
        <tr><td><span class="chip g">${esc(g.attribute)}</span></td>
            <td class="num">${g.in_group.n} / ${g.others.n}</td>
            <td class="num">${g.in_group.actual_dropouts} / ${g.others.actual_dropouts}</td>
            <td class="num">${fmt(g.in_group.recall)} / ${fmt(g.others.recall)}</td>
            <td class="num">${fmt(g.in_group.fpr)} / ${fmt(g.others.fpr)}</td>
            ${gapCell(g.eod, g.unstable)}${gapCell(g.fpr_diff, g.unstable)}</tr>`).join("")}
      </table>
      <p class="muted"><b>EOD</b> (Equal Opportunity Difference) = recall of the group minus recall of everyone else; 0 means equal.
        <b>FPR diff.</b> = how much more often the group gets a false alarm. Red = gap of 0.10 or more.
        <b>*</b> = fewer than 5 dropouts or non-dropouts on one side, so one student changes the number a lot; do not draw conclusions from it.
        The reliable fairness results are in the paper (test set of 875 students, bootstrap confidence intervals).</p>
    </div>`;
  }

  html += `
    <div class="panel">
      <h3>Every student</h3>
      <div class="table-wrap">
      <table class="data">
        <tr><th class="num">#</th><th>Dropout risk</th><th>Flagged</th><th>Equity groups</th>${hasActual ? "<th>Real outcome</th><th>Prediction</th>" : ""}</tr>
        ${d.rows.map((r) => `
        <tr>
          <td class="num">${r.row}</td>
          <td style="white-space:nowrap"><span class="mini"><span style="width:${(r.probability * 100).toFixed(0)}%;background:${bandColor(r.probability)}"></span></span>${pct(r.probability)}</td>
          <td><span class="tag ${r.flagged ? "yes" : "no"}">${r.flagged ? "Yes" : "No"}</span></td>
          <td>${r.groups.length ? r.groups.map((g) => `<span class="chip g">${esc(g)}</span>`).join("") : `<span class="muted">-</span>`}</td>
          ${hasActual ? `<td>${esc(r.actual)}</td><td><span class="tag ${r.correct ? "right" : "wrong"}">${r.correct ? "Correct" : "Wrong"}</span></td>` : ""}
        </tr>`).join("")}
      </table>
      </div>
    </div>`;

  $("batch-result").innerHTML = html;
  $("batch-result").hidden = false;
  $("btn-download").addEventListener("click", downloadBatch);
}

function downloadBatch() {
  const d = LAST_BATCH;
  const hasActual = d.evaluation !== null;
  const head = ["row", "dropout_risk", "flagged", "equity_groups"].concat(hasActual ? ["actual", "correct"] : []);
  const lines = [head.join(",")].concat(d.rows.map((r) =>
    [r.row, r.probability, r.flagged ? 1 : 0, `"${r.groups.join("; ")}"`]
      .concat(hasActual ? [r.actual, r.correct ? 1 : 0] : []).join(",")));
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `predictions_${d.phase}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---------------------------------------------------------------- about
function renderAbout(s) {
  const u = s.unseen_scores || {};
  $("about-body").innerHTML = `
    <div class="panel">
      <p style="margin-top:0"><b>What it predicts:</b> whether a student will <b>drop out</b> (yes or no). "Enrolled" and "Graduate" both count as not dropout.</p>
      <div class="phase-cards">
        <div class="phase-card"><h3>At enrollment</h3><div class="muted">XGBoost</div>
          <p>Admission, personal, family, financial and economic data. Earliest warning, but less certain.</p></div>
        <div class="phase-card rec"><h3>After Semester 1</h3><div class="muted">XGBoost &middot; recommended</div>
          <p>Everything above plus first-semester results. Still early enough to help, and much more accurate.</p></div>
      </div>
    </div>
    <div class="panel">
      <h3>Score on the ${fmt(s.n_unseen)} unseen students (After Semester 1)</h3>
      <div class="tiles">
        ${["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"].map((k) =>
          `<div class="tile"><div class="k">${k.replace("_", "-")}</div><div class="v">${u[k] !== undefined ? u[k].toFixed(3) : "n/a"}</div></div>`).join("")}
      </div>
      <p class="muted">Data: ${fmt(s.n_model)} students for modelling (${fmt(s.n_train)} training, ${fmt(s.n_test)} testing) plus ${fmt(s.n_unseen)} unseen students kept aside for this demo.
        Overall dropout rate: ${s.overall_dropout_rate ? pct(s.overall_dropout_rate) : "n/a"}.</p>
    </div>
    <div class="panel">
      <h3>Equity groups checked</h3>
      <p><span class="chip g">Debtor</span><span class="chip g">Tuition unpaid</span><span class="chip g">Non-scholar</span><span class="chip g">Age 25 or older</span></p>
      <h3>Limitations</h3>
      <div class="callout">One Portuguese institution (2008/09 to 2018/19), so results may not transfer to Philippine schools. Fixed 50% threshold.
        Small groups give unstable fairness numbers. The tool helps an adviser decide whom to contact first; it does not judge a student.</div>
    </div>`;
}

// ---------------------------------------------------------------- start
async function init() {
  try {
    const [meta, samples, summary] = await Promise.all([
      fetch("/api/meta").then((r) => r.json()),
      fetch("/api/samples").then((r) => r.json()),
      fetch("/api/summary").then((r) => r.json()),
    ]);
    META = meta;
    SAMPLES = samples;
    buildForm();
    $("sample-select").innerHTML = `<option value="">(choose)</option>` +
      SAMPLES.map((s) => `<option value="${s.id}">Unseen student #${s.id}</option>`).join("");
    renderAbout(summary);
  } catch (e) {
    document.querySelector("main").innerHTML = `<div class="error">Could not reach the server. Is <code>run.bat</code> still running?</div>`;
  }
  const start = location.hash.replace("#", "");
  if (["one", "batch", "about"].includes(start)) showTab(start);
}
init();
