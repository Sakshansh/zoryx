const $ = (id) => document.getElementById(id);
const form = $("ask");
const q = $("q");
const go = $("go");
const progress = $("progress");
const progressDetail = $("progress-detail");
const elapsedEl = $("elapsed");
const errorBox = $("error");
const result = $("result");
const health = $("health");

const BAND = {
  green: { name: "Stable", verdict: "Consistent", sub: "The extra answers agree with every sentence." },
  yellow: { name: "Shaky", verdict: "Shaky", sub: "Some extra answers disagree. Double-check the highlighted parts." },
  red: { name: "Contradicted", verdict: "Likely hallucination", sub: "The model contradicts itself. Don't trust the red parts." },
};
const STEPS = ["main", "samples", "compare"];

let busy = false;
let timer = null;
let lastQuestion = "";

/* ---------- health ---------- */

async function checkHealth() {
  const text = health.querySelector("span");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    text.textContent = data.detail;
    health.className = "health " + (data.state || (data.ok ? "ok" : "down"));
    health.title = data.error || "";
  } catch {
    text.textContent = "Can't reach the Zoryx server.";
    health.className = "health down";
  }
}

/* ---------- busy state & progress ---------- */

function setBusy(on) {
  busy = on;
  go.disabled = on;
  go.textContent = on ? "Scanning…" : "Scan answer";
  q.readOnly = on;
  document.querySelectorAll(".chip, #rerun").forEach((b) => (b.disabled = on));
  clearInterval(timer);
  if (on) {
    const t0 = Date.now();
    elapsedEl.textContent = "";
    timer = setInterval(() => {
      elapsedEl.textContent = Math.round((Date.now() - t0) / 1000) + "s";
    }, 1000);
  }
}

function showStep(step, detail) {
  const idx = STEPS.indexOf(step);
  progress.querySelectorAll(".steps li").forEach((li, i) => {
    li.classList.toggle("done", idx > i);
    li.classList.toggle("active", idx === i);
  });
  if (detail) progressDetail.textContent = detail;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

/* ---------- request ---------- */

async function analyse(question, force = false) {
  question = (question || "").trim();
  if (busy) return;
  if (!question) {
    q.focus();
    return;
  }
  lastQuestion = question;
  q.value = question;
  history.replaceState(null, "", "?q=" + encodeURIComponent(question)); // shareable link
  errorBox.hidden = true;
  result.hidden = true;
  progress.hidden = false;
  showStep("start", "Starting…");
  setBusy(true);

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, force }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.error || `Server error (${res.status})`);
    }

    let gotResult = false;
    const handle = (line) => {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.step === "error") throw new Error(event.error || "Analysis failed.");
      if (event.step === "done" && event.result) {
        gotResult = true;
        render(event.result);
      } else {
        showStep(event.step, event.detail);
      }
    };

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      buf += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buf.split("\n");
      buf = lines.pop();
      lines.forEach(handle);
      if (done) break;
    }
    handle(buf);
    if (!gotResult) throw new Error("The scan stopped before it finished. Check the server terminal for details.");
  } catch (e) {
    showError(e.message || String(e));
    checkHealth();
  } finally {
    setBusy(false);
    progress.hidden = true;
  }
}

/* ---------- rendering ---------- */

const fmt = (x) => (typeof x === "number" ? x.toFixed(2) : "–");

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

function render(d) {
  const band = BAND[d.overall_band] || BAND.yellow;
  const worst = d.worst ?? d.overall;

  // Verdict card
  $("verdict").className = "verdict " + d.overall_band;
  $("verdict-word").textContent = band.verdict;
  let sub = band.sub;
  if (d.overall_band === "green" && d.unverified) {
    sub = `Nothing is contradicted, but ${d.unverified} sentence${d.unverified > 1 ? "s are" : " is"} not backed up by any extra answer.`;
  }
  $("verdict-sub").textContent = sub;
  $("stat-worst").textContent = fmt(worst);
  $("stat-avg").textContent = fmt(d.overall);
  $("stat-n").textContent = d.n_samples ?? "–";
  $("gauge-pin").style.left = Math.min(100, Math.max(0, worst * 100)) + "%";

  $("refusal").hidden = !d.refusal;
  $("cached").hidden = !d.cached;

  // Coloured answer + per-claim details
  const ans = $("answer");
  const det = $("details");
  ans.replaceChildren();
  det.replaceChildren();
  const tpl = $("claim-tpl");

  (d.claims || []).forEach((c, i) => {
    const name = (BAND[c.band] || {}).name || c.band;
    const id = "claim-" + i;

    const span = el("span", "seg " + c.band + (c.unverified ? " unverified" : ""), c.claim);
    span.tabIndex = 0;
    span.setAttribute("role", "button");
    span.title = `${name} · suspicion ${fmt(c.score)}${c.unverified ? " · unverified" : ""} (click for details)`;
    span.setAttribute("aria-label", `${c.claim} — ${span.title}`);
    const open = () => {
      const box = $(id);
      box.open = true;
      box.scrollIntoView({ behavior: "smooth", block: "center" });
      box.classList.remove("flash");
      void box.offsetWidth;
      box.classList.add("flash");
    };
    span.addEventListener("click", open);
    span.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        open();
      }
    });
    ans.append(span, " ");

    const box = tpl.content.firstElementChild.cloneNode(true);
    box.id = id;
    box.classList.add(c.band);
    const pill = box.querySelector(".pill");
    pill.textContent = name;
    pill.classList.add(c.band);
    if (c.unverified) box.querySelector(".claim-score").before(el("span", "pill unverified", "Unverified"));
    box.querySelector(".claim-score").textContent = fmt(c.score);
    box.querySelector(".claim-text").textContent = c.claim;

    const stack = box.querySelector(".stack");
    stack.setAttribute(
      "aria-label",
      `${c.supports} support, ${c.contradicts} contradict, ${c.unrelated} unrelated`
    );
    [["supports", c.supports], ["contradicts", c.contradicts], ["unrelated", c.unrelated]].forEach(([k, v]) => {
      if (!v) return;
      const seg = el("i", k);
      seg.style.flexGrow = v;
      seg.title = `${v} ${k}`;
      stack.append(seg);
    });
    box.querySelector(".counts").textContent =
      `${c.supports} support · ${c.contradicts} contradict · ${c.unrelated} unrelated   |   ` +
      `contradiction ${fmt(c.score_contra)} · unsupported ${fmt(c.score_unsupported)}`;

    const list = box.querySelector(".evidence");
    (c.evidence || []).forEach((e) => {
      const li = el("li", "ev " + e.label);
      const tag = el("span", "tag " + e.label, `#${e.sample_no} ${e.label}`);
      const p = e.label === "supports" ? e.p_entailment : e.label === "contradicts" ? e.p_contradiction : e.p_neutral;
      if (typeof p === "number") tag.append(el("small", null, ` ${Math.round(p * 100)}%`));
      li.append(tag, el("span", "ev-text", e.text));
      list.append(li);
    });
    det.append(box);
  });

  result.hidden = false;
  result.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------- events ---------- */

form.addEventListener("submit", (e) => {
  e.preventDefault();
  analyse(q.value);
});
document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    q.value = btn.dataset.q || "";
    analyse(q.value);
  });
});
$("rerun").addEventListener("click", () => analyse(lastQuestion, true));

checkHealth();
const fromUrl = new URLSearchParams(location.search).get("q");
if (fromUrl) analyse(fromUrl);
setInterval(() => !busy && checkHealth(), 15000);
