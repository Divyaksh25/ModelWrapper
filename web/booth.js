// Booth: webcam preview, 3-2-1 capture, queue and result controls. Runs on the demo PC (localhost = secure
// context, so the browser allows the camera without HTTPS). From another machine, add ?key=<admin_key>.
const $ = (id) => document.getElementById(id);
const key = new URLSearchParams(location.search).get("key") || "";
const headers = { "Content-Type": "application/json", ...(key && { "X-Admin-Key": key }) };
const video = $("video");
let who = null, busy = false, state = {}, pairs = [];
const mine = new Set();  // tickets taken here and not finished yet

function say(text, bad = false) { $("msg").textContent = text; $("msg").className = "msg" + (bad ? " bad" : ""); }

async function post(path, body = {}) {
  const r = await fetch(path, { method: "POST", headers, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || data.detail || `Error ${r.status}`);
  return data;
}

// ---------- camera ----------
async function startCamera(deviceId) {
  if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
  try {
    const video_ = { width: { ideal: 1920 }, height: { ideal: 1080 }, ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "user" }) };
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: video_, audio: false });
    $("nocam").hidden = true;
    $("shoot").disabled = false;
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    const current = video.srcObject.getVideoTracks()[0].getSettings().deviceId;
    $("camera").replaceChildren(...cams.map((c, i) => new Option(c.label || `Camera ${i + 1}`, c.deviceId, false, c.deviceId === current)));
    $("camera").hidden = cams.length < 2;
  } catch (e) {
    $("nocam").hidden = false;
    $("nocam").textContent = window.isSecureContext
      ? `Camera not available: ${e.message}. Check that it is plugged in and not used by another app, then reload.`
      : "The camera only works when this page is opened on the demo PC itself (http://localhost).";
    $("shoot").disabled = true;
  }
}
$("camera").onchange = (e) => { localStorage.heroCamera = e.target.value; startCamera(e.target.value); };

function grab() {
  const c = document.createElement("canvas");
  c.width = video.videoWidth; c.height = video.videoHeight;
  const g = c.getContext("2d");
  g.translate(c.width, 0); g.scale(-1, 1);  // store what people saw: the mirrored preview
  g.drawImage(video, 0, 0);
  return c.toDataURL("image/jpeg", 0.92);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function shoot() {
  if (busy || $("shoot").disabled) return;
  busy = true; $("shoot").disabled = true; say("");
  for (const n of [3, 2, 1]) { $("count").textContent = n; await sleep(800); }
  $("count").textContent = "";
  const image = grab();
  $("flash").classList.remove("go"); void $("flash").offsetWidth; $("flash").classList.add("go");
  try {
    const r = await post("/api/capture", { image, who });
    mine.add(r.ticket);
    say(r.position > 1 ? `Got it. Hero #${r.ticket}, ${r.position - 1} ahead.` : `Got it. Drawing hero #${r.ticket}...`);
  } catch (e) {
    say(e.message, true);
  }
  busy = false; $("shoot").disabled = false;
}
$("shoot").onclick = shoot;
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !["BUTTON", "SELECT", "INPUT"].includes(document.activeElement.tagName)) { e.preventDefault(); shoot(); }
});

// ---------- state ----------
function renderWho() {
  const opts = state.who || [];
  if (!opts.includes(who)) who = localStorage.heroWho && opts.includes(localStorage.heroWho) ? localStorage.heroWho : opts[0];
  $("who").replaceChildren(...opts.map((w) => {
    const b = document.createElement("button");
    b.textContent = w; b.setAttribute("aria-pressed", w === who);
    b.onclick = () => { who = localStorage.heroWho = w; renderWho(); };
    return b;
  }));
}

function renderStatus() {
  const q = state.queue ? state.queue.length : 0;
  const parts = [state.paused ? "<b>Paused</b>" : state.current ? `Drawing <b>#${state.current}</b>` : "Ready"];
  parts.push(`${q} waiting`);
  if (state.seconds) parts.push(`last ${state.seconds} s`);
  $("status").innerHTML = parts.join(" &middot; ");
  $("pause").textContent = state.paused ? "Resume" : "Pause";
}

function renderList() {
  if (!pairs.length) { $("list").innerHTML = '<p class="empty">No heroes yet.</p>'; return; }
  $("list").replaceChildren(...pairs.map((p) => {
    const el = document.createElement("div");
    el.className = "item" + (p.hidden ? " hidden" : "");
    const q = key ? `?key=${encodeURIComponent(key)}` : "";
    el.innerHTML = `<img alt="Photo" src="${p.selfie_url}${q}"><img alt="Hero" src="${p.hero_url}${q}">
      <div class="meta"><span>#${p.ticket} &middot; ${p.seconds ?? "?"} s${p.hidden ? " &middot; hidden" : ""}</span>
      <div class="row"><button class="btn small" data-act="hide">${p.hidden ? "Show" : "Hide"}</button>
      <button class="btn small danger" data-act="delete">Delete</button></div></div>`;
    el.querySelector('[data-act="hide"]').onclick = () => post("/api/admin/hide", { id: p.id, hidden: !p.hidden }).catch((e) => say(e.message, true));
    el.querySelector('[data-act="delete"]').onclick = () => {
      if (confirm(`Delete hero #${p.ticket} and the photo?`)) post("/api/admin/delete", { id: p.id }).catch((e) => say(e.message, true));
    };
    return el;
  }));
}

$("pause").onclick = () => post(state.paused ? "/api/admin/resume" : "/api/admin/pause").catch((e) => say(e.message, true));
$("clear").onclick = () => post("/api/admin/clear").catch((e) => say(e.message, true));
$("delete-all").onclick = () => {
  if (confirm("Delete every photo and hero image? This cannot be undone.")) post("/api/admin/delete_all").then((r) => say(`Deleted ${r.deleted}.`)).catch((e) => say(e.message, true));
};

async function load() {
  const r = await fetch("/api/state" + (key ? `?key=${encodeURIComponent(key)}` : ""));
  const s = await r.json();
  pairs = s.recent; state = s;
  renderWho(); renderStatus(); renderList();
}

function listen() {
  const es = new EventSource("/api/events");
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "state") { Object.assign(state, ev); renderStatus(); renderWho(); }
    else if (ev.type === "done") {
      pairs.unshift(ev.pair); renderList();
      if (mine.delete(ev.pair.ticket)) say(`Hero #${ev.pair.ticket} is on the screen (${ev.pair.seconds} s).`);
    }
    else if (ev.type === "update") { pairs = pairs.map((p) => (p.id === ev.pair.id ? ev.pair : p)); renderList(); }
    else if (ev.type === "removed") { pairs = ev.id ? pairs.filter((p) => p.id !== ev.id) : []; renderList(); }
    else if (ev.type === "error" && mine.delete(ev.ticket)) say(`#${ev.ticket}: ${ev.message}`, true);
  };
  es.onerror = () => { renderStatus(); $("status").innerHTML = "<b>Reconnecting...</b>"; };
  es.onopen = load;
}

startCamera(localStorage.heroCamera);
listen();
