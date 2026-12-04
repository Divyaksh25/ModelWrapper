// Projector: the newest photo next to its hero, a "drawing" placeholder while the GPU works, earlier heroes below.
const $ = (id) => document.getElementById(id);
let pairs = [], state = {}, drawing = null;

function frame(cls, tag, src, alt, reveal) {
  const f = document.createElement("div");
  f.className = `frame ${cls}`;
  if (src) {
    const img = new Image();
    img.alt = alt; img.src = src;
    if (reveal) img.className = "reveal";
    f.append(img);
  }
  const t = document.createElement("span");
  t.className = "tag"; t.textContent = tag;
  f.append(t);
  return f;
}

function renderQueue() {
  const q = state.queue ? state.queue.length : 0;
  $("queue").textContent = state.paused ? "Paused" : q ? `${q} waiting` : "";
}

function render(reveal = false) {
  const stage = $("stage");
  const latest = pairs.find((p) => !p.hidden);
  if (!latest && !drawing) {
    stage.innerHTML = `<div class="idle"><img src="/hero.jpg" alt="The hero"><p>Your face here next.</p></div>`;
  } else if (drawing) {
    const hero = frame("hero", "Hero", null);
    hero.insertAdjacentHTML("beforeend", `<div class="wait">Drawing hero #${drawing}&hellip;</div>`);
    stage.replaceChildren(frame("", "You", `/live/${drawing}.jpg`, "Photo", true), arrow(), hero);
  } else {
    stage.replaceChildren(frame("", "You", latest.selfie_url, "Photo"), arrow(),
                          frame("hero", "Hero", latest.hero_url, "The same person as the hero", reveal));
  }
  const rest = pairs.filter((p) => !p.hidden && (drawing || p !== latest)).slice(0, 14);
  $("strip").replaceChildren(...rest.map((p) => Object.assign(new Image(), { src: p.hero_url, alt: `Hero ${p.ticket}` })));
  renderQueue();
}

function arrow() {
  const a = document.createElement("div");
  a.className = "arrow"; a.textContent = "→"; a.setAttribute("aria-hidden", "true");
  return a;
}

async function load() {
  const s = await (await fetch("/api/state")).json();
  pairs = s.recent.filter((p) => !p.hidden); state = s;
  drawing = s.current;
  render();
}

function listen() {
  const es = new EventSource("/api/events");
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "state") {
      Object.assign(state, ev);
      const next = ev.current || null;
      if (next !== drawing) { drawing = next; render(); } else renderQueue();
    } else if (ev.type === "generating") { if (drawing !== ev.ticket) { drawing = ev.ticket; render(); } }
    else if (ev.type === "done") { drawing = null; pairs.unshift(ev.pair); render(true); }
    else if (ev.type === "update") {
      pairs = ev.pair.hidden ? pairs.filter((p) => p.id !== ev.pair.id) : pairs.some((p) => p.id === ev.pair.id) ? pairs : [ev.pair, ...pairs].sort((a, b) => b.ticket - a.ticket);
      render();
    } else if (ev.type === "removed") { pairs = ev.id ? pairs.filter((p) => p.id !== ev.id) : []; render(); }
    else if (ev.type === "error" && ev.ticket === drawing) { drawing = null; render(); }
  };
  es.onopen = load;
}

listen();
