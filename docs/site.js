const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id);
const nf = new Intl.NumberFormat("ro-RO", { maximumFractionDigits: 1 });

// service worker-ul versiunii vechi se dezinstalează singur la prima actualizare
navigator.serviceWorker?.getRegistrations().then((regs) => regs.forEach((r) => r.update())).catch(() => {});

/* ---------- literele din cerneală ---------- */
(() => {
  const canvas = $("ink"), ctx = canvas.getContext("2d");
  const GLYPHS = [["RoGPT", ""], ["ă", "ă, ca în mămăligă"], ["â", "â, ca în cântec"], ["î", "î, ca în început"], ["ș", "ș, ca în șoaptă"], ["ț", "ț, ca în țară"]];
  let W = 0, H = 0, index = 0, particles = [], color = "#2746db", visible = true, last = 0, changed = 0;
  const pointer = { x: -9999, y: -9999 };

  function targets(text) {
    const off = document.createElement("canvas");
    off.width = W; off.height = H;
    const o = off.getContext("2d", { willReadFrequently: true });
    let size = H * (text.length > 1 ? 0.7 : 0.92);
    o.font = `750 ${size}px Bricolage, sans-serif`;
    size = Math.min(size, size * (W * 0.94) / o.measureText(text).width);
    o.font = `750 ${size}px Bricolage, sans-serif`;
    const m = o.measureText(text);
    o.textBaseline = "alphabetic";
    o.fillText(text, (W - m.width) / 2, (H + m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2);
    const data = o.getImageData(0, 0, W, H).data, points = [];
    const step = W < 600 ? 4 : 5;
    for (let y = 0; y < H; y += step) for (let x = 0; x < W; x += step) if (data[(y * W + x) * 4 + 3] > 128) points.push([x, y]);
    for (let i = points.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [points[i], points[j]] = [points[j], points[i]]; }
    return points;
  }

  function show(i) {
    index = (i + GLYPHS.length) % GLYPHS.length;
    changed = performance.now();
    $("ink-word").textContent = GLYPHS[index][1];
    const points = targets(GLYPHS[index][0]);
    const count = Math.min(W < 600 ? 1100 : 2400, points.length);
    while (particles.length < count) particles.push({ x: Math.random() * W, y: Math.random() * H, vx: 0, vy: 0, k: 0.008 + Math.random() * 0.02 });
    particles.length = count;
    particles.forEach((p, n) => { [p.tx, p.ty] = points[n]; if (reduced) { p.x = p.tx; p.y = p.ty; } });
  }

  function draw(time) {
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = color; ctx.lineCap = "round"; ctx.lineWidth = W < 600 ? 2 : 2.4;
    ctx.beginPath();
    for (const p of particles) {
      if (!reduced) {
        const wave = Math.sin(p.ty * 0.035 + time * 0.0012) + Math.cos(p.tx * 0.028 - time * 0.0009);
        p.vx += (p.tx - p.x) * p.k + Math.cos(wave * 2.2) * 0.07;
        p.vy += (p.ty - p.y) * p.k + Math.sin(wave * 2.2) * 0.07;
        const dx = p.x - pointer.x, dy = p.y - pointer.y, d2 = dx * dx + dy * dy;
        if (d2 < 8100) { const f = (1 - d2 / 8100) * 2.4 / (Math.sqrt(d2) + 1); p.vx += dx * f; p.vy += dy * f; }
        p.vx *= 0.86; p.vy *= 0.86; p.x += p.vx; p.y += p.vy;
      }
      // o liniuță de stilou, mai lungă cu cât particula se mișcă mai repede
      const len = Math.hypot(p.vx, p.vy);
      const ux = len > 0.35 ? p.vx : 0.9, uy = len > 0.35 ? p.vy : -0.9;
      const s = Math.min(10, (W < 600 ? 3.2 : 4.2) + len * 1.6) / Math.hypot(ux, uy);
      ctx.moveTo(p.x, p.y); ctx.lineTo(p.x - ux * s, p.y - uy * s);
    }
    ctx.stroke();
  }

  function frame(time) {
    if (visible && time - last >= 15) {
      last = time;
      if (time - changed > (index === 0 ? 4600 : 3200)) show(index + 1);
      draw(time);
    }
    requestAnimationFrame(frame);
  }

  function resize() {
    const ratio = Math.min(devicePixelRatio || 1, 2), box = canvas.getBoundingClientRect();
    if (Math.round(box.width) === W && Math.round(box.height) === H) return;
    W = Math.round(box.width); H = Math.round(box.height);
    canvas.width = W * ratio; canvas.height = H * ratio; ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    color = getComputedStyle(document.documentElement).getPropertyValue("--pen").trim();
    show(index);
    if (reduced) draw(0);
  }

  canvas.addEventListener("pointermove", (e) => { const b = canvas.getBoundingClientRect(); pointer.x = e.clientX - b.left; pointer.y = e.clientY - b.top; });
  canvas.addEventListener("pointerleave", () => { pointer.x = pointer.y = -9999; });
  canvas.addEventListener("pointerup", (e) => { if (e.pointerType !== "mouse") pointer.x = pointer.y = -9999; });
  canvas.addEventListener("click", () => { show(index + 1); if (reduced) draw(0); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { color = getComputedStyle(document.documentElement).getPropertyValue("--pen").trim(); if (reduced) draw(0); });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);
  document.fonts.load("750 100px Bricolage", "RoGPTăâîșț").finally(() => {
    resize();
    addEventListener("resize", resize);
    if (!reduced) requestAnimationFrame(frame);
  });
})();

/* ---------- cereri de exemplu ---------- */
(() => {
  const PROMPTS = {
    chat: ["Am mâine un interviu și am emoții. Ajută-mă să mă pregătesc în 20 de minute.", "Scrie-i vecinului un mesaj politicos despre muzica de la miezul nopții."],
    code: ["Scrie în Python jocul „ghicește numărul” și explică-mi fiecare linie.", "De ce îmi dă eroarea „list index out of range” și cum o repar?"],
    math: ["Un tren pleacă la 8:15 și merge cu 90 km/h. În cât timp face 166 km?", "Explică-mi teorema lui Pitagora cu un exemplu din curtea școlii."],
    story: ["Continuă povestea: în noaptea aceea, tramvaiul 41 n-a mai oprit în nicio stație.", "Fă o poezie scurtă despre prima ninsoare în București."],
  };
  const out = $("typed"), tabs = [...document.querySelectorAll(".ask-tabs button")];
  let kind = "chat", n = 0, timer = 0;
  function type() {
    const text = PROMPTS[kind][n % PROMPTS[kind].length];
    clearInterval(timer);
    if (reduced) { out.textContent = text; return; }
    let i = 0;
    out.textContent = "";
    timer = setInterval(() => { out.textContent = text.slice(0, ++i); if (i >= text.length) clearInterval(timer); }, 24);
  }
  tabs.forEach((tab) => tab.addEventListener("click", () => {
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
    kind = tab.dataset.kind; n = 0; type();
  }));
  $("another").addEventListener("click", () => { n++; type(); });
  new IntersectionObserver(([e], obs) => { if (e.isIntersecting) { type(); obs.disconnect(); } }, { threshold: 0.4 }).observe(out.closest(".sheet"));
})();

/* ---------- starea antrenării (cifre reale din status.json) ---------- */
function duel(base, ours) {
  if (!base) return;
  const tests = [["arc", "Întrebări grilă"], ["gsm8k", "Probleme de matematică"], ["code", "Programare în Python"]];
  $("duel-rows").replaceChildren(...tests.filter(([key]) => base[key] !== undefined).map(([key, label]) => {
    const tr = document.createElement("tr"), name = document.createElement("th");
    name.scope = "row"; name.textContent = label; tr.append(name);
    for (const side of [base, ours]) {
      const td = document.createElement("td");
      const value = side?.[key];
      td.textContent = value === undefined ? "în antrenare" : `${nf.format(value)}%`;
      if (value === undefined) td.className = "wait";
      else td.style.setProperty("--p", `${value}%`);
      tr.append(td);
    }
    return tr;
  }));
  $("duel").hidden = false;
}

function chart(points) {
  const svg = $("chart"), NS = "http://www.w3.org/2000/svg";
  const add = (tag, attrs) => { const el = document.createElementNS(NS, tag); for (const k in attrs) el.setAttribute(k, attrs[k]); svg.append(el); return el; };
  svg.replaceChildren();
  for (let y = 0; y <= 320; y += 40) add("line", { class: "rule", x1: 0, x2: 800, y1: y, y2: y });
  $("chart-empty").hidden = points.length > 1;
  if (points.length < 2) return;
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const px = (v) => ((v - x0) / (x1 - x0 || 1)) * 790 + 5;
  const py = (v) => 290 - ((v - y0) / (y1 - y0 || 1)) * 260;
  const d = points.map((p, i) => `${i ? "L" : "M"}${px(p[0]).toFixed(1)} ${py(p[1]).toFixed(1)}`).join("");
  const line = add("path", { class: "line", d });
  const [sx, sy] = points[points.length - 1];
  add("path", { class: "last", d: `M${px(sx)} ${py(sy)}h0.01` });
  const de = sx % 100 === 0 || sx % 100 >= 20 ? "de " : "";
  $("chart-note").textContent = `De la ${nf.format(points[0][1])} la ${nf.format(sy)}, în ${nf.format(sx)} ${de}pași.`;
  if (reduced) return;
  line.style.clipPath = "inset(-10px 100% -10px 0)";
  new IntersectionObserver(([e], obs) => {
    if (!e.isIntersecting) return;
    line.style.transition = "clip-path 1.8s cubic-bezier(.4,0,.2,1)";
    line.style.clipPath = "inset(-10px -10px -10px 0)";
    obs.disconnect();
  }, { threshold: 0.3 }).observe(svg);
}

fetch("status.json", { cache: "no-store" })
  .then((r) => r.json())
  .then((s) => {
    const ready = s.state === "ready";
    const percent = ready || s.state === "tuning" ? 100 : Math.min(99, Math.round((100 * s.hoursDone) / s.hoursTotal));
    document.body.classList.toggle("ready", ready);
    $("now-title").textContent = ready ? "Gata de descărcat" : s.title || "În antrenare";
    $("now-phase").textContent = s.phase ? `· ${s.phase}` : "";
    $("bar").setAttribute("aria-valuenow", percent);
    requestAnimationFrame(() => { $("bar").firstElementChild.style.width = `${Math.max(percent, 2)}%`; });
    const when = new Date(s.updated).toLocaleString("ro-RO", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "Europe/Bucharest" });
    $("now-meta").textContent = ready ? "" : s.note || `${percent}% din antrenare, după ultima verificare (${when}).`;
    $("f-hours").textContent = `${nf.format(s.hoursDone)} din ${s.hoursTotal}`;
    $("f-examples").textContent = s.examples ? new Intl.NumberFormat("ro-RO").format(s.examples) : "se numără";
    $("f-eta").textContent = ready ? "gata" : s.eta;
    $("f-updated").textContent = when;
    chart(s.loss || []);
    duel(s.base, s.rogpt);
    if (ready && s.download) {
      const button = $("dl");
      button.disabled = false;
      button.textContent = `Descarcă pentru Windows (${s.download.size})`;
      button.addEventListener("click", () => { location.href = s.download.url; });
      $("dl-text").textContent = "Dezarhivează, pornește RoGPT și chatul se deschide în browser.";
    }
  })
  .catch(() => { chart([]); $("now-meta").textContent = "Cifrele antrenării nu s-au putut încărca. Reîncarcă pagina."; });
