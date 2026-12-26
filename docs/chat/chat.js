const $ = (id) => document.getElementById(id);
const input = $("input"), send = $("send"), log = $("log"), scroller = $("scroll");
const KEY = "rogpt.chats";
const IDEAS = [
  "Explică-mi cum funcționează curcubeul, ca pentru un copil de 10 ani.",
  "Scrie în Python un program care verifică dacă un cuvânt e palindrom.",
  "Scrie o poezie scurtă despre iarna în București.",
  "Ajută-mă să-mi fac un plan de învățat pentru un test de istorie.",
];

let chats = load(), current = null, online = false, running = null;

function load() {
  try { const data = JSON.parse(localStorage.getItem(KEY)); return Array.isArray(data) ? data : []; } catch { return []; }
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(chats.slice(0, 50))); } catch { /* stocare plină sau blocată */ }
}

function sidebar(open) {
  document.body.classList.toggle("side", open);
  $("side-open").setAttribute("aria-expanded", String(open));
}

function drawList() {
  $("list").replaceChildren(...chats.map((chat) => {
    const li = document.createElement("li"), title = document.createElement("button"), del = document.createElement("button");
    if (chat === current) li.setAttribute("aria-current", "true");
    title.type = del.type = "button";
    title.className = "title"; title.textContent = chat.title;
    title.onclick = () => { if (running) return; current = chat; drawList(); drawLog(); sidebar(false); };
    del.className = "del"; del.textContent = "Șterge";
    del.onclick = () => {
      if (running) return;
      if (!del.classList.contains("sure")) { del.classList.add("sure"); del.textContent = "Sigur?"; setTimeout(() => { del.classList.remove("sure"); del.textContent = "Șterge"; }, 2500); return; }
      chats = chats.filter((c) => c !== chat);
      if (current === chat) current = null;
      save(); drawList(); drawLog();
    };
    li.append(title, del);
    return li;
  }));
}

function addMessage(message) {
  const li = document.createElement("li"), body = document.createElement("div");
  li.className = message.role === "user" ? "user" : "bot";
  li.append(body);
  if (message.role === "user") body.textContent = message.content;
  else { body.className = "md"; renderMarkdown(body, message.content); if (message.content) addCopy(li, message); }
  log.append(li);
  return { li, body };
}

function addCopy(li, message) {
  const button = document.createElement("button");
  button.type = "button"; button.className = "copy-answer"; button.textContent = "Copiază răspunsul";
  button.onclick = () => navigator.clipboard.writeText(message.content).then(() => { button.textContent = "Copiat"; });
  li.append(button);
}

function drawLog() {
  log.replaceChildren();
  current?.messages.forEach(addMessage);
  $("empty").hidden = !!current?.messages.length;
  scroller.scrollTop = scroller.scrollHeight;
}

function setBusy(busy) {
  send.textContent = busy ? "Oprește" : "Trimite";
  send.disabled = !busy && !(online && input.value.trim());
}

function grow() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

async function answer(text) {
  if (!current) {
    current = { id: Date.now(), title: text.slice(0, 60), messages: [] };
    chats.unshift(current);
  } else {
    chats = [current, ...chats.filter((c) => c !== current)];
  }
  const chat = current;
  const user = { role: "user", content: text }, reply = { role: "assistant", content: "" };
  chat.messages.push(user);
  $("empty").hidden = true;
  addMessage(user);
  const history = chat.messages.slice(-16);
  const view = addMessage(reply);
  view.li.classList.add("live");
  scroller.scrollTop = scroller.scrollHeight;
  drawList();

  running = new AbortController();
  setBusy(true);
  let frame = 0;
  const paint = () => {
    frame = 0;
    const stick = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 90;
    renderMarkdown(view.body, reply.content);
    if (stick) scroller.scrollTop = scroller.scrollHeight;
  };

  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: running.signal,
      body: JSON.stringify({
        // identitatea nu s-a prins din antrenare, așa că o spunem la fiecare cerere
        messages: [{ role: "system", content: "Te numești RoGPT. Ești un asistent care vorbește românește corect, cu diacritice, construit pe modelul deschis Gemma 4 de la Google și adaptat pentru română de Andrei." }, ...history],
        stream: true,
        temperature: Number(document.querySelector("input[name=mode]:checked").value),
        top_p: 0.95,
        max_tokens: 2048,
        chat_template_kwargs: { enable_thinking: false },
      }),
    });
    if (!response.ok) throw new Error(response.status === 400 ? "Conversația e prea lungă. Începe una nouă." : `Modelul a răspuns cu eroarea ${response.status}. Încearcă din nou.`);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const parts = buffer.split("\n");
      buffer = parts.pop();
      for (const part of parts) {
        if (!part.startsWith("data: ") || part.includes("[DONE]")) continue;
        const delta = JSON.parse(part.slice(6)).choices?.[0]?.delta?.content;
        if (delta) { reply.content += delta; frame ||= requestAnimationFrame(paint); }
      }
    }
  } catch (error) {
    if (error.name !== "AbortError") {
      const p = document.createElement("p");
      p.className = "error";
      p.textContent = error instanceof TypeError ? "S-a pierdut legătura cu modelul. Verifică dacă fereastra RoGPT e încă deschisă." : error.message;
      view.li.append(p);
    }
  } finally {
    cancelAnimationFrame(frame);
    paint();
    view.li.classList.remove("live");
    if (reply.content) { chat.messages.push(reply); addCopy(view.li, reply); }
    running = null;
    setBusy(false);
    save();
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (running) { running.abort(); return; }
  const text = input.value.trim();
  if (!text || !online) return;
  input.value = ""; grow();
  answer(text);
});
input.addEventListener("input", () => { grow(); if (!running) setBusy(false); });
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !matchMedia("(pointer: coarse)").matches) {
    event.preventDefault();
    if (!running) $("form").requestSubmit();
  }
});
$("new").onclick = () => { if (running) return; current = null; drawList(); drawLog(); sidebar(false); if (online) input.focus(); };
$("side-open").onclick = () => sidebar(true);
$("side-close").onclick = $("shade").onclick = () => sidebar(false);
addEventListener("keydown", (event) => { if (event.key === "Escape") sidebar(false); });

async function findModel() {
  try {
    const response = await fetch("/health", { cache: "no-store" });
    if (response.status === 503) return "loading";
    return response.ok && (await response.json()).status === "ok" ? "ok" : "none";
  } catch { return "none"; }
}

async function start() {
  const found = await findModel();
  const state = $("state");
  if (found === "loading") {
    state.textContent = "Modelul se încarcă…";
    $("empty-title").textContent = "Se încarcă RoGPT";
    $("empty-text").textContent = "Durează de obicei sub un minut.";
    setTimeout(start, 2000);
    return;
  }
  online = found === "ok";
  state.classList.toggle("on", online);
  if (online) {
    state.textContent = "Rulează local";
    $("empty-title").textContent = "Cu ce te ajut?";
    $("empty-text").textContent = "";
    $("ideas").replaceChildren(...IDEAS.map((idea) => {
      const button = document.createElement("button");
      button.type = "button"; button.textContent = idea;
      button.onclick = () => { if (!running) answer(idea); };
      return button;
    }));
    input.disabled = false;
    input.focus();
    return;
  }

  // Pe site (fără model local): spunem adevărul despre stadiu.
  const status = await fetch("../status.json", { cache: "no-store" }).then((r) => r.json()).catch(() => null);
  const ready = status?.state === "ready";
  state.textContent = ready ? "Modelul nu rulează aici" : "În antrenare";
  $("empty-title").textContent = ready ? "Descarcă RoGPT ca să vorbiți" : "RoGPT e încă în antrenare";
  $("empty-text").textContent = ready
    ? "Modelul rulează la tine pe calculator. Pornește aplicația descărcată și chatul se deschide singur."
    : "Interfața e gata, modelul încă nu. După antrenare îl descarci și vorbești cu el chiar aici, pe calculatorul tău.";
  if (status && !ready) {
    $("bar").hidden = false;
    $("bar").firstElementChild.style.width = `${Math.max(2, Math.min(99, (100 * status.hoursDone) / status.hoursTotal))}%`;
  }
  const link = document.createElement("a");
  link.href = ready ? "../#descarca" : "../#antrenare";
  link.textContent = ready ? "Mergi la descărcare" : "Vezi cum merge antrenarea";
  $("ideas").replaceChildren(link);
  input.placeholder = ready ? "Disponibil în aplicația descărcată" : "Disponibil după antrenare";
}

drawList();
drawLog();
start();
