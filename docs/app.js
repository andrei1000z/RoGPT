const $ = (id) => document.getElementById(id);
const MODEL_BASE = new URL('model/', location.href);
const EXAMPLES = {
  chat: ['Salut! Cine ești?', 'Care este capitala României?', 'Dă-mi o idee de cadou pentru mama.', 'Cum fac o omletă?'],
  text: ['A fost odată ca niciodată', 'România este o țară', 'Într-o dimineață de iarnă,', 'Știința ne învață că'],
};

let info = null;
let worker = null;
let mode = 'chat';
let busy = false;
let current = null;
let genId = 0;
const history = [];

const mb = (bytes) => (bytes / 1e6).toFixed(0) + ' MB';
const storage = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* fără stocare: se întreabă din nou */ } },
  del: (k) => { try { localStorage.removeItem(k); } catch { /* nimic */ } },
};

async function setupServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  try {
    await navigator.serviceWorker.register('sw.js');
    // fără limită de timp, pagina ar rămâne blocată în browserele care nu pornesc service worker-ul
    await Promise.race([navigator.serviceWorker.ready, new Promise((resolve) => setTimeout(resolve, 5000))]);
    if (!navigator.serviceWorker.controller) {
      await new Promise((resolve) => {
        navigator.serviceWorker.addEventListener('controllerchange', resolve, { once: true });
        setTimeout(resolve, 3000);
      });
    }
    // o singură reîncărcare, ca pagina să poată folosi mai multe nuclee de procesor
    let reloaded = false;
    try { reloaded = sessionStorage.getItem('rogpt-coi') === '1'; sessionStorage.setItem('rogpt-coi', '1'); } catch { reloaded = true; }
    if (!window.crossOriginIsolated && navigator.serviceWorker.controller && !reloaded) {
      location.reload();
      await new Promise(() => {});
    }
  } catch (e) {
    console.warn('service worker', e);
  }
}

function showSetup(title, text) {
  $('setup-title').textContent = title;
  $('setup-text').textContent = text;
}

function setProgress(done, total, label) {
  $('progress').hidden = false;
  $('fill').style.width = `${Math.min(100, (done / total) * 100).toFixed(1)}%`;
  $('progress-text').textContent = label;
}

const cacheName = () => `rogpt-model-${info.version}`;

async function download() {
  const total = info.files.reduce((s, f) => s + f.bytes, 0);
  let done = 0;
  const cache = 'caches' in window ? await caches.open(cacheName()) : null;
  navigator.storage?.persist?.();
  for (const file of info.files) {
    const url = new URL(file.path, MODEL_BASE).href;
    const hit = cache && await cache.match(url);
    if (hit) { done += file.bytes; setProgress(done, total, `${mb(done)} din ${mb(total)}`); continue; }
    const res = await fetch(url, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`Nu pot descărca ${file.path} (${res.status})`);
    const reader = res.body.getReader();
    const chunks = [];
    for (;;) {
      const { done: finished, value } = await reader.read();
      if (finished) break;
      chunks.push(value);
      done += value.length;
      setProgress(done, total, `${mb(done)} din ${mb(total)}`);
    }
    if (cache) await cache.put(url, new Response(new Blob(chunks), { headers: { 'Content-Type': res.headers.get('Content-Type') || 'application/octet-stream', 'Content-Length': String(file.bytes) } }));
  }
}

function startWorker() {
  worker = new Worker('worker.js', { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.id !== undefined && data.id !== genId) return; // răspuns dintr-o conversație ștearsă
    if (data.type === 'ready') {
      storage.set('rogpt-installed', info.version);
      $('setup').hidden = true;
      $('app').hidden = false;
      $('clear').hidden = false;
      $('info').textContent = `${(info.params / 1e6).toFixed(0)} milioane de parametri, antrenat pe ${(info.base_tokens / 1e9).toFixed(1)} miliarde de tokeni. Rulează acum pe ${data.device === 'webgpu' ? 'placa video (WebGPU)' : 'procesor'}.`;
      renderChips();
      $('input').focus();
    } else if (data.type === 'token') {
      if (current) { current.text.textContent += data.text; scrollDown(); }
    } else if (data.type === 'done') {
      finish(data);
    } else if (data.type === 'error') {
      if ($('app').hidden) {
        showSetup('Ceva n-a mers', data.message);
        $('install').hidden = false;
        $('install').textContent = 'Încearcă din nou';
      } else {
        if (current) current.text.textContent += `\n[eroare: ${data.message}]`;
        finish({});
      }
    }
  };
  worker.onerror = (e) => showSetup('Ceva n-a mers', e.message || 'Nu pot porni modelul în acest browser.');
  worker.postMessage({ type: 'load', dtype: info.dtype });
}

async function install() {
  $('install').hidden = true;
  showSetup('Se instalează…', 'Nu închide pagina până se termină.');
  try {
    await download();
    showSetup('Se pornește modelul…', 'Durează câteva secunde.');
    if (worker) worker.terminate();
    startWorker();
  } catch (e) {
    showSetup('Instalarea a eșuat', `${e.message}. Verifică internetul și spațiul liber.`);
    $('install').hidden = false;
  }
}

function scrollDown() {
  const log = $('log');
  if (log.scrollHeight - log.scrollTop - log.clientHeight < 120) log.scrollTop = log.scrollHeight;
}

function bubble(role, content) {
  const el = document.createElement('div');
  el.className = `msg ${role}`;
  const text = document.createElement('span');
  text.textContent = content;
  el.append(text);
  $('log').append(el);
  $('log').scrollTop = $('log').scrollHeight;
  return { el, text };
}

function setBusy(value) {
  busy = value;
  $('send').hidden = value;
  $('stop').hidden = !value;
  document.querySelectorAll('#chips button').forEach((b) => { b.disabled = value; });
}

function send(text) {
  text = text.trim();
  if (!text || busy) return;
  setBusy(true);
  const params = { temperature: Number($('temp').value), maxNew: Number($('len').value) };
  genId += 1;
  if (mode === 'chat') {
    bubble('user', text);
    history.push({ role: 'user', content: text });
    current = bubble('bot', '');
    worker.postMessage({ type: 'generate', id: genId, mode, messages: history, params });
  } else {
    current = bubble('bot doc', '');
    const start = document.createElement('strong');
    start.textContent = text;
    current.el.prepend(start);
    worker.postMessage({ type: 'generate', id: genId, mode, text, params });
  }
  current.text.classList.add('typing');
  $('chips').hidden = true; // lasă loc conversației
}

function finish(data) {
  if (!current) return;
  current.text.classList.remove('typing');
  if (mode === 'chat' && current.el.classList.contains('bot')) history.push({ role: 'assistant', content: current.text.textContent });
  if (data.tokens) {
    const meta = document.createElement('small');
    meta.textContent = `${data.tokens} tokeni · ${data.speed.toFixed(1)}/s`;
    current.el.append(meta);
  }
  current = null;
  setBusy(false);
  scrollDown();
}

function renderChips() {
  $('chips').replaceChildren(...EXAMPLES[mode].map((q) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = q;
    b.onclick = () => send(q);
    return b;
  }));
}

function reset() {
  if (busy) worker.postMessage({ type: 'stop' });
  genId += 1;
  history.length = 0;
  current = null;
  $('log').replaceChildren();
  $('chips').hidden = false;
  setBusy(false);
}

function setMode(next) {
  if (busy || next === mode) return;
  mode = next;
  $('tab-chat').setAttribute('aria-selected', String(mode === 'chat'));
  $('tab-text').setAttribute('aria-selected', String(mode === 'text'));
  $('input').placeholder = mode === 'chat' ? 'Scrie-i ceva lui RoGPT…' : 'Începe o propoziție și modelul o continuă…';
  reset();
  renderChips();
}

$('form').addEventListener('submit', (e) => {
  e.preventDefault();
  const value = $('input').value;
  if (!busy) { $('input').value = ''; $('input').style.height = 'auto'; send(value); }
});
$('input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('form').requestSubmit(); }
});
$('input').addEventListener('input', (e) => { e.target.style.height = 'auto'; e.target.style.height = `${e.target.scrollHeight}px`; });
$('stop').onclick = () => worker.postMessage({ type: 'stop' });
$('clear').onclick = reset;
$('tab-chat').onclick = () => setMode('chat');
$('tab-text').onclick = () => setMode('text');
$('temp').oninput = (e) => { $('temp-out').textContent = e.target.value; };
$('len').oninput = (e) => { $('len-out').textContent = e.target.value; };
$('install').onclick = install;
$('remove').onclick = async () => {
  if (!confirm('Ștergi modelul de pe acest dispozitiv?')) return;
  storage.del('rogpt-installed');
  for (const key of await caches.keys()) if (key.startsWith('rogpt-model-')) await caches.delete(key);
  location.reload();
};

let installPrompt = null;
window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); installPrompt = e; $('pwa').hidden = false; });
$('pwa').onclick = async () => { $('pwa').hidden = true; await installPrompt?.prompt(); };

async function main() {
  await setupServiceWorker();
  try {
    const res = await fetch(new URL('rogpt.json', MODEL_BASE), { cache: 'no-cache' });
    if (!res.ok) throw new Error(String(res.status));
    info = await res.json();
  } catch {
    showSetup('Modelul încă se antrenează', 'RoGPT învață română chiar acum, pe plăci video gratuite. Revino puțin mai târziu.');
    return;
  }
  const size = info.files.reduce((s, f) => s + f.bytes, 0);
  if (storage.get('rogpt-installed') === info.version) {
    showSetup('Se pornește modelul…', 'Este deja instalat.');
    await download().then(startWorker).catch(() => { showSetup('Instalează modelul', `Are ${mb(size)}.`); $('install').hidden = false; });
  } else {
    showSetup('Instalează RoGPT', `Modelul are ${mb(size)}, plus motorul care îl rulează (vreo 27 MB). Se descarcă în browser și totul rulează pe dispozitivul tău.`);
    $('install').hidden = false;
  }
}

main();
