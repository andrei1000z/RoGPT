// Păstrează aplicația și modelul pe dispozitiv, ca să meargă și fără internet.
const SHELL = 'rogpt-shell-v1';
const ASSETS = ['./', 'index.html', 'style.css', 'app.js', 'worker.js', 'manifest.webmanifest', 'icon-192.png', 'icon-512.png'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(SHELL).then((c) => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(self.clients.claim());
});

// Cu aceste două antete, browserul permite folosirea mai multor nuclee de procesor.
function isolate(response) {
  if (!response || response.status === 0) return response;
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
  headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

async function networkFirst(request) {
  const cache = await caches.open(SHELL);
  try {
    const res = await fetch(request, { cache: 'no-cache' });
    if (res.ok) cache.put(request, res.clone());
    return res;
  } catch (e) {
    const hit = await cache.match(request, { ignoreSearch: true });
    if (hit) return hit;
    throw e;
  }
}

async function cacheFirst(request) {
  const hit = await caches.match(request);
  if (hit) return hit;
  const res = await fetch(request);
  if (res.ok) (await caches.open(SHELL)).put(request, res.clone());
  return res;
}

self.addEventListener('fetch', (e) => {
  const { request } = e;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  const own = url.origin === self.location.origin;
  const library = url.hostname === 'cdn.jsdelivr.net';
  if (!own && !library) return;
  if (own && url.pathname.includes('/model/') && !url.pathname.endsWith('rogpt.json')) {
    // fișierele mari sunt puse în cache de pagină, cu bară de progres
    e.respondWith(caches.match(url.href).then((hit) => hit || fetch(request)).then(isolate));
    return;
  }
  e.respondWith((library ? cacheFirst(request) : networkFirst(request)).then(isolate));
});
