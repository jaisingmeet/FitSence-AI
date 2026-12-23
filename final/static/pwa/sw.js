/* FitSense AI service worker: makes the site installable and fast on phones.
 * - pages: network first (always the newest catalogue and results), a small offline page when there is no network
 * - /static/: served from the cache, refreshed in the background
 * - /api/ and the try-on: never cached (AI results and photos are never stored by the service worker) */
var VERSION = "fitsense-v1";
var STATIC = VERSION + "-static";
var PRECACHE = ["/static/pwa/icon-192.png", "/static/pwa/icon-512.png", "/static/pwa/mobile.css?v=1", "/static/pwa/pwa.js?v=1"];

var OFFLINE_HTML = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
  '<title>FitSense AI - offline</title><style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;' +
  'font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#F4F8FB;color:#1F375D;text-align:center;padding:24px}' +
  'img{width:88px;height:88px;border-radius:20px}button{margin-top:18px;padding:12px 22px;border:0;border-radius:12px;background:#1F375D;color:#fff;font-weight:700;font-size:1rem}</style></head>' +
  '<body><div><img src="/static/pwa/icon-192.png" alt=""><h1>You are offline</h1><p>FitSense AI needs the internet for the body scan and the virtual try-on.</p>' +
  '<button onclick="location.reload()">Try again</button></div></body></html>';

self.addEventListener("install", function (e) {
  e.waitUntil(caches.open(STATIC).then(function (c) { return c.addAll(PRECACHE); }).catch(function () {}).then(function () { return self.skipWaiting(); }));
});

self.addEventListener("activate", function (e) {
  e.waitUntil(caches.keys().then(function (keys) {
    return Promise.all(keys.filter(function (k) { return k.indexOf(VERSION) !== 0; }).map(function (k) { return caches.delete(k); }));
  }).then(function () { return self.clients.claim(); }));
});

self.addEventListener("fetch", function (e) {
  var req = e.request;
  if (req.method !== "GET") return;
  var url = new URL(req.url);
  if (url.origin !== self.location.origin) return;               // product photos, fonts: the browser's own cache
  if (url.pathname.indexOf("/api/") === 0 || url.pathname === "/health") return;   // AI results: always live

  if (req.mode === "navigate") {
    e.respondWith(fetch(req).catch(function () {
      return new Response(OFFLINE_HTML, { headers: { "Content-Type": "text/html; charset=utf-8" } });
    }));
    return;
  }
  if (url.pathname.indexOf("/static/") === 0 && url.pathname.indexOf("/static/tryon_demo/") !== 0) {
    e.respondWith(caches.open(STATIC).then(function (c) {
      return c.match(req).then(function (hit) {
        var fresh = fetch(req).then(function (r) { if (r && r.ok) c.put(req, r.clone()); return r; }).catch(function () { return hit; });
        return hit || fresh;
      });
    }));
  }
});
