/* FitSense AI — Virtual Try-On (FASHN VTON v1.5), browser side.
 *
 * Ported from the FitSense_AI shop (src/lib/tryon/client.ts, photo.ts, session.ts, TryOnStage, TryOnViewer,
 * FittingRoom, TryOnSettings) to plain JavaScript for this Flask app.
 *
 * How it works (see tryon_worker/README.md):
 *   - The shopper's own try-on worker (tryon_worker/tryon_worker.ipynb on a free Colab / Kaggle T4 GPU) runs
 *     FASHN VTON v1.5 behind a token, reached through an ngrok / Cloudflare https link.
 *   - This page sends the person photo + the product's photo URL + category: POST /tryon answers at once with a
 *     job id, then GET /tryon/<job> every 3 s for the real progress, then the picture (no request lasts long, so the
 *     tunnel's ~100 s limit never cuts a slow picture off).
 *   - The person photo stays IN MEMORY only (this tab): never localStorage, cookies or this app's server; it goes only
 *     to the worker link set in Try-on settings, and the worker drops it after the picture.
 *   - One result per (photo, product) per session (cache); after a scan the first 3 recommendations are prepared
 *     quietly in the background (if the worker answers), so they are ready when clicked.
 *
 * Public API: window.FitsenseTryOn = { setPhoto, setSize, select, tryOn, prefetch, decorateCard, openSettings,
 *   openFittingRoom, mount }.
 */
(function () {
  "use strict";

  // ------------------------------------------------------------------ settings
  var KEY = "fitsense.tryon.v1";
  var STEP_OPTIONS = [
    [10, "Fast (10 steps)"],
    [12, "Standard (12 steps, recommended)"],
    [20, "Fine (20 steps)"],
    [30, "Finer (30 steps)"],
    [50, "Best (50 steps, slow)"],
  ];
  var DEFAULT_STEPS = 12;
  var DEFAULT_TIMEOUT_S = 420; // no picture after 7 minutes -> "timed out"
  var MAX_BACKGROUND = 3; // background try-ons after a scan, never more in flight
  var POLL_MS = 3000; // ngrok free plan counts requests: ~10-15 polls per picture
  var LOST_AFTER = 4; // this many polls in a row without an answer -> the worker is gone
  var MAX_SIDE = 1920; // the worker crops around the person, so keep detail
  var WORKER_HEADERS = { "ngrok-skip-browser-warning": "1" };
  // public website (Hugging Face Space): this app's server forwards to the cloud GPU worker and adds the token itself
  var PROXY_URL = "/api/tryon/proxy";
  var proxyMode = false;
  function isProxy(u) { return String(u || "").indexOf(PROXY_URL) === 0; }
  var DEFAULTS = { url: "", token: "", demo: false, steps: DEFAULT_STEPS, timeoutS: DEFAULT_TIMEOUT_S, prefetch: true, removeClothes: true };

  function loadSettings() {
    try {
      var j = JSON.parse(localStorage.getItem(KEY) || "null");
      if (!j) return Object.assign({}, DEFAULTS);
      return {
        url: typeof j.url === "string" ? j.url : "",
        token: typeof j.token === "string" ? j.token : "",
        demo: j.demo === true,
        steps: STEP_OPTIONS.some(function (o) { return o[0] === j.steps; }) ? j.steps : DEFAULT_STEPS,
        timeoutS: typeof j.timeoutS === "number" && j.timeoutS >= 5 ? j.timeoutS : DEFAULT_TIMEOUT_S,
        prefetch: j.prefetch !== false,
        removeClothes: typeof j.removeClothes === "boolean" ? j.removeClothes : true,
        fromEnv: j.fromEnv === true,
      };
    } catch (e) {
      return Object.assign({}, DEFAULTS);
    }
  }
  var settings = loadSettings();
  function saveSettings(s) {
    s.url = normaliseUrl(s.url);
    if (s.fromEnv === undefined) s.fromEnv = settings && s.url === settings.url && s.token === settings.token ? settings.fromEnv === true : false;
    settings = s;
    try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) { /* storage blocked: this page only */ }
    changed();
    if (typeof refreshOnline === "function" && booted) refreshOnline();
  }
  function normaliseUrl(u) { return String(u || "").trim().replace(/\/+$/, ""); }

  /** A worker link: https on ngrok's / Cloudflare quick tunnel hosts (no port, path, query or login), or this
   * computer. Anything else is refused: a crafted link must not send the shopper's photos to someone else's server. */
  var TUNNEL_HOST = /^[a-z0-9]+(?:-[a-z0-9]+)*\.(?:ngrok-free\.app|ngrok-free\.dev|ngrok\.app|ngrok\.dev|trycloudflare\.com)$/;
  function workerLink(raw) {
    if (!raw) return null;
    var u;
    try { u = new URL(String(raw).trim()); } catch (e) { return null; }
    if (u.username || u.password || u.search || u.hash || (u.pathname && u.pathname !== "/")) return null;
    var tunnel = u.protocol === "https:" && !u.port && TUNNEL_HOST.test(u.hostname);
    var local = (u.protocol === "http:" || u.protocol === "https:") && (u.hostname === "localhost" || u.hostname === "127.0.0.1");
    return tunnel || local ? u.protocol + "//" + u.host : null;
  }

  // ------------------------------------------------------------------ categories
  // shop category -> what FASHN VTON v1.5 dresses
  var CAT_MAP = {
    "shirts": "tops", "shirt": "tops", "t-shirts": "tops", "tshirts": "tops", "t-shirt": "tops", "polos": "tops", "polo": "tops",
    "sweatshirts": "tops", "hoodies": "tops", "jackets": "tops", "sweaters": "tops", "blazers": "tops", "tops": "tops",
    "topwear": "tops", "kurtas": "tops", "kurta": "tops", "coats": "tops", "waistcoats": "tops", "tshirt": "tops",
    "jeans": "bottoms", "trousers": "bottoms", "shorts": "bottoms", "track pants": "bottoms", "track-pants": "bottoms",
    "joggers": "bottoms", "leggings": "bottoms", "skirts": "bottoms", "bottomwear": "bottoms", "chinos": "bottoms", "pants": "bottoms",
    "dresses": "one-pieces", "jumpsuits": "one-pieces", "co-ords": "one-pieces", "fullbody": "one-pieces",
  };
  function tryonCategory(cat, title) {
    var c = String(cat || "").trim().toLowerCase();
    if (CAT_MAP[c]) return CAT_MAP[c];
    var t = (c + " " + String(title || "")).toLowerCase();
    if (/\b(dress|jumpsuit|co-ord|playsuit)\b/.test(t)) return "one-pieces";
    if (/\b(jeans|trouser|chino|shorts|jogger|track ?pant|pants|skirt|legging)s?\b/.test(t)) return "bottoms";
    return "tops";
  }

  // ------------------------------------------------------------------ products
  /** One shape for the catalog cards, the home page's curated products and the ?image= preload. */
  function normProduct(p) {
    if (!p) return null;
    var image = p.primary_image_url || p.image || p.image_url || "";
    // the catalog fills a stock photo when a product has none: that is not this product, so it is not tried on
    if (/^https?:\/\/images\.unsplash\.com\//i.test(image)) image = "";
    var title = p.title || p.name || "Selected garment";
    var key = String(image || ("id:" + (p.product_id || title)));
    var shown = p.primary_image_url || p.image || p.image_url || "";
    return {
      key: key,
      id: p.product_id || null,
      brand: p.brand || "",
      title: title,
      price: String(p.price_current || p.price || "").replace(/^\s*₹\s*/, ""),
      image: image,
      shown: shown,
      category: p.category || "",
      tcat: tryonCategory(p.category, title),
      buy: p.product_url || p.url || p.buy || null,
    };
  }

  // ------------------------------------------------------------------ photo (memory only)
  var photo = null; // { id, dataUrl, source: "scan" | "chosen", width, height }
  function newId() { return Math.random().toString(36).slice(2, 10); }
  function loadImg(src) {
    return new Promise(function (res, rej) {
      var img = new Image();
      img.onload = function () { res(img); };
      img.onerror = function () { rej(new Error("The photo could not be read.")); };
      img.src = src;
    });
  }
  function shrink(img) {
    var k = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    var c = document.createElement("canvas");
    c.width = Math.round(img.naturalWidth * k);
    c.height = Math.round(img.naturalHeight * k);
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    return { dataUrl: c.toDataURL("image/jpeg", 0.9), width: c.width, height: c.height };
  }
  function setPhoto(dataUrl, source) {
    if (!dataUrl) return Promise.resolve();
    return loadImg(dataUrl).then(function (img) {
      var s = shrink(img);
      var old = photo && photo.id;
      photo = { id: (source || "chosen") + "-" + newId(), dataUrl: s.dataUrl, source: source || "chosen", width: s.width, height: s.height };
      dropTryonsExcept(photo.id, old);
      if (current && stage.kind !== "running") stage = { kind: "idle" };
      changed();
      if (proxyMode) fetch(PROXY_URL + "/health?wake=1", { cache: "no-store" }).catch(function () {}); // start the cloud GPU now
    }).catch(function () { /* not an image: ignore */ });
  }
  function setChosenFile(file) {
    if (!file) return;
    var url = URL.createObjectURL(file);
    setPhoto(url, "chosen").then(function () { URL.revokeObjectURL(url); });
  }
  function forgetPhoto() {
    photo = null;
    dropTryonsExcept(null);
    if (stage.kind !== "running") stage = { kind: "idle" };
    changed();
  }

  // ------------------------------------------------------------------ errors
  var MSG = {
    setup: "Try-on needs your try-on worker: set its link and token in Try-on settings.",
    offline: "The try-on worker is offline: the Colab / Kaggle notebook is not running, or it restarted with a new link. Start it (Runtime → Run all) and use its link: one click on the notebook's \"Use this link in the shop\" (step 5b), or paste it in Try-on settings.",
    lost: "The try-on worker stopped answering while it was making your picture: Colab may have disconnected. Look at the notebook tab; if it stopped, run it again and use its new link.",
    restarted: "The try-on worker restarted while making your picture, so the picture is lost. Press Try again.",
    timeout: "Timed out: no picture after several minutes. The free GPU may be overloaded; try again, or choose Fast quality in Try-on settings.",
    oom: "The worker's GPU ran out of memory on this picture. Try again (the worker frees its memory after a failure); if it keeps happening, restart the notebook.",
    token: "The try-on worker refused the token: copy the token from the notebook (your FITSENSE_TOKEN secret, or the one printed in step 5) into Try-on settings.",
    garment: "The worker could not download this product's photo. Try again in a moment.",
    busy: "The try-on worker is busy with other pictures. Try again in a minute.",
  };
  function TryonError(kind, message) { this.kind = kind; this.message = message; }
  TryonError.prototype = Object.create(Error.prototype);

  /** The browser's fetch failed (ngrok's error page has no CORS headers): ask this app's server what the link answers. */
  function whyUnreachable(url) {
    if (isProxy(url)) return Promise.resolve(null);
    return fetch("/api/tryon/diagnose?url=" + encodeURIComponent(url), { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (j) { return typeof j.message === "string" && j.kind !== "offline" ? j.message : null; })
      .catch(function () { return null; });
  }
  function bodyOf(r) {
    return r.text().catch(function () { return ""; }).then(function (text) {
      try { var j = JSON.parse(text); if (j && typeof j === "object") return j; } catch (e) { /* not JSON */ }
      if (/ERR_NGROK_\d+/.test(text)) throw new TryonError("tunnel", "ngrok answered instead of the worker (" + text.match(/ERR_NGROK_\d+/)[0] + "). In Colab: Runtime → Run all again.");
      throw new TryonError("offline", MSG.offline);
    });
  }
  function timeoutSignal(ms) {
    if (window.AbortSignal && AbortSignal.timeout) return AbortSignal.timeout(ms);
    var c = new AbortController(); setTimeout(function () { c.abort(); }, ms); return c.signal;
  }

  /** Is the worker reachable with this token? (Settings "Test connection"; before background try-ons.) */
  function checkWorker(s) {
    var url = normaliseUrl(s.url);
    if (!url) return Promise.resolve({ ok: false, message: "Paste the worker link first." });
    var auth = Object.assign({ Authorization: "Bearer " + s.token }, WORKER_HEADERS);
    return fetch(url + "/health", { headers: auth, cache: "no-store", signal: timeoutSignal(15000) })
      .then(function (r) {
        return bodyOf(r).then(function (j) {
          if (r.status === 401) return { ok: false, message: MSG.token };
          return r.ok && j.ok
            ? { ok: true, model: String(j.model), device: String(j.device), dtype: String(j.dtype), gpu: j.gpu || null, secPerStep: typeof j.sec_per_step === "number" ? j.sec_per_step : null }
            : { ok: false, message: typeof j.error === "string" ? j.error : "The worker answered " + r.status + "." };
        }).catch(function (e) { return { ok: false, message: e.message || MSG.offline }; });
      }, function () {
        return whyUnreachable(url).then(function (why) { return { ok: false, message: why || MSG.offline }; });
      });
  }

  // ------------------------------------------------------------------ jobs + session cache
  var jobs = new Map(); // "photo|product" -> { promise, progress, listeners:Set, since, background }
  var done = new Map(); // "photo|product" -> result { image, seconds, demo, crop, before }
  var metas = new Map(); // product key -> normalized product (+ size)
  function jkey(photoId, productKey) { return photoId + "|" + productKey; }

  function dropTryonsExcept(keep) {
    Array.from(done.keys()).forEach(function (k) { var ph = k.split("|")[0]; if (ph !== keep && ph !== "demo") done.delete(k); });
    Array.from(jobs.keys()).forEach(function (k) { var ph = k.split("|")[0]; if (ph !== keep && ph !== "demo") jobs.delete(k); });
  }
  function cachedTryon(productKey) {
    var ph = settings.demo ? "demo" : photo && photo.id;
    return ph ? done.get(jkey(ph, productKey)) || null : null;
  }
  function sessionItems() {
    var ph = settings.demo ? "demo" : photo && photo.id;
    if (!ph) return [];
    var out = [];
    done.forEach(function (r, k) {
      var i = k.indexOf("|");
      if (k.slice(0, i) === ph) out.push({ meta: metas.get(k.slice(i + 1)) || { key: k.slice(i + 1), title: "Product" }, result: r });
    });
    return out;
  }
  function backgroundInFlight() {
    var n = 0;
    jobs.forEach(function (e, k) { if (e.background && !done.has(k)) n += 1; });
    return n;
  }

  function requestTryon(product, onProgress, background) {
    var k = jkey(photo.id, product.key);
    var hit = jobs.get(k);
    if (hit) {
      if (onProgress) { hit.listeners.add(onProgress); if (hit.progress) onProgress(hit.progress); }
      return hit.promise;
    }
    var entry = { promise: null, progress: null, listeners: new Set(onProgress ? [onProgress] : []), since: Date.now(), background: !!background };
    var report = function (p) { entry.progress = p; entry.listeners.forEach(function (fn) { fn(p); }); };
    var s = Object.assign({}, settings);
    entry.promise = run(s, photo.dataUrl, product, report).then(function (r) { done.set(k, r); changed(); return r; });
    entry.promise.catch(function () { jobs.delete(k); });
    jobs.set(k, entry);
    changed();
    return entry.promise;
  }

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  /** The product photo for the worker: an https URL it downloads itself, or the picture as a data URL (uploads / local files). */
  function garmentField(image) {
    if (/^https?:\/\//i.test(image) && !/^https?:\/\/(localhost|127\.0\.0\.1)[:/]/i.test(image)) return Promise.resolve({ garment_url: image });
    if (/^data:image\//.test(image)) return Promise.resolve({ garment: image });
    return fetch(image).then(function (r) { return r.blob(); }).then(function (b) {
      return new Promise(function (res) { var fr = new FileReader(); fr.onload = function () { res({ garment: fr.result }); }; fr.readAsDataURL(b); });
    });
  }

  async function run(s, person, product, report) {
    var url = normaliseUrl(s.url);
    if (!url || !s.token) throw new TryonError("setup", MSG.setup);
    var auth = Object.assign({ Authorization: "Bearer " + s.token }, WORKER_HEADERS);
    var t0 = Date.now();
    var base = { state: "sending", stage: "sending your photo", step: 0, steps: s.steps, position: 0, elapsed: 0, eta: null, answering: true };
    report(base);
    var garment;
    try { garment = await garmentField(product.image); } catch (e) { throw new TryonError("garment", "This product's photo could not be read."); }
    var r;
    try {
      r = await fetch(url + "/tryon", {
        method: "POST", headers: Object.assign({ "Content-Type": "application/json" }, auth),
        body: JSON.stringify(Object.assign({
          person: person, category: product.tcat, garment_photo_type: "model", steps: s.steps, frame: "crop",
          segmentation_free: !s.removeClothes,
        }, garment)),
        signal: timeoutSignal(isProxy(url) ? 600000 : 30000), // the cloud GPU may need 1-2 minutes to start
      });
    } catch (e) {
      var why = await whyUnreachable(url);
      throw why ? new TryonError("tunnel", why) : new TryonError("offline", MSG.offline);
    }
    if (r.status === 401) throw new TryonError("token", MSG.token);
    var j = await bodyOf(r);
    if (r.status === 400) throw new TryonError("bad", "The worker did not accept the request: " + (j.error || "bad input") + ".");
    if (r.status === 429) throw new TryonError("busy", j.error || MSG.busy);
    if (r.status === 503 && isProxy(url)) throw new TryonError("offline", j.error || MSG.offline);
    if (r.status === 503) throw new TryonError("busy", MSG.busy);
    if (r.status !== 202 || typeof j.job !== "string") throw new TryonError("offline", MSG.offline);
    var job = j.job, boot = j.boot;
    var last = Object.assign({}, base, { state: "queued", stage: "waiting for the GPU", position: typeof j.position === "number" ? j.position : 0 });
    report(last);
    var misses = 0;
    for (;;) {
      await sleep(POLL_MS);
      var elapsed = Math.round((Date.now() - t0) / 1000);
      if (elapsed > s.timeoutS) throw new TryonError("timeout", MSG.timeout);
      var status = 599, b = {};
      try {
        var p = await fetch(url + "/tryon/" + job, { headers: auth, cache: "no-store", signal: timeoutSignal(15000) });
        status = p.status;
        b = await p.json();
      } catch (e) { status = 599; b = {}; }
      if (status === 200 && typeof b.state === "string") {
        misses = 0;
        if (b.state === "done" && typeof b.image === "string") {
          var c = b.crop;
          var crop = c && Array.isArray(c.size) ? { box: Array.isArray(c.box) && c.box.length === 4 ? c.box : null, size: c.size } : null;
          return { image: b.image, seconds: typeof b.seconds === "number" ? b.seconds : null, demo: false, crop: crop };
        }
        if (b.state === "error") {
          if (b.kind === "oom") throw new TryonError("oom", MSG.oom);
          if (b.kind === "garment") throw new TryonError("garment", MSG.garment);
          if (b.kind === "abandoned") throw new TryonError("timeout", MSG.timeout);
          throw new TryonError("model", "The try-on model failed on this picture (" + String(b.error || "unknown error") + "). Try again, or try another photo.");
        }
        last = {
          state: b.state === "queued" ? "queued" : "running", stage: String(b.stage || ""), step: Number(b.step || 0), steps: Number(b.steps || s.steps),
          position: Number(b.position || 0), elapsed: elapsed, eta: typeof b.eta === "number" ? b.eta : null, answering: true,
        };
        report(last);
        continue;
      }
      if (status === 404 && typeof b.boot === "string") {
        throw new TryonError(b.boot !== boot ? "restarted" : "model", b.boot !== boot ? MSG.restarted : "The worker lost this picture. Press Try again.");
      }
      if (status === 401) throw new TryonError("token", MSG.token);
      misses += 1;
      report(Object.assign({}, last, { elapsed: elapsed, answering: false }));
      if (misses >= LOST_AFTER) {
        var why2 = await whyUnreachable(url);
        throw why2 ? new TryonError("tunnel", why2) : new TryonError("lost", MSG.lost);
      }
    }
  }

  // demo mode: pictures made earlier (tryon_worker/tryon_demo.py) -> static/tryon_demo/manifest.json
  var manifest = null;
  function demoManifest() {
    manifest = manifest || fetch("/static/tryon_demo/manifest.json", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : null; }).catch(function () { return null; });
    return manifest;
  }
  function demoTryon(product) {
    return demoManifest().then(function (m) {
      var it = m && m.items && (m.items[product.key] || (product.id && m.items[product.id]));
      return it ? { image: "/static/tryon_demo/" + it.image, seconds: it.seconds, demo: true, crop: null, before: it.before ? "/static/tryon_demo/" + it.before : null } : null;
    });
  }

  // ------------------------------------------------------------------ background prepare after a scan
  var prefetched = new Set();
  function prefetch(products) {
    var s = settings;
    if (s.demo || !s.prefetch || !normaliseUrl(s.url) || !s.token || !photo || prefetched.has(photo.id)) return;
    var ph = photo.id;
    prefetched.add(ph);
    var list = (products || []).map(normProduct).filter(Boolean);
    list.forEach(remember);
    checkWorker(s).then(function (h) {
      if (!h.ok || !photo || photo.id !== ph) return;
      var started = 0;
      list.forEach(function (p) {
        if (started >= MAX_BACKGROUND || backgroundInFlight() >= MAX_BACKGROUND) return;
        if (!p.image || jobs.has(jkey(ph, p.key)) || done.has(jkey(ph, p.key))) return;
        requestTryon(p, null, true).catch(function () { /* shown if the shopper opens it */ });
        started += 1;
      });
    });
  }

  // ------------------------------------------------------------------ UI state
  var current = null; // the selected product (normalized)
  var SIZE_KEY = "fitsense.tryon.size"; // the last recommended size, so the product page knows it too
  var SIZES = ["XS", "S", "M", "L", "XL", "XXL", "XXXL"];
  var size = (function () { try { return localStorage.getItem(SIZE_KEY) || null; } catch (e) { return null; } })();
  var mode = "studio"; // "studio" (body scan page) | "product" (/fit: one product, its own page)
  var view = "model"; // gallery: "model" | "you"
  var stage = { kind: "idle" }; // idle | running {since, progress} | done {result} | error {message, reason, settings}
  var tick = null;
  var root = null;
  var listening = null; // { key, fn } joined job listener

  function remember(p) {
    if (!p) return;
    var old = metas.get(p.key) || {};
    metas.set(p.key, Object.assign({}, old, p, { size: p.size || old.size || size }));
  }

  function progressText(p, secs) {
    if (!p) return "Starting… " + secs + " s";
    if (!p.answering) return "No answer from the worker for a moment, still trying… " + secs + " s";
    if (p.state === "sending") return "Sending your photo… " + secs + " s";
    if (p.state === "queued") return p.position > 0 ? "Waiting for the GPU: " + p.position + " picture" + (p.position > 1 ? "s" : "") + " ahead of yours · " + secs + " s" : "Waiting for the GPU… " + secs + " s";
    var redo = p.stage.indexOf("float32") >= 0;
    if (p.stage.indexOf("dressing") === 0 && p.steps) {
      return "Dressing you" + (redo ? " (once more, more carefully)" : "") + ": step " + Math.min(p.step + 1, p.steps) + " of " + p.steps + " · " + secs + " s" + (p.eta != null ? " · about " + p.eta + " s left" : "");
    }
    if (redo) return "The fast try came out wrong: making it again, more carefully… " + secs + " s";
    return "Preparing (" + p.stage.replace(/^preparing \(|\)$/g, "") + ")… " + secs + " s";
  }

  /** The "before" for the viewer: the same view of the shopper's photo as the try-on (the worker's crop box). */
  function beforeOf(r) {
    if (r.before) return Promise.resolve(r.before);
    if (!photo || r.demo) return Promise.resolve(null);
    var box = r.crop && r.crop.box;
    if (!box) return Promise.resolve(photo.dataUrl);
    return loadImg(photo.dataUrl).then(function (img) {
      var k = r.crop.size && r.crop.size[0] ? img.naturalWidth / r.crop.size[0] : 1;
      var x0 = box[0] * k, y0 = box[1] * k, x1 = box[2] * k, y1 = box[3] * k;
      var c = document.createElement("canvas");
      c.width = Math.round(x1 - x0); c.height = Math.round(y1 - y0);
      c.getContext("2d").drawImage(img, x0, y0, x1 - x0, y1 - y0, 0, 0, c.width, c.height);
      return c.toDataURL("image/jpeg", 0.92);
    }).catch(function () { return null; });
  }

  function errorState(e) {
    var reason = e instanceof TryonError ? e.kind : "model";
    return { kind: "error", message: (e && e.message) || "Try-on failed.", reason: reason, settings: ["offline", "tunnel", "setup", "token", "lost", "timeout"].indexOf(reason) >= 0 };
  }

  /** Show the selected product's state: a finished picture, a job on its way (joined), or idle. */
  function syncStage() {
    if (listening) { var e0 = jobs.get(listening.k); if (e0) e0.listeners.delete(listening.fn); listening = null; }
    if (!current) { stage = { kind: "idle" }; return; }
    var hit = cachedTryon(current.key);
    if (hit) { stage = { kind: "done", result: hit }; return; }
    if (photo && !settings.demo) {
      var k = jkey(photo.id, current.key);
      var e = jobs.get(k);
      if (e && !done.has(k)) {
        var key = current.key;
        var fn = function (p) { if (current && current.key === key && stage.kind === "running") { stage.progress = p; paintProgress(); } };
        e.listeners.add(fn);
        listening = { k: k, fn: fn };
        stage = { kind: "running", since: e.since, progress: e.progress };
        e.promise.then(function (r) { if (current && current.key === key) { stage = { kind: "done", result: r }; view = "you"; render(); } })
          .catch(function (err) { if (current && current.key === key) { stage = errorState(err); render(); } });
        return;
      }
    }
    if (stage.kind !== "error") stage = { kind: "idle" };
  }

  function select(p, opts) {
    var n = normProduct(p);
    if (!n) return;
    if (opts && opts.size) size = opts.size;
    remember(n);
    var same = current && current.key === n.key;
    current = metas.get(n.key);
    if (!same) { stage = { kind: "idle" }; view = "model"; }
    syncStage();
    if (stage.kind === "done" || stage.kind === "running") view = "you";
    render();
    if (opts && opts.scroll) scrollToStage();
  }

  /** "Try On" on a card: select it, go to the stage, and start when everything is ready. */
  function tryOn(p, opts) {
    select(p, Object.assign({}, opts || {}, { scroll: true }));
    view = "you";
    if (stage.kind === "idle" || stage.kind === "error") start();
    else render();
  }

  function start() {
    if (!current) return;
    var p = current;
    view = "you";
    if (!p.image) { stage = { kind: "error", message: "This product has no real product photo in the catalog yet, so it cannot be tried on. Pick another one.", reason: "bad", settings: false }; render(); return; }
    if (settings.demo) {
      stage = { kind: "running", since: Date.now(), progress: null };
      render();
      demoTryon(p).then(function (r) {
        if (r) { done.set(jkey("demo", p.key), r); }
        if (!current || current.key !== p.key) return;
        stage = r ? { kind: "done", result: r } : { kind: "error", message: "This product is not in the demo set. Turn demo mode off in Try-on settings to use your worker.", reason: "demo", settings: true };
        changed();
      });
      return;
    }
    if (!normaliseUrl(settings.url) || !settings.token) { stage = { kind: "idle" }; render(); openSettings(); return; }
    if (!photo) { stage = { kind: "idle" }; render(); var f = root && root.querySelector(".fs-file input"); if (f) f.click(); return; }
    stage = { kind: "running", since: Date.now(), progress: null };
    render();
    var key = p.key;
    requestTryon(p, function (prog) { if (current && current.key === key && stage.kind === "running") { stage.progress = prog; paintProgress(); } })
      .then(function (r) { if (current && current.key === key) { stage = { kind: "done", result: r }; view = "you"; render(); } })
      .catch(function (e) { if (current && current.key === key) { stage = errorState(e); render(); } });
  }

  function scrollToStage() {
    var el = document.getElementById("tryon-section") || root;
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ------------------------------------------------------------------ rendering helpers
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; });
  }
  function h(html) { var t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; }
  function workerReady() { return settings.demo || (normaliseUrl(settings.url) && settings.token); }

  var changeScheduled = false;
  function changed() {
    if (changeScheduled) return;
    changeScheduled = true;
    requestAnimationFrame(function () {
      changeScheduled = false;
      if (current) syncStageSoft();
      render();
      refreshCards();
      renderRoomButton();
      if (roomOpen) renderRoom();
    });
  }
  function syncStageSoft() {
    // a background job for the shown product may have finished, or a new one started
    if (stage.kind === "idle" || stage.kind === "done") syncStage();
  }

  function render() {
    if (!root) return;
    if (tick && stage.kind !== "running") { clearInterval(tick); tick = null; }
    var p = current;
    var sz = (p && p.size) || size;
    var html = '<div class="fs-tryon">';
    html += '<div class="fs-head"><div><h2>✨ Virtual Try-On <span class="fs-pill">FASHN VTON v1.5</span></h2>' +
      '<p>See the exact product on <b>your own photo</b>, really worn: folds, logo and your body shape. About 30 s per picture' + (proxyMode ? "." : " on your free cloud GPU.") + '</p></div>' +
      '<div class="fs-head-actions"><span class="fs-status ' + (settings.demo ? "demo" : !workerReady() || online === false ? "off" : "on") + '"' +
      (online === false ? ' title="' + esc(onlineWhy || "") + '"' : "") + '>' +
      (settings.demo ? "Demo mode" : proxyMode ? (online === false ? "Try-on unavailable" : "✨ AI try-on ready") : !workerReady() ? "Worker not set" : online === true ? "Worker online" : online === false ? "Worker offline: start the notebook" : "Checking worker…") + '</span>' +
      (proxyMode ? "" : '<button type="button" class="fs-btn fs-ghost" data-act="settings">⚙ Try-on settings</button>') + '</div></div>';

    if (!p) {
      html += '<div class="fs-empty"><div class="fs-empty-art">👕</div><b>Pick a product to see it on you</b>' +
        '<p>Scan yourself above (or choose a photo), then press <b>✨ Try on</b> on any recommendation.</p>' + photoControls() + '</div></div>';
      root.innerHTML = html;
      return;
    }

    html += '<div class="fs-grid">';
    // gallery
    html += '<div class="fs-gallery"><div class="fs-toggle" role="tablist">' +
      '<button type="button" role="tab" data-act="view-model" class="' + (view === "model" ? "on" : "") + '">On model</button>' +
      '<button type="button" role="tab" data-act="view-you" class="' + (view === "you" ? "on" : "") + '">✨ On you</button></div>';
    html += '<div class="fs-stage">';
    if (view === "model") {
      html += p.shown ? '<img class="fs-main" src="' + esc(p.shown) + '" alt="' + esc(p.title) + ' (product photo)">' : '<div class="fs-centre">No product photo.</div>';
    } else if (stage.kind === "done") {
      html += '<button type="button" class="fs-open" data-act="viewer" aria-label="Open full screen, before / after">' +
        '<img class="fs-main" src="' + esc(stage.result.image) + '" alt="You wearing this product (virtual try-on)"></button>' +
        '<span class="fs-tag">' + (stage.result.demo ? "Demo · made earlier" : "✨ On you") + (sz ? " · size " + esc(sz) : "") + '</span>' +
        '<span class="fs-zoom">Tap for full screen · before / after</span>';
    } else if (stage.kind === "running") {
      html += '<div class="fs-centre"><b class="fs-big">How it looks' + (sz ? " · size " + esc(sz) : "") + '</b>' +
        '<span class="fs-progress-text"></span><div class="fs-track"><div class="fs-fill"></div></div>' +
        '<p class="fs-small">' + (settings.demo ? "" : "A realistic picture takes about 30 s on the free GPU. You can keep browsing: it will be in your Fitting room.") + '</p></div>';
    } else {
      html += '<div class="fs-centre"><b class="fs-big">How it looks' + (sz ? " · size " + esc(sz) : "") + '</b>';
      if (!workerReady()) {
        html += '<p class="fs-small">Try-on runs on your own try-on worker (free Colab GPU).</p><button type="button" class="fs-btn fs-primary fs-cta" data-act="settings">Set up try-on</button>';
      } else if (!settings.demo && !photo) {
        html += '<p class="fs-small">' + (mode === "product" ? "Add a full-body photo of yourself, standing straight and facing the camera." :
          "Scan yourself first (your photo stays in this tab only), or choose a full-body front photo.") + '</p>' +
          '<div class="fs-row fs-gap fs-center"><label class="fs-btn fs-primary fs-cta fs-file">🖼 Choose a photo<input type="file" accept="image/*"></label>' +
          (hasCamera() ? '<button type="button" class="fs-btn fs-ghost fs-cta" data-act="camera">📸 Take a photo</button>' : "") + '</div>';
      } else {
        html += '<button type="button" class="fs-btn fs-primary fs-cta" data-act="start">✨ ' + (stage.kind === "error" ? "Try again" : "See it on you") + '</button>';
      }
      if (stage.kind === "error") {
        html += '<p class="fs-error" role="alert">' + esc(stage.message) + (stage.settings ? ' <a href="#" data-act="settings">Try-on settings</a>' : "") + '</p>';
      }
      html += '</div>';
    }
    html += '</div>';
    // thumbnails
    html += '<div class="fs-thumbs">' +
      (p.shown ? '<button type="button" data-act="view-model" class="' + (view === "model" ? "on" : "") + '"><img src="' + esc(p.shown) + '" alt=""><span>Model</span></button>' : "") +
      '<button type="button" data-act="view-you" class="' + (view === "you" ? "on" : "") + '">' +
      (stage.kind === "done" ? '<img src="' + esc(stage.result.image) + '" alt="">' : photo ? '<img src="' + esc(photo.dataUrl) + '" alt="">' : '<i>✨</i>') + '<span>You</span></button></div>';
    html += '</div>';

    // info panel
    html += '<div class="fs-info">';
    html += '<div class="fs-brand">' + esc(p.brand) + '</div><div class="fs-title">' + esc(p.title) + '</div>';
    if (p.price) html += '<div class="fs-price">₹' + esc(p.price) + '</div>';
    html += '<div class="fs-sizebox"><div><span class="fs-label">' + (mode === "product" ? "Your size" : "Your recommended size") + '</span>' +
      (mode === "product" ? '<span class="fs-sizes">' + SIZES.map(function (x) { return '<button type="button" data-act="size" data-size="' + x + '" class="' + (x === sz ? "on" : "") + '">' + x + '</button>'; }).join("") + '</span>'
        : '<span class="fs-size">' + esc(sz || "—") + '</span>') + '</div>' +
      '<button type="button" class="fs-btn fs-primary" data-act="see"' + (stage.kind === "running" ? " disabled" : "") + '>✨ ' +
      (stage.kind === "done" ? "Showing" : stage.kind === "running" ? "Making" : "See") + (sz ? " size " + esc(sz) : " it") + ' on you</button></div>';
    html += '<p class="fs-note"><b>How it looks</b> is the picture; <b>how it fits</b> is ' + (mode === "product" ?
      'your size: not sure? <a href="/tryon#scan-section">Get your exact size with a body scan</a>.' : "your size report above.") +
      (stage.kind === "done" && stage.result.seconds != null ? " Made in " + esc(stage.result.seconds) + " s." : "") + '</p>';
    html += photoControls();
    html += '<div class="fs-actions">' + (p.buy ? '<a class="fs-btn fs-buy" href="' + esc(p.buy) + '" target="_blank" rel="noopener noreferrer">Buy on Myntra ↗</a>' : "") +
      (stage.kind === "done" ? '<a class="fs-btn fs-ghost" href="' + esc(stage.result.image) + '" download="fitsense-tryon.jpg">⬇ Download</a>' : "") +
      '<button type="button" class="fs-btn fs-ghost" data-act="room">👗 Fitting room (' + sessionItems().length + ')</button></div>';
    html += '</div></div></div>';
    root.innerHTML = html;

    if (stage.kind === "running") {
      paintProgress();
      if (!tick) tick = setInterval(paintProgress, 500);
    }
  }

  function photoControls() {
    if (settings.demo) return '<p class="fs-small">Demo mode: showing pictures made earlier (no worker needed).</p>';
    var out = '<div class="fs-photo">';
    if (photo) out += '<img src="' + esc(photo.dataUrl) + '" alt="Your photo"><div><b>Your photo</b><span>' + (photo.source === "scan" ? "your scan's photo" : photo.source === "camera" ? "taken with your camera" : "the one you chose") + '</span>';
    else out += '<div><b>No photo yet</b><span>' + (mode === "product" ? "Choose or take a full-body front photo." : "Scan yourself, or choose a full-body front photo.") + '</span>';
    out += '<div class="fs-row"><label class="fs-link fs-file">' + (photo ? "Use another photo" : "Choose a photo") + '<input type="file" accept="image/*"></label>' +
      (hasCamera() ? '<button type="button" class="fs-link" data-act="camera">Take a photo</button>' : "") +
      (photo ? '<button type="button" class="fs-link" data-act="forget">Forget photo</button>' : "") + '</div></div></div>' +
      (proxyMode ? '<p class="fs-privacy">🔒 Your photo is used only to make your try-on picture: it is sent securely to the FitSense try-on GPU and is not saved.</p>'
        : '<p class="fs-privacy">🔒 Your photo stays in this tab (never saved, never sent to this app\'s server). It goes only to your own try-on worker, which deletes it after the picture.</p>');
    return out;
  }

  function paintProgress() {
    if (!root || stage.kind !== "running") return;
    var secs = Math.max(0, Math.round((Date.now() - stage.since) / 1000));
    var t = root.querySelector(".fs-progress-text");
    if (t) t.textContent = settings.demo ? "Loading the demo picture…" : progressText(stage.progress, secs);
    var f = root.querySelector(".fs-fill");
    var p = stage.progress;
    if (f) {
      if (p && p.stage && p.stage.indexOf("dressing") === 0 && p.steps) { f.classList.add("steps"); f.style.width = Math.round((p.step / p.steps) * 100) + "%"; }
      else { f.classList.remove("steps"); f.style.width = ""; }
    }
  }

  // ------------------------------------------------------------------ events (one delegated listener)
  function onClick(e) {
    var a = e.target.closest("[data-act]");
    if (!a || !root || !root.contains(a)) return;
    var act = a.getAttribute("data-act");
    if (a.tagName === "A") e.preventDefault();
    if (act === "settings") openSettings();
    else if (act === "start" || act === "see") start();
    else if (act === "view-model") { view = "model"; render(); }
    else if (act === "view-you") { view = "you"; render(); }
    else if (act === "viewer" && stage.kind === "done") { var r = stage.result; beforeOf(r).then(function (b) { openViewer(r.image, b); }); }
    else if (act === "forget") forgetPhoto();
    else if (act === "room") openFittingRoom();
    else if (act === "camera") openCamera();
    else if (act === "size") setSize(a.getAttribute("data-size"));
  }
  function onChange(e) {
    var inp = e.target;
    if (inp && inp.type === "file" && inp.closest(".fs-file") && inp.files && inp.files[0]) {
      var f = inp.files[0];
      inp.value = "";
      setChosenFile(f);
    }
  }

  function mount(el) {
    root = typeof el === "string" ? document.querySelector(el) : el;
    if (!root) return;
    mode = root.getAttribute("data-mode") || "studio";
    root.addEventListener("click", onClick);
    root.addEventListener("change", onChange);
    render();
  }

  // ------------------------------------------------------------------ camera: a full-body photo with a timer
  function hasCamera() { return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia); }
  function openCamera() {
    if (!hasCamera()) return;
    var back = document.activeElement, stream = null, timer = null;
    var v = h('<div class="fs-viewer fs-cam" role="dialog" aria-modal="true" aria-label="Take a photo">' +
      '<div class="fs-vbar"><span>Take a full-body photo</span><button type="button" class="fs-btn fs-ghost fs-close">Close</button></div>' +
      '<div class="fs-vstage"><video class="fs-vimg" autoplay playsinline muted></video><span class="fs-count" aria-live="assertive"></span></div>' +
      '<p class="fs-vnote">Step back until your whole body is in the picture, face the camera, arms a little away from your body.</p>' +
      '<div class="fs-row fs-gap fs-center"><button type="button" class="fs-btn fs-primary" data-c="10">📸 Take in 10 s</button>' +
      '<button type="button" class="fs-btn fs-ghost" data-c="0">Take now</button></div></div>');
    document.body.appendChild(v);
    var video = v.querySelector("video"), count = v.querySelector(".fs-count");
    function close() {
      clearInterval(timer);
      if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
      v.remove(); document.removeEventListener("keydown", onKey);
      if (back && back.focus) back.focus();
    }
    function onKey(e) { if (e.key === "Escape") close(); }
    document.addEventListener("keydown", onKey);
    function snap() {
      if (!video.videoWidth) return;
      var c = document.createElement("canvas");
      c.width = video.videoWidth; c.height = video.videoHeight;
      var g = c.getContext("2d");
      g.translate(c.width, 0); g.scale(-1, 1); // as seen in the preview (mirror)
      g.drawImage(video, 0, 0);
      var url = c.toDataURL("image/jpeg", 0.92);
      close();
      setPhoto(url, "camera");
    }
    v.addEventListener("click", function (e) {
      if (e.target === v || e.target.closest(".fs-close")) return close();
      var b = e.target.closest("[data-c]");
      if (!b || !stream) return;
      var n = +b.getAttribute("data-c");
      clearInterval(timer);
      if (!n) return snap();
      count.textContent = n;
      timer = setInterval(function () { n -= 1; if (n <= 0) { clearInterval(timer); count.textContent = ""; snap(); } else count.textContent = n; }, 1000);
    });
    navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 1920 } }, audio: false }).then(function (s) {
      stream = s; video.srcObject = s;
      if (!document.body.contains(v)) close();
    }, function (err) {
      v.querySelector(".fs-vstage").innerHTML = '<p class="fs-error" role="alert">The camera could not start (' + esc(err && err.name || "error") + '). Allow the camera for this site in the browser, or choose a photo instead.</p>';
    });
  }

  // ------------------------------------------------------------------ full-screen viewer (before / after)
  function openViewer(after, before) {
    var back = document.activeElement;
    var overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    var v = h('<div class="fs-viewer" role="dialog" aria-modal="true" aria-label="Virtual try-on, full screen">' +
      '<div class="fs-vbar"><span>' + (before ? "Before / after" : "Virtual try-on") + '</span>' +
      '<a class="fs-btn fs-ghost" href="' + esc(after) + '" download="fitsense-tryon.jpg">Download</a>' +
      '<button type="button" class="fs-btn fs-ghost fs-close">Close</button></div>' +
      '<div class="fs-vstage">' + (before ? '<img class="fs-vimg" src="' + esc(before) + '" alt="Your photo (before)" draggable="false">' : "") +
      '<img class="fs-vimg fs-after" src="' + esc(after) + '" alt="You wearing this product (virtual try-on)" draggable="false">' +
      (before ? '<span class="fs-handle"><span>‹ ›</span></span><span class="fs-vtag l">Before</span><span class="fs-vtag r">Try-on</span>' : "") + '</div>' +
      (before ? '<input type="range" min="0" max="100" value="50" class="fs-range" aria-label="Before and after">' : "") +
      '<p class="fs-vnote">How it looks, not how it fits: the fit is in your size report.</p></div>');
    document.body.appendChild(v);
    var stg = v.querySelector(".fs-vstage"), aft = v.querySelector(".fs-after"), hd = v.querySelector(".fs-handle"), rng = v.querySelector(".fs-range");
    aft.onload = function () { if (aft.naturalHeight) stg.style.setProperty("--ar", aft.naturalWidth / aft.naturalHeight); };
    function setPos(pc) {
      pc = Math.max(0, Math.min(100, pc));
      if (!before) return;
      aft.style.clipPath = "inset(0 0 0 " + pc + "%)";
      hd.style.left = pc + "%";
      rng.value = Math.round(pc);
    }
    setPos(50);
    var drag = false;
    function fromX(x) { var r = stg.getBoundingClientRect(); if (r.width) setPos(((x - r.left) / r.width) * 100); }
    stg.addEventListener("pointerdown", function (e) { if (!before) return; drag = true; stg.setPointerCapture(e.pointerId); fromX(e.clientX); });
    stg.addEventListener("pointermove", function (e) { if (drag) fromX(e.clientX); });
    stg.addEventListener("pointerup", function () { drag = false; });
    stg.addEventListener("pointercancel", function () { drag = false; });
    if (rng) rng.addEventListener("input", function () { setPos(Number(rng.value)); });
    function close() {
      window.removeEventListener("keydown", key);
      document.body.style.overflow = overflow;
      v.remove();
      if (back && back.focus) back.focus();
    }
    function key(e) { if (e.key === "Escape") close(); }
    window.addEventListener("keydown", key);
    v.querySelector(".fs-close").addEventListener("click", close);
    v.addEventListener("click", function (e) { if (e.target === v) close(); });
    v.querySelector(".fs-close").focus();
  }

  // ------------------------------------------------------------------ product cards: "✨ Ready on you" + flip
  function decorateCard(card, p) {
    var n = normProduct(p);
    if (!card || !n) return;
    remember(n);
    card.setAttribute("data-fs-key", n.key);
    var btn = card.querySelector(".btn-try-select");
    if (btn) btn.innerHTML = "✨ Try on";
    paintCard(card);
  }
  function paintCard(card) {
    var k = card.getAttribute("data-fs-key");
    var r = cachedTryon(k);
    var wrap = card.querySelector(".product-img-wrap") || card;
    var badge = wrap.querySelector(".fs-ready");
    var flip = wrap.querySelector(".fs-flip");
    var running = photo && !settings.demo && jobs.has(jkey(photo.id, k)) && !done.has(jkey(photo.id, k));
    if (!r && !running) {
      if (badge) badge.remove();
      if (flip) flip.remove();
      card.classList.remove("fs-has-tryon");
      return;
    }
    if (!badge) { badge = h('<span class="fs-ready"></span>'); wrap.appendChild(badge); }
    badge.textContent = r ? "✨ Ready on you" : "⏳ Preparing on you…";
    badge.classList.toggle("busy", !r);
    if (r) {
      if (!flip) {
        flip = h('<img class="fs-flip" alt="You wearing this product">');
        wrap.appendChild(flip);
        if (!wrap.hasAttribute("data-fs-tap")) {
          // phone: a tap on the photo flips it (hover does it on desktop)
          wrap.setAttribute("data-fs-tap", "1");
          wrap.addEventListener("click", function (e) { if (e.target.closest(".fs-flip, img")) card.classList.toggle("fs-flipped"); });
        }
      }
      if (flip.getAttribute("src") !== r.image) flip.setAttribute("src", r.image);
      card.classList.add("fs-has-tryon");
    }
  }
  function refreshCards() {
    document.querySelectorAll("[data-fs-key]").forEach(paintCard);
  }

  // ------------------------------------------------------------------ fitting room
  var roomOpen = false;
  var compare = new Set();
  var roomBtn = null;
  function renderRoomButton() {
    var n = sessionItems().length;
    var busy = 0;
    if (photo) jobs.forEach(function (e, k) { if (k.indexOf(photo.id + "|") === 0 && !done.has(k)) busy += 1; });
    if (!roomBtn) {
      roomBtn = h('<button type="button" class="fs-room-btn" aria-label="Open my fitting room"></button>');
      roomBtn.addEventListener("click", openFittingRoom);
      document.body.appendChild(roomBtn);
    }
    roomBtn.hidden = n === 0 && busy === 0;
    roomBtn.innerHTML = "👗 Fitting room <b>" + n + "</b>" + (busy ? ' <span class="fs-busy">+' + busy + " on the way</span>" : "");
  }
  var roomEl = null;
  function openFittingRoom() {
    roomOpen = true;
    if (!roomEl) {
      roomEl = h('<div class="fs-room" role="dialog" aria-modal="true" aria-label="My fitting room"><div class="fs-room-panel"></div></div>');
      roomEl.addEventListener("click", function (e) {
        if (e.target === roomEl) return closeRoom();
        var a = e.target.closest("[data-r]");
        if (!a) return;
        var act = a.getAttribute("data-r"), k = a.getAttribute("data-k");
        if (act === "close") closeRoom();
        else if (act === "show") { var m = metas.get(k); closeRoom(); if (m) { select(m, { scroll: true }); view = "you"; render(); } }
        else if (act === "full") { var it = sessionItems().find(function (i) { return i.meta.key === k; }); if (it) beforeOf(it.result).then(function (b) { openViewer(it.result.image, b); }); }
        else if (act === "clear-compare") { compare.clear(); renderRoom(); }
      });
      roomEl.addEventListener("change", function (e) {
        var c = e.target.closest("[data-cmp]");
        if (!c) return;
        var k = c.getAttribute("data-cmp");
        if (c.checked) { if (compare.size >= 3) { c.checked = false; return; } compare.add(k); } else compare.delete(k);
        renderRoom();
      });
      document.addEventListener("keydown", function (e) { if (roomOpen && e.key === "Escape") closeRoom(); });
    }
    document.body.appendChild(roomEl);
    renderRoom();
  }
  function closeRoom() { roomOpen = false; if (roomEl) roomEl.remove(); }
  function renderRoom() {
    if (!roomEl) return;
    var items = sessionItems();
    Array.from(compare).forEach(function (k) { if (!items.some(function (i) { return i.meta.key === k; })) compare.delete(k); });
    var html = '<div class="fs-room-head"><div><h3>👗 My fitting room</h3><p>Every try-on of this session' + (settings.demo ? " (demo)" : "") + '. Tick 2–3 to compare side by side.</p></div>' +
      '<button type="button" class="fs-btn fs-ghost" data-r="close">Close</button></div>';
    if (!items.length) {
      html += '<div class="fs-empty"><b>Nothing tried on yet</b><p>Press ✨ Try on on a recommendation. Pictures stay only in this tab.</p></div>';
    } else {
      if (compare.size >= 2) {
        html += '<div class="fs-compare">' + items.filter(function (i) { return compare.has(i.meta.key); }).map(function (i) {
          return '<figure><img src="' + esc(i.result.image) + '" alt=""><figcaption>' + esc(i.meta.brand) + " · size " + esc(i.meta.size || size || "—") + '</figcaption></figure>';
        }).join("") + '<button type="button" class="fs-link" data-r="clear-compare">Clear comparison</button></div>';
      }
      html += '<div class="fs-room-grid">' + items.map(function (i) {
        var m = i.meta;
        return '<div class="fs-room-item"><button type="button" class="fs-room-img" data-r="full" data-k="' + esc(m.key) + '"><img src="' + esc(i.result.image) + '" alt="You in ' + esc(m.title) + '"></button>' +
          '<div class="fs-room-meta"><b>' + esc(m.brand) + '</b><span>' + esc(m.title) + '</span>' +
          '<span class="fs-room-size">Size ' + esc(m.size || size || "—") + (m.price ? " · ₹" + esc(m.price) : "") + '</span>' +
          '<div class="fs-row"><button type="button" class="fs-link" data-r="show" data-k="' + esc(m.key) + '">Show</button>' +
          (m.buy ? '<a class="fs-link" href="' + esc(m.buy) + '" target="_blank" rel="noopener noreferrer">Buy on Myntra ↗</a>' : "") +
          '<label class="fs-cmp"><input type="checkbox" data-cmp="' + esc(m.key) + '"' + (compare.has(m.key) ? " checked" : "") + '> Compare</label></div></div></div>';
      }).join("") + '</div>';
    }
    roomEl.querySelector(".fs-room-panel").innerHTML = html;
  }

  // ------------------------------------------------------------------ settings dialog
  var settingsEl = null;
  function openSettings(opts) {
    opts = opts || {};
    if (settingsEl) settingsEl.remove();
    var s = Object.assign({}, settings);
    settingsEl = h('<div class="fs-room fs-settings" role="dialog" aria-modal="true" aria-label="Try-on settings"><div class="fs-room-panel fs-narrow">' +
      '<div class="fs-room-head"><div><h3>⚙ Try-on settings</h3><p>Your own try-on worker: the notebook <code>tryon_worker/tryon_worker.ipynb</code> on a free Colab / Kaggle T4 GPU.</p></div>' +
      '<button type="button" class="fs-btn fs-ghost" data-s="close">Close</button></div>' +
      (opts.banner ? '<div class="fs-banner">' + opts.banner + '</div>' : "") +
      '<label class="fs-field"><span>Worker link</span><div class="fs-row"><input type="url" name="url" placeholder="https://your-name.ngrok-free.dev  or  https://xxxx.trycloudflare.com" value="' + esc(s.url) + '">' +
      '<button type="button" class="fs-btn fs-ghost" data-s="paste">Paste new link</button></div></label>' +
      '<label class="fs-field"><span>Token</span><div class="fs-row"><input type="password" name="token" autocomplete="off" placeholder="your FITSENSE_TOKEN (16+ characters)" value="' + esc(s.token) + '">' +
      '<button type="button" class="fs-btn fs-ghost" data-s="show">Show</button></div></label>' +
      '<label class="fs-field"><span>Quality</span><select name="steps">' + STEP_OPTIONS.map(function (o) { return '<option value="' + o[0] + '"' + (o[0] === s.steps ? " selected" : "") + '>' + o[1] + '</option>'; }).join("") + '</select></label>' +
      '<label class="fs-check"><input type="checkbox" name="removeClothes"' + (s.removeClothes ? " checked" : "") + '> Remove my own clothes first (cleaner when your own shirt / trousers are longer or bulkier)</label>' +
      '<label class="fs-check"><input type="checkbox" name="prefetch"' + (s.prefetch ? " checked" : "") + '> After a scan, prepare my first 3 recommendations in the background</label>' +
      '<label class="fs-check"><input type="checkbox" name="demo"' + (s.demo ? " checked" : "") + '> Demo mode: show pictures made earlier (no worker needed; for presentations)</label>' +
      '<div class="fs-row fs-gap"><button type="button" class="fs-btn fs-ghost" data-s="test">Test connection</button><button type="button" class="fs-btn fs-primary" data-s="save">Save</button></div>' +
      '<p class="fs-test" aria-live="polite"></p>' +
      '<details class="fs-help"><summary>How to start the worker (about 2 minutes)</summary><ol>' +
      '<li>Open <a href="https://colab.research.google.com" target="_blank" rel="noopener">colab.research.google.com</a> → File → Upload notebook → <code>tryon_worker/tryon_worker.ipynb</code>.</li>' +
      '<li>Runtime → Change runtime type → <b>T4 GPU</b> → Save.</li>' +
      '<li>First time only: add the secrets (key icon) <code>FITSENSE_TOKEN</code> (and for a permanent link <code>NGROK_AUTHTOKEN</code>, <code>NGROK_DOMAIN</code>).</li>' +
      '<li>Runtime → <b>Run all</b>. Wait for <code>READY: https://…</code>.</li>' +
      '<li>Step 5b: click <b>"Use this link in the shop"</b> (or paste the link here), and the same token. Test connection → Save.</li></ol>' +
      '<p>Free sessions end after ~90 min idle. A quick-tunnel link changes on every restart; the token stays.</p></details>' +
      '</div></div>');
    document.body.appendChild(settingsEl);
    var f = function (n) { return settingsEl.querySelector('[name="' + n + '"]'); };
    var out = settingsEl.querySelector(".fs-test");
    function read() {
      return { url: f("url").value, token: f("token").value.trim(), steps: Number(f("steps").value) || DEFAULT_STEPS, removeClothes: f("removeClothes").checked,
        prefetch: f("prefetch").checked, demo: f("demo").checked, timeoutS: settings.timeoutS };
    }
    function validLink(v) {
      var u = normaliseUrl(v);
      if (!u) return "";
      var ok = workerLink(u);
      if (!ok) { out.className = "fs-test bad"; out.textContent = "Only an https ngrok link (…ngrok-free.dev / .app) or a Cloudflare quick tunnel (…trycloudflare.com), or localhost, is accepted: a different link could send your photo to someone else's server."; return null; }
      return ok;
    }
    function test() {
      var r = read(); var u = validLink(r.url);
      if (u === null) return Promise.resolve(false);
      r.url = u;
      out.className = "fs-test"; out.textContent = "Testing…";
      return checkWorker(r).then(function (res) {
        if (res.ok) { out.className = "fs-test good"; out.textContent = "✓ Connected: " + res.model + " on " + res.device + (res.gpu ? " (" + res.gpu + ")" : "") + ", " + res.dtype + (res.secPerStep ? ", about " + Math.round(res.secPerStep * r.steps + 4) + " s per picture" : "") + "."; }
        else { out.className = "fs-test bad"; out.textContent = res.message; }
        return res.ok;
      });
    }
    settingsEl.addEventListener("click", function (e) {
      if (e.target === settingsEl) return close();
      var a = e.target.closest("[data-s]");
      if (!a) return;
      var act = a.getAttribute("data-s");
      if (act === "close") close();
      else if (act === "show") { var t = f("token"); t.type = t.type === "password" ? "text" : "password"; a.textContent = t.type === "password" ? "Show" : "Hide"; }
      else if (act === "paste") {
        if (navigator.clipboard && navigator.clipboard.readText) navigator.clipboard.readText().then(function (t) { f("url").value = t.trim(); test(); }, function () { f("url").focus(); });
        else f("url").focus();
      } else if (act === "test") test();
      else if (act === "use" && opts.pending) {
        f("url").value = opts.pending;
        f("demo").checked = false;
        var s2 = Object.assign({}, settings, { url: opts.pending, demo: false });
        saveSettings(s2);
        var bn = settingsEl.querySelector(".fs-banner");
        if (bn) bn.innerHTML = "New worker link saved: <b>" + esc(opts.pending) + "</b>" + (s2.token ? "" : ". Now paste your token and Save.");
        if (s2.token) test();
      } else if (act === "save") {
        var r = read(); var u = validLink(r.url);
        if (u === null) return;
        r.url = u || "";
        saveSettings(r);
        out.className = "fs-test good"; out.textContent = "Saved.";
        if (r.url && r.token && !r.demo) test();
        else setTimeout(close, 400);
      }
    });
    function close() { if (settingsEl) { settingsEl.remove(); settingsEl = null; } document.removeEventListener("keydown", esc2); }
    function esc2(e) { if (e.key === "Escape") close(); }
    document.addEventListener("keydown", esc2);
    if (opts.autoTest) test();
  }

  /** The notebook's one-click "Use this link in the shop": /settings/try-on#worker=<link> (redirected to the studio;
   * the hash is never sent to a server, the token is never in it). The shop asks before using a new link. */
  function handleLinkHash() {
    var m = /(?:^#|&)worker=([^&]+)/.exec(location.hash || "");
    if (!m) return false;
    var raw = decodeURIComponent(m[1]);
    history.replaceState(null, "", location.pathname + location.search);
    var link = workerLink(raw);
    if (!link) { openSettings({ banner: "The link in the address was refused (not an ngrok / trycloudflare / localhost https link): " + esc(raw) }); return true; }
    // ask first, in the page: a crafted link must not silently receive the shopper's photos
    openSettings({ pending: link, banner: "Use this new try-on worker link from your notebook?<br><b>" + esc(link) + "</b><br>Your photos will be sent to it: only accept it if it came from your own notebook." +
      '<div class="fs-row fs-gap"><button type="button" class="fs-btn fs-primary" data-s="use">Use it</button><button type="button" class="fs-btn fs-ghost" data-s="close">Cancel</button></div>' });
    return true;
  }

  // ------------------------------------------------------------------ boot
  function setSize(sz) {
    size = sz || null;
    try { if (size) localStorage.setItem(SIZE_KEY, size); } catch (e) { /* private mode */ }
    if (current && sz) { current.size = sz; metas.set(current.key, current); }
    render();
  }

  window.FitsenseTryOn = {
    mount: mount, setPhoto: setPhoto, setSize: setSize, select: select, tryOn: tryOn, prefetch: prefetch,
    decorateCard: decorateCard, openSettings: openSettings, openFittingRoom: openFittingRoom,
    // for checks
    _state: function () { return { settings: settings, photo: photo && { id: photo.id, source: photo.source, width: photo.width, height: photo.height }, current: current, stage: stage.kind, items: sessionItems().length }; },
    _workerLink: workerLink, _tryonCategory: tryonCategory,
  };

  // the worker's state for the header chip: one /health on page load and after settings change (not polled)
  var online = null, onlineWhy = null;
  function refreshOnline() {
    if (settings.demo || !workerReady()) { online = null; render(); return; }
    online = null; render();
    checkWorker(settings).then(function (h) { online = h.ok; onlineWhy = h.ok ? null : h.message; render(); });
  }

  /** START_FITSENSE.bat: the worker link + token come from .env (TRYON_WORKER_URL / TRYON_WORKER_TOKEN) through this
   * app's /api/tryon/config (answered to this computer only). They fill empty settings, or replace ones that came from
   * .env before; a link the shopper set by hand in Try-on settings wins. */
  function loadEnvConfig() {
    return fetch("/api/tryon/config", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (c) {
      if (c && c.proxy) {
        proxyMode = true;
        MSG.offline = "The virtual try-on is starting up or busy. Please try again in a minute.";
        MSG.lost = "The try-on GPU stopped answering while making your picture. Please press Try again.";
        MSG.restarted = "The try-on GPU restarted while making your picture. Please press Try again.";
        MSG.timeout = "This is taking longer than usual (many shoppers at once). Please try again in a few minutes.";
        MSG.token = MSG.setup = "The virtual try-on is not available right now.";
        if (settings.url !== PROXY_URL || settings.demo) saveSettings(Object.assign({}, settings, { url: PROXY_URL, token: "proxy", demo: false, fromEnv: true }));
        return;
      }
      if (isProxy(settings.url)) saveSettings(Object.assign({}, settings, { url: "", token: "", fromEnv: false })); // back on a laptop copy
      if (!c || !c.url || !c.token) return;
      if (settings.url && !settings.fromEnv) return;
      if (settings.url === c.url && settings.token === c.token) return;
      saveSettings(Object.assign({}, settings, { url: c.url, token: c.token, fromEnv: true }));
    }).catch(function () { /* no config: settings as they are */ });
  }

  function boot() {
    var el = document.getElementById("fs-tryon-root");
    if (el) mount(el);
    renderRoomButton();
    var linked = handleLinkHash();
    (linked ? Promise.resolve() : loadEnvConfig()).then(refreshOnline);
    var q = new URLSearchParams(location.search);
    if (q.get("settings") === "tryon" && !settingsEl) openSettings();
    window.addEventListener("storage", function (e) { if (e.key === KEY) { settings = loadSettings(); changed(); } });
  }
  var booted = false;
  var bootOnce = function () { if (!booted) { boot(); booted = true; } };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bootOnce);
  else bootOnce();
})();
