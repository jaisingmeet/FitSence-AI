/* FitSense AI as an app: registers the service worker and offers "Install app" (Android / desktop Chrome / Edge) or
 * shows how to add it to the Home Screen (iPhone / iPad Safari). Nothing here touches the AI features. */
(function () {
  "use strict";
  if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
    window.addEventListener("load", function () { navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(function () {}); });
  }

  // app tab bar for phones and tablets (mobile.css shows it under 900px only)
  function tabbar() {
    if (document.querySelector(".fs-tabbar")) return;
    var tabs = [["/", "🏠", "Home", "home"], ["/tryon#scan-section", "📸", "Body scan", "scan"],
      ["/tryon#products-section", "🛍️", "Shop", "shop"], ["/tryon#tryon-section", "✨", "Try-on", "tryon"]];
    var nav = document.createElement("nav");
    nav.className = "fs-tabbar";
    nav.setAttribute("aria-label", "FitSense AI");
    nav.innerHTML = tabs.map(function (t) { return '<a href="' + t[0] + '" data-tab="' + t[3] + '"><span aria-hidden="true">' + t[1] + "</span>" + t[2] + "</a>"; }).join("");
    document.body.appendChild(nav);
    document.body.classList.add("fs-has-tabbar");
    function mark() {
      var p = location.pathname, h = location.hash;
      var on = p === "/" ? "home" : p === "/fit" ? "tryon" : h === "#products-section" ? "shop" : h === "#tryon-section" ? "tryon" : "scan";
      Array.prototype.forEach.call(nav.querySelectorAll("a"), function (a) {
        var yes = a.getAttribute("data-tab") === on;
        a.classList.toggle("on", yes);
        if (yes) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
      });
    }
    mark();
    window.addEventListener("hashchange", mark);
    nav.addEventListener("click", function () { setTimeout(mark, 0); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", tabbar); else tabbar();

  var KEY = "fitsense.install.dismissed";
  var standalone = window.matchMedia("(display-mode: standalone)").matches || window.navigator.standalone === true;
  if (standalone) { document.documentElement.classList.add("fs-standalone"); return; }
  function dismissed() { try { return Date.now() - Number(localStorage.getItem(KEY) || 0) < 7 * 864e5; } catch (e) { return false; } }
  function dismiss() { try { localStorage.setItem(KEY, String(Date.now())); } catch (e) { /* private mode */ } }

  function bar(html, onInstall) {
    if (dismissed() || document.querySelector(".fs-install")) return;
    var el = document.createElement("div");
    el.className = "fs-install";
    el.setAttribute("role", "dialog");
    el.setAttribute("aria-label", "Install FitSense AI");
    el.innerHTML = '<img src="/static/pwa/icon-192.png" alt=""><div class="fs-install-text">' + html + "</div>" +
      (onInstall ? '<button type="button" class="fs-install-go">Install</button>' : "") +
      '<button type="button" class="fs-install-x" aria-label="Not now">✕</button>';
    document.body.appendChild(el);
    el.querySelector(".fs-install-x").addEventListener("click", function () { dismiss(); el.remove(); });
    if (onInstall) el.querySelector(".fs-install-go").addEventListener("click", function () { el.remove(); onInstall(); });
  }

  // Android, desktop Chrome / Edge: the browser's own install dialog
  var deferred = null;
  window.addEventListener("beforeinstallprompt", function (e) {
    e.preventDefault();
    deferred = e;
    setTimeout(function () {
      bar("<b>Install FitSense AI</b><span>Open it from your home screen, full screen, like an app.</span>", function () {
        deferred.prompt();
        deferred.userChoice.then(function (c) { if (c.outcome !== "accepted") dismiss(); deferred = null; });
      });
    }, 4000);
  });
  window.addEventListener("appinstalled", function () { var el = document.querySelector(".fs-install"); if (el) el.remove(); });

  // iPhone / iPad Safari: no install dialog exists, so show the two taps
  var ua = navigator.userAgent || "";
  var ios = /iphone|ipad|ipod/i.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  var safari = /safari/i.test(ua) && !/crios|fxios|edgios|opios/i.test(ua);
  if (ios && safari) {
    window.addEventListener("load", function () {
      setTimeout(function () {
        bar('<b>Add FitSense AI to your Home Screen</b><span>Tap <span class="fs-ios-share" aria-label="Share">⬆︎</span> Share, then <b>Add to Home Screen</b>.</span>', null);
      }, 5000);
    });
  }
})();
