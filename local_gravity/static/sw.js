/**
 * Pass-through Service Worker for LocalGravity Android Chrome / iOS / Desktop PWA.
 * Supports Frontier Find system notifications & click-to-focus deep links.
 * Intentionally does NOT cache API calls, SSE streams, or live MJPEG desktop video.
 */
self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (url.pathname.startsWith("/api/")) {
    return;
  }
  event.respondWith(fetch(event.request));
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const tab = (event.notification.data && event.notification.data.tab) || "science";
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clients) => {
      for (const client of clients) {
        if ("focus" in client) {
          client.focus();
          client.postMessage({ type: "lg_open_tab", tab });
          return;
        }
      }
      if (self.clients.openWindow) {
        return self.clients.openWindow("/?tab=" + encodeURIComponent(tab));
      }
    })
  );
});
