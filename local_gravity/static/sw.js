/**
 * Minimal pass-through Service Worker for Android Chrome / iOS PWA installation.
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
  // Never intercept API, SSE chat streams, or live MJPEG streams
  if (url.pathname.startsWith("/api/")) {
    return;
  }
  event.respondWith(fetch(event.request));
});
