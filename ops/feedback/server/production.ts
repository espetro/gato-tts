#!/usr/bin/env node
// Production entry: adapter-node handler plus redirects so / and old
// /ca URLs land under /tts. SvelteKit with kit.paths.base does not run
// hooks for paths outside the base, so those redirects live here.

import http from "node:http";
import { handler } from "../client/build/handler.js";

const host = process.env.HOST ?? "0.0.0.0";
const port = Number(process.env.PORT ?? "3010");
const BASE = "/tts";
const LEGACY = new Set(["ca", "gl", "pl", "eu", "nl", "en", "es"]);

const server = http.createServer((req, res) => {
  const hostHeader = req.headers.host ?? "127.0.0.1";
  const url = new URL(req.url ?? "/", `http://${hostHeader}`);
  const path = url.pathname;
  if (path === "/" || path === "") {
    res.writeHead(302, { Location: `${BASE}/${url.search}` });
    res.end();
    return;
  }
  const first = path.split("/").filter(Boolean)[0];
  if (first && LEGACY.has(first) && !path.startsWith(BASE)) {
    res.writeHead(302, { Location: `${BASE}${path}${url.search}` });
    res.end();
    return;
  }
  handler(req, res);
});

server.listen(port, host, () => {
  console.log(`feedback listening on http://${host}:${port}${BASE}/`);
});
