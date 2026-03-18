import fs from "node:fs/promises";
import type { IncomingMessage, Server, ServerResponse } from "node:http";
import express, { type Express } from "express";
import { danger } from "../globals.js";
import { SafeOpenError, readFileWithinRoot } from "../infra/fs-safe.js";
import { defaultRuntime, type RuntimeEnv } from "../runtime.js";
import { detectMime } from "./mime.js";
import { cleanOldMedia, getMediaDir, MEDIA_MAX_BYTES } from "./store.js";

const DEFAULT_TTL_MS = 2 * 60 * 1000;
const MAX_MEDIA_ID_CHARS = 200;
const MEDIA_ID_PATTERN = /^[\p{L}\p{N}._-]+$/u;
const MAX_MEDIA_BYTES = MEDIA_MAX_BYTES;

const isValidMediaId = (id: string) => {
  if (!id) {
    return false;
  }
  if (id.length > MAX_MEDIA_ID_CHARS) {
    return false;
  }
  if (id === "." || id === "..") {
    return false;
  }
  return MEDIA_ID_PATTERN.test(id);
};

export function attachMediaRoutes(
  app: Express,
  ttlMs = DEFAULT_TTL_MS,
  _runtime: RuntimeEnv = defaultRuntime,
) {
  app.get("/media/:id", async (req, res) => {
    const handled = await handleMediaHttpRequest(req, res, ttlMs);
    if (!handled) {
      res.status(404).send("not found");
    }
  });

  // periodic cleanup
  setInterval(() => {
    void cleanOldMedia(ttlMs, { recursive: false });
  }, ttlMs).unref();
}

export async function handleMediaHttpRequest(
  req: IncomingMessage,
  res: ServerResponse,
  ttlMs = DEFAULT_TTL_MS,
): Promise<boolean> {
  res.setHeader("X-Content-Type-Options", "nosniff");
  const urlRaw = req.url;
  if (!urlRaw) {
    return false;
  }
  const url = new URL(urlRaw, "http://localhost");
  const pathname = url.pathname;
  if (!pathname.startsWith("/media/")) {
    return false;
  }
  const id = pathname.slice("/media/".length);
  if (!isValidMediaId(id)) {
    res.statusCode = 400;
    res.end("invalid path");
    return true;
  }
  try {
    const mediaDir = getMediaDir();
    const {
      buffer: data,
      realPath,
      stat,
    } = await readFileWithinRoot({
      rootDir: mediaDir,
      relativePath: id,
      maxBytes: MAX_MEDIA_BYTES,
    });
    if (Date.now() - stat.mtimeMs > ttlMs) {
      await fs.rm(realPath).catch(() => {});
      res.statusCode = 410;
      res.end("expired");
      return true;
    }
    const mime = await detectMime({ buffer: data, filePath: realPath });
    if (mime) {
      res.setHeader("Content-Type", mime);
    }
    res.statusCode = 200;
    res.end(data);
    res.on("finish", () => {
      const cleanup = () => {
        void fs.rm(realPath).catch(() => {});
      };
      if (process.env.VITEST || process.env.NODE_ENV === "test") {
        queueMicrotask(cleanup);
        return;
      }
      setTimeout(cleanup, 50);
    });
    return true;
  } catch (err) {
    if (err instanceof SafeOpenError) {
      if (err.code === "outside-workspace") {
        res.statusCode = 400;
        res.end("file is outside workspace root");
        return true;
      }
      if (err.code === "invalid-path") {
        res.statusCode = 400;
        res.end("invalid path");
        return true;
      }
      if (err.code === "not-found") {
        res.statusCode = 404;
        res.end("not found");
        return true;
      }
      if (err.code === "too-large") {
        res.statusCode = 413;
        res.end("too large");
        return true;
      }
    }
    res.statusCode = 404;
    res.end("not found");
    return true;
  }
}

export async function startMediaServer(
  port: number,
  ttlMs = DEFAULT_TTL_MS,
  runtime: RuntimeEnv = defaultRuntime,
): Promise<Server> {
  const app = express();
  attachMediaRoutes(app, ttlMs, runtime);
  return await new Promise((resolve, reject) => {
    const server = app.listen(port, "127.0.0.1");
    server.once("listening", () => resolve(server));
    server.once("error", (err) => {
      runtime.error(danger(`Media server failed: ${String(err)}`));
      reject(err);
    });
  });
}
