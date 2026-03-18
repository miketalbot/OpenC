#!/usr/bin/env python3
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path


AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".aiff", ".aif", ".aac", ".caf"}
RUNNING = True


def env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


QUEUE_DIR = env_path(
    "OPENCLAW_HOST_AUDIO_QUEUE",
    "/Users/michaeltalbot/Library/Application Support/OpenClawHostAudio/queue",
)
POLL_SECS = float(os.environ.get("OPENCLAW_HOST_AUDIO_POLL_SECS", "1.0"))
SETTLE_SECS = float(os.environ.get("OPENCLAW_HOST_AUDIO_SETTLE_SECS", "2.0"))
MAX_BYTES = int(os.environ.get("OPENCLAW_HOST_AUDIO_MAX_BYTES", str(200 * 1024 * 1024)))
MAX_AGE_SECS = int(os.environ.get("OPENCLAW_HOST_AUDIO_MAX_AGE_SECS", str(24 * 60 * 60)))


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def should_ignore(path: Path) -> bool:
    return (
        not path.is_file()
        or path.name.startswith(".")
        or path.suffix.lower() not in AUDIO_EXTS
    )


def queue_files() -> list[Path]:
    if not QUEUE_DIR.exists():
        return []
    files = [path for path in QUEUE_DIR.iterdir() if not should_ignore(path)]
    return sorted(files, key=lambda path: (path.stat().st_mtime, path.name))


def total_bytes(paths: list[Path]) -> int:
    return sum(path.stat().st_size for path in paths if path.exists())


def prune(paths: list[Path]) -> None:
    now = time.time()
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        age = now - stat.st_mtime
        if age > MAX_AGE_SECS:
            path.unlink(missing_ok=True)
            log(f"deleted stale file {path.name}")

    paths = queue_files()
    size = total_bytes(paths)
    while size > MAX_BYTES and paths:
        victim = paths.pop(0)
        try:
            victim_size = victim.stat().st_size
        except FileNotFoundError:
            continue
        victim.unlink(missing_ok=True)
        size -= victim_size
        log(f"deleted old file to stay under cap: {victim.name}")


def settled(path: Path, seen: dict[Path, tuple[int, float, float]], now: float) -> bool:
    try:
        stat = path.stat()
    except FileNotFoundError:
        seen.pop(path, None)
        return False
    current = (stat.st_size, stat.st_mtime)
    previous = seen.get(path)
    if previous is None or previous[:2] != current:
        seen[path] = (current[0], current[1], now)
        return False
    return now - previous[2] >= SETTLE_SECS


def play_file(path: Path) -> None:
    playing = path.with_name(f".playing-{path.name}")
    path.rename(playing)
    try:
        log(f"playing {path.name}")
        proc = subprocess.run(
            ["/usr/bin/afplay", str(playing)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            log(f"playback failed for {path.name}: {stderr or f'exit {proc.returncode}'}")
        else:
            log(f"finished {path.name}")
    finally:
        playing.unlink(missing_ok=True)


def handle_signal(signum: int, _frame: object) -> None:
    global RUNNING
    RUNNING = False
    log(f"received signal {signum}, shutting down")


def main() -> int:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    seen: dict[Path, tuple[int, float, float]] = {}
    log(f"watching {QUEUE_DIR}")
    while RUNNING:
        paths = queue_files()
        prune(paths)
        now = time.time()
        available = queue_files()
        available_set = set(available)
        for tracked in list(seen):
            if tracked not in available_set:
                seen.pop(tracked, None)
        for path in available:
            if settled(path, seen, now):
                seen.pop(path, None)
                play_file(path)
                break
        time.sleep(POLL_SECS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
