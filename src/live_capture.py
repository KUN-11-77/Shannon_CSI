#!/usr/bin/env python3
"""Unattended CSI_DATA capture from an ESP32-C5 serial port.

Writes raw CSI_DATA lines to rotating files.  This is intentionally inference
free: it keeps the serial link alive for hours and lets several models replay
exactly the same stream later.  Files rotate every --rotate-seconds.

Example:
    python src/live_capture.py --port /dev/cu.usbmodem11101 \
        --out-dir results/live_20261210/raw --rotate-seconds 300
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rotate-seconds", type=float, default=300.0)
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="0 means run until interrupted")
    args = parser.parse_args()

    import serial
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "manifest.jsonl"
    started = time.time()
    total = 0
    while not args.max_seconds or time.time() - started < args.max_seconds:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = args.out_dir / f"csi_{stamp}.txt"
        handle = None
        try:
            port = serial.Serial(args.port, args.baudrate, timeout=1.0,
                                 dsrdtr=False, rtscts=False)
            handle = path.open("w", encoding="utf-8")
            chunk_start = time.time()
            chunk_lines = 0
            while (not args.max_seconds or time.time() - started < args.max_seconds):
                if time.time() - chunk_start >= args.rotate_seconds:
                    break
                line = port.readline().decode("utf-8", errors="replace")
                if "CSI_DATA," in line:
                    handle.write(line if line.endswith("\n") else line + "\n")
                    chunk_lines += 1
                    total += 1
            handle.flush()
            record = {"file": path.name, "start": stamp, "lines": chunk_lines,
                      "started_at": chunk_start, "ended_at": time.time()}
            with manifest.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
        except (serial.SerialException, OSError) as exc:
            print(f"serial error: {exc}; reconnecting in 2 s", flush=True)
            time.sleep(2.0)
        finally:
            if handle is not None:
                handle.close()
            try:
                port.close()
            except Exception:
                pass
    print(f"capture finished: {total} CSI lines in {time.time()-started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
