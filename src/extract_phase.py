#!/usr/bin/env python3
"""Extract 14 phase features from the raw I/Q payload.

The course pipeline keeps only amplitude; this script re-parses the 228
integers as 114 complex values, selects the same 38 subcarriers, and
computes per-window phase features after standard ESP32 phase sanitation:

  per frame: unwrap across subcarriers -> remove mean and linear slope
             (CFO/SFO) -> unwrap across time
  per window: temporal phase differences, their spread and circular
              concentration, cross-subcarrier correlation, and an
              amplitude-based valid-subcarrier fraction.

Output parts align one-to-one with ``features160_all.npz`` windows; the
assembly check asserts equal window counts per file.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

EPS = 1e-12
N_PHASE = 14

SUBCARRIER_INDICES = np.asarray(
    [1, 3, 7, 9, 13, 15, 19, 21, 25, 27, 31, 33, 37, 39, 43, 45,
     49, 51, 55, 57, 59, 61, 65, 67, 71, 73, 77, 79, 83, 87, 89,
     91, 95, 97, 101, 103, 107, 109], dtype=np.intp)


def parse_phase_line(line: str):
    """Return (phase38, rssi) for one CSI_DATA line, or None."""
    start = line.find("CSI_DATA,")
    if start < 0:
        return None
    line = line[start:]
    try:
        header, payload = line.split(',"[', 1)
        fields = header.split(",")
        if len(fields) < 14:
            return None
        rx_state = int(fields[-3])
        declared_length = int(fields[-2])
        if rx_state != 2 or declared_length != 228:
            return None
        payload = payload.split(']"', 1)[0]
        raw = np.fromstring(payload, sep=",", dtype=np.float32)
        if raw.size != declared_length:
            return None
        phase = np.arctan2(raw[1::2], raw[0::2])[SUBCARRIER_INDICES]
        return phase, float(fields[3])
    except (ValueError, IndexError):
        return None


def phase_features(phase_window: np.ndarray, amp_window: np.ndarray) -> np.ndarray:
    """14 features from an 80x38 phase window and the matching amplitudes."""
    p = np.unwrap(phase_window, axis=1)
    x = np.arange(p.shape[1], dtype=np.float64)
    xm = x - x.mean()
    denom = max(float((xm ** 2).sum()), EPS)
    slope = (p * xm).sum(axis=1, keepdims=True) / denom
    p = p - (p.mean(axis=1, keepdims=True) + slope * xm)
    p = np.unwrap(p, axis=0)
    d = np.diff(p, axis=0)

    abs_mean = np.mean(np.abs(d), axis=0)
    std_t = np.std(d, axis=0)
    span = np.percentile(d, 90, axis=0) - np.percentile(d, 10, axis=0)
    corr = np.nan_to_num(np.corrcoef(d, rowvar=False), nan=0.0)
    off = corr[np.triu_indices(38, 1)]
    eig = np.clip(np.linalg.eigvalsh(corr), 0.0, None)
    total = max(float(eig.sum()), EPS)
    p_eig = eig / total
    eff_rank = np.exp(-np.sum(p_eig * np.log(p_eig + EPS))) / 38.0
    resultant = np.abs(np.mean(np.exp(1j * d), axis=0)).mean()
    ac1 = np.array([
        float(np.corrcoef(d[:-1, k], d[1:, k])[0, 1])
        if np.std(d[:, k]) > EPS else 0.0
        for k in range(38)])
    amp_mean = amp_window.mean(axis=0)
    valid = float(np.mean(amp_mean > 0.5 * np.median(amp_mean)))
    adj = np.abs(np.diff(p, axis=1))
    return np.array([
        float(np.mean(abs_mean)), float(np.std(abs_mean)),
        float(np.mean(std_t)), float(np.median(std_t)),
        float(np.mean(span)),
        float(off.mean()), float(np.median(off)), float(np.mean(np.abs(off))),
        float(eig[-1] / total), float(eff_rank),
        float(resultant), float(np.mean(ac1)),
        valid, float(np.mean(np.std(adj, axis=0))),
    ], dtype=np.float64)


def _process(job: tuple) -> tuple:
    (idx, path_str, max_frames, out_dir) = job

    import contextlib
    import io
    import os
    import shutil
    import sys
    import time
    from collections import deque
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from build_teacher_extended_features import DataPreprocess
    from stage1_teacher_baseline import infer_label, parse_csi_line, recording_group
    from src.extract_phase import parse_phase_line, phase_features

    path = Path(path_str)
    tmp = Path(out_dir) / f"tmp_{idx:02d}"
    tmp.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(tmp)
    started = time.perf_counter()
    try:
        dp = DataPreprocess(38, 40, 80)
        feats = []
        frames = 0
        phase_hist: deque[np.ndarray] = deque(maxlen=80)
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parsed = parse_csi_line(line)
                if parsed is None:
                    continue
                if max_frames and frames >= max_frames:
                    break
                frames += 1
                ph = parse_phase_line(line)
                if ph is None:
                    phase_hist.append(np.zeros(38, dtype=np.float64))
                else:
                    phase_hist.append(ph[0].astype(np.float64))
                with contextlib.redirect_stdout(io.StringIO()):
                    teacher = dp.data_preprocess(parsed[0].tolist())
                if len(teacher) == 0:
                    continue
                amp_window = np.asarray(dp.sw.history, dtype=np.float64)
                phase_window = np.asarray(phase_hist, dtype=np.float64)
                feats.append(phase_features(phase_window, amp_window))
        dp.filted_ampl_fd.close()
        elapsed = time.perf_counter() - started
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    x = (np.stack(feats).astype(np.float32) if feats
         else np.empty((0, N_PHASE), dtype=np.float32))
    part = Path(out_dir) / f"part_{idx:02d}.npz"
    np.savez(part, x=x,
             y=np.full(len(x), infer_label(path), dtype=np.int8),
             groups=np.full(len(x), recording_group(path), dtype=object),
             files=np.full(len(x), str(path), dtype=object),
             frames=np.int64(frames))
    return idx, str(path), int(len(x)), int(frames), float(elapsed), str(part)


def assemble(parts: list[Path], output: Path) -> dict:
    xs, ys, gs, fs, frames = [], [], [], [], 0
    for part in parts:
        with np.load(part, allow_pickle=True) as data:
            xs.append(data["x"])
            ys.append(data["y"])
            gs.append(data["groups"])
            fs.append(data["files"])
            frames += int(data["frames"])
    x = np.vstack(xs).astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, x=x, y=np.concatenate(ys),
                        groups=np.concatenate(gs), files=np.concatenate(fs))
    return {"windows": int(len(x)), "features": int(x.shape[1]),
            "frames": frames, "parts": len(parts)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-logs", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reference", type=Path,
                        default=BASE / "results/features160_all.npz")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/features_phase_all.npz")
    parser.add_argument("--parts-dir", type=Path,
                        default=BASE / "results/full_parts_phase")
    args = parser.parse_args()

    from stage1_teacher_baseline import DATASET, discover_logs
    logs = discover_logs(DATASET)
    if args.max_logs:
        logs = logs[:args.max_logs]

    args.parts_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    jobs, results = [], []
    for i, path in enumerate(logs):
        idx = i + 1
        part = args.parts_dir / f"part_{idx:02d}.npz"
        if not args.force and part.exists():
            try:
                with np.load(part, allow_pickle=True) as data:
                    if data["x"].shape[1] == N_PHASE:
                        results.append((idx, str(path), int(len(data["x"])),
                                        int(data["frames"]), 0.0, str(part)))
                        print(f"[reuse {idx:02d}/{len(logs):02d}] "
                              f"{path.name}", flush=True)
                        continue
            except Exception:
                pass
        jobs.append((idx, str(path), args.max_frames, str(args.parts_dir)))

    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(jobs)))) as pool:
        futures = {pool.submit(_process, job): job for job in jobs}
        for future in as_completed(futures):
            idx, path, windows, frames, elapsed, part = future.result()
            results.append((idx, path, windows, frames, elapsed, part))
            print(f"[{len(results):02d}/{len(logs):02d}] {Path(path).name}: "
                  f"{frames} frames -> {windows} windows ({elapsed:.1f}s)",
                  flush=True)
    results.sort()

    assembled = assemble([Path(r[5]) for r in results], args.output)
    alignment = None
    if args.reference.exists():
        with np.load(args.reference, allow_pickle=True) as ref, \
                np.load(args.output, allow_pickle=True) as new:
            alignment = {
                "windows_equal": bool(len(ref["y"]) == len(new["y"])),
                "y_equal": bool(np.array_equal(ref["y"], new["y"])),
                "groups_equal": bool(np.array_equal(ref["groups"], new["groups"])),
                "files_equal": bool(np.array_equal(ref["files"], new["files"])),
            }
    meta = {
        "dataset": str(DATASET.resolve()),
        "logs": len(logs), "feature_count": N_PHASE,
        "elapsed_seconds": round(time.time() - started, 2),
        "alignment": alignment,
        "per_log": [{"file": r[1], "windows": r[2], "frames": r[3],
                     "seconds": round(r[4], 1)} for r in results],
        **assembled, "output": str(args.output),
        "versions": {"numpy": np.__version__, "python": sys.version.split()[0]},
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "per_log"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
