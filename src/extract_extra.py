#!/usr/bin/env python3
"""Extract the 120-D cache plus E1/E2 features (160 columns).

Column layout
-------------
0:120    existing 120-D feature set
120:128  existing 8 periodicity / burstiness summaries
128:138  E1 signal strength / quality (10)
            median and IQR of subcarrier means, relative dispersion,
            mean/median subcarrier temporal std, subcarrier energy
            inverse participation ratio, temporal std of frame mean,
            RSSI median / std / range
138:148  E2a cross-subcarrier correlation (10)
            mean, median, mean |corr|, top eigenvalue share and effective
            rank, computed on first differences and again after removing
            the common (median-across-subcarrier) component
148:160  E2b multi-scale spectral structure (12)
            for 80 / 160 / 300-frame windows at fs = 50 Hz:
            spectral entropy, dominant frequency (Hz), low-band (<3.75 Hz)
            energy ratio, autocorrelation peak

The first 128 columns keep the original 120-D amplitude layout plus the
eight periodicity summaries.  Long windows use all available history (>= 80
frames) so early windows are still emitted with the same label/order.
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

FS_HZ = 50.0
EPS = 1e-12


def _corr_block(d: np.ndarray) -> list[float]:
    corr = np.nan_to_num(np.corrcoef(d, rowvar=False), nan=0.0)
    off = corr[np.triu_indices(38, 1)]
    eig = np.clip(np.linalg.eigvalsh(corr), 0.0, None)
    total = max(eig.sum(), EPS)
    share = eig[-1] / total
    p = eig / total
    eff_rank = np.exp(-np.sum(p * np.log(p + EPS))) / 38.0
    return [off.mean(), np.median(off), np.mean(np.abs(off)), share, eff_rank]


def e1_features(window: np.ndarray, rssi: np.ndarray) -> list[float]:
    sub_mean = window.mean(axis=0)
    sub_std = window.std(axis=0)
    base = max(float(sub_mean.mean()), EPS)
    ipr = (sub_mean.sum() ** 2) / (38.0 * max(float((sub_mean ** 2).sum()), EPS))
    return [
        float(np.median(sub_mean)),
        float(np.percentile(sub_mean, 75) - np.percentile(sub_mean, 25)),
        float(sub_mean.std() / base),
        float(sub_std.mean()),
        float(np.median(sub_std)),
        float(ipr),
        float(window.mean(axis=1).std()),
        float(np.median(rssi)),
        float(np.std(rssi)),
        float(rssi.max() - rssi.min()),
    ]


def e2a_features(window: np.ndarray) -> list[float]:
    z = window / np.maximum(window.mean(axis=0), EPS)
    d = np.diff(z, axis=0)
    feats = _corr_block(d)
    feats += _corr_block(d - np.median(d, axis=1, keepdims=True))
    return feats


def _spectral_block(part: np.ndarray) -> list[float]:
    L = part.shape[0]
    z = part / np.maximum(part.mean(axis=0), EPS)
    zc = z - z.mean(axis=0)
    power = np.abs(np.fft.rfft(zc, axis=0)) ** 2
    freqs = np.fft.rfftfreq(L, d=1.0 / FS_HZ)
    power = power[1:]
    freqs = freqs[1:]
    total = power.sum(axis=0) + EPS
    p = power / total
    entropy = -np.sum(p * np.log(p + EPS), axis=0) / np.log(len(freqs))
    dom = freqs[np.argmax(power, axis=0)]
    low = power[freqs < 3.75].sum(axis=0) / total
    full = np.abs(np.fft.rfft(zc, axis=0)) ** 2
    ac = np.fft.irfft(full, n=L, axis=0)
    ac = ac / np.maximum(ac[0], EPS)
    peak = ac[1:max(2, L // 2)].max(axis=0)
    return [float(entropy.mean()), float(dom.mean()),
            float(low.mean()), float(peak.mean())]


def e2b_features(long_window: np.ndarray) -> list[float]:
    feats: list[float] = []
    for scale in (80, 160, 300):
        part = long_window[-scale:] if len(long_window) >= scale else long_window
        feats += _spectral_block(part)
    return feats


def _process(job: tuple) -> tuple:
    """Worker: one log -> one part file.  Must stay top-level for pickling."""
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
    from build_teacher_extended_features import DataPreprocess, extended_features
    from stage1_teacher_baseline import infer_label, parse_csi_line, recording_group
    from src.extract_extra import e1_features, e2a_features, e2b_features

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
        rssi_hist: deque[float] = deque(maxlen=80)
        long_hist: deque[np.ndarray] | None = None
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parsed = parse_csi_line(line)
                if parsed is None:
                    continue
                if max_frames and frames >= max_frames:
                    break
                frames += 1
                rssi_hist.append(float(parsed[1]))
                with contextlib.redirect_stdout(io.StringIO()):
                    teacher = dp.data_preprocess(parsed[0].tolist())
                window = np.asarray(dp.sw.history, dtype=np.float64)
                if len(window) == 80:
                    if long_hist is None:
                        long_hist = deque((row.copy() for row in window),
                                          maxlen=300)
                    else:
                        long_hist.append(window[-1].copy())
                if len(teacher) == 0:
                    continue
                base = extended_features(
                    np.asarray(teacher, dtype=np.float64), window, 128)
                extra = np.array(
                    e1_features(window, np.asarray(rssi_hist, dtype=np.float64))
                    + e2a_features(window)
                    + e2b_features(np.asarray(long_hist, dtype=np.float64)),
                    dtype=np.float64)
                feats.append(np.concatenate((base, extra)))
        dp.filted_ampl_fd.close()
        elapsed = time.perf_counter() - started
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    x = (np.stack(feats).astype(np.float32) if feats
         else np.empty((0, 160), dtype=np.float32))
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


def _valid_part(part: Path, log_path: str) -> bool:
    """A part can be reused only if it is a complete 160-column cache."""
    try:
        with np.load(part, allow_pickle=True) as data:
            x = data["x"]
            if x.ndim != 2 or x.shape[1] != 160:
                return False
            if len(x) and str(data["files"][0]) != log_path:
                return False
            return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-logs", type=int, default=0)
    parser.add_argument("--force", action="store_true",
                        help="reprocess logs even if a valid part exists")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/features160_all.npz")
    parser.add_argument("--parts-dir", type=Path,
                        default=BASE / "results/full_parts_extra")
    args = parser.parse_args()

    from stage1_teacher_baseline import DATASET, discover_logs
    logs = discover_logs(DATASET)
    if args.max_logs:
        logs = logs[:args.max_logs]

    args.parts_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    jobs = []
    results = []
    for i, path in enumerate(logs):
        idx = i + 1
        part = args.parts_dir / f"part_{idx:02d}.npz"
        if not args.force and _valid_part(part, str(path)):
            with np.load(part, allow_pickle=True) as data:
                windows = int(len(data["x"]))
                frames = int(data["frames"])
            results.append((idx, str(path), windows, frames, 0.0, str(part)))
            print(f"[reuse {idx:02d}/{len(logs):02d}] {Path(path).name}: "
                  f"{windows} windows", flush=True)
            continue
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
    total_windows = sum(r[2] for r in results) or 1
    total_single_core = sum(r[4] for r in results)
    meta = {
        "dataset": str(DATASET.resolve()),
        "logs": len(logs), "feature_count": 160, "max_frames": args.max_frames,
        "workers": args.workers,
        "elapsed_seconds": round(time.time() - started, 2),
        "mean_ms_per_window_single_core": round(
            1000.0 * total_single_core / total_windows, 3),
        "feature_layout": {
            "base": [0, 120], "periodic_summary": [120, 128],
            "E1_signal": [128, 138], "E2a_correlation": [138, 148],
            "E2b_multiscale_spectral": [148, 160],
        },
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
