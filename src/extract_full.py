#!/usr/bin/env python3
"""Parallel full-frame extraction of the teacher 41-D features plus the
120/128-D temporal extension, for every labelled log.

The course ``DataPreprocess`` object is stateful (Hampel history + sliding
window), so each log is processed in its own worker process, exactly as the
single-threaded builder does.  Each worker runs in a private temporary
directory because the course class appends a ``filted_ampl_log_*.csv`` file to
the current working directory.

Outputs one ``part_XX.npz`` per log under ``results/full_parts`` so a
crashed run can resume, then assembles a single compressed cache.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))


def _process(job: tuple) -> tuple:
    """Worker: one log -> one part file.  Must stay top-level for pickling."""
    (idx, path_str, feature_count, max_frames, out_dir) = job

    import contextlib
    import io
    import os
    import shutil
    import sys
    import time
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from build_teacher_extended_features import DataPreprocess, extended_features
    from stage1_teacher_baseline import infer_label, parse_csi_line, recording_group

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
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parsed = parse_csi_line(line)
                if parsed is None:
                    continue
                if max_frames and frames >= max_frames:
                    break
                frames += 1
                with contextlib.redirect_stdout(io.StringIO()):
                    teacher = dp.data_preprocess(parsed[0].tolist())
                if len(teacher) == 0:
                    continue
                window = np.asarray(dp.sw.history, dtype=np.float64)
                feats.append(extended_features(
                    np.asarray(teacher, dtype=np.float64), window, feature_count))
        dp.filted_ampl_fd.close()
        elapsed = time.perf_counter() - started
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    x = (np.stack(feats).astype(np.float32) if feats
         else np.empty((0, feature_count), dtype=np.float32))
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
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--feature-count", type=int, choices=(120, 128), default=128)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/full_parts/features128_all.npz")
    parser.add_argument("--parts-dir", type=Path,
                        default=BASE / "results/full_parts")
    parser.add_argument("--verify-file", type=Path, default=None,
                        help="process one log only and compare with teacher41 cache")
    parser.add_argument("--max-logs", type=int, default=0)
    args = parser.parse_args()

    from stage1_teacher_baseline import DATASET, discover_logs
    logs = discover_logs(DATASET)
    if args.max_logs:
        logs = logs[:args.max_logs]
    if args.verify_file is not None:
        logs = [args.verify_file]

    args.parts_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    jobs = [(i + 1, str(path), args.feature_count, args.max_frames,
             str(args.parts_dir)) for i, path in enumerate(logs)]
    results = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {pool.submit(_process, job): job for job in jobs}
        for future in as_completed(futures):
            idx, path, windows, frames, elapsed, part = future.result()
            results.append((idx, path, windows, frames, elapsed, part))
            print(f"[{len(results):02d}/{len(jobs):02d}] {Path(path).name}: "
                  f"{frames} frames -> {windows} windows ({elapsed:.1f}s)",
                  flush=True)
    results.sort()

    parts = [Path(r[5]) for r in results]
    meta = {
        "dataset": str(DATASET.resolve()),
        "logs": len(logs), "feature_count": args.feature_count,
        "max_frames": args.max_frames, "workers": args.workers,
        "elapsed_seconds": round(time.time() - started, 2),
        "per_log": [{"file": r[1], "windows": r[2], "frames": r[3]} for r in results],
    }
    if args.verify_file is not None:
        ref = BASE / "results/baseline/teacher_baseline/teacher41.npz"
        with np.load(parts[0], allow_pickle=True) as new, np.load(ref, allow_pickle=True) as old:
            mask = old["files"] == str(args.verify_file)
            old_x = old["x"][mask]
            new_x = new["x"][:, :41]
            ok = (old_x.shape == new_x.shape
                  and np.allclose(old_x, new_x, rtol=0, atol=1e-6)
                  and np.array_equal(old["y"][mask], new["y"])
                  and np.array_equal(old["groups"][mask], new["groups"]))
        print(json.dumps({"verify_ok": bool(ok), "reference_windows": int(mask.sum()),
                          "new_windows": int(len(new_x))}, ensure_ascii=False))
        return 0 if ok else 1

    assembled = assemble(parts, args.output)
    meta.update(assembled)
    meta["output"] = str(args.output)
    meta["versions"] = {"numpy": np.__version__,
                        "python": sys.version.split()[0]}
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "per_log"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
