"""Convert files in worker processes.

Plugins are native code running someone else's preset: they can crash or hang. A dead or stuck
worker costs one file, gets replaced, and the batch carries on. Workers also point their stdout
at stderr, so chatter printed by a plugin cannot corrupt `--json` output.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import replace
from multiprocessing.connection import wait
from pathlib import Path

from .engine import Context, Options, Result, convert_file


def _worker(conn, opts: Options) -> None:
    os.dup2(2, 1)
    ctx = Context()
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            return
        if job is None:
            return
        index, path, failure = job
        try:
            if failure is None:
                results = convert_file(Path(path), opts, ctx)
            else:
                results = _without_plugin(path, opts, ctx, failure)
        except BaseException as exc:  # noqa: BLE001 - the parent must always get an answer
            results = [Result(path, Path(path).stem, "unknown", error=f"{type(exc).__name__}: {exc}")]
        try:
            conn.send((index, results))
        except (OSError, ValueError):
            return


def _without_plugin(path: str, opts: Options, ctx: Context, failure: str) -> list[Result]:
    """Second try after the plugin hung or crashed: translate the file alone, and say so."""
    results = convert_file(Path(path), replace(opts, use_plugins=False, plugin=None, method="auto"), ctx)
    for r in results:
        if r.doc:
            r.approximated.append({"field": "plugin", "note": f"translated without the plugin: {failure}"})
            r.status = "approx"
        else:
            r.error = f"{failure}; without the plugin: {r.error}"
    return results


class _Slot:
    def __init__(self, opts: Options, ctx):
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(child, opts), daemon=True)
        self.process.start()
        child.close()
        self.job: tuple[int, str, str | None] | None = None
        self.started = 0.0

    def give(self, job: tuple[int, str, str | None]) -> None:
        self.job, self.started = job, time.monotonic()
        self.conn.send(job)

    def stop(self) -> None:
        try:
            if self.job is None:
                self.conn.send(None)
                self.process.join(2)
        except OSError:
            pass
        if self.process.is_alive():
            self.process.kill()
        self.conn.close()


def run(files: list[str], opts: Options, jobs: int = 1, timeout: float = 600.0):
    """Yields (index, path, results) as files finish."""
    ctx = mp.get_context("spawn")
    # One maths thread per worker: the matrices are small, and OpenBLAS's idle spinning otherwise
    # starves Vital's renderer and roughly doubles the time per preset. Inherited by the workers.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    queue = [(i, f, None) for i, f in enumerate(files)][::-1]
    can_retry = opts.method == "auto" and (opts.use_plugins or opts.plugin is not None)
    slots = [_Slot(opts, ctx) for _ in range(max(1, min(jobs, len(files))))] if files else []
    try:
        while queue or any(s.job for s in slots):
            for s in slots:
                if s.job is None and queue:
                    s.give(queue.pop())
            busy = [s for s in slots if s.job]
            ready = wait([s.conn for s in busy], timeout=1.0)
            for i, s in enumerate(slots):
                if s.job is None:
                    continue
                index, path, failure = s.job
                error = None
                if s.conn in ready:
                    try:
                        index, results = s.conn.recv()
                        s.job = None
                        yield index, path, results
                        continue
                    except (EOFError, OSError):
                        error = "the converter crashed on this file (usually the plugin rejecting it)"
                elif time.monotonic() - s.started > timeout:
                    error = f"gave up after {timeout:.0f} s"
                elif not s.process.is_alive():
                    error = "the converter crashed on this file"
                if error:
                    s.job = None
                    s.stop()
                    slots[i] = _Slot(opts, ctx)
                    if can_retry and failure is None:
                        queue.append((index, path, error))
                    else:
                        yield index, path, [Result(path, Path(path).stem, "unknown", error=error)]
    finally:
        for s in slots:
            s.job = None if not s.process.is_alive() else s.job
            s.stop()
