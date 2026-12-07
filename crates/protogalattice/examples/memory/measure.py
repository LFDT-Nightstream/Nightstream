#!/usr/bin/env python3
"""measure.py -- peak memory and time of the `memory` example, macOS only.

Each run launches the example and samples its physical footprint with `proc_pid_rusage` every
few milliseconds, tagged with the phase the example is in, or `after <phase>` between phases. When the example exits, the
script reads the kernel's lifetime peak footprint from the not yet reaped process, then its
maximum resident set size from `wait4`. That maximum is the metric, as `/usr/bin/time -l` reports
it. The footprint and the phase peaks show where the memory goes. Sampling can miss a phase shorter
than the interval, or a peak between two samples, so the summary marks a phase that got no sample
and prints the lifetime peak footprint beside the phase peaks.

Several binaries run alternately, A B A B, so that drift favours none. A run is an error when it
exits non-zero, passes the memory cap, prints no `benchmark_finished`, its final check rejects, or
its final proof's digest differs from another run's or from `--expect`. Bytes per element divide
the maximum by `F'`'s witness length `m`, which the example reports.

With `--verify PROOF` each run only verifies a final proof that `memory --write` saved, so the
maximum resident set size is the IVC verifier's peak, building its key and reading the proof
included. With `--chain K` each step is K links of the reference chain (`memory --chain`). Each
run also records its CPU time, user and system, from `wait4`.

  cargo build --release -p protogalattice --example memory
  python3 crates/protogalattice/examples/memory/measure.py --steps 2 --runs 5 \\
      --bin base=path/to/memory --bin new=target/release/examples/memory --out run.json
"""
import argparse
import ctypes
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time

LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
RUSAGE_INFO_V4 = 4
# struct rusage_info_v4 is a 16-byte uuid, then 35 uint64 fields (<sys/resource.h>).
RESIDENT, FOOTPRINT, LIFETIME_MAX_FOOTPRINT = 2 + 6, 2 + 7, 2 + 28


def rusage(pid):
    buf = (ctypes.c_uint64 * 37)()
    if LIBC.proc_pid_rusage(pid, RUSAGE_INFO_V4, buf) != 0:
        return None
    return buf


def exited(pid):
    """Whether the child has exited, leaving it unreaped so that its rusage is still readable."""
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None


def label(rec):
    """The label of the samples after a phase record: the phase, or the gap after it."""
    return rec["phase"] if rec["event"] == "phase_started" else f"after {rec['phase']}"


def one_run(binary, steps, cap, interval, extra):
    with tempfile.TemporaryFile() as err:
        start = time.monotonic()
        p = subprocess.Popen([binary, str(steps), *extra], stdout=subprocess.PIPE, stderr=err, text=True)
        records, phase = [], ["start"]

        def read():
            for line in p.stdout:
                rec = json.loads(line)
                records.append(rec)
                if rec["event"] in ("phase_started", "phase_finished"):
                    phase[0] = label(rec)

        reader = threading.Thread(target=read)
        reader.start()
        # A freed buffer can stay in the footprint, so each phase also records where it started.
        peaks, firsts, killed = {}, {}, False
        while not exited(p.pid):
            r = rusage(p.pid)
            # A footprint of zero is the process tearing down, not a measurement.
            if r is not None and r[FOOTPRINT] > 0:
                firsts.setdefault(phase[0], r[FOOTPRINT])
                peaks[phase[0]] = max(peaks.get(phase[0], 0), r[FOOTPRINT])
                if r[FOOTPRINT] > cap and not killed:
                    p.kill()
                    killed = True
            time.sleep(interval)
        final = rusage(p.pid)
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        seconds = time.monotonic() - start
        reader.join()
        err.seek(0)
        stderr = err.read().decode(errors="replace")[-2000:]
    finished = next((r for r in records if r["event"] == "benchmark_finished"), None)
    errors = []
    if killed:
        errors.append(f"killed above the cap of {cap} bytes")
    if p.returncode != 0:
        errors.append(f"exit {p.returncode}: {stderr.strip()}")
    if finished is None:
        errors.append("no benchmark_finished record")
    elif finished["accepted"] is False:
        errors.append("verify_lane_ivc rejected")
    return {
        "max_rss": ru.ru_maxrss,
        "lifetime_max_footprint": final[LIFETIME_MAX_FOOTPRINT] if final is not None else None,
        "seconds": round(seconds, 3),
        "cpu_seconds": round(ru.ru_utime + ru.ru_stime, 3),
        "phase_peak_footprint": peaks,
        "phase_start_footprint": firsts,
        "phases": ["start"] + [label(r) for r in records if r["event"] in ("phase_started", "phase_finished")],
        "phase_seconds": {r["phase"]: r["seconds"] for r in records if r["event"] == "phase_finished"},
        "m": finished and finished["m"],
        "block_cells": finished and finished.get("block_cells"),
        "proof_shake256": finished and finished["proof_shake256"],
        "proof_bytes": finished and finished["proof_bytes"],
        "errors": errors,
    }


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5, help="runs per binary")
    ap.add_argument("--bin", action="append", default=[], help="label=path, repeatable")
    ap.add_argument("--cap-gib", type=float, default=48, help="kill a run whose footprint passes this")
    ap.add_argument("--interval-ms", type=float, default=5)
    ap.add_argument("--expect", help="the final proof's digest every run must give")
    ap.add_argument("--verify", metavar="PROOF", help="verify this saved final proof instead of proving")
    ap.add_argument("--chain", type=int, metavar="K", help="K links of the reference chain per step")
    ap.add_argument("--out", help="write the full record here as JSON")
    a = ap.parse_args()
    bins = dict(b.split("=", 1) for b in a.bin) or {"current": "target/release/examples/memory"}
    record = {
        "schema": 4, "steps": a.steps, "verify": a.verify, "chain": a.chain,
        "commit": git("rev-parse", "HEAD"),
        "dirty": git("status", "--porcelain").splitlines(), "machine": os.uname().machine,
        "binaries": {k: {"path": v, "sha256": hashlib.sha256(open(v, "rb").read()).hexdigest()}
                     for k, v in bins.items()},
        "runs": {k: [] for k in bins},
    }
    extra = (["--chain", str(a.chain)] if a.chain else []) + (["--verify", a.verify] if a.verify else [])
    for i in range(a.runs):
        for label, path in bins.items():
            r = one_run(path, a.steps, int(a.cap_gib * 2**30), a.interval_ms / 1000, extra)
            record["runs"][label].append(r)
            print(f"{label} run {i + 1}: max RSS {r['max_rss'] / 2**20:.1f} MiB, {r['seconds']} s"
                  + (f", errors {r['errors']}" if r["errors"] else ""), file=sys.stderr)
    digests = {r["proof_shake256"] for runs in record["runs"].values() for r in runs}
    if a.expect:
        digests.add(a.expect)
    mismatch = len(digests) > 1
    summary = {}
    for label, runs in record["runs"].items():
        rss = [r["max_rss"] for r in runs]
        phases = list(dict.fromkeys(p for r in runs for p in r["phases"]))
        lifetime = [r["lifetime_max_footprint"] for r in runs if r["lifetime_max_footprint"] is not None]
        summary[label] = {
            "median_max_rss": statistics.median(rss), "min_max_rss": min(rss), "max_max_rss": max(rss),
            "bytes_per_element": round(statistics.median(rss) / runs[0]["m"], 1) if runs[0]["m"] else None,
            "median_seconds": statistics.median(r["seconds"] for r in runs),
            "median_lifetime_max_footprint": statistics.median(lifetime) if lifetime else None,
            # A phase shorter than the sampling interval may get no sample in some runs: None when
            # it got none in any, else the median over the runs that sampled it.
            "median_phase_footprint": {
                p: [statistics.median(v) if (v := [r[key][p] for r in runs if p in r[key]]) else None
                    for key in ("phase_start_footprint", "phase_peak_footprint")]
                for p in phases},
            "phase_runs_sampled": {p: sum(p in r["phase_peak_footprint"] for r in runs) for p in phases},
            "errors": sum(len(r["errors"]) for r in runs) + (len(runs) if mismatch else 0),
            "runs_finished": sum(r["proof_shake256"] is not None for r in runs),
        }
    record["summary"] = summary
    record["proof_shake256"] = sorted(d for d in digests if d)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(record, f, indent=1)
    for label, s in summary.items():
        print(f"{label}: median max RSS {s['median_max_rss'] / 2**20:.1f} MiB "
              f"(range {s['min_max_rss'] / 2**20:.1f} to {s['max_max_rss'] / 2**20:.1f}), "
              f"{s['bytes_per_element']} B per element, {s['median_seconds']} s, "
              f"{s['runs_finished']} of {len(record['runs'][label])} runs finished, errors {s['errors']}")
        runs = len(record["runs"][label])
        for p, (first, peak) in s["median_phase_footprint"].items():
            sampled = s["phase_runs_sampled"][p]
            if peak is None:
                if not p.startswith("after "):
                    print(f"  {p}: not sampled, shorter than the {a.interval_ms:g} ms interval")
                continue
            print(f"  {p}: footprint {first / 2**20:.1f} MiB at the start, {peak / 2**20:.1f} MiB at the peak"
                  + (f" (sampled in {sampled} of {runs} runs)" if sampled < runs else ""))
        if s["median_lifetime_max_footprint"] is not None:
            print(f"  lifetime peak footprint {s['median_lifetime_max_footprint'] / 2**20:.1f} MiB; a phase "
                  f"peak below it means the peak fell between samples")
    print(f"final proof digests: {record['proof_shake256']}" + ("  MISMATCH" if mismatch else ""))
    sys.exit(1 if mismatch or any(s["errors"] for s in summary.values()) else 0)


if __name__ == "__main__":
    main()
