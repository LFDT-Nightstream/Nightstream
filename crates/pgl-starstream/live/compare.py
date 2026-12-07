"""Measure fresh live Starstream creates with one warmed prover per backend."""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import signal
import statistics
import subprocess
import time
from pathlib import Path

PGL = Path(__file__).resolve().parents[3]
DEFAULT_KEY_CACHE_MIB = 896
DEFAULT_PREPARED_KEY_BYTES = 939_515_472
TESTS = {
    "pgl": "benchmark_live_pgl_create",
    "superneo": "benchmark_live_superneo_create",
}
PROOFS = {
    "pgl": (82534, "d53c6b1bf203c937176e87cfb1d3e13e5b86ce94a02e3c4cdb62f3856a3e644b"),
    "superneo": (313339, "938304309bfc82d1f367603da8f47eda819f4fcfbab7387154aadd5f1da042db"),
}
AUTOMATIC_PROOF = (76173, "bfa9edc012ff7ddd60643ca1fd0cfee0ccba715497ef619bd3f98735cf0a3ffb")
PGL_TRANSACTIONS = {
    "small": (82783, "682346cbe6cb4cb2eec50629808256d129d85619846c01f2ba9aa882acb2c642"),
    "automatic": (76422, "906c5f0a325aadcf01f006c65824d7c402256fafe8e1ac1f856810762fc9fef4"),
}
COMMITMENT = "[5384281537164676387, 11568285322027272482, 11252177859309201766, 10861613556856017902]"


def build(star, engine):
    features = "pgl-proving"
    if engine == "metal":
        features += ",starstream-proving-runtime/metal"
    args = ["cargo", "test", "--locked", "--release", "-p", "starstream-ledger", "--features",
            features, "--test", "proving", "--no-run", "--message-format=json-render-diagnostics"]
    env = dict(os.environ, CARGO_PROFILE_RELEASE_LTO="thin")
    env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
    out = subprocess.check_output(args, cwd=star, env=env, text=True)
    binary, = [item["executable"] for item in map(json.loads, out.splitlines())
               if item.get("executable") and item["target"]["name"] == "proving"]
    return Path(binary)


def read_run(log, side, count, engine=None, preset="default", profile="small"):
    raw = log.read_text()
    if "test result: ok. 1 passed; 0 failed;" not in raw:
        raise ValueError(f"{log}: the selected integration test did not pass")
    names = ["cold"] + [f"warm{i}" for i in range(1, count + 1)]
    ids = re.findall(rf"^LIVE_CREATE identity backend={side} pass=(\w+) commitment=(.*)$", raw, re.M)
    if [name for name, _ in ids] != names or len({value for _, value in ids}) != 1:
        raise ValueError(f"{log}: capture identity changed or a capture is missing")
    identity = ids[0][1]
    if not identity.startswith(COMMITMENT + " roots="):
        raise ValueError(f"{log}: fixture commitment changed")
    proofs = re.findall(rf"^LIVE_CREATE proof_digest backend={side} pass=(\w+) sha256=(\w+)$", raw, re.M)
    proof_sizes = re.findall(rf"^LIVE_CREATE totals backend={side} pass=(\w+) .*? ledger_proof_bytes=(\d+)$", raw, re.M)
    automatic = side == "pgl" and profile == "automatic"
    size, digest = AUTOMATIC_PROOF if automatic else PROOFS[side]
    if proofs != [(name, digest) for name in names] or proof_sizes != [(name, str(size)) for name in names]:
        raise ValueError(f"{log}: submitted proof differs across captures or from the pinned fixture")
    if side == "pgl":
        geometry = re.findall(r"^PGL_AUTOMATIC pass=(\w+) rom_bits=(\d+) ram_bits=(\d+) "
                              r"slots=(\d+) max_segments=(\d+) sizing_ns=(\d+)$", raw, re.M)
        if automatic:
            if ([row[0] for row in geometry] != names or len({row[1:5] for row in geometry}) != 1):
                raise ValueError(f"{log}: missing or inconsistent automatic geometry")
        elif geometry:
            raise ValueError(f"{log}: expected fixed Small geometry")
        artifacts = re.findall(
            r"^PGL_JOINT_ARTIFACT pass=(\w+) profiles=\[Small, Small\] joint_bytes=([1-9]\d*) "
            r"standalone_count=0 prepared_key_bytes=(\d+) ledger_bytes=(\d+) transaction_sha256=([0-9a-f]{64})$",
            raw, re.M)
        checks = ("PGL_AUTOMATIC_CHECKS altered_envelopes_rejected=6" if automatic
                  else "PGL_SMALL_CHECKS altered_envelopes_rejected=5")
        if ([row[0] for row in artifacts] != names or len({row[1:] for row in artifacts}) != 1 or
                checks not in raw.splitlines()):
            raise ValueError(f"{log}: joint transaction or its rejection controls changed")
        tx_size, tx_hash = int(artifacts[0][3]), artifacts[0][4]
        if (tx_size, tx_hash) != PGL_TRANSACTIONS[profile]:
            raise ValueError(f"{log}: {profile} transaction differs from the pinned fixture")
        if preset == "m5-ultra":
            receipt = f"PGL_DIRECT_OPENING runs=3 witness_vars={23 if automatic else 24}"
            dispatches = re.findall(rf"^({receipt})$|^(PGL_JOINT_ARTIFACT pass=\w+)", raw, re.M)
            if dispatches != [event for name in names for event in ((receipt, ""), ("", f"PGL_JOINT_ARTIFACT pass={name}"))]:
                raise ValueError(f"{log}: missing completed single-group Akita opening for a capture")
    else:
        if engine is not None:
            expected_engine = {"cpu": "Optimized", "metal": "Metal"}[engine]
            if f"LIVE_CREATE engine={expected_engine}" not in raw.splitlines():
                raise ValueError(f"{log}: SuperNeo did not select {expected_engine}")
        selected = re.findall(r"^LIVE_CREATE run backend=superneo pass=(\w+) coroutine=(\S+) size=(\S+) ", raw, re.M)
        if selected != [(name, role, "Small") for name in names for role in ("Coord(1)", "Utxo(0)")]:
            raise ValueError(f"{log}: expected both SuperNeo WASM jobs to use Small")
    rows = [dict(field.split("=", 1) for field in line.split()[2:])
            for line in raw.splitlines() if line.startswith("LIVE_CREATE totals ") and f"backend={side} " in line]
    if [row["pass"] for row in rows] != names:
        raise ValueError(f"{log}: warm timing count is inconsistent")
    cold, *rows = rows
    ns = [int(row["through_first_verify_ns"]) for row in rows]
    if any(total < int(row["capture_ns"]) + int(row["first_verify_ns"]) for total, row in zip(ns, rows)):
        raise ValueError(f"{log}: total excludes capture or first verification")
    physical = re.search(r"(\d+)\s+peak memory footprint", raw)
    if physical:
        metric, peak = "peak_physical_footprint_bytes", int(physical[1])
    else:
        linux = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", raw)
        if not linux:
            raise ValueError(f"{log}: missing process memory measurement")
        metric, peak = "peak_rss_bytes", 1024 * int(linux[1])
    result = {"cold_create": cold, "warm_creates": rows, "median_s": statistics.median(ns) / 1e9,
              "range_s": [min(ns) / 1e9, max(ns) / 1e9], metric: peak,
              "ledger_proof_bytes": size, "sha256": digest}
    if side == "pgl":
        result.update(joint_bytes=int(artifacts[0][1]), prepared_key_bytes=int(artifacts[0][2]),
                      transaction_bytes=tx_size, transaction_sha256=tx_hash)
        if automatic:
            result["geometry"] = dict(zip(("rom_bits", "ram_bits", "slots", "max_segments"), map(int, geometry[0][1:5])))
            result["sizing_ns"] = {row[0]: int(row[5]) for row in geometry}
    return identity, result


def ready(proc, gate, index, log):
    deadline = time.monotonic() + 600
    while not (gate / f"{index}.ready").exists():
        if proc.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"create {index} did not become ready; see {log}")
        time.sleep(.05)


def wait_for_external_cpu(groups):
    started = time.monotonic()
    consecutive = 0
    while True:
        processes = subprocess.check_output(["ps", "-Ao", "pcpu=,pgid=,comm="], text=True)
        rows = (line.split(None, 2) for line in processes.splitlines())
        cpu = sum(float(pct) for pct, group, command in rows if int(group) not in groups and Path(command).name != "ps")
        consecutive = consecutive + 1 if cpu <= 300 else 0
        waited = time.monotonic() - started
        if consecutive >= 2 or waited >= 15:
            return {"external_cpu_pct": cpu, "wait_s": waited, "quiet": consecutive >= 2}
        time.sleep(.5)


def verify_export(binary, star, directory, count, shared_env, result):
    public_tx = directory / "create-transaction.cbor"
    tx_size = result["transaction_bytes"]
    tx_hash = result["transaction_sha256"]
    passes = ["cold"] + [f"warm{i}" for i in range(1, count + 1)]
    wire_paths = [public_tx] + [directory / f"{name}-transaction.cbor" for name in passes]
    for path in wire_paths:
        wire = path.read_bytes()
        if len(wire) != tx_size or hashlib.sha256(wire).hexdigest() != tx_hash:
            raise ValueError(f"{path}: exported transaction differs from the measured transaction")
    submitted = (directory / "submitted-proof.cbor").read_bytes()
    if (len(submitted), hashlib.sha256(submitted).hexdigest()) != (result["ledger_proof_bytes"], result["sha256"]):
        raise ValueError("exported submitted proof differs from the measured proof")
    log = directory / "public-verification.log"
    with log.open("w") as stream:
        subprocess.run([str(binary), "live_create::verify_exported_joint_create", "--exact", "--ignored", "--nocapture"],
                       check=True, cwd=star / "starstream-ledger", env=dict(shared_env, PGL_TEST_TRANSACTION=str(public_tx)),
                       stdout=stream, stderr=subprocess.STDOUT)
    raw = log.read_text()
    record = (f"JOINT_INDEPENDENT_VERIFY total_bytes={tx_size} submitted_bytes={len(submitted)} "
              f"transaction_sha256={tx_hash} prepared_key_bytes=0")
    if result["profile"] == "automatic" and "PGL_AUTOMATIC_CHECKS altered_circuit_and_source_rejected=2" not in raw.splitlines():
        raise ValueError(f"{log}: missing altered automatic statement checks")
    if "test result: ok. 1 passed; 0 failed;" not in raw or record not in raw.splitlines():
        raise ValueError(f"{log}: missing independent verification of the exported transaction")


def run(binary, star, directory, sides, count, key_cache_mib=None, engine="cpu", preset="default", profile="small"):
    timer = "-l" if platform.system() == "Darwin" else "-v"
    key_budget_bytes = (key_cache_mib * 2**20 if key_cache_mib is not None
                        else int(os.environ.get("PGL_TEST_KEY_BUDGET_BYTES", DEFAULT_KEY_CACHE_MIB * 2**20)))
    if key_budget_bytes < 0:
        raise ValueError("the prepared key budget must be nonnegative")
    profiles = {side: "small" if side == "pgl-small" else profile for side in sides if side != "superneo"}
    if "small" in profiles.values() and (not os.environ.get("PGL_LIVE_SMALL") or "PGL_LIVE_MEDIUM" in os.environ):
        raise ValueError("set PGL_LIVE_SMALL to the updated Small package, and unset PGL_LIVE_MEDIUM")
    shared_env = {key: value for key, value in os.environ.items() if not key.startswith(("PGL_", "NS_"))}
    for name in ("PGL_LIVE_FPRIME", "PGL_LIVE_INTERLEAVING"):
        shared_env[name] = str(Path(os.environ[name]).resolve())
    profile_env = {name: {"PGL_LIVE_WASM_PROFILE": name} for name in profiles.values()}
    emitter_digest = None
    if "automatic" in profiles.values():
        cache = Path(shared_env["PGL_LIVE_INTERLEAVING"]).parent / "automatic"
        emitter = PGL / "formal/.lake/build/bin/pgl-memory-package"
        profile_env["automatic"]["PGL_LIVE_AUTOMATIC_DIR"] = str(Path(os.getenv("PGL_LIVE_AUTOMATIC_DIR", cache)).resolve())
        emitter = Path(os.getenv("PGL_LIVE_MEMORY_EMITTER", emitter)).resolve()
        profile_env["automatic"]["PGL_LIVE_MEMORY_EMITTER"] = str(emitter)
        emitter_digest = hashlib.sha256(emitter.read_bytes()).hexdigest()
    if "small" in profiles.values():
        profile_env["small"]["PGL_LIVE_SMALL"] = str(Path(os.environ["PGL_LIVE_SMALL"]).resolve())
    if preset == "m5-ultra":
        settings = json.loads(Path(__file__).with_name("m5-ultra.json").read_text())
    else:
        settings = {key: value for key, value in os.environ.items()
                    if key.startswith("PGL_") and not key.startswith(("PGL_LIVE_", "PGL_TEST_", "PGL_PROFILE_"))}
    executable_digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    directory.mkdir(parents=True)
    workers = {}
    try:
        with contextlib.ExitStack() as stack:
            for side in sides:
                gate, log = directory / side, directory / f"{side}.log"
                gate.mkdir()
                env = dict(shared_env, LC_ALL="C", PGL_PROFILE_GATE_DIR=str(gate), PGL_PROFILE_REPEATS=str(count))
                if side in profiles:
                    env.update(profile_env[profiles[side]])
                    env.update(settings)
                    if preset == "m5-ultra":
                        env["PGL_METAL_RECEIPT"] = "1"
                    env["PGL_TEST_EXPORT_WIRE"] = str(gate if side == "pgl-small" else directory)
                    env["PGL_TEST_KEY_BUDGET_BYTES"] = str(key_budget_bytes)
                else:
                    env["PGL_SUPERNEO_ENGINE"] = engine
                backend = "pgl" if side in profiles else side
                proc = subprocess.Popen(["/usr/bin/time", timer, str(binary), "live_create::" + TESTS[backend],
                                         "--exact", "--ignored", "--nocapture"], env=env, cwd=star / "starstream-ledger",
                                        stdout=stack.enter_context(log.open("w")), stderr=subprocess.STDOUT, start_new_session=True)
                workers[side] = (proc, gate, log)
                ready(proc, gate, 1, log)
            order, dispatch = [], []
            for i in range(1, count + 1):
                for side in (sides if i % 2 else sides[::-1]):
                    proc, gate, log = workers[side]
                    if preset == "m5-ultra":
                        load = wait_for_external_cpu({p.pid for p, _, _ in workers.values()})
                        dispatch.append({"pass": i, "backend": side, **load})
                    (gate / f"{i}.go").touch()
                    if i < count:
                        ready(proc, gate, i + 1, log)
                    elif proc.wait(timeout=600) != 0:
                        raise RuntimeError(f"{side} failed; see {log}")
                    order.append([i, side])
    finally:
        for proc, _, _ in workers.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    runs, identities = {}, set()
    for side, (_, _, log) in workers.items():
        backend = "pgl" if side in profiles else side
        selected = profiles.get(side, "small")
        identity, runs[side] = read_run(log, backend, count, engine, preset, selected)
        if side in profiles:
            prepared = runs[side]["prepared_key_bytes"]
            default_budget = key_budget_bytes == DEFAULT_KEY_CACHE_MIB * 2**20
            if prepared > key_budget_bytes or (selected == "small" and default_budget and prepared != DEFAULT_PREPARED_KEY_BYTES):
                raise ValueError(f"{log}: unexpected prepared key size {prepared} for budget {key_budget_bytes}")
            runs[side].update(key_budget_bytes=key_budget_bytes, profile=selected, preset=preset)
            if preset == "m5-ultra":
                runs[side]["settings"] = settings
            export_dir = directory / side if side == "pgl-small" else directory
            verify_export(binary, star, export_dir, count, {**shared_env, **profile_env[selected]}, runs[side])
        identities.add(identity)
    if len(identities) != 1:
        raise ValueError("the backends proved different transactions")
    if "superneo" in sides:
        runs["superneo"]["engine"] = engine
    checkouts = {"ProtogaLattice": PGL, "Starstream": star}
    revisions = {name: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
                 for name, path in checkouts.items()}
    superneo_sources = re.findall(
        r'^name = "nightstream"\nversion = "[^"]+"\nsource = "git\+[^"]+#([0-9a-f]{40})"$',
        (star / "Cargo.lock").read_text(), re.M)
    if len(superneo_sources) != 1:
        raise ValueError("expected one locked SuperNeo Git revision")
    revisions["SuperNeo"] = superneo_sources[0]
    if hashlib.sha256(binary.read_bytes()).hexdigest() != executable_digest:
        raise ValueError("the benchmark executable changed during measurement")
    result = {"profile": profile, "identity": identity, "host": platform.node(), "platform": platform.platform(),
              "checkout_revisions": revisions, "warm_samples_per_backend": count, "commitment": COMMITMENT,
              "executable_sha256": executable_digest, "order": order, "backends": runs}
    result["adapter_sha256"] = hashlib.sha256(Path(__file__).with_name("starstream-live.patch").read_bytes()).hexdigest()
    if emitter_digest is not None:
        result["memory_emitter_sha256"] = emitter_digest
    if dispatch:
        result["dispatch"] = dispatch
    (directory / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    for side, data in runs.items():
        metric = next(k for k in data if k.startswith("peak_"))
        print(f"{side}: {data['median_s']:.3f} s median, {data[metric] / 2**30:.3f} GiB {metric.removesuffix('_bytes')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory for raw logs and measurements.json")
    parser.add_argument("--starstream", type=Path, default=PGL.parent / "Starstream")
    parser.add_argument("--binary", type=Path, help="already built Starstream proving integration test executable")
    parser.add_argument("--runs", type=int, default=2, help="timed warm captures per backend")
    parser.add_argument("--key-cache-mib", type=int, help=f"prepared public key budget in MiB (default: PGL_TEST_KEY_BUDGET_BYTES or {DEFAULT_KEY_CACHE_MIB} MiB)")
    parser.add_argument("--profile", choices=("small", "automatic"), default="automatic",
                        help="PGL WASM memory geometry for the live create")
    parser.add_argument("--pgl-preset", choices=("default", "m5-ultra"), default="default",
                        help="use the measured Apple M5 Ultra proving configuration")
    parser.add_argument("--superneo-engine", choices=("cpu", "metal"),
                        help="SuperNeo prover for the comparison; Metal requires Apple hardware")
    parser.add_argument("--compare", action="store_true", help="include SuperNeo in the final alternating run")
    parser.add_argument("--against-small", action="store_true",
                        help="alternate automatic with fixed Small in the same executable")
    args = parser.parse_args()
    if args.against_small and args.profile != "automatic":
        parser.error("--against-small needs --profile automatic")
    if args.runs < 1 or args.directory.exists():
        parser.error("choose a positive run count and a new output directory")
    if args.key_cache_mib is not None and args.key_cache_mib < 0:
        parser.error("--key-cache-mib must be nonnegative")
    if args.pgl_preset == "m5-ultra" and (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        parser.error("--pgl-preset m5-ultra requires Apple Silicon")
    engine = args.superneo_engine or ("metal" if args.pgl_preset == "m5-ultra" else "cpu")
    star = args.starstream.resolve()
    sides = ["pgl"]
    if args.against_small:
        sides.append("pgl-small")
    if args.compare:
        sides.append("superneo")
    run((args.binary or build(star, engine)).resolve(), star, args.directory.resolve(),
        sides, args.runs, args.key_cache_mib, engine, args.pgl_preset, args.profile)
