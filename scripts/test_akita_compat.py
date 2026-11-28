"""Check six compressed memory proofs across CPU, Metal and the previous Akita protocol.

Run python3 scripts/test_akita_compat.py on an Apple Metal host. On other hosts,
pass --cpu-only to run just the CPU comparison. Both verifiers run on the CPU.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
STOCK = "cdc29e826bb167fa58d9a14425693503f149b892"
AKITA = "d50f700fb1a292395a717cef0e6f437c7ce2cdb1"
UPSTREAM = f"git+https://github.com/LayerZero-Labs/akita.git?rev={AKITA}#{AKITA}"


def stock_checkout(destination):
    subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", ROOT, destination], check=True)
    has_stock = subprocess.run(["git", "cat-file", "-e", STOCK + "^{commit}"], cwd=destination,
                               stderr=subprocess.DEVNULL)
    if has_stock.returncode:
        subprocess.run(["git", "fetch", "--quiet", "--depth", "1",
                        "https://github.com/LFDT-Nightstream/Nightstream.git", STOCK], cwd=destination, check=True)
    subprocess.run(["git", "checkout", "--quiet", "--detach", STOCK], cwd=destination, check=True)
    examples = destination / "crates/nightstream/examples"
    examples.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "crates/nightstream/tests/akita_compat/driver.rs", examples / "akita_compat.rs")


def build(cargo, source, target, *, reference=False, metal=False):
    features = ["--features", "nightstream/metal"] if metal else []
    graph = json.loads(subprocess.check_output([cargo, "metadata", "--locked", "--format-version", "1", *features],
                                               cwd=source))
    packages = {p["id"]: p for p in graph["packages"]}
    if reference:
        akita_sources = {p["source"] for p in packages.values() if p["name"].startswith("akita-")}
        if akita_sources != {UPSTREAM}:
            raise ValueError(f"unexpected reference Akita sources: {akita_sources}")
    else:
        check_runtime_dependencies(graph, packages)
    lines = subprocess.check_output([cargo, "build", "--release", "--locked", "-p", "nightstream",
                                     "--example", "akita_compat", "--target-dir", target,
                                     "--message-format=json-render-diagnostics", *features], cwd=source)
    executable, = (m["executable"] for m in map(json.loads, lines.splitlines())
                   if m.get("executable") and m["target"]["name"] == "akita_compat")
    return executable


def check_runtime_dependencies(graph, packages):
    edges = {n["id"]: {d["name"]: d["pkg"] for d in n["deps"]
                      if any(k["kind"] is None for k in d["dep_kinds"])} for n in graph["resolve"]["nodes"]}
    api, = (p for p in graph["workspace_members"] if packages[p]["name"] == "nightstream")
    deps = edges[edges[api]["ns_compress"]]
    vendor = ROOT / "vendor/akita"
    pins = json.loads((vendor / "pins.json").read_text())
    roots = {
        "prover": {"akita_pcs": "akita-pcs", **{f"prover_akita_{n}": f"akita-{n}" for n in ("config", "params", "types")}},
        "verifier": {f"akita_{n}": f"akita-{n}" for n in ("verifier", "params", "config", "types", "serialization")},
    }
    upstream_leaves = {"akita-algebra", "akita-error", "akita-serialization"}
    for role, aliases in roots.items():
        pending = []
        for alias, expected in aliases.items():
            package = deps[alias]
            if packages[package]["name"] != expected:
                raise ValueError(f"mismatched {role} dependency for {alias}: {package}")
            pending.append(package)
        pin = pins[role]
        source = f"git+{pin['url']}?rev={pin['base']}#{pin['base']}"
        seen = set()
        while pending:
            package = pending.pop()
            if package in seen:
                continue
            seen.add(package)
            dep = packages[package]
            name = dep["name"]
            if name.startswith("akita-"):
                if name in upstream_leaves:
                    valid = dep["source"] == source
                else:
                    valid = dep["source"] is None and Path(dep["manifest_path"]) == vendor / role / name / "Cargo.toml"
                if not valid:
                    raise ValueError(f"unexpected {role} dependency: {package}")
            pending.extend(edges[package].values())


def run(binary, command, directory):
    subprocess.run([binary, command, directory], check=True, timeout=300)


def compare(cargo, stock, target, temp, engines):
    receiver = build(cargo, stock, target / "reference", reference=True)
    original = temp / "original"
    original.mkdir()
    run(receiver, "cpu", original)
    run(receiver, "verify", original)
    for engine in engines:
        candidate = build(cargo, ROOT, target / "candidate", metal=(engine == "metal"))
        proofs = temp / engine
        proofs.mkdir()
        run(candidate, engine, proofs)
        run(candidate, "verify", proofs)
        run(candidate, "reject", original)
        run(receiver, "reject", proofs)
        if engine == "metal":
            for index in range(6):
                name = f"{index}.proof"
                if (temp / "cpu" / name).read_bytes() != (proofs / name).read_bytes():
                    raise ValueError(f"Metal and CPU disagree on {name}")
        print(f"{engine}: six verified proofs. Both versions rejected the other version's proofs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Reference Nightstream {STOCK}, upstream Akita {AKITA}.")
    parser.add_argument("--check-pins", action="store_true", help="check the default Cargo graph and source fingerprint")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target/akita-compat")
    parser.add_argument("--cargo", default="cargo", help="Cargo or a wrapper executable")
    args = parser.parse_args()
    subprocess.run([sys.executable, ROOT / "scripts/vendor_akita.py", "check"], check=True)
    if args.check_pins:
        graph = json.loads(subprocess.check_output([args.cargo, "metadata", "--locked", "--format-version", "1"], cwd=ROOT))
        check_runtime_dependencies(graph, {p["id"]: p for p in graph["packages"]})
        sys.exit(0)
    if not args.cpu_only and sys.platform != "darwin":
        parser.error("Metal requires macOS. Use --cpu-only to check the CPU prover.")
    with TemporaryDirectory(prefix="nightstream-proof-") as directory:
        temp = Path(directory)
        stock = temp / "stock"
        stock_checkout(stock)
        compare(args.cargo, stock, args.target_dir.resolve(), temp, ["cpu"] if args.cpu_only else ["cpu", "metal"])
