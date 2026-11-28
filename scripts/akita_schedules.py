"""Generate the shipped P64 Akita catalogs with the pinned planner."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
ARTIFACTS = ROOT / "crates/ns-compress/artifacts"
FAMILY = "fp64_quartic_dense_recursive"


def run(cwd, *command, **kwargs):
    return subprocess.run(command, cwd=cwd, check=True, **kwargs)


def planner(checkout, working):
    pins = json.loads((ROOT / "vendor/akita/pins.json").read_text())
    verifier = pins["verifier"]
    run(ROOT, "git", "clone", "--quiet", "--no-checkout", "--", checkout, working)
    run(working, "git", "checkout", "--quiet", "--detach", verifier["base"])
    for patch in pins["patches"]:
        run(working, "git", "apply", "--index", SCRIPTS / patch)
    tree = run(working, "git", "write-tree", capture_output=True, text=True).stdout.strip()
    if tree != verifier["tree"]:
        raise ValueError(f"planner source tree {tree} differs from the verifier pin")


def catalog(working, output, key, witness, inverse):
    run(working, "cargo", "run", "--locked", "--release", "-p", "akita-planner", "--features", "catalog-gen",
        "--bin", "gen_schedule_artifacts", "--", output, "--final-group", f"{FAMILY}:{inverse}:1",
        "--precommitted-group", f"{FAMILY}:{key}:1", "--precommitted-group", f"{FAMILY}:{witness}:1")
    return output / f"{FAMILY}.aks"


def check_rust_bounds(working, key30, output):
    manifest = working / "crates/akita-planner/Cargo.toml"
    dependency = 'akita-transcript = { path = "../akita-transcript", default-features = false }'
    text = manifest.read_text()
    if dependency not in text:
        manifest.write_text(text.replace("[dev-dependencies]", f"[dev-dependencies]\n{dependency}"))
    examples = working / "crates/akita-planner/examples"
    for driver in ("akita_matrix_prices", "akita_row_errors"):
        shutil.copyfile(SCRIPTS / f"{driver}.rs", examples / f"{driver}.rs")
    cargo = ["cargo", "run", "--release", "-p", "akita-planner", "--features", "catalog-security", "--example"]
    prices, ledger = output / "prices.tsv", output / "full-budget-wide.tsv"
    with prices.open("w") as out:
        run(working, *cargo, "akita_matrix_prices", "--", key30, "336", stdout=out)
    with ledger.open("w") as out:
        run(working, *cargo, "akita_row_errors", "--", key30, prices, stdout=out)
    fixtures = SCRIPTS / "tests/fixtures/akita-quartic"
    narrow_catalog = fixtures / "key30.aks"
    if json.loads(narrow_catalog.read_bytes())["rows"] != json.loads(key30.read_bytes())["rows"]:
        raise ValueError("the 32-byte digest comparison must use the shipped row geometry")
    run(working, "git", "apply", "--reverse", SCRIPTS / "akita-digest264.patch")
    narrow_ledger = output / "full-budget-narrow.tsv"
    with narrow_ledger.open("w") as out:
        run(working, *cargo, "akita_row_errors", "--", narrow_catalog, prices, stdout=out)
    for observed in (prices, ledger, narrow_ledger):
        if observed.read_bytes() != (fixtures / observed.name).read_bytes():
            raise ValueError(f"regenerated key30 {observed.name} differs from its pin")
    return ledger, prices


def check_lean_bounds(key30, ledger, prices):
    validate = ROOT / "formal/nightstream-fprime/scripts/validate.sh"
    run(ROOT, "bash", validate, "build", "tests.AkitaSchedules", "tests.AkitaQuarticField")
    run(ROOT, "bash", validate, "lean-executable", "lake", "env", "lean", "--run",
        "tests/AkitaQuarticLedger.lean", str(key30), str(ledger), str(prices))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("checkout", type=Path, help="Akita checkout containing the verifier base revision")
    args.add_argument("--check", action="store_true", help="compare both catalogs and replay the key30 bounds")
    options = args.parse_args()
    with TemporaryDirectory(prefix="akita-schedules-") as temporary:
        output = Path(temporary)
        working = output / "akita"
        planner(options.checkout.resolve(), working)
        catalogs = {
            "key20": catalog(working, output / "key20", 20, "16", 16),
            "key30": catalog(working, output / "key30", 30, "26..=27", 26),
        }
        for name, source in catalogs.items():
            destination = ARTIFACTS / f"{name}.aks"
            if options.check:
                if source.read_bytes() != destination.read_bytes():
                    raise ValueError(f"regenerated {name} differs from the shipped catalog")
            else:
                shutil.copyfile(source, destination)
        if options.check:
            key30 = ARTIFACTS / "key30.aks"
            check_lean_bounds(key30, *check_rust_bounds(working, key30, output))


if __name__ == "__main__":
    main()
