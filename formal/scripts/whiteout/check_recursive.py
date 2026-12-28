"""Compile the direct-create suffix against the SuperNeo revision in check_fresh_akita.sh."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from graphlib import TopologicalSorter
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile

FORMAL = Path(__file__).resolve().parents[2]
PIN = "68b0b0d553297d83f1b6fbdd4216a032ce5f9e89"
PREFIX = "formal/nightstream-fprime"


def check(checkout, scratch):
    local_sources = shutil.copytree(FORMAL / "whiteout296", scratch / "whiteout296")
    archive = scratch / "source.tar"
    subprocess.run(["git", "-C", checkout, "archive", "-o", archive, PIN, PREFIX], check=True)
    subprocess.run(["tar", "-xf", archive, "-C", scratch], check=True)
    upstream = scratch / PREFIX
    if (upstream / "lean-toolchain").read_text().strip() != (FORMAL / "lean-toolchain").read_text().strip():
        raise ValueError("Lean toolchain mismatch")
    subprocess.run(["lake", "build", "--wfail", "+tests.Whiteout.BoundResult"], cwd=FORMAL, check=True)

    def lake(*args):
        return subprocess.check_output(["lake", *args], cwd=FORMAL, text=True).strip()

    lean = lake("env", "which", "lean")
    lib = scratch / "lib"
    env = dict(os.environ, LEAN_PATH=f"{lib}:{lake('env', 'printenv', 'LEAN_PATH')}")
    sources = {}
    graph = TopologicalSorter()

    def visit(name):
        if name in sources:
            return
        local = name.startswith("W")
        root = local_sources if local else upstream
        path = Path(name.replace(".", "/") + ".lean")
        sources[name] = (root, path)
        imports = re.findall(r"^(?:public )?import +([\w.]+)", (root / path).read_text(), re.M)
        deps = [m for m in imports if m.startswith(("NightstreamFPrime.", "W"))]
        graph.add(name, *deps)
        for dep in deps:
            visit(dep)

    visit("WAudit")
    graph.prepare()

    def compile_module(name):
        root, path = sources[name]
        out = lib / path.with_suffix(".olean")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([lean, "-j2", "-DwarningAsError=true", "-DautoImplicit=false",
                        "-DrelaxedAutoImplicit=false", "-o", out, path], cwd=root, env=env, check=True)

    pending = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        while graph.is_active():
            for name in graph.get_ready():
                pending[pool.submit(compile_module, name)] = name
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in done:
                task.result()
                graph.done(pending.pop(task))
    print(f"Checked {len(sources)} modules against {PIN}")


if __name__ == "__main__":
    checkout = Path(sys.argv[1]) if len(sys.argv) > 1 else FORMAL / ".lake/akita-fresh-superneo"
    with tempfile.TemporaryDirectory() as tmp:
        check(checkout, Path(tmp))
