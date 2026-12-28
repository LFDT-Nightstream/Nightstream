"""Check the generated W24 certificate inside the Nightstream Lake environment."""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from graphlib import TopologicalSorter
from pathlib import Path

CERTIFICATE = Path(__file__).resolve().parent
FORMAL = CERTIFICATE.parents[1]


def imports(path):
    with path.open() as source:
        return {line.split()[1] for line in source if line.startswith("import ")}


def certificate(directory):
    for stage in ("inner", "seed", "outer"):
        subprocess.run([sys.executable, "-B", CERTIFICATE / stage / "generate.py", directory], check=True)

    modules = {source.stem: source for source in directory.glob("*.lean")}
    dependencies = {}
    queue = ["PinnedW24"]
    while queue:
        name = queue.pop()
        if name in dependencies:
            continue
        dependencies[name] = imports(modules[name]) & modules.keys()
        queue.extend(dependencies[name])

    compile_modules(directory, modules, dependencies, "certificate")


def proofs():
    root = FORMAL / "akita296"
    sources = [*root.glob("*.lean"), *(root / "native/wire-atoms").glob("*.lean")]
    modules = {source.stem: source for source in sources}
    if len(modules) != len(sources):
        raise ValueError("duplicate W24 module")
    dependencies = {name: imports(file) & modules.keys() for name, file in modules.items()}
    compile_modules(FORMAL / ".lake/akita-fresh-olean", modules, dependencies, "proof")


def compile_modules(directory, modules, dependencies, label):
    env = os.environ.copy()
    paths = [directory, FORMAL / ".lake/akita-fresh-olean"]
    env["LEAN_PATH"] = os.pathsep.join([*map(str, dict.fromkeys(paths)), env["LEAN_PATH"]])

    def compile_module(name):
        command = ["lean", "-DElab.async=false", "-DwarningAsError=true", "-R", modules[name].parent,
                   "-o", directory / f"{name}.olean", modules[name]]
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            print(result.stdout, file=sys.stderr, flush=True)
            raise RuntimeError(f"Lean failed on {name} (exit {result.returncode})")
        if label == "proof" or name == "PinnedW24":
            print(result.stdout, end="", flush=True)

    graph = TopologicalSorter(dependencies)
    graph.prepare()
    jobs = min(6, max(1, int(env.get("LEAN_NUM_THREADS", "1"))))
    env["LEAN_NUM_THREADS"] = "1"
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        running = {}
        completed = 0
        while graph.is_active():
            for name in graph.get_ready():
                running[pool.submit(compile_module, name)] = name
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for task in finished:
                task.result()
                graph.done(running.pop(task))
                completed += 1
                if completed % 100 == 0 or completed == len(dependencies):
                    print(f"Checked {completed}/{len(dependencies)} W24 {label} modules", flush=True)


if __name__ == "__main__":
    proofs()
    with tempfile.TemporaryDirectory(prefix="w24-certificate-") as scratch:
        certificate(Path(scratch))
