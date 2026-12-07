"""Check the generated W24 certificate inside the pinned SuperNeo Lake environment."""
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


def check(directory, workers):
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
    graph = TopologicalSorter(dependencies)
    graph.prepare()

    env = os.environ.copy()
    env["LEAN_PATH"] = os.pathsep.join(map(str, [
        directory, FORMAL / ".lake/akita-fresh-olean", env["LEAN_PATH"], FORMAL / ".lake/build/lib/lean"
    ]))

    def compile_module(name):
        command = ["lean", "-DElab.async=false", "-DwarningAsError=true", "-R", directory,
                   "-o", directory / f"{name}.olean", modules[name]]
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            print(result.stdout, file=sys.stderr, flush=True)
            raise RuntimeError(f"Lean failed on {name} (exit {result.returncode})")
        if name == "PinnedW24":
            print(result.stdout, end="", flush=True)

    ready = []
    running = {}
    completed = 0
    with ThreadPoolExecutor(workers) as pool:
        while graph.is_active():
            ready.extend(graph.get_ready())
            while ready and len(running) < workers:
                name = ready.pop()
                running[pool.submit(compile_module, name)] = name
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
                graph.done(running.pop(future))
                completed += 1
                if completed % 100 == 0:
                    print(f"Checked {completed}/{len(dependencies)} W24 certificate modules", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="w24-certificate-") as scratch:
        check(Path(scratch), int(os.environ.get("PGL_LEAN_JOBS", "1")))
