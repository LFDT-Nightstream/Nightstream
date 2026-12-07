"""Compare the native proof reader, full Lean decoder, and logical fold replay."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from traces import events


def consumed(log, size):
    left = size
    for line in log.read_text().splitlines():
        before, after = map(int, line.split())
        if before != left or not 0 <= after <= before:
            raise ValueError("discontinuous native proof reader")
        left = after
    return size - left


def run(source, out, lake):
    out.mkdir()
    for name in ("pgl", "spongefish", "fixture"):
        shutil.copytree(source / name, out / name)
    shutil.copy(source / "native.trace", out)
    proof = (out / "fixture/proof.bin").read_bytes()
    shutil.copytree(out / "fixture", out / "short")
    (out / "short/proof.bin").write_bytes(proof[:-1])
    subprocess.run(["git", "apply", HERE / "reader.patch"], cwd=out / "spongefish", check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", out / "target")).resolve()
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_PROFILE_RELEASE_LTO="false")
    for key in ("PGL_AUDIT_DUPLEX", "PGL_FORK_PREFIX", "PGL_CURSOR_LOG", "PGL_FOLD_ANSWER"):
        env.pop(key, None)
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "protogalattice",
                    "--no-default-features", "--features", "compress,prover", "--example", "field_fork"],
                   cwd=out / "pgl", env=env, check=True)
    binary = target / "release/examples/field_fork"
    fresh_trace = out / "control.trace"
    subprocess.run([binary, "verify", out / "fixture"], check=True,
                   env=dict(env, PGL_AUDIT_DUPLEX=str(fresh_trace), PGL_CURSOR_LOG=str(out / "control.cursor")))
    raw = fresh_trace.read_bytes()
    if raw != (out / "native.trace").read_bytes() or consumed(out / "control.cursor", len(proof)) != len(proof):
        raise ValueError("expected the original accepted capture and complete read")
    formal = HERE.parents[3]
    paths = subprocess.check_output(["lake", "env", "printenv", "LEAN_PATH"], cwd=lake, text=True).strip()
    lean_env = dict(env, LEAN_PATH=os.pathsep.join([str(formal / ".lake/akita-fresh-olean"),
                                                    paths, str(formal / ".lake/build/lib/lean")]))
    calls = list(events(raw))
    for name, index, level in (("root", 10, 0), ("suffix", 317, 1)):
        case = out / name
        case.mkdir()
        offset, kind, original = calls[index]
        answer = (HERE / f"{name}-answer.bin").read_bytes()
        if kind != 2 or len(original) != len(answer) or original == answer:
            raise ValueError("unexpected challenge at selected index")
        (case / "prefix").write_bytes(raw[:offset])
        (case / "answer.bin").write_bytes(answer)
        sizes = []
        for fixture, capture in (("fixture", "fork"), ("short", "short")):
            log = case / f"{capture}.cursor"
            trace = case / f"{capture}.trace"
            subprocess.run([binary, "reject", out / fixture], check=True, env=dict(
                env, PGL_FORK_PREFIX=str(case / "prefix"), PGL_FOLD_ANSWER=str(case / "answer.bin"),
                PGL_CURSOR_LOG=str(log), PGL_AUDIT_DUPLEX=str(trace)))
            sizes.append(consumed(log, (out / fixture / "proof.bin").stat().st_size))
        if sizes[0] != sizes[1] or (case / "fork.trace").read_bytes() != (case / "short.trace").read_bytes():
            raise ValueError("removing the last byte changed the native path")
        subprocess.run(["elan", "run", "leanprover/lean4:v4.36.0", "lean", "-DElab.async=false",
                        "-DwarningAsError=true", "--run", HERE.parent / "CheckFork.lean",
                        "reads", name, str(index), str(level), str(sizes[0])],
                       env=lean_env, cwd=out, check=True)


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:])
    run(source.resolve(), destination.resolve(), Path(os.environ["SUPERNEO_FORMAL"]).resolve())
