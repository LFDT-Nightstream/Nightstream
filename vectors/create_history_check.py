"""Regenerate and independently check three automatic Starstream creates with two folds."""
import argparse
import hashlib
import io
import json
import lzma
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import common_check as cc
import lane_fs_check as lf
import lane_package_check as package
import starstream_check as create
from change_check import DOMAIN
from joint_memory_check import digest

FIXTURE = create.FIXTURE / "create_history"
RUST_SESSION = [15253578585754237084, 3998018855204466720, 17970973021062239643, 14416519357350981783]


def benchmark():
    create.joint_proof()
    arrays = {}
    create.decode((create.FIXTURE / "create.bin").read_bytes(), arrays=arrays)
    return b"\x84" + b"".join(arrays[i,] for i in range(3)) + b"\x40"


def history(run, aux, endpoints, tx):
    ram = run["ram"].copy()
    for pad, store, _, address, _, value, _ in run["ops"]:
        if not pad and store:
            ram[address] = value
    rom = run["rom"]
    program = digest(0x50474C52414D02, rom)
    start, end = [run["values"][slice(*run[name])] for name in ("app_in", "app_out")]
    shape = [len(rom), len(ram), len(run["ops"]), len(start), aux]
    initial = digest(0x50474C52414D03, shape + program + run["ram"] + start)
    terminal = digest(0x50474C52414D03, shape + program + ram + end)
    if [initial, terminal] != endpoints:
        raise ValueError(f"{run['name']} differs from the automatic create registration")
    prior = [0] * 4
    states = []
    for _ in range(3):
        prior = digest(DOMAIN, prior + tx + initial + terminal)
        states.append(prior)
    return dict(initial=initial, terminal=terminal, history=states, app=end, ram=ram, ops=run["ops"])


def folds(messages, pp, states):
    z = lf.Sizes(package.ELL1, package.ELLZ, package.S, 7, package.B, package.KAPPA, 4)
    step_tag, acc_tag = lf.tags(z)
    links = [dict(row=i, col=i + 1, val=1) for i in range(2 * z.w)]
    app = dict(w=z.w, matrices=[links, [], [], []],
               terms=[dict(coeff=1, mats=[0, 1]), dict(coeff=-1, mats=[2]), dict(coeff=1, mats=[3] * 7)])
    acc = lf.zero_acc(z)
    root = lf.acc_digest(acc_tag, acc)
    zero = [0] * z.w
    before = package.state_hash(z, pp, 0, zero, zero, root)
    trace = []
    for i in range(2):
        fresh = cc.words(messages.read(z.kappa * cc.N * 8))
        if len(fresh) != z.kappa * cc.N or any(x >= cc.Q for x in fresh):
            raise ValueError("invalid fresh commitment")
        after = package.state_hash(z, pp, i + 1, zero, states[i], root)
        statement = dict(pp=pp, index=i, fresh=cc.rings_of(fresh), state=before + after)
        proof = messages.read(lf.proof_len(z))
        result = lf.verify(dict(app=app, statement=statement), z, acc, proof, step_tag, acc_tag)
        if result["reason"]:
            raise ValueError(f"fold {i} rejected with {result['reason']}")
        acc = result["output"]
        root = lf.acc_digest(acc_tag, acc)
        trace.append(dict(input=before, output=after, digest=root, accumulator=lf.acc_elements(acc),
                          challenges=lf.challenges_json(result["ch"])))
        before = after
    fresh = messages.read(z.kappa * cc.N * 8)
    prefix = struct.pack(f"<{len(trace[-1]['accumulator'])}Q", *trace[-1]["accumulator"]) + fresh
    return trace, package.state_hash(z, pp, 3, zero, states[2], root), prefix + struct.pack("<4Q", *before)


def check(directory):
    source = json.loads((directory / "input.json").read_bytes())
    params = json.loads((directory / "parameters.json").read_bytes())
    registration = json.loads((create.FIXTURE / "registration.json").read_bytes())
    tx = hashlib.sha256((directory / "create.cbor").read_bytes()).digest()
    if bytes(source["digest"]) != tx or len(source["lanes"]) != 3:
        raise ValueError("expected the three lanes of the benchmark transaction")
    messages = io.BytesIO((directory / "messages.bin").read_bytes())
    histories, lanes, fresh = [], [], []
    joint = b"PGL\x0f\x01"
    for run, aux, endpoints, pp in zip(source["lanes"], params["aux"], registration["endpoints"],
                                       params["pp"], strict=True):
        frame = history(run, aux, endpoints, list(struct.unpack("<8I", tx)))
        trace, output, prefix = folds(messages, pp, frame["history"])
        joint += prefix
        histories.append(frame)
        lanes.append(trace)
        fresh.append(output)
    if (directory / "joint.bin").read_bytes() != joint + messages.read():
        raise ValueError("Lean and Python disagree on the final joint proof")
    if json.loads((directory / "history.json").read_bytes()) != dict(lanes=histories):
        raise ValueError("Lean and Python disagree on the create histories")
    if json.loads((directory / "folds.json").read_bytes()) != dict(lanes=lanes, fresh=fresh, session=RUST_SESSION):
        raise ValueError("Lean differs from the Python folds or Rust opening session")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="write the checked Lean outputs")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "create.cbor").write_bytes(benchmark())
        for name in ("input.json", "rows.json"):
            with lzma.open(FIXTURE / (name + ".xz")) as src, (directory / name).open("wb") as dest:
                shutil.copyfileobj(src, dest)
        for name in ("parameters.json", "messages.bin"):
            shutil.copyfile(FIXTURE / name, directory / name)
        subprocess.run(["lake", "exe", "pgl-create-history", directory], cwd=create.ROOT / "formal", check=True)
        check(directory)
        proof = directory / "joint.bin"
        if args.emit:
            shutil.copyfile(proof, FIXTURE / "joint.bin")
        elif proof.read_bytes() != (FIXTURE / "joint.bin").read_bytes():
            raise ValueError("stale joint proof")
        for name in ("history.json", "folds.json"):
            raw = (directory / name).read_bytes()
            path = FIXTURE / (name + ".xz")
            if path.exists() and lzma.decompress(path.read_bytes()) == raw:
                continue
            if not args.emit:
                raise ValueError(f"stale {path.name}")
            path.write_bytes(lzma.compress(raw))
    print("Checked three Starstream creates, two folds per lane and the joint opening session")


if __name__ == "__main__":
    main()
