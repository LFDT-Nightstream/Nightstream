"""Regenerate the Automatic create proofs and independently check their public traces."""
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
from joint_memory_check import digest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "vectors/starstream/create_history"
ORDERED = FIXTURE.with_name("ordered_create")


def history(run, aux, tx, ordered):
    ram = run["ram"].copy()
    for pad, store, _, address, _, value, _ in run["ops"]:
        if not pad and store:
            ram[address] = value
    rom = run["rom"]
    program = digest(0x50474C52414D02, rom)
    start, end = [run["values"][slice(*run[name])] for name in ("app_in", "app_out")]
    shape = [len(rom), len(ram), len(run["ops"]), len(start), aux]

    def boundary(image, app):
        if ordered:
            commitment = digest(0x50474C52414D05, image)
            return digest(0x50474C52414D06, shape + program + commitment + app)
        return digest(0x50474C52414D03, shape + program + image + app)

    initial = boundary(run["ram"], start)
    terminal = boundary(ram, end)
    prior = [0] * 4
    states = []
    for _ in range(3):
        if ordered:
            prior = digest(0x50474C52414D07, prior + initial + [1] + terminal)
        else:
            prior = digest(0x50474C52414D04, prior + tx + initial + terminal)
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


def check(directory, ordered):
    source = json.loads((directory / "input.json").read_bytes())
    params = json.loads((directory / "parameters.json").read_bytes())
    tx = hashlib.sha256((directory / "create.cbor").read_bytes()).digest()
    if bytes(source["digest"]) != tx or len(source["lanes"]) != 3:
        raise ValueError("expected the three lanes of the benchmark transaction")
    messages = io.BytesIO((directory / "messages.bin").read_bytes())
    histories, lanes, fresh = [], [], []
    joint = b"PGL\x0f\x01"
    direct = b"PGL\x11\x01"
    for run, aux, pp in zip(source["lanes"], params["aux"], params["pp"], strict=True):
        frame = history(run, aux, list(struct.unpack("<8I", tx)), ordered)
        trace, output, prefix = folds(messages, pp, frame["history"])
        joint += prefix
        direct += struct.pack("<4Q", *trace[0]["input"])
        histories.append(frame)
        lanes.append(trace)
        fresh.append(output)
    if ordered:
        single = (directory / "direct.bin").read_bytes()
        if not single.startswith(direct) or len(single) == len(direct):
            raise ValueError("expected three initial state hashes in the direct proof")
    proof = (directory / "joint.bin").read_bytes()
    if messages.read() or not proof.startswith(joint) or len(proof) == len(joint):
        raise ValueError("expected exactly three lanes and the computed joint prefix")
    if json.loads((directory / "history.json").read_bytes()) != dict(lanes=histories):
        raise ValueError("Lean and Python disagree on the create histories")
    result = json.loads((directory / "folds.json").read_bytes())
    if result["lanes"] != lanes or result["fresh"] != fresh:
        raise ValueError("Lean and Python disagree on the folds")


def witness_hashes(directory):
    hashes = []
    for lane in range(3):
        for fold in range(2):
            path = directory / f"witness-{lane}-{fold}.bin"
            if not path.stat().st_size or path.stat().st_size % (64 * 8):
                raise ValueError(f"incomplete ring element in {path.name}")
            with path.open("rb") as witness:
                hashes.append(hashlib.file_digest(witness, "sha256").hexdigest())
    return (json.dumps(hashes, indent=2) + "\n").encode()


def compare_or_emit(directory, ordered, emit):
    check(directory, ordered)
    fixture = ORDERED if ordered else FIXTURE
    if emit:
        fixture.mkdir(exist_ok=True)
    (directory / "witnesses.json").write_bytes(witness_hashes(directory))
    names = ["parameters.json", "witnesses.json", "messages.bin", "joint.bin"]
    if ordered:
        names.append("direct.bin")
    for name in names:
        if emit:
            shutil.copyfile(directory / name, fixture / name)
        elif (directory / name).read_bytes() != (fixture / name).read_bytes():
            raise ValueError(f"stale {name}")
    for name in ("history.json", "folds.json"):
        raw = (directory / name).read_bytes()
        path = fixture / (name + ".xz")
        if path.exists() and lzma.decompress(path.read_bytes()) == raw:
            continue
        if not emit:
            raise ValueError(f"stale {path.name}")
        path.write_bytes(lzma.compress(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="write the checked Lean outputs")
    parser.add_argument("--ordered", action="store_true", help="generate DR-041 for one and three creates")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        shutil.copyfile(FIXTURE / "create.cbor", directory / "create.cbor")
        for name in ("input.json", "rows.json"):
            with lzma.open(FIXTURE / (name + ".xz")) as src, (directory / name).open("wb") as dest:
                shutil.copyfileobj(src, dest)
        flags = ["--ordered"] if args.ordered else []
        subprocess.run(["lake", "exe", "pgl-create-history", *flags, directory], cwd=ROOT / "formal", check=True)
        compare_or_emit(directory, args.ordered, args.emit)
    if args.ordered:
        print("Checked DR-041 committed boundaries, ordered links and the direct prefix")
    print("Checked three Starstream creates, two folds per lane and the joint prefix")


if __name__ == "__main__":
    main()
