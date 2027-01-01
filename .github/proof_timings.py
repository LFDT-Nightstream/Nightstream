import hashlib
import json
import os
import platform
import re
from operator import itemgetter
from pathlib import Path
from statistics import median

FIELDS = ("push_ns", "compress_ns", "verify_ns", "bytes")
LABELS = ("1 direct", "3 direct", "1 folded (3 creates)")


def validate(data, sha):
    if (data["sha"] != sha or not re.fullmatch("[0-9a-f]{64}", data["workload"])
            or type(data["peak_kib"]) is not int or not 0 < data["peak_kib"] < 2**32):
        raise ValueError("invalid proof run")
    pairs = data["pairs"]
    if not isinstance(pairs, list) or len(pairs) != 3:
        raise ValueError("expected three warm pairs")
    for pair in pairs:
        if not isinstance(pair["direct"], list) or len(pair["direct"]) != 3:
            raise ValueError("expected three independent proofs")
        for sample in [*pair["direct"], pair["folded"]]:
            if any(type(sample[k]) is not int or not 0 < sample[k] < 10**14 for k in FIELDS):
                raise ValueError("invalid proof measurement")
    return data


def measurements(data):
    pairs = data["pairs"]
    direct = [sample for pair in pairs for sample in pair["direct"]]
    separate = [{k: sum(s[k] for s in pair["direct"]) for k in FIELDS} for pair in pairs]
    folded = [pair["folded"] for pair in pairs]
    return direct, separate, folded


def prove(sample):
    return sample["push_ns"] + sample["compress_ns"]


def total(sample):
    return prove(sample) + sample["verify_ns"]


def folding_cost(separate, folded):
    def ratio(metric):
        return median(map(metric, folded)) / median(map(metric, separate))

    return (f"**Folding vs three direct proofs** · {ratio(prove):.2f}× proving time · "
            f"{ratio(itemgetter('verify_ns')) - 1:+.1%} verification time · "
            f"{ratio(itemgetter('bytes')) - 1:+.1%} proof bytes")


def render(data, previous=None, *, compare=False):
    lines = ["## Warm Starstream proofs", "",
             "Recorded `authorized_amount.create()` on Linux ARM64. Each create runs two WASM lanes and interleaving.",
             "", "| Proofs | Prove | Verify | Total | Per create | Proof bytes |" + (" Total vs main |" if compare else ""),
             "|---|---:|---:|---:|---:|---:|" + ("---:|" if compare else "")]
    stages = []
    old = measurements(previous) if previous else None
    current = measurements(data)
    for i, samples in enumerate(current):
        times = [total(s) for s in samples]
        elapsed = median(times)
        per_create = elapsed / (1 if i == 0 else 3)
        change = "—"
        if old:
            base = median(map(total, old[i]))
            change = f"{(elapsed / base - 1):+.1%}"
        lines.append(f"| {LABELS[i]} | {median(map(prove, samples)) / 1e9:.2f} s | "
                     f"{median(s['verify_ns'] for s in samples) / 1e6:.1f} ms | **{elapsed / 1e9:.2f} s** | "
                     f"{per_create / 1e9:.2f} s | {median(s['bytes'] for s in samples):,} |"
                     + (f" {change} |" if compare else ""))
        stages.append(f"| {LABELS[i]} | {median(s['push_ns'] for s in samples) / 1e9:.2f} s | "
                      f"{median(s['compress_ns'] for s in samples) / 1e9:.2f} s | "
                      f"{min(times) / 1e9:.2f}–{max(times) / 1e9:.2f} s | {len(samples)} |")
    lines += ["", folding_cost(current[1], current[2]), "",
              f"Peak RSS **{data['peak_kib'] / 2**20:.2f} GiB** for the benchmark process including warm-up. "
              + (f"Compared with `main` at `{previous['sha'][:12]}`." if previous
                 else "No comparable main run yet." if compare else ""),
              "", "<details><summary>Proof stages and sample ranges</summary>", "",
              "| Proofs | Start and push | Compress | Total range | Samples |", "|---|---:|---:|---:|---:|",
              *stages, "",
              "Three rounds alternate which mode runs first. Each round compares three separate proofs "
              "with one proof covering the same three creates, with two folds per lane. "
              "The single-create row uses the nine direct proofs from these rounds.", "",
              "Medians exclude setup, one warm-up per mode, capture and ledger work. "
              "Prove includes start, push and compression. Total includes first verification. "
              "Bytes count the joint arguments alone. CI uses a release build without LTO.", "", "</details>"]
    return "\n".join(lines)


def main():
    temp = Path(os.environ["RUNNER_TEMP"])
    vectors = Path("vectors/starstream/ordered_create")
    identity = (platform.system(), platform.machine(), len(os.sched_getaffinity(0)),
                os.environ["RUSTUP_TOOLCHAIN"], os.environ["CARGO_PROFILE_RELEASE_LTO"])
    workload = hashlib.sha256(json.dumps(identity).encode())
    for fixture in ("input.json.xz", "rows.json.xz", "authorized-amount.wasm"):
        workload.update((vectors / fixture).read_bytes())
    sha = os.environ["GITHUB_SHA"]
    data = validate(dict(sha=sha, workload=workload.hexdigest(), peak_kib=int((temp / "peak-kib").read_text()),
                         pairs=json.loads(Path(os.environ["PGL_PROOF_TIMINGS"]).read_bytes())), sha)
    (temp / "proofs.json").write_text(json.dumps(data))
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        print(render(data), file=summary)


if __name__ == "__main__":
    main()
