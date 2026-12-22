#!/usr/bin/env python3
"""Check the key28 package and replay the four nonce requests of the base step."""

import argparse
import json
from pathlib import Path

import common_check as cc
import lane_fs_check as lane
import lane_package_check as package
from lane_fs_key28_check import profile
from sampler_v2_check import THRESHOLDS, draw, equal, evaluations, require

DIR = Path(__file__).with_name("lane_package_key28")


class Key28:
    settings = ("pgl-vectors/lane_package_key28/fprime_key28/v1", 16, 18, 23, 7,
                package.RULE.replace("41", "23").replace("ternary", "base-7"), [("nonces", 4, [])])
    shape = staticmethod(profile)

    @staticmethod
    def check_inputs(z, at, digest, gold):
        stmt = {"pp": at("key"), "index": cc.Q - 1, "fresh": cc.rings_of(at("fresh_cm")),
                "state": at("fresh_x")}
        msgs = lane.decode_proof(z, bytes(lane.proof_len(z)))
        outs = lane.run_ops(lane.tags(z)[0], lane.transcript(z, stmt, digest, msgs))
        nonces = []
        for seed in outs[4 + z.ell:]:
            nonces.append(next(n for n in range(256)
                               if max(evaluations(draw(seed, n)[1])[2]) <= THRESHOLDS["27"]))
        equal(at("nonces"), nonces, "nonce columns")
        equal(gold["nonces"], nonces, "golden nonces")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    meta = json.loads((DIR / "fprime_key28.json").read_text())
    equal(meta["files"], {("reference" if n == "app" else n): f"{n}.bin.xz" for n in package.NAMES},
          "package files")
    equal(meta["golden"]["seed"], bytes(range(32)).hex(), "golden seed")
    equal(list(map(int, meta["golden"]["z0"])),
          [3935774486848180498, 17937708578470471451, 12082950346204438460, 656024077693436708],
          "golden initial state")
    equal(meta["theorems"], ["ProtogaLattice.Export.LanePackageKey28.xc_eq"] +
          ["ProtogaLattice.Exec.Circuit." + t for t in
          ("Key28.circuit_eq", "v2Key28_fprime_sound", "v2Key28_fprime_encodes", "v2Key28_fprime_base")],
          "package theorems")
    require([meta["circuit_" + f] for f in ("offset", "inputs", "columns", "rows")] ==
            [9, 3701, 97618, 94120], "unexpected circuit dimensions")
    if args.pack:
        package.pack(DIR)
    package.check(meta, DIR, profile=Key28)


if __name__ == "__main__":
    main()
