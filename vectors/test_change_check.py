"""Regression checks for the DR-039 fixture, using private copies of the public inputs."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import change_check as change


class ChangeCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fixture = shutil.copytree(change.FIXTURE, Path(tmp.name) / "change")
        override = patch.object(change, "FIXTURE", self.fixture)
        override.start()
        self.addCleanup(override.stop)

    def test_altered_proof(self):
        path = self.fixture / "joint.bin"
        proof = path.read_bytes()
        for altered in (proof + b"\0", proof[:-1] + bytes([proof[-1] ^ 1])):
            path.write_bytes(altered)
            with self.assertRaisesRegex(ValueError, "joint proof"):
                change.check()

    def test_altered_parameters(self):
        path = self.fixture / "pp.json"
        pp = json.loads(path.read_text())
        pp[0][0] ^= 1
        path.write_text(json.dumps(pp))
        with self.assertRaisesRegex(ValueError, "Rust session"):
            change.check()

    def test_recomputed_histories(self):
        frames = self.fixture / "frames.json"
        lanes = json.loads(frames.read_text())
        ids = change.transaction_ids()
        lane = lanes[1]
        lane[0][0][0] ^= 1
        state = [0] * 4
        for frame, tx in zip(lane, ids, strict=True):
            state = change.digest(change.DOMAIN, state + tx + frame[0] + frame[1])
            frame[2] = state
        frames.write_text(json.dumps(lanes))
        golden = self.fixture / "histories.json"
        golden.write_text(json.dumps(dict(histories=change.histories(lanes, ids), session=change.RUST_SESSION)))
        with self.assertRaisesRegex(ValueError, "Rust session"):
            change.check()

    def test_lean_reads_raw_coins(self):
        path = self.fixture / "tx3.bin"
        wire = path.read_bytes()
        arrays = {}
        change.decode(wire, arrays=arrays)
        preceding = {}
        change.decode((self.fixture / "tx2.bin").read_bytes(), arrays=preceding)
        outpoint = arrays[0, 0]
        output = arrays[1, 0]
        for original, replacement, reason in (
            (outpoint, outpoint[:-1] + b"\x01", "change handoff failed"),
            (outpoint, outpoint[:-1] + b"\x18\x00", "invalid Coin transaction"),
            (outpoint, preceding[0, 0], "invalid Coin transaction"),
            (output, output[:-1] + b"\0", "invalid Coin transaction"),
            (output, preceding[1, 0], "change handoff failed"),
        ):
            path.write_bytes(wire.replace(original, replacement, 1))
            result = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                                     "scripts/change_histories.lean", self.fixture / "frames.json",
                                     self.fixture, self.fixture / "result.json"],
                                    cwd=change.ROOT / "formal", capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)


if __name__ == "__main__":
    unittest.main()
