import lzma
import tempfile
import unittest
from pathlib import Path

from lean_package import _compare


class LanePackage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "generated"
        self.vectors = Path(self.tmp.name) / "vectors"
        (self.root / "formal").mkdir(parents=True)

    def package(self, directory, metadata):
        raw = self.root / "vectors" / directory
        committed = self.vectors / directory
        for path in (raw, committed):
            path.mkdir(parents=True)
            (path / metadata).write_bytes(b'{"key":1}\n')
        for name in ("ccs", "witness", "app", "assignment", "region"):
            data = name.encode() * (300000 if name == "witness" else 1)
            (raw / f"{name}.bin").write_bytes(data)
            (committed / f"{name}.bin.xz").write_bytes(lzma.compress(data, preset=0))
        return raw

    def test_metadata_is_byte_exact_and_no_binary_can_be_skipped(self):
        raw = self.package("lane_package", "fprime_v1.json")
        _compare(self.root, self.vectors, False)
        for path in raw.iterdir():
            data = path.read_bytes()
            with self.subTest(name=path.name):
                for changed in (data[:-1], data + b" ", data[:-1] + b"!"):
                    path.write_bytes(changed)
                    with self.assertRaisesRegex(SystemExit, "differs"):
                        _compare(self.root, self.vectors, False)
                path.write_bytes(data)

    def test_compact_requires_all_and_only_expected_files(self):
        raw = self.package("lane_package_v2", "fprime_v2.json")
        _compare(self.root, self.vectors, True)
        (raw / "ccs.bin").rename(raw / "wrong.bin")
        with self.assertRaisesRegex(SystemExit, "missing .*ccs.bin.*unexpected .*wrong.bin"):
            _compare(self.root, self.vectors, True)
        (raw / "wrong.bin").rename(raw / "ccs.bin")
        (self.root / "vectors" / ".extra").touch()
        with self.assertRaisesRegex(SystemExit, "unexpected .*extra"):
            _compare(self.root, self.vectors, True)
