import tempfile
import unittest
from pathlib import Path

from lean_memory import _can_build_together


class LeanMemory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mount = self.root / "sys/fs/cgroup"
        self.mount.mkdir(parents=True)
        (self.mount / "cgroup.controllers").write_text("cpu memory io\n")
        (self.root / "proc/self").mkdir(parents=True)
        (self.root / "proc/self/cgroup").write_text("0::/\n")
        (self.root / "proc/meminfo").write_text("MemAvailable:   50331648 kB\n")

    def test_host_threshold_at_real_root(self):
        self.assertTrue(_can_build_together(self.root))
        (self.root / "proc/meminfo").write_text("MemAvailable:   50331647 kB\n")
        self.assertFalse(_can_build_together(self.root))

    def test_ancestor_usage_and_namespace_root(self):
        (self.root / "proc/self/cgroup").write_text("0::/ci/runner\n")
        (self.mount / "ci/runner").mkdir(parents=True)
        (self.mount / "ci/runner/memory.max").write_text("max\n")
        (self.mount / "ci/memory.max").write_text(str(64 << 30))
        used = self.mount / "ci/memory.current"
        self.assertFalse(_can_build_together(self.root))
        used.write_text(str(16 << 30))
        self.assertTrue(_can_build_together(self.root))
        used.write_text(str((16 << 30) + 1))
        self.assertFalse(_can_build_together(self.root))
        used.write_text("0")
        (self.mount / "memory.max").write_text(str(32 << 30))
        (self.mount / "memory.current").write_text("0")
        self.assertFalse(_can_build_together(self.root))

    def test_unknown_capacity(self):
        for group in ("1:memory:/", "0::/\n1:cpu:/", "0::/../runner", "0::/missing"):
            with self.subTest(group=group):
                (self.root / "proc/self/cgroup").write_text(group)
                self.assertFalse(_can_build_together(self.root))
