import re
import sys
from pathlib import Path

_REQUIRED_BYTES = 48 * 1024**3


def _can_build_together(root):
    try:
        meminfo = (root / "proc/meminfo").read_text()
        available, = re.findall(r"^MemAvailable: +([0-9]+) kB$", meminfo, re.MULTILINE)
        if int(available) * 1024 < _REQUIRED_BYTES:
            return False

        group, = (root / "proc/self/cgroup").read_text().splitlines()
        relative = Path(group.removeprefix("0::/"))
        if not group.startswith("0::/") or relative.is_absolute() or ".." in relative.parts:
            return False

        mount = root / "sys/fs/cgroup"
        for path in (relative, *relative.parents):
            folder = mount / path
            try:
                limit = (folder / "memory.max").read_text().strip()
            except FileNotFoundError:
                # https://docs.kernel.org/admin-guide/cgroup-v2.html#memory-interface-files
                return folder == mount and "memory" in (mount / "cgroup.controllers").read_text().split()
            if limit != "max":
                used = (folder / "memory.current").read_text().strip()
                if not limit.isdecimal() or not used.isdecimal() or int(limit) - int(used) < _REQUIRED_BYTES:
                    return False
        return True
    except (OSError, ValueError):
        return False


if __name__ == "__main__":
    sys.exit(0 if _can_build_together(Path("/")) else 1)
