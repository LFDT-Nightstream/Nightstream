import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def _sample(generator):
    if not sys.platform.startswith("linux"):
        return
    stat = Path(f"/proc/{generator.pid}/stat")
    print("RESOURCES", len(os.sched_getaffinity(0)), os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE"), flush=True)
    for resource in ("cpu.max", "memory.max", "cpu.stat"):
        path = Path("/sys/fs/cgroup") / resource
        if path.is_file():
            print(resource, path.read_text().strip(), flush=True)
    while generator.poll() is None:
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            return
        print("SAMPLE", time.monotonic_ns(), fields[11], fields[12], fields[17], fields[21], flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    with subprocess.Popen([".lake/build/bin/pgl-create-history", directory], stdin=subprocess.DEVNULL,
                          env=dict(os.environ, PGL_PROFILE_INNER="1", MIMALLOC_SHOW_STATS="1")) as generator:
        threading.Thread(target=_sample, args=(generator,), daemon=True).start()
        subprocess.run(["bash", "-e"], check=True)
        sys.path.insert(0, "../vectors")
        from create_history_check import _finish

        if generator.wait():
            sys.exit(generator.returncode)
        _finish(directory, True)
