import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    with subprocess.Popen([".lake/build/bin/pgl-create-history", directory], stdin=subprocess.DEVNULL) as generator:
        subprocess.run(["bash", "-e"], check=True)
        sys.path.insert(0, "../vectors")
        from create_history_check import _finish

        if generator.wait():
            sys.exit(generator.returncode)
        _finish(directory, True)
