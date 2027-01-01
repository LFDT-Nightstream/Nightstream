import lzma
import subprocess
import sys
import tempfile
from pathlib import Path


def _compare(root, vectors, compact):
    directory, metadata = ("lane_package_v2", "fprime_v2.json") if compact else ("lane_package", "fprime_v1.json")
    package = Path("vectors") / directory
    names = {metadata, "ccs.bin", "witness.bin", "app.bin", "assignment.bin", "region.bin"}
    expected = {Path("formal"), Path("vectors"), package} | {package / name for name in names}
    actual = {path.relative_to(root) for path in root.rglob("*")}
    if actual != expected:
        sys.exit(f"{directory}: missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}")
    for name in sorted(names):
        source = vectors / directory / name
        reader = lzma.open(f"{source}.xz") if name.endswith(".bin") else source.open("rb")
        with reader, (root / package / name).open("rb") as generated:
            while True:
                block = reader.read(1024 * 1024)
                if generated.read(1024 * 1024) != block:
                    sys.exit(f"{directory}/{name} differs from the committed fixture")
                if not block:
                    break


if __name__ == "__main__":
    args = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "formal").mkdir()
        (root / "vectors").mkdir()
        emitter = Path.cwd() / ".lake/build/bin/pgl-lane-package"
        with subprocess.Popen([sys.executable, "../vectors/lane_package_check.py", *args]) as checker:
            status = subprocess.run([emitter, *args], cwd=root / "formal").returncode
            if status:
                sys.exit(status)
            _compare(root, Path("../vectors"), args == ["--compact"])
            sys.exit(checker.wait())
