import re
import sys
from functools import cache
from pathlib import Path

_IMPORT = re.compile(r"\s*(?:(?:public|meta|private)\s+)*import\s+")
_MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_KEYWORDS = {"import", "public", "meta", "private", "all"}


@cache
def _imports(path):
    modules = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "import" in line and _IMPORT.match(line):
            modules.extend(word for word in line.partition("--")[0].split()
                           if word not in _KEYWORDS and _MODULE.fullmatch(word))
    return modules


def _source(module):
    return Path(module.replace(".", "/") + ".lean")


def _reachable(roots):
    seen = set()
    stack = list(roots)
    while stack:
        module = stack.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _source(module)
        if path.is_file():
            stack.extend(_imports(path))
    return seen


def _under(module, root):
    return module == root or module.startswith(root + ".")


def _library_errors(path):
    parts = path.parts[1:]
    component = parts[0].partition(".")[0]
    may_import_emitter = (
        parts[0] == "Claims" or parts in {("Claims.lean",), ("Implementation.lean",)}
        or parts[:2] == ("Implementation", "Export")
    )
    for name in _imports(path):
        if name == "ProtogaLattice":
            yield f"{path} imports the root aggregator {name}"
        if _under(name, "tests"):
            yield f"{path} imports the test library {name}"
        if name.startswith("ProtogaLattice.") and not _source(name).is_file():
            yield f"{path} imports missing module {name}"
        if _under(name, "ProtogaLattice.Claims") and component != "Claims":
            yield f"{path} imports the public claims through {name}"
        if name == "ProtogaLattice.Implementation" or _under(name, "ProtogaLattice.Implementation.Export"):
            if not may_import_emitter:
                yield f"{path} imports a vector emitter through {name}"


def _errors(files, sources, roots):
    for path in sources:
        if any(name == "tests.Meta.AuditNegative" or _under(name, "Challenge") for name in _imports(path)):
            yield f"{path} imports a negative-test or comparator challenge fixture"
    for path in files:
        if path.parts[0] == "ProtogaLattice":
            yield from _library_errors(path)
    for path in files:
        if path.parts[0] in {"PGLToMathlib", "PGLToMathlib.lean"}:
            for name in _imports(path):
                if not _under(name, "Mathlib") and not _under(name, "PGLToMathlib"):
                    yield f"{path} imports {name}; PGLToMathlib imports Mathlib and PGLToMathlib only"
    seen = _reachable(roots)
    for path in files:
        if ".".join(path.with_suffix("").parts) not in seen:
            yield f"unreachable Lean module: {path}"


def _main():
    files, sources = sys.stdin.read().split("\n\n")
    paths = [Path(name) for name in files.splitlines()]
    errors = _errors(paths, map(Path, sources.splitlines()), sys.argv[1:])
    failed = False
    for error in errors:
        failed = True
        print(f"[check] {error}", file=sys.stderr)
    return failed


if __name__ == "__main__":
    sys.exit(_main())
