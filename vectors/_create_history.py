import lzma
from pathlib import Path
import shutil
import sys


def _prepare(ordered, directory):
    shutil.copyfile(ordered / "authorized-amount.wasm", directory / "authorized-amount.wasm")
    for name in ("input.json", "rows.json"):
        with lzma.open(ordered / (name + ".xz")) as src, (directory / name).open("wb") as dest:
            shutil.copyfileobj(src, dest)


if __name__ == "__main__":
    _, action, path = sys.argv
    if action == "prepare":
        _prepare(Path(__file__).resolve().parent / "starstream/ordered_create", Path(path))
    elif action == "emit":
        from create_history_check import _finish
        _finish(Path(path), True)
    else:
        raise ValueError(action)
