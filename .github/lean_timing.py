import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

MODULE = (r"(?:ProtogaLattice|PGLToMathlib|tests|scripts|Trusted|Solution|Challenge|"
          r"PGLApplication|test_fixture|Check)(?:\.[A-Za-z0-9_]+)*")
BUILT = re.compile(rf"\[\d+/\d+\] Built ({MODULE}) \(([0-9]+(?:\.[0-9]+)?)(ms|s)\)$")
ANSI = re.compile(rb"\x1b\[[0-9;]*m")


def record(job, wall, modules):
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    path = Path(os.environ["RUNNER_TEMP"]) / f"lean-{run}-{attempt}-{job}.json"
    if path.exists():
        data = json.loads(path.read_bytes())
    else:
        formal = Path(__file__).resolve().parents[1] / "formal"
        inputs = (formal / "lean-toolchain").read_bytes() + (formal / "lake-manifest.json").read_bytes()
        data = dict(sha=os.environ["GITHUB_SHA"], cache=hashlib.sha256(inputs).hexdigest(),
                    wall=0, cpu=0, peak_mib=0, modules={})
    data["wall"] += wall
    data["cpu"] += usage.ru_utime + usage.ru_stime
    # https://github.com/apple-oss-distributions/xnu/blob/main/bsd/man/man2/getrusage.2
    # https://man7.org/linux/man-pages/man2/getrusage.2.html
    rss_per_mib = 1024**2 if sys.platform == "darwin" else 1024
    data["peak_mib"] = max(data["peak_mib"], usage.ru_maxrss / rss_per_mib)
    data["modules"].update(modules)
    path.write_text(json.dumps(data))


def measure(script):
    job = os.environ["GITHUB_JOB"]
    modules = {}
    start = time.monotonic()
    stream = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT) if job == "proofs" else {}
    with subprocess.Popen(["bash", "-e", script], **stream) as child:
        if child.stdout:
            for line in child.stdout:
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
                match = BUILT.search(ANSI.sub(b"", line).decode(errors="replace"))
                if match:
                    name, value, unit = match.groups()
                    modules[name] = float(value) / (1000 if unit == "ms" else 1)
        status = child.wait()
    try:
        record(job, time.monotonic() - start, modules)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"::warning::Could not record Lean timing ({type(error).__name__})")
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(measure(sys.argv[1]))
