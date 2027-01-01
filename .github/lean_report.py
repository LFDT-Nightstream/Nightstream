import io
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode

import rust_report
from lean_timing import MODULE

JOBS = dict(line.split("=", 1) for line in Path(__file__).with_name("lean-jobs.env").read_text().splitlines())
JOB_IDS = {label: name for name, label in JOBS.items()}
MARKER = "<!-- nightstream-lean-timings -->"
LIMIT = 2_000_000


class Job(NamedTuple):
    status: str
    timing: dict | None


class Baseline(NamedTuple):
    sha: str
    wall: float
    rebuilt: int


def api(path, method="GET", body=None):
    command = ["gh", "api", f'repos/{os.environ["GITHUB_REPOSITORY"]}/{path}', "-X", method]
    payload = None
    if body is not None:
        command.extend(["--input", "-"])
        payload = json.dumps({"body": body}).encode()
    if path.endswith("/logs"):
        command.append("--allow-escape-sequences")
        with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
            result = process.stdout.read(8_000_000)
            if len(result) == 8_000_000:
                process.kill()
                return b""
            if process.wait():
                return b""
            return result
    result = subprocess.check_output(command, input=payload)
    return result if path.endswith("/zip") else json.loads(result)


def read_json(artifact, filename):
    if artifact["expired"] or artifact["size_in_bytes"] > LIMIT:
        return None
    payload = api(f'actions/artifacts/{artifact["id"]}/zip')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.namelist() != [filename] or archive.getinfo(filename).file_size > LIMIT:
            raise ValueError("unexpected timing archive")
        return json.loads(archive.read(filename))


def read_sample(artifact, filename, sha):
    data = read_json(artifact, filename)
    if data is None:
        return None
    if data["sha"] != sha or not re.fullmatch("[0-9a-f]{64}", data["cache"]):
        raise ValueError("invalid build identity")
    modules = data["modules"]
    if not isinstance(modules, dict) or any(len(n) > 256 or not re.fullmatch(MODULE, n) for n in modules):
        raise ValueError("invalid module name")
    for value in (data["wall"], data["cpu"], data["peak_mib"], *modules.values()):
        if type(value) not in (int, float) or not 0 <= value < 1e12:
            raise ValueError("invalid measurement")
    return data


def samples(run, requested=JOBS):
    root = f'actions/runs/{run["id"]}'
    results = {name: Job("unavailable", None) for name in requested}
    artifacts = {a["name"]: a for a in api(root + "/artifacts?per_page=100")["artifacts"]}
    if not artifacts:
        return results
    jobs = api(root + "/jobs?filter=latest&per_page=100")["jobs"]
    for job in jobs:
        name = JOB_IDS.get(job["name"], job["name"])
        if name not in requested:
            continue
        attempt = job["run_attempt"]
        artifact = artifacts.get(f"lean-{name}-{attempt}")
        data = None
        if artifact:
            filename = f'lean-{run["id"]}-{attempt}-{name}.json'
            try:
                data = read_sample(artifact, filename, run["head_sha"])
            except (ValueError, TypeError, KeyError, RuntimeError, zipfile.BadZipFile,
                    subprocess.CalledProcessError) as error:
                print(f"::warning::Could not read {name} timing ({type(error).__name__})")
        results[name] = Job(job["conclusion"], data)
    return results


def baseline(run, current):
    query = urlencode(dict(event="push", branch="main", status="success", per_page=10,
                           created="<" + run["created_at"]))
    history = api(f"actions/workflows/lean.yml/runs?{query}")["workflow_runs"]
    previous, modules = {}, {}
    needed = {name for name, job in current.items() if job.timing}
    proof = current["proofs"].timing
    rebuilt = set(proof["modules"]) if proof else set()
    for old in history:
        if not needed:
            break
        for job, (status, data) in samples(old, needed).items():
            if status != "success" or not data or data["cache"] != current[job].timing["cache"]:
                continue
            sha = old["head_sha"]
            previous.setdefault(job, Baseline(sha[:12], data["wall"], len(data["modules"])))
            if job == "proofs":
                for name in rebuilt.intersection(data["modules"]):
                    modules.setdefault(name, (data["modules"][name], sha))
            if job != "proofs" or len(modules) == len(rebuilt):
                needed.remove(job)
    return previous, modules


def module_table(title, names, rebuilt, modules):
    if not names:
        return []
    lines = ["", f"### {title}", "", "| Module | Current (s) | Main (s) | Δ (s) | Main commit |",
             "|---|---:|---:|---:|---|"]
    for name in names[:5]:
        row = f"| `{name}` | {rebuilt[name]:g} |"
        if name in modules:
            old, sha = modules[name]
            row += f" {old:g} | {rebuilt[name] - old:+g} | `{sha[:12]}` |"
        else:
            row += " — | — | — |"
        lines.append(row)
    return lines


def render(run, current, previous, modules):
    lines = [MARKER, "## Lean timings", "",
             f'[{run["head_sha"][:12]}]({run["html_url"]}/attempts/{run["run_attempt"]}) · {run["conclusion"]}',
             "", "| Job | Status | Wall (s) | Main (s) | Δ (s) | CPU (s) | Peak RSS (MiB) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for job, (status, data) in current.items():
        if not data:
            lines.append(f"| {JOBS[job]} | {status} | — | — | — | — | — |")
            continue
        comparison = "— | —"
        if job in previous and status == "success":
            base = previous[job]
            comparison = f'{base.wall:.1f} `{base.sha}` | {data["wall"] - base.wall:+.1f}'
        lines.append(f'| {JOBS[job]} | {status} | {data["wall"]:.1f} | {comparison} | '
                     f'{data["cpu"]:.1f} | {data["peak_mib"]:.1f} |')

    if not previous:
        lines += ["", "No comparable main build is available yet."]
    proof = current["proofs"].timing
    if proof:
        rebuilt = proof["modules"]
        noun = "module" if len(rebuilt) == 1 else "modules"
        count = f"Lake rebuilt **{len(rebuilt):,}** project {noun} in {JOBS['proofs']}"
        if "proofs" in previous:
            base = previous["proofs"]
            count += f", compared with **{base.rebuilt:,}** on `main` at `{base.sha}`"
        lines += ["", count + "."]
        if rebuilt:
            lines.append(f"Recent `main` builds have matching timings for **{len(modules):,}**.")
        increases = [n for n in modules if rebuilt[n] > modules[n][0]]
        slowest = sorted(rebuilt, key=rebuilt.get, reverse=True)
        largest = sorted(increases, key=lambda n: (rebuilt[n] - modules[n][0], n), reverse=True)
        lines += module_table("Largest increases", largest, rebuilt, modules)
        lines += module_table("Slowest rebuilt modules", slowest, rebuilt, modules)

    lines += ["", "Timings cover build and check commands after setup and cache fetch. "
              "CPU includes user and system time. Peak RSS is the maximum for one process.",
              "", "The report checks the ten preceding successful `main` pushes and uses the most recent "
              "timing with the same Lean toolchain and manifest. Runner load and incremental caches vary."]
    return "\n".join(lines)


def publish(number, run, body):
    page = 1
    while True:
        comments = api(f"issues/{number}/comments?per_page=100&page={page}")
        target = next((c for c in comments if c["user"] and c["user"]["login"] == "github-actions[bot]"
                       and c["user"]["type"] == "Bot" and c["body"].startswith(MARKER + "\n")), None)
        if target or len(comments) < 100:
            break
        page += 1
    pr = api(f"pulls/{number}")
    head = pr["head"]
    if (pr["state"] != "open" or not head["repo"] or head["repo"]["full_name"] != os.environ["GITHUB_REPOSITORY"]
            or head["ref"] != run["head_branch"] or head["sha"] != run["head_sha"]):
        return
    if not target:
        api(f"issues/{number}/comments", "POST", body)
    elif target["body"] != body:
        api(f'issues/comments/{target["id"]}', "PATCH", body)


def lean_section(run):
    current = samples(run)
    if not any(job.timing for job in current.values()):
        return ""
    try:
        previous, modules = baseline(run, current)
    except subprocess.CalledProcessError:
        print("::warning::Could not fetch Lean timings from main")
        previous, modules = {}, {}
    return render(run, current, previous, modules).removeprefix(MARKER + "\n")


def main(event):
    pr = event.get("pull_request")
    trigger = event.get("workflow_run")
    branch = pr["head"]["ref"] if pr else trigger["head_branch"]
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = pr["head"]["sha"] if pr else trigger["head_sha"]
    if pr and pr["head"]["repo"]["full_name"] != repo:
        return
    query = urlencode(dict(event="push", branch=branch, per_page=1))
    builds = {}
    for workflow in ("lean", "rust"):
        runs = api(f"actions/workflows/{workflow}.yml/runs?{query}")["workflow_runs"]
        if not runs:
            continue
        latest = runs[0]
        if (latest["conclusion"] in ("success", "failure") and latest["head_branch"] == branch
                and latest["head_sha"] == sha and latest["head_repository"]["full_name"] == repo):
            builds[workflow] = latest
    if not builds or (trigger and not any(
            (r["id"], r["run_attempt"]) == (trigger["id"], trigger["run_attempt"]) for r in builds.values())):
        return
    run = next(iter(builds.values()))
    lean = lean_section(builds["lean"]) if "lean" in builds else ""
    rust = rust_report.report(builds["rust"], api, read_json) if "rust" in builds else ""
    if not (lean or rust):
        return
    body = MARKER + "\n" + "\n\n".join(filter(None, (rust, lean)))
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        print(body, file=summary)
    owner = repo.split("/")[0]
    pulls = [pr] if pr else api("pulls?" + urlencode(dict(state="open", head=f"{owner}:{branch}")))
    for pull in pulls:
        publish(pull["number"], run, body)


if __name__ == "__main__":
    main(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes()))
