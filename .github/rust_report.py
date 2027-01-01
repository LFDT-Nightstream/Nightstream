import re
import subprocess
import zipfile
from datetime import datetime
from urllib.parse import urlencode

import proof_timings

BENCHMARK = "Starstream proof timings"


def proof_sample(run, jobs, api, read_json):
    job = next((j for j in jobs if j["name"] == BENCHMARK and j["conclusion"] == "success"), None)
    if not job:
        return None
    name = f"starstream-proofs-{job['run_attempt']}"
    artifacts = api(f"actions/runs/{run['id']}/artifacts?per_page=100")["artifacts"]
    for artifact in artifacts:
        if artifact["name"] == name and not artifact["expired"]:
            try:
                return proof_timings.validate(read_json(artifact, "proofs.json"), run["head_sha"])
            except (ValueError, TypeError, KeyError, RuntimeError, zipfile.BadZipFile,
                    subprocess.CalledProcessError) as error:
                print(f"::warning::Could not read proof timings ({type(error).__name__})")
    return None


def elapsed(job):
    start = datetime.fromisoformat(job["started_at"])
    return int((datetime.fromisoformat(job["completed_at"]) - start).total_seconds())


def duration(seconds):
    minutes, left = divmod(seconds, 60)
    return f"{minutes}m {left:02}s" if minutes else f"{left}s"


def peak(job, api):
    try:
        log = api(f"actions/jobs/{job['id']}/logs")
    except subprocess.CalledProcessError:
        return None
    sizes = re.findall(rb"Z peak_kib=(\d{1,10})\r?$", log, re.MULTILINE)
    return max(map(int, sizes), default=None)


def job_table(run, jobs, base, peaks):
    active = [j for j in jobs if j["conclusion"] != "skipped"]
    passed = sum(j["conclusion"] == "success" for j in active)
    url = f"{run['html_url']}/attempts/{run['run_attempt']}"
    wall = datetime.fromisoformat(run["updated_at"]) - datetime.fromisoformat(run["run_started_at"])
    peak_kib = max(filter(None, peaks.values()), default=None)
    title = f"## Rust checks · [{passed}/{len(active)} passed]({url})"
    if all(j["run_attempt"] == run["run_attempt"] for j in active):
        title += f" · {duration(int(wall.total_seconds()))}"
    if peak_kib:
        title += f" · {peak_kib / 2**20:.2f} GiB peak"
    lines = [title, ""]
    if len(active) < len(jobs):
        lines += [f"{len(jobs) - len(active)} skipped. Constant-time tests run nightly or on demand.", ""]
    failed = []
    rows = []
    for job in sorted(active, key=elapsed, reverse=True):
        name = job["name"]
        label = name if re.fullmatch(r"[a-zA-Z0-9 ,()._-]{1,90}", name) else "Rust job"
        failure = next((s["number"] for s in job["steps"] if s["conclusion"] == "failure"), None)
        anchor = f"#step:{failure}:1" if failure else ""
        link = f"[{label}]({run['html_url']}/job/{job['id']}{anchor})"
        status = job["conclusion"]
        if status != "success":
            failed.append(link)
        seconds = elapsed(job)
        delta = f"{seconds - base[name]:+d}s" if name in base and status == "success" else "—"
        rss = peaks.get(job["id"])
        memory = f"{rss / 2**20:.2f} GiB" if rss else "—"
        rows.append(f"| {link} | {status} | {duration(seconds)} | {delta} | {memory} |")
    if failed:
        lines += ["Failed or cancelled " + ", ".join(failed), ""]
    lines += ["<details><summary>Jobs by duration</summary>", "",
              "| Job | Result | Wall | vs main | Peak RSS |", "|---|---|---:|---:|---:|", *rows, "",
              "Wall includes setup. Peak RSS is the largest process in a timed shell step. "
              "The `rust` check covers workspace, release, Akita, platform and frontend tests. "
              "Proof timings, fuzzing, the dependency audit and minimum Rust version report separately.",
              "", "</details>"]
    return "\n".join(lines)


def report(run, api, read_json):
    def jobs_for(build):
        return api(f"actions/runs/{build['id']}/jobs?filter=latest&per_page=100")["jobs"]

    jobs = jobs_for(run)
    if not any(j["name"] == BENCHMARK and j["conclusion"] != "skipped" for j in jobs):
        return ""
    data = proof_sample(run, jobs, api, read_json)
    base, previous = {}, None
    query = urlencode(dict(event="push", branch="main", status="success", per_page=10,
                           created="<" + run["created_at"]))
    try:
        history = api(f"actions/workflows/rust.yml/runs?{query}")["workflow_runs"] if data else []
        for old in history:
            prior_jobs = jobs_for(old)
            sample = proof_sample(old, prior_jobs, api, read_json)
            if sample and sample["workload"] == data["workload"]:
                previous = sample
                base = {j["name"]: elapsed(j) for j in prior_jobs if j["conclusion"] == "success"}
                break
    except subprocess.CalledProcessError:
        print("::warning::Could not fetch Rust timings from main")
    peaks = {j["id"]: peak(j, api) for j in jobs if j["conclusion"] != "skipped"}
    sections = [proof_timings.render(data, previous, compare=True)] if data else []
    sections.append(job_table(run, jobs, base, peaks))
    return "\n\n".join(sections)
