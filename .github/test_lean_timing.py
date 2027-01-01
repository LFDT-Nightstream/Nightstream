import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import lean_report as report

REPO = {"full_name": "owner/repo"}
RUN = dict(id=3, head_branch="nico/topic", head_sha="a" * 64, run_attempt=1, created_at="2026-12-31T01:00:00Z",
           conclusion="success", head_repository=REPO, html_url="https://github.com/owner/repo/actions/runs/3")
PR = dict(number=42, state="open", head=dict(ref=RUN["head_branch"], sha=RUN["head_sha"], repo=REPO))
BOT = dict(login="github-actions[bot]", type="Bot")


class LeanTiming(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.summary = self.folder / "summary"
        self.enterContext(patch.dict(os.environ, RUNNER_TEMP=tmp.name, GITHUB_JOB="proofs",
                                     GITHUB_STEP_SUMMARY=str(self.summary),
                                     HELPERS=str(Path(__file__).with_name("lean_checks.sh")),
                                     GITHUB_RUN_ID="3", GITHUB_RUN_ATTEMPT="1", GITHUB_SHA=RUN["head_sha"]))

    def shell(self, contents):
        script = self.folder / "step"
        script.write_text(contents)
        command = [sys.executable, Path(__file__).with_name("lean_timing.py"), script]
        return subprocess.run(command, capture_output=True, text=True)

    def test_builds_accumulate_and_keep_shell_failure(self):
        first = self.shell("echo '✔ [7279/7330] Built ProtogaLattice.Proofs.X (1.0s)'\n"
                           "echo '✔ [20/50] Built Mathlib.X (9s)'\n"
                           "echo '✔ [21/50] Replayed ProtogaLattice.Cached (1s)'")
        self.assertEqual(first.returncode, 0)
        result = self.shell("echo 'ℹ [1/2] Built tests.X (150ms)' >&2\n(exit 17)\necho unreachable")
        self.assertEqual(result.returncode, 17)
        self.assertEqual(result.stdout, "ℹ [1/2] Built tests.X (150ms)\n")
        record = json.loads((self.folder / "lean-3-1-proofs.json").read_bytes())
        self.assertEqual(record["modules"], {"ProtogaLattice.Proofs.X": 1, "tests.X": .15})
        self.assertGreater(record["wall"], 0)
        self.assertGreater(record["peak_mib"], 0)
        self.assertGreaterEqual(record["cpu"], 0)

    def test_summary_preserves_background_failures(self):
        result = self.shell("""
            source "$HELPERS"
            suite "Lane tests"
            (exit 17) &
            pid=$!
            check "Inputs" true
            check "Lane package" wait "$pid"
            echo unreachable
        """)
        self.assertEqual(result.returncode, 17)
        self.assertNotIn("unreachable", result.stdout)
        self.assertIn("::error title=Lane package::Exit code 17", result.stdout)
        self.assertEqual(self.summary.read_text().splitlines(), [
            "| Lane tests | Result |", "|---|---|", "| Inputs | Passed |", "| Lane package | Failed |",
        ])

    def test_summary_reports_failed_pipeline_input(self):
        result = self.shell("""
            source "$HELPERS"
            set -o pipefail
            build() { (exit 19) | cat; }
            check "Generators" build
        """)
        self.assertEqual(result.returncode, 19)
        self.assertIn("| Generators | Failed |", self.summary.read_text())

    def test_timing_write_failure_does_not_fail_build(self):
        with patch.dict(os.environ, RUNNER_TEMP=str(self.folder / "missing")):
            result = self.shell("echo done")
        self.assertEqual(result.returncode, 0)
        self.assertIn("done", result.stdout)
        self.assertIn("::warning::", result.stdout)


def archive(run, modules, job="proofs", attempt=1, **kwargs):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        data = dict(wall=10, cpu=20, peak_mib=42, cache="b" * 64, sha=run["head_sha"], modules=modules)
        bundle.writestr(f'lean-{run["id"]}-{attempt}-{job}.json', json.dumps(data | kwargs))
    return stream.getvalue()


class JobLogs(unittest.TestCase):
    @patch.dict(os.environ, GITHUB_REPOSITORY=REPO["full_name"])
    def test_reads_colored_rust_logs_without_printing_them(self):
        log = b"\x1b[36;1mcargo test\x1b[0m\n2027-01-01T01:01:01Z peak_kib=12345\n"
        with patch.object(subprocess, "Popen") as command:
            process = command.return_value.__enter__.return_value
            process.stdout = io.BytesIO(log)
            process.wait.return_value = 0
            self.assertEqual(report.rust_report.peak({"id": 4}, report.api), 12345)
            self.assertIn("--allow-escape-sequences", command.call_args.args[0])
            self.assertIs(command.call_args.kwargs["stdout"], subprocess.PIPE)


class Report(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.summary = Path(tmp.name) / "summary"
        self.enterContext(patch.dict(os.environ, GITHUB_REPOSITORY=REPO["full_name"],
                                     GITHUB_STEP_SUMMARY=str(self.summary)))
        self.history = [RUN | dict(id=i, head_branch="main", head_sha=str(i) * 64) for i in (2, 1)]
        self.payloads = {3: archive(RUN, {"tests.A": 2, "tests.B": 10, "tests.New": 1}),
                         2: archive(self.history[0], {"tests.A": 5}, wall=14),
                         1: archive(self.history[1], {"tests.A": 1, "tests.B": 6})}
        self.human = dict(id=8, user=dict(login="human"), body=report.MARKER + "\ntext")
        self.comments = [self.human]
        self.live = PR
        self.run = RUN
        self.rust_runs = []
        self.writes = []
        self.enterContext(patch.object(report, "api", self.api))

    def api(self, path, method="GET", body=None):
        if method != "GET":
            self.writes.append((method, path, body))
        elif path.startswith("actions/workflows/lean.yml/runs?"):
            return {"workflow_runs": self.history if "branch=main" in path else [self.run]}
        elif path.startswith("actions/workflows/rust.yml/runs?"):
            return {"workflow_runs": self.rust_runs}
        elif "/jobs?" in path:
            return {"jobs": [dict(name="proofs", run_attempt=1, conclusion="success")]}
        elif "/artifacts?" in path:
            return {"artifacts": [dict(name="lean-proofs-1", id=int(path.split("/")[2]),
                                       expired=False, size_in_bytes=500)]}
        elif path.endswith("/zip"):
            return self.payloads[int(path.split("/")[2])]
        elif path.startswith("pulls?"):
            return [PR]
        elif path.startswith("issues/42/comments"):
            start = (int(path.split("page=")[-1]) - 1) * 100
            return self.comments[start:start + 100]
        elif path == "pulls/42":
            return self.live
        else:
            self.fail(path)

    def test_late_open_then_update_once_across_pages(self):
        report.main({"pull_request": PR})
        self.assertEqual(self.writes[0][:2], ("POST", "issues/42/comments"))
        body = self.writes[0][2]
        self.assertEqual(body + "\n", self.summary.read_text())
        self.assertIn("| Proofs and axioms | success | 10.0 | 14.0 `222222222222` | -4.0 | 20.0 | 42.0 |", body)
        self.assertIn("| `tests.B` | 10 | 6 | +4 | `111111111111` |", body)
        self.assertIn("| `tests.A` | 2 | 5 | -3 |", body)
        self.assertIn("**3** project modules in Proofs and axioms, compared with **1**", body)
        self.assertIn("matching timings for **2**", body)
        self.assertNotIn("tests.A", body.split("### Slowest")[0])
        self.comments = [self.human] * 99 + [dict(user=BOT, body="unrelated"), dict(id=9, user=BOT, body=body)]
        report.main({"workflow_run": RUN})
        self.assertEqual(len(self.writes), 1)
        self.payloads[1] = archive(self.history[1], {"tests.B": 1}, cache="c" * 64)
        report.main({"workflow_run": RUN})
        self.assertEqual(self.writes[1][:2], ("PATCH", "issues/comments/9"))
        self.assertIn("matching timings for **1**", self.writes[1][2])

    def test_rust_updates_the_same_comment_only_for_this_commit(self):
        rust = RUN | dict(id=4)
        self.rust_runs = [rust | dict(head_sha="b" * 64)]
        with patch.object(report.rust_report, "report", return_value="## Rust checks") as render:
            report.main({"workflow_run": RUN})
            render.assert_not_called()
            self.comments.append(dict(id=9, user=BOT, body=self.writes[0][2]))
            self.rust_runs = [rust]
            report.main({"workflow_run": rust})
            render.assert_called_once()
        self.assertEqual(self.writes[1][:2], ("PATCH", "issues/comments/9"))
        body = self.writes[1][2]
        self.assertTrue(body.startswith(report.MARKER + "\n## Rust checks"))
        self.assertIn("## Lean timings", body)
        self.assertEqual(body.count(report.MARKER), 1)

    def test_job_titles_and_ids_across_runs(self):
        run = RUN | dict(run_attempt=2)
        main = self.history[0]
        ids = ("proofs", "vectors", "golden")
        titles = ("Proofs and axioms", "Starstream and protocol tests", "Akita replay and lane tests")

        def responses(build, names):
            jobs, artifacts, payloads = [], [], []
            for job, name in zip(ids, names):
                attempt = build["run_attempt"] if job == "vectors" else 1
                jobs.append(dict(name=name, run_attempt=attempt, conclusion="success"))
                artifacts.append(dict(name=f"lean-{job}-{attempt}", id=len(artifacts),
                                      expired=False, size_in_bytes=500))
                payloads.append(archive(build, {}, job, attempt))
            jobs.append(dict(name="Proofs and axioms extra", run_attempt=1, conclusion="failure"))
            return [{"artifacts": artifacts}, {"jobs": jobs}, *payloads]

        for current_names, main_names in [(titles, ids), (ids, titles), (titles, titles)]:
            calls = responses(run, current_names) + [{"workflow_runs": [main]}] + responses(main, main_names)
            with self.subTest(current=current_names, main=main_names), patch.object(report, "api", side_effect=calls):
                current = report.samples(run)
                body = report.render(run, current, *report.baseline(run, current))
                self.assertIn("## Lean timings", body)
                for title in titles:
                    self.assertIn(f"| {title} | success | 10.0 | 10.0 `222222222222` |", body)

    def test_rerun_retains_unchanged_job_and_handles_missing_baseline(self):
        self.history = []
        self.run = RUN | dict(run_attempt=2)
        self.payloads[3] = archive(RUN, {})
        report.main({"workflow_run": self.run})
        self.assertIn("No comparable main build", self.summary.read_text())
        self.assertIn("rebuilt **0** project modules", self.summary.read_text())

    def test_skipped_push_keeps_the_existing_comment(self):
        calls = [{"workflow_runs": [RUN]}, {"workflow_runs": []}, {"artifacts": []}]
        with patch.object(report, "api", side_effect=calls):
            report.main({"workflow_run": RUN})
        self.assertFalse(self.summary.exists())

    def test_failed_job_keeps_partial_measurements_without_a_wall_delta(self):
        timing = dict(wall=9, cpu=14, peak_mib=42, modules={})
        jobs = dict(proofs=report.Job("success", timing), vectors=report.Job("failure", timing),
                    golden=report.Job("failure", None))
        baseline = {"vectors": report.Baseline(RUN["head_sha"], 20, 0)}
        body = report.render(RUN | dict(conclusion="failure"), jobs, baseline, {})
        self.assertIn("| Starstream and protocol tests | failure | 9.0 | — | — | 14.0 | 42.0 |", body)
        self.assertIn("| Akita replay and lane tests | failure | — | — | — | — | — |", body)

    def test_rejects_wrong_run_head_repo_or_state(self):
        for change in [dict(state="closed"), dict(head=PR["head"] | dict(sha="c" * 64)),
                       dict(head=PR["head"] | dict(repo=dict(full_name="fork/repo"))),
                       dict(head=PR["head"] | dict(ref="other"))]:
            self.live = PR | change
            report.main({"workflow_run": RUN})
        self.live = PR
        report.main({"workflow_run": RUN | dict(id=1)})
        report.main({"workflow_run": RUN | dict(run_attempt=2)})
        self.assertEqual(self.writes, [])

    def test_unreachable_main_still_reports_this_build(self):
        def unavailable(path, *args):
            if "branch=main" in path:
                raise subprocess.CalledProcessError(1, "gh")
            return self.api(path, *args)

        with patch.object(report, "api", unavailable), patch("sys.stdout", new=io.StringIO()):
            report.main({"workflow_run": RUN})
        self.assertIn("No comparable main build", self.summary.read_text())
        self.assertIn("tests.B", self.writes[0][2])

    def test_rejects_malformed_or_mismatched_artifact(self):
        self.enterContext(patch("sys.stdout", new=io.StringIO()))
        for payload in (archive(RUN, {"tests.X\n@mention": 1}), archive(RUN, {}, wall=float("nan")),
                        archive(RUN, {}, sha="f" * 64), b"bad zip"):
            self.payloads[3] = payload
            report.main({"workflow_run": RUN})
        self.assertEqual(self.writes, [])
        self.assertFalse(self.summary.exists())


if __name__ == "__main__":
    unittest.main()
