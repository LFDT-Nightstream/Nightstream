import unittest
from unittest.mock import Mock

import proof_timings
import rust_report


def fixture():
    def proof(seconds):
        return dict(push_ns=10_000_000, compress_ns=seconds * 10**9, verify_ns=20_000_000, bytes=100)

    pairs = [dict(direct=[proof(1), proof(1), proof(n)], folded=proof(n)) for n in (2, 3, 8)]
    return dict(sha="a" * 64, workload="b" * 64, pairs=pairs, peak_kib=2**20)


class ProofTimings(unittest.TestCase):
    def test_aggregate_each_round_before_taking_medians(self):
        data = fixture()
        body = proof_timings.render(data, data, compare=True)
        self.assertIn("1 direct | 1.01 s | 20.0 ms | **1.03 s**", body)
        self.assertIn("3 direct | 5.03 s | 60.0 ms | **5.09 s** | 1.70 s | 300 | +0.0%", body)
        self.assertIn("1 folded (3 creates) | 3.01 s | 20.0 ms | **3.03 s** | 1.01 s", body)
        self.assertIn("4.09–10.09 s | 3 |", body)
        self.assertIn("1.00 GiB", body)
        self.assertIn("0.60× proving time · -66.7% verification time · -66.7% proof bytes", body)
        self.assertNotIn("vs main", proof_timings.render(data))

    def test_rejects_incomplete_and_malformed_samples(self):
        data = fixture()
        sha = data["sha"]
        self.assertEqual(proof_timings.validate(data, sha), data)
        for bad in [dict(sha="c" * 64), dict(peak_kib=-1), dict(pairs=data["pairs"][:2]), dict(workload="bad")]:
            with self.assertRaises(ValueError):
                proof_timings.validate(data | bad, sha)
        for bad in (False, float("nan"), 0, -1, "@user"):
            data["pairs"][1]["direct"][0]["verify_ns"] = bad
            with self.assertRaises(ValueError):
                proof_timings.validate(data, sha)
        data["pairs"][1]["direct"].pop()
        with self.assertRaises(ValueError):
            proof_timings.validate(data, sha)

    def test_rerun_compares_only_the_same_workload(self):
        data = fixture()
        start = "2027-01-01T03:00:00Z"
        end = "2027-01-01T03:08:18Z"
        run = dict(id=7, head_sha=data["sha"], run_attempt=2, created_at=start, run_started_at=start,
                   updated_at=end, html_url="https://github.com/owner/repo/actions/runs/7")
        job = dict(name=rust_report.BENCHMARK, id=9, started_at=start, completed_at=end,
                   run_attempt=1, conclusion="success", steps=[])
        failed = job | dict(name="Lane proofs", id=10, run_attempt=2, conclusion="failure",
                            steps=[dict(number=4, conclusion="failure")])
        artifact = dict(name="starstream-proofs-1", expired=False)
        other = data | dict(workload="c" * 64)
        for previous, expected in [(data, "+0.0%"), (other, "No comparable main run")]:
            api = Mock(side_effect=[dict(jobs=[job, failed]), dict(artifacts=[artifact]),
                                    dict(workflow_runs=[run]), dict(jobs=[job]), dict(artifacts=[artifact]),
                                    b"Z peak_kib=1024\nZ peak_kib=2097152\n", b""])
            body = rust_report.report(run, api, Mock(side_effect=[data, previous]))
            self.assertIn(expected, body)
            self.assertIn("2.00 GiB peak", body)
            self.assertIn("1/2 passed", body)
            self.assertIn("/job/10#step:4:1", body)
            self.assertNotIn("passed](" + run["html_url"] + "/attempts/2) · 8m", body)

    def test_ignores_wrong_attempt_or_failed_benchmark(self):
        job = dict(name=rust_report.BENCHMARK, run_attempt=2, conclusion="success")
        api = Mock(return_value=dict(artifacts=[dict(name="starstream-proofs-1", expired=False)]))
        reader = Mock()
        for status in ("failure", "success"):
            self.assertIsNone(rust_report.proof_sample({"id": 7}, [job | dict(conclusion=status)], api, reader))
        reader.assert_not_called()
