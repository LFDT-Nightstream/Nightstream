# Fixtures

These files are copied unchanged from SuperNeo-deprecated at commit `730c07e9` (Apache-2.0; see
`NOTICE`). Their generators live in that repository, so a change to a fixture starts there.
Lean names below are that repository's.

| File | Source in that repository | Generator |
| --- | --- | --- |
| `poseidon2-vectors.json` | `scripts/poseidon2/vectors.json` | `scripts/poseidon2/derive.py`, checked by `check.py` |
| `nebula-memory-v1-start.json`, `nebula-memory-n1-start.json`, `nebula-memory-v1-other-start.json` | `crates/nightstream/tests/fixtures/` | `emitBoundedDepth --application-start` in `formal/nightstream-fprime` |
| `nebula-memory-v1-terminal.json`, `nebula-memory-n1-terminal.json` | `crates/nightstream/tests/fixtures/` | `emitBoundedDepth --application-terminal` in `formal/nightstream-fprime` |
| `nebula-gate-parity-v1.json` | `formal/nightstream-fprime/artifacts/nightstream-fprime-nebula-gate-parity-v1.json` | the Lean memory gate artifact of `formal/nightstream-fprime` |

The start files hold `D_init` of each program (`initRootWords`). The terminal files hold the
SPEC.md Algorithm 8 cases of each plan (`NebulaMemoryTerminal.cases`); this crate reads only their
carry words and the final state digests of the accepted cases. The gate file holds the
SPEC.md section 7.1 rule 6 decisions (`Spec.Nebula.SegmentGate`).
