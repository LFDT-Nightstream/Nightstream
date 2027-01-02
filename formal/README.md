# ProtogaLattice in Lean

The [Lean definitions](ProtogaLattice/Spec/) specify v1 of
[ProtogaLattice](https://eprint.iacr.org/2026/1317). Start with the
[claims guide](ProtogaLattice/Claims/README.md) to find a theorem and check its hypotheses.
[DEVIATIONS.md](DEVIATIONS.md) records what remains open for the deployed verifier,
including the 100-bit end-to-end target. The [trust guide](../TRUST.md) explains which
assumptions extend beyond Lean.

The [two-accumulator refresh claims](ProtogaLattice/Claims/README.md#two-accumulator-refresh) cover a
two-slot schedule, its honest run, a trace reader and a conditional reverse walk. Deployed v1 and
its fold limit are unchanged, and the extraction obligations are registered as open. The
[certificate log claims](ProtogaLattice/Claims/README.md#certificate-log-variant-l) prove long runs
in the random permutation model with a final verifier that checks every certificate and is not
succinct.

## Find a proof

Import `ProtogaLattice.Claims` for all [public statements](ProtogaLattice/Claims.lean).
Each public theorem applies one theorem outside the claims directory. Follow that name
to the proof. Use the [module index](MODULES.md) to locate definitions by topic.

For example, compare [the two v1 F′ claims](ProtogaLattice/Claims/FPrime/V1.lean).
Both require `4 + 4 < 2 ^ ℓz` and `V1LaneFits`. For any seed, `FPrime.v1_sound`
gives soundness. With the additional hypothesis `B.FitsSpans spans`, `FPrime.v1_encodes`
also gives completeness and four public state columns. See the
[definition of the conclusion](ProtogaLattice/Spec/IVC/Scheme/Targets.lean)
and the [proofs](ProtogaLattice/Proofs/FPrime/V1.lean).

Run all commands on this page from `formal/`. Check the
[premise list](artifacts/claims-premises.tsv) for the extra `hS` argument.

```sh
grep -F 'Claims.FPrime.v1_' artifacts/claims-premises.tsv
```

[STATUS.md](STATUS.md) lists test targets, their proving or refuting theorems, axioms,
named assumptions and fingerprints. A target can itself be an implication.
Check the full statement before citing a result.

## Build and audit

Use elan with the [pinned toolchain](lean-toolchain) and [dependencies](lake-manifest.json).
For a first build, fetch the Mathlib cache with `lake exe cache get`.
To rebuild one module and its imports, use the module name with a leading `+`.

```sh
lake build --wfail +ProtogaLattice.Proofs.FPrime.V1
lake env lean -Dprofiler=true ProtogaLattice/Proofs/FPrime/V1.lean
```

The second command profiles the file. For the full build, premise audit and documentation
checks, follow the [verification guide](../VERIFY.md#lean-statements-and-proofs).

If concurrent builds exhaust memory, use the [workflow's sequential build order](../.github/workflows/lean.yml).
For changes to executable definitions, regenerate the affected [test vectors](../vectors/README.md#regenerate-the-files).

## Maintain the audits

- Give each module a `# Title` docstring. Keep it under 1,500 lines and reachable
  from an explicit [Lake root](lakefile.toml). After adding, moving or retitling a
  module, run `python3 scripts/module_index.py`.
- Define a target in the relevant [test group](tests/) as a `def` returning `Prop`.
  State the target or its negation in a theorem. Use a unique test file name and
  the namespace `ProtogaLattice.Tests.<Name>`. Register new test files in the lakefile.
- Express assumptions as hypotheses. Add a fully qualified `#audit_axioms` line
  in the tests for every theorem. `python3 scripts/qualify_audits.py` expands short names.
  The [axiom audit](tests/Meta/AxiomAudit.lean) permits only `propext`, `Classical.choice`
  and `Quot.sound`. Use kernel-checked `@[csimp]` equalities for optimized executable bodies.
  The [static checks](scripts/check.sh) scan comments as well as code for forbidden
  proof shortcuts. Only marked [negative tests](tests/Meta/AuditNegative.lean) are exempt.
- If claim premises or proposition names change, rebuild the imported modules and run
  `lake env lean -Dweak.premiseCensus.write=true tests/Meta/PremiseCensus.lean`.
  Review both files in [artifacts](artifacts/). After the tests build, regenerate
  [STATUS.md](STATUS.md) with `python3 scripts/status.py`. Review any changed
  fingerprints against the sections of [SPEC.md](../SPEC.md) that cite them.

## Separate checks

The [Linux comparator](../.github/workflows/lean-comparator.yml) replays the
[frozen statements](comparator/Trusted/V1.lean) with Lean and nanoda.
It also checks the Paper 2 and machine-model links. To reproduce those two checks,
use a clean checkout of `anthropics/formal-math` at the revision in the workflow.

```sh
bash scripts/check_paper2.sh /path/to/formal-math
bash scripts/check_formal_math_tm2.sh /path/to/formal-math
```

[DR-056](../paper/decisions/DR-056-local-proof-replay.md#replay) gives the pinned
revisions and commands for the DR-037 memory proofs and the W24 Akita model.
The [active checks](../.github/workflows/lean.yml) use neither archive.

For the paper's line references, see the [errata](../paper/errata.md) and the local
copy described in [VERIFY.md](../VERIFY.md). [NOTICE](../NOTICE) credits the SuperNeo
compression code. [PGLToMathlib](PGLToMathlib/README.md) holds generic lemmas for upstream use.

## Sources for the proof models

- Oracle queries and replay draw on [VCVio random-oracle semantics](https://github.com/Verified-zkEVM/VCVio/blob/ddb5a3464276d888da1f4809e93132f0f89007f0/VCVio/OracleComp/QueryTracking/RandomOracle/EagerTable.lean#L138-L153) and [VCVio, Appendix G.4](https://eprint.iacr.org/2026/899). For the checkpoint argument see [Zhang and Zhang, Lemma 5](https://eprint.iacr.org/2026/2936). The preset experiment follows [Coretti et al., §§2.2 and 6.1](https://eprint.iacr.org/2017/937).
- Paper 2 uses [Definition 10.1](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/PaperDefs/P02.lean#L152-L157) and [Theorem 10.2](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/PaperDefs/P02.lean#L437-L447). Compare the [statement's constant](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/proof/QLStatement/P02/Text/One.lean#L86-L87) with [its use in the proof](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/proof/QL/Papers/P02.lean#L181-L191). The [machine simulation](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/proof/QL/Consistency/Turing/Oracle.lean#L737-L750) is a separate result.
