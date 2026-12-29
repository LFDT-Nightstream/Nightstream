# DR-002: what v1 implements, and what Lean proves before Rust

Status: **Accepted** 2026-10-21. DR-014, DR-015, DR-018, DR-020, DR-022,
DR-024, DR-026 and DR-027 amended the scope. [SPEC.md](../../SPEC.md)
defines the current profile.

## Scope

Use DR-001's fold with one fresh instance per fold, a single committed
witness, and invertible slack in the relaxed opening relation (ERR-PGL-012).
The scope excludes Appendix A.2's multi-round commitments, the `H(t_i) = 1`
check and zero knowledge. The printed fold and the naive field embedding
need repairs (ERR-PGL-003 and ERR-PGL-018).

DR-010 represents field CCS with a constant column. DR-014 adds public
input and output state. DR-015 merges the range check, CCS check and
accumulator claims before a degree-one fold. DR-027 stacks those claims.
DR-022 replaced DR-012's field and ring. DR-008 chose Poseidon2 so that
the recursive verifier can check the same transcript. DR-026 changed its
power and the CCS row.

DR-018 replaces the native run package with a recursive proof. A run of
`n` steps with a clear proof uses `n` folds, including the final fold.
DR-033 changes the compressed final check. The cap is **64 steps**.
DR-020 lifted it with two slots and a refresh, amended by DR-024.
DR-027 restored one slot and the cap on 2026-11-18. Neither refresh nor
PGL-Boot is part of v1. See DR-004 for the composition problem.

## What Lean proves before Rust

The scope requires the following evidence. [The audited targets](../../formal/STATUS.md)
record the hypotheses for each result.

1. Completeness of the fold and the range proof, and of every run of at most L folds that the parameters allow.
2. Deterministic soundness of each of them, in special-soundness form. Accepting transcripts on enough challenges give witnesses in explicit relaxed relations, or a nonzero kernel vector of A of explicit norm (an MSIS solution).
3. Lemma 1's probability bound over sampling sets.
4. Bounds and sizes for the chosen `q, N, κ, L`, with no wraparound modulo `q`.
5. Agreement of the executable reference with the specified verifier and honest prover. Its test vectors cover ring operations, challenges, folded instances, and parameter and proof encodings.

Rust conformance uses [positive and rejection vectors](../../vectors/README.md).
The proofs cover the Lean definitions. They do not verify Rust.

## Assumptions

Module-SIS hardness and the estimator results are external inputs.
Attema, Fehr and Klooß [AFK22] give the generic passage from special
soundness to knowledge soundness. The size of the extraction tree
precludes a concrete claim by that route (ERR-PGL-015). The separate
binding argument for one interactive step fixes the openings before
the challenges and rewinds only `c`. Lean covers the query bound of
Attema, Cramer and Kohl, CRYPTO 2021, Lemma 4 (`CollisionGameQueries`).

DR-013 states the Fiat-Shamir assumption for the actual verifier.
Recursive extraction requires DR-018's Assumption 1 even for circuits
that compute Poseidon2 and the commitment. Neither the non-interactive
step nor a 64-step run inherits the interactive step's concrete target.
See [TRUST.md](../../TRUST.md) for the hypotheses of the current results.
