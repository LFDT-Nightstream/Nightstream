# DR-013: The Fiat–Shamir assumption for v1's non-interactive step

Status: **Accepted** 2026-10-24. Amended by DR-015, DR-018, DR-022,
DR-023 and DR-026. **No numerical level is claimed for the non-interactive step.**

## Decision

1. Follow SuperNeo's `FiatShamirModel`. For the actual seeded verifier and DR-008 transcript, let `p` be the probability of acceptance **with a witness of the output accumulator**. Assume that after `Q` queries some deterministic interactive prover succeeds, output relation included, on a fraction at least `g(Q,p) − δ(Q)` of the challenge tuples. The loss functions apply uniformly to admitted adversaries.
2. Conditional on that transfer, success above the interactive binding threshold would give witnesses or a Module-SIS solution by the binding argument. The transfer itself has no Lean proof.
3. Leave the numerical claim open while `g` and `δ` lack justification. AFK22 Theorem 3 carries the tree cost of DR-002. Bellare and Neven's general forking lemma (CCS 2006) motivates the separate concern about loss on rewinding.
4. Separate per-query counting from the fork on `c`. The oracle model adapts Ironwood's Orchard query trees (see [NOTICE](../../NOTICE)). With at most `Q` queries, escape sets of size at most `b` independent of their own answer, and a uniform function, `OracleEscapeBound` bounds escape by `Q b / |F|`.

## What remains assumed

Chiesa and Orrù, *A Fiat-Shamir Transformation From Duplex Sponges*
(ePrint 2025/536, revision 2026-03-27, Lemma 5.1 and sections 5.1 to
5.7), model an overwriting duplex. DR-008 adds into the rate, has no
salt, and uses separate tagged roots for the transcript, accumulator
and setup. IVC adds the state hash. The [trace results](../../formal/tests/V1/SpongeTrace.lean)
assume consistency with one permutation and recover all blocks without
relying on the paper's offsets. For a root set `R` and query count within
the rate space, `V1BackTrack` bounds the exceptional fraction by
`(Q² + |R| Q)/(q⁴ − 1)`. This is a trace result only.

DR-018's Assumption 1 directly assumes an efficient extractor for the
non-interactive step with one error for all admitted adversaries, even
when the circuit computes Poseidon2 and the commitment. Lean does not
derive it from item 1. The query budget including replays, permutation
loss, transfer experiment and fork remain open. See [TRUST.md](../../TRUST.md).
