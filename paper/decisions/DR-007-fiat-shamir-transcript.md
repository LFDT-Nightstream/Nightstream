# DR-007: v1's Fiat–Shamir transcript

Status: **Accepted** by the user, 2026-10-21, **superseded in part by DR-008** the same day, and **amended by DR-010** the same day: Π_CCS's operations come before the step's operations below, and its messages before the proof's (see Step). **Amended by DR-012**, 2026-10-22: 12 parameter words, ring elements of 42 coefficients since 2026-10-27 (54 before), and `E = F_q[u]/(u^2 − 7)`. **Amended by DR-014**, 2026-10-27: when the CCS has a state width `w > 0`, the statement also absorbs the step's public state after the fresh commitment (DR-008's `pgl/state`). **Amended by DR-015**, 2026-10-28: the step's operations are one sum-check (`sum/…`), then the fold with `fold/sigma` and without `fold/g`; the accumulator in the statement is `(cm, r, Y, β, e, u)`; the parameter word `d` is 1; and the proof is 8,240 bytes at v1 (see Step). **Amended by DR-018**, 2026-11-06: in DR-018's IVC each step's CCS is `F'`, so `pgl/pp` binds `F'` (DR-018, item 2). `F'` has state width `w = 4`, and a fresh instance's `pgl/state` is the hash of the IVC state `(pp, i, z_0, z_i, U_i)` before its step and the hash after it (`SPEC.md`, section 5.6). So the statement binds the IVC's state through that hash. The order of operations and the proof's layout stay. At `F'`'s `2^19` the proof is 7,984 bytes (DR-018, item 4). DR-008 replaces this record's hash, framing and samplers with Poseidon2 over `F_q`. The order of operations, the statement's content, the proof's layout and the verifier's checks stay as below. This record's Lean implementation and `vectors/fs/` stay until DR-008's field transcript replaces them. Not confirmed with the paper's authors, whose paper does not specify a transcript. Its Definition 15 (line 937) asks only that each challenge be the hash of the committed transcript before it. This record also hashes the statement first (strong Fiat–Shamir, condition 1), which Definition 15 allows. **Amended by DR-022**, 2026-11-13: the parameter words are `q, 64, 18, m, n, d, k, ν, L, B, 2, 128` with `q = 2^64 − 59`, ring elements have 64 coefficients (512 bytes), and `E = F_q[u]/(u² − 2)`. At v1 the proof is `29 · 4 · 16 + (16 + 3) · 512 = 11,584` bytes (Lean `V1ProofLen`), a challenge of `C = [−2, 2]^64` reads 64 squeezed elements, and the hash is DR-008's Poseidon2 instance for `q` (DR-008). **Amended by DR-026**, 2026-11-14: at v1 the words are `q, 64, 18, 2^22, 8, 1, 1, 2, 64, 1, 2, 128`, and the proof is `(6 · 4 + 22 · 8) · 16 + (20 + 4) · 512 = 15,488` bytes (Lean `V1Words`, `V1ProofLen`). The hash is DR-008's instance with `x^7` and 8 + 22 rounds. **Amended by DR-027**, 2026-11-18: v1's step is DR-027's stacked step. After the last round's `sum/r` it absorbs `sum/values`, the 6 values in `E` of each instance, the fresh input's first, then squeezes `sum/lambda`, 3 elements of `E`, then absorbs `sum/claims`, one claim of 2 ring elements for each instance, `Ŷ_1` then `Ŷ_0`. The fold runs at `t = 1`, so `fold/F` is one ring element. The pattern has 71 operations, against 69 (Lean `V1StackSpongeCalls`). The statement's accumulator is DR-027's `(cm, r, G, Ŷ, β, e, u)`, with `G` by its generators, and DR-008's digest absorbs it. The parameter words do not change. At v1 the proof is `(6 · 4 + 22 · 8) · 16 + 2 · 6 · 16 + (4 + 1) · 512 = 5,952` bytes: 3,200 of rounds, 192 of values, 2,048 of claims and 512 of `F` (Lean `V1StackProofLen`). The stacked step's targets are `StackFSVerifyAccepts`, `StackFSRejectReason`, `StackFSRejectsLength`, `StackProofEncoding`, `StackProofPayloads`, `StackFSChallengesAgree`, `StackFSComplete` and `StackFSHonest` (`tests/Exec/ExecStackStep.lean`), and `StackChallengeOrder` states the order: `λ⃗` after the values, `σ` after the claims.

The record marks where its claims come from. "Lean" means a theorem in `formal/` proves it. "Inferred" means this record derives it. "Read" means a cited source says it.

## Problem

A v1 step is interactive: since DR-015, one sum-check over `E` for Π_NC on the fresh input, Π_CCS on the application and the accumulator's claims, then DR-001's fold at `k = 1` and degree 1. When this record was written it was Π_NC on the fresh input (DR-003), then DR-001's fold. The Rust verifier is non-interactive, so each challenge must come from a hash of the transcript. Lean proves completeness and soundness for the interactive step. These transfer to the non-interactive step only under the Fiat–Shamir assumption DR-013 names, in the random-oracle model, and only if the transcript meets four conditions:

1. Every challenge is derived from everything before it, including the whole statement: the parameters, the public parameters, the accumulator instance and the fresh commitment (strong Fiat–Shamir). Omitting the statement is a known source of attacks. Unit E2 flagged it (`.audit/lean-validation.tsv`).
2. The byte encoding of the transcript is unambiguous: two different transcripts never hash the same bytes.
3. Each challenge is drawn from the set the interactive protocol samples from, with that distribution.
4. A proof has exactly one encoding. Unit E4 found that the executable sumcheck accepts round messages padded with trailing zeros, so the wire format must fix every length.

## Decision

### Hash

The transcript hash is SHAKE256 (FIPS 202). A challenge is read from SHAKE256 applied to the framed transcript up to and including the challenge's own request. An implementation keeps one running SHAKE256 state, clones it at each request, and reads the clone. This is the same as hashing the whole prefix (inferred from the sponge construction).

### Framing

A transcript is a list of operations. Each operation is an absorb, which carries bytes, or a squeeze, which requests a challenge. An operation is encoded as:

| Field | Bytes |
|---|---|
| kind | 1: `0x01` absorb, `0x02` squeeze |
| label length | 1 |
| label | the label's ASCII bytes, at most 255 |
| payload length | 8, little-endian |
| payload | the bytes absorbed; for a squeeze, the sample kind (1 byte: `0x01` a challenge of `C`, `0x02` an element of `E`) and the count (4 bytes, little-endian) |

The transcript's bytes are the concatenation of its operations' encodings. The encoding is prefix-free, so the transcript can be read back from its bytes (Lean target `FramesInjective`).

### Statement

Before the first challenge the transcript absorbs, in order:

1. `"pgl/domain"`: the ASCII bytes `ProtogaLattice/v1/step/shake256`.
2. `"pgl/params"`: the 12 words `q, N, κ, m, n, d, k, ν, L, B, B_C, T` of `Params.v1`, each 8 bytes little-endian. `n` and `d` are the paper's: the number of ring constraints of the relation `Ξ_{f,n,B}` that PGL-Fold folds, and `deg f` (Table 3, lines 731–753 of the pinned text; Table 4's caption, line 774: `d := deg f`). Under DR-010 that relation is Π_CCS's claim rows, so `n = sν = 2s`; DR-015's fold folds them at a point, so `d = 1` (`totalDegree_pointRowPoly_le`), where DR-010's step had `d = ℓn + 1`. The range proof's `ν` rows are `f_RP`, outside `n`, as in the paper. At v1 the words are `q, 42, 29, 2^23, 6, 1, 1, 2, 64, 1, 4, 336`. Settled on 2026-10-23 from the paper's glossary, at the user's request; Lean's `Params.v1`, every emitter and the Rust `param_words` agree.
3. `"pgl/pp"`: a 32-byte digest of the public parameters, the commitment key `A` and the constraint system: DR-011's digest of the seed, κ, m and the CCS (accepted 2026-10-24), which the verifier of a seeded setup derives itself (`fsVerifySeeded`).
4. `"pgl/index"`: the number `j` of folds the input accumulator has taken, 8 bytes little-endian. The verifier rejects `j ≥ L = 64` (DR-002's cap) and outputs `j + 1`.
5. `"acc/cm"`, `"acc/x"`, `"acc/beta"`, `"acc/e"`, `"acc/u"`: the accumulator instance of DR-001, its `κ` commitment entries, `x_RP`, `β`, `e` and `u`, as ring elements. DR-008 absorbs the accumulator as one digest, `acc/digest`, instead. Since DR-015 the accumulator is `(cm, r, Y, β, e, u)`: the carried point `r ∈ E^{ℓ_hi}` and the claims `Y` at it take the place of `x_RP`.
6. `"fresh/cm"`: the fresh commitment, `κ` ring elements.

A ring element is the existing codec's encoding: 42 coefficients, each 8 bytes little-endian, canonical in `[0, q)` (`Implementation.Transcript.Encoding.Bytes`). An element of `E = F_q[u]/(u^2 − 7)` is its two coordinates in that encoding, the constant coordinate first.

### Step

Amended by DR-015 (section 4), 2026-10-28. Amended by DR-027 (section 7), 2026-11-18: in v1's step `sum/values` and `sum/lambda` come before `sum/claims`, which carries one claim of 2 ring elements for each instance, and `fold/F` is one ring element (Status). After the statement, and `pgl/state` when `w > 0` (DR-014), the step runs one sum-check over `E` for Π_NC, Π_CCS and the accumulator's claims, then DR-001's fold at degree 1:

| Operation | Label | Content |
|---|---|---|
| squeeze | `sum/alpha` | `ℓ` elements of `E`, the zero-check point `α`, with `ℓ = 6 + log₂ m` (64 coefficient slots, DR-012); Π_CCS's point is its last `log₂ m` |
| squeeze | `sum/beta` | 6 elements of `E`, `β_lo`, which batches the accumulator's 42 coefficients |
| squeeze | `sum/gamma` | 1 element of `E`, the batching challenge `γ` |
| for each round `i = 1, …, ℓ`: absorb | `sum/round` | the round polynomial's coefficients other than the linear one: 4 elements of `E` at `b = 2`, and `deg + 1` in a position round when the CCS's degree `deg` is above 3 |
| then squeeze | `sum/r` | 1 element of `E`, the round's challenge |
| absorb | `sum/claims` | the fresh input's claims `Y'_1`, then the accumulator's `Y'_0`, `2(s + 1)` ring elements each |
| squeeze | `fold/sigma` | 1 challenge of `C`, `σ` |
| squeeze | `fold/delta` | 1 challenge of `C` |
| absorb | `fold/F` | `F_1, …, F_t`, `t` ring elements |
| squeeze | `fold/alpha` | 1 challenge of `C` |
| squeeze | `fold/c` | 1 challenge of `C` |

A round polynomial has degree at most 4 at an R1CS. Its linear coefficient is not sent: the verifier recovers it as `c_1 = s_i − 2c_0 − Σ_{k ≥ 2} c_k` from the round's claim `s_i = g_i(0) + g_i(1)`, which is `γ² v_acc` in the first round and `g_{i−1}(r_{i−1})` after. This needs no division. The verifier checks only the sum-check's final value, since the rebuilt polynomials meet every round check (DR-015, section 2).

The proof is the concatenation of the absorbed payloads after the statement, in order (`ProofPayloads`). Every length is fixed by the parameters, so the proof carries no lengths. At v1 it is `29 · 4 · 16 + (16 + 3) · 336 = 8240` bytes: 1,856 of rounds, 2,688 for each instance's claims and 1,008 for `F` (`Params.foldProofBits / 8`, Lean's `proofLen`, `V1ProofLen`). The verifier rejects a proof of any other length and any non-canonical word. The output accumulator instance is computed by the verifier, not sent.

Before DR-015 the step ran three parts in turn, each with its own challenges. Π_CCS came first (DR-010, item 5): `ccs/tau`, then for each of `log n` rounds `ccs/round` and `ccs/r`, then `ccs/claims`. Π_NC followed: `nc/alpha`, `nc/gamma`, then for each of `ℓ` rounds `nc/round` and `nc/r`, then `nc/yhat`. The fold ended it: `fold/delta`, `fold/F`, `fold/alpha`, `fold/g` with `d_fold − 1` ring elements, and `fold/c`. In Π_NC the round claim started at `0`, and `γ` was squeezed though never read. At v1 that proof was 14,384 bytes.

### Challenges from bytes

Superseded by DR-008, which reads every challenge from squeezed field elements: an element of `E` from 2, a challenge of `C = [−4, 4]^42` from 42.

## Consequences

- The Rust verifier's transcript is fixed byte for byte by this record and by Lean's executable functions, and the vectors check it.
- Every challenge is derived from its prefix, so the interactive results apply to the non-interactive step under DR-002's random-oracle assumption.
- The binding route's concrete knowledge claim (`V1BindKnowledge`) is for the interactive step. No published theorem gives Fiat–Shamir for it with compressing commitments, so v1 still claims no concrete security level for the non-interactive step (DR-002).
- With DR-008's pattern a v1 step, since DR-015, makes 36 squeeze requests and absorbs 1,227 field elements of statement (`pp`, the index, the accumulator digest and the fresh commitment, at `w = 0`) before the proof (inferred from DR-008's table: 3 squeezes before the rounds, one per round, 4 in the fold).
- The step's verifier checks the merged sum-check's final value and nothing about the fold's message `F`: it only combines it into the output (DR-001). A proof with a changed `F` is accepted with a wrong output accumulator (vector `F_changed`). The wrong value shows only when the accumulator's relation is checked, at the next step's final check or the run's, so a Rust verifier must not treat an accepted step as a checked accumulator. Before DR-015 the same held for `F` and `g`, with Π_NC's check in place of the merged one.

## Verification

Lean targets, in `formal/tests/Exec/ExecFiatShamir.lean` unless noted. Each is proved from `formal/ProtogaLattice/Implementation/Transcript/FiatShamir/` and passes the axiom audit.

- `ExecHash` (`formal/tests/Exec/ExecHash.lean`): SHAKE256 (`Implementation/Transcript/Hash/Keccak.lean`) matches 17 known-answer vectors from Python's `hashlib`, checked by `#guard`.
- `FramesInjective` (`frames_injective`, from `unframes_frames`): two transcripts of well-formed operations with the same bytes are equal.
- `SamplersInSets` (`toRq_sampleChallenge_mem`): a challenge read from field elements lies in `C`. DR-008 states the rest of the target.
- `ProofEncoding` (`decodeProof_eq_some_iff`): bytes decode to a proof exactly when they are that proof's encoding, which has `proofLen` bytes. So a proof has one encoding, and a word not below `q` never decodes.
- `FSVerifyAccepts` (`fsVerify_eq_some_iff`): the verifier outputs `(acc', j + 1)` exactly when `j < L`, the proof decodes, the merged sum-check's verifier on one path accepts at the challenges derived from the transcript, for the claimed sum `γ² v_acc`, and `acc'` is DR-001's folded instance at degree 1 at those challenges. `FSRejectsLength` (`fsVerify_eq_none_of_length`): a proof of any other length is rejected. `FSRejectReason`: its reasons to reject, in order. `ProofPayloads`: the proof is the payloads absorbed after the statement.
- `FSChallengesAgree` (`fsProof_spec`): on the honest proof the verifier derives the prover's challenges, and the proof's messages are the provers' at them.
- `FSComplete` (`fsVerify_fsProve`): a front-end prover that passes the merged verifier on every challenge path is accepted, with any `F`. `FSCompleteHonest`: DR-015's honest prover on a fresh witness and an accumulator witness in its relation is. These targets were restated on DR-015's step on 2026-10-28; before, they were about Π_CCS, Π_NC and the fold in turn.
- Each challenge is a function of the operations before it by construction: `Transcript.squeeze` hashes the frames so far and its own request. No separate theorem states it.
- `#guard` runs v1's ring with SHAKE256 at `m = 2`: the honest proof is accepted, and a changed byte, an extra byte and the fold index `64` are rejected.

The vectors this record produced, 11 transcript cases, 4 accepted steps and 7 rejected proofs, are replaced by DR-008's. Python's independent `vectors/fs_check.py` had reproduced every byte of them from this record's text. Since DR-008 (2026-10-21) the Lean step takes its hash as `FSHash`, and the theorems above hold for every oracle and digest, so they apply to DR-008's Poseidon2 transcript. The SHAKE256 transcript and this record's 128-byte `F_q` sampler are gone from Lean. This record's framing remains, for DR-008's tags.

Not proved: Fiat–Shamir security, the assumption DR-013 names.

## Open

- The hash: resolved by DR-008 and DR-012, Plonky3's Poseidon2 over Goldilocks with a field-native transcript.
- The public-parameter digest: resolved by DR-011.
- The state of the IVC layer beyond the accumulator and the fold index. Resolved by DR-018 (2026-11-06): the step's public state carries the IVC state's hash, as in Status.
