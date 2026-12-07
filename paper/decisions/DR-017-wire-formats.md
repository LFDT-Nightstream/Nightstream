# DR-017: The wire formats

Status: **Proposed**, 2026-10-31, not accepted. It answers `crates/DESIGN.md` open question 2, DR-014's Open item "The wire framing" and `AUDIT.md` known issue 3. Each decision states what the code does today and gives options, with recommendations where stated. The choices are collected under "What the owner decides". Accepting it amends DR-014 (decision 8's framing) and adds the formats to `SPEC.md` section 4. This draft changes no code, protocol or vector. The framing recommendation is conditional on the owner's profile identity choice in decision 3; security profile enforcement is a separate open choice in decision 6. Neither choice is settled by accepting the proposed resource limits. **Amended by DR-018**, 2026-11-06: kind 5 is the IVC's final proof (Phase 7b), and the run package is deleted (Phase 8a), so what this record says of the run package and its framing no longer applies. **Amended by DR-020**, 2026-11-10: kind 5 carries two slots at version 1. It is `U_n` as `pc` and both slots' digests, the last fresh instance's input state, the last fold (its kind, the slot it starts from and a light or refresh bundle), the other slot unless it is at its start, and both slots' witnesses, each up to its circuit's live columns, which the verifier takes from its own assemblies (`SPEC.md` section 4.6). Kind 6 is the refresh bundle, the step bundle's layout with a refresh proof. The version stays 1, as it did through DR-015's changes, so decision 5's choice covers this change too. At v1 the final proof is 65,708,609 bytes after 2 steps and 385,342,373 after 66 (measured, DR-020 unit 8). **Amended by DR-022**, 2026-11-13: a ring element is 64 coefficients, 512 bytes. At v1 the accumulator is `4 + 8·((κ + 2(s + 1) + t + 2)·64 + 2ℓ₁)` = 16,244 bytes, the commitment `512κ` = 9,216 bytes, and a step bundle at `w = 0` is `512κ + proofLen` = 20,800 bytes, with the 11,584-byte proof and the 2,030-element accumulator (`SPEC.md` sections 4.2 to 4.5). The golden circuit's bundle is 17,920 bytes (computed). The profile a caller must select is κ = 18 and `b = 2`. The final proof at `2^20` is 78,493,265 bytes after 2 steps (computed, `SPEC.md` section 4.6) and 443,995,541 after 66 (measured, `vectors/ivc/ivc_v1.json`). **Amended by DR-023**, 2026-11-14: Lean's packages are smaller, with 132,843 live columns in the light circuit and 617,318 in the refresh circuit, so the final proof at `2^20` is 68,052,561 bytes after 2 steps (computed, `SPEC.md` section 4.6) and 384,135,573 after 66 (measured, `vectors/ivc/ivc_v1.json`). The wire formats do not change. **Amended by DR-024 and DR-025**, 2026-11-14: with 14 refresh children and the shared Poseidon2 instance the light circuit has 133,421 live columns and the refresh circuit 586,714, so the final proof at `2^20` is 68,348,497 bytes after 2 steps (computed, `SPEC.md` section 4.6) and 368,762,261 after 66 (measured, `vectors/ivc/ivc_v1.json`), and the refresh bundle at `2^20` is 202,912 bytes (computed, `SPEC.md` section 4.6). The wire formats do not change. **Amended by DR-026**, 2026-11-14: v1's CCS has 4 matrices and degree 7, so at `2^20` a light proof is 15,232 bytes, a refresh proof 210,816, the light bundle 24,480 and the refresh bundle 220,064 (computed, `SPEC.md` section 4.6). The light circuit has 140,769 live columns and the refresh circuit 583,512, so the final proof at `2^20` is 72,116,049 bytes after 2 steps (computed, `SPEC.md` section 4.6) and 370,891,925 after 66 (measured, `vectors/ivc/ivc_v1.json`). v1's largest size is `2^22`. The wire formats do not change. **Amended by DR-027**, 2026-11-18: v1's step and IVC are DR-027's, so v1's accumulator, bundle and final proof take three new kinds, 7, 8 and 9, under the same header and version 1 (read, `wire::Kind`). Kind 7 is the stacked accumulator: the fold index (LE4), then the instance's words in the digest's order, `cm ‖ r ‖ r'_lo ‖ λ⃗ ‖ μ ‖ Ŷ ‖ β ‖ e ‖ u` (`stackAccBytes`), so `4 + 8 · 1,544 = 12,356` bytes of body at v1 (read, `StackAccumulator::to_bytes` in `crates/protogalattice/src/stack/mod.rs`; inferred from `V1StackAccDigest`). Kind 8 is the stacked bundle, the step bundle's layout with the stacked proof, exactly `stackProofLen` bytes of `encodeStackProof`: `8w + 512κ + 5,952 = 15,168` bytes at v1 and `w = 0` (read, `StackBundle::to_bytes`; inferred from `V1StackProofLen`). Kind 9 is the one-slot IVC's final proof: `U_n`'s words as in kind 7 without the index, the last fresh instance's input state (`w` LE8 words), the last fold's kind 8 body, then `encodeVec` of `U_{n+1}`'s witness up to the assembly's live columns. `n` is not stored, and `U_n`'s fold index is `n − 1` (read, `StackFinalProof::to_bytes` in `crates/protogalattice/src/stack_ivc/mod.rs`). Kinds 2, 4, 5 and 6, today's accumulator, step bundle, two-slot final proof and refresh bundle, are retired with today's step and IVC, and no decoder reads them (DR-027, F1 and F2). Kind 1 is the stacked step's key, `stack::StackKey`, with decision 2's verifier key body, and kind 3, the commitment, does not change (read, `wire.rs`). **Amended by DR-028**, 2026-11-19: kind 10 is the compressed final proof of one or more runs, each run's last fold as kind 9 holds it, then one argument in place of their witnesses: the named values, the lengths and bytes of Akita's two commitments, the two sum-checks after their round counts, the values and the length and bytes of Akita's opening, with the runs, their steps and their matrices taken from the runs' keys; at `2^20` one run's is 113,023 bytes and three runs' 178,142 (measured, unit C8; `SPEC.md` section 4.7).

The record marks where its claims come from. "Read" means the cited code or record says it. "Measured" means `fuzz/examples/seed_corpus.rs` printed it on 2026-10-31, encoding the vectors' values with the Rust at commit `8975c40`. "Inferred" means this record derives it, for a size from the field tables below. "Lean" means a Lean target proves it.

## Problem

- **Starstream will persist these bytes, and no record pins them.** `crates/protogalattice/src/wire.rs` defines a header and four bodies, for the verifier key, the accumulator, the commitment and the step bundle, and calls them "Not covered by any DR yet" (read). Once a node stores a byte string, a format change breaks that node's data.
- **One version number already names two layouts.** DR-015 changed the verifier key's and the accumulator's bodies and kept version 1 (read, `wire.rs` and commit `ced2801`, "The wire VERSION stays 1 until the wire-format DR"). Before DR-015 a key's fixed part was κ, b, L, d, then ℓn, ℓz, s and the term count. Today it is κ, b, L, then ℓ₁, s and the term count. Today's decoder reads an old key two words out of step, and it fails unless the shifted words happen to describe a valid key of the same length (inferred).
- **The run package has no framing.** Its body is Lean's (DR-014 decision 8, `encodeRunPackage`), with no magic, kind or version, and nothing in it names the decider key it was proved under (read, `crates/protogalattice/src/run/mod.rs`).
- **The decider key has no byte form** (read). Each verifier builds it from its own copy of the CCS, the profile and the seed (`crates/DESIGN.md`, Usage, call site 2).
- **A verifier key from untrusted bytes is bounded only in part.** Since PR #9, `StepShape::new` refuses a κ or b above v1's. The matrix count and the degree are bounded only by the key's length, and each matrix costs 4 bytes of key and adds 672 bytes to every accumulator (read; `AUDIT.md`, known issue 2).
- **Only the package has vectors.** Lean emits each linked run's package byte for byte. The other kinds are checked only by Rust's own round trips (`crates/pgl-conformance/tests/wire.rs`), which pass whatever the format is (read).

## Decision (proposed)

Every count below is a 4-byte little-endian integer, LE4, and every field element an 8-byte little-endian word below q, LE8 (`SPEC.md` section 4.1). A ring element is its 42 coefficients, 336 bytes (`SPEC.md` section 4.2). The sizes are for v1's R1CS at w = 0 unless a row says otherwise.

### 1. The header

**Today (read, `wire.rs`).** Every kind except the run package starts with 5 bytes:

| Offset | Size | Content |
|---|---|---|
| 0 | 3 | the magic `PGL`, the bytes 0x50 0x47 0x4C |
| 3 | 1 | the kind: 1 for the verifier key, 2 the accumulator, 3 the commitment, 4 the step bundle |
| 4 | 1 | the version, 1 for every kind (`wire::VERSION`) |

`Reader::new` returns `FormatError::Header` for an input shorter than 5 bytes, another magic, or a kind other than the one the caller decodes, whether that kind is unknown or another known one. Only then does it read the version, and any value but 1 gives `FormatError::Version(v)`. A decoder then reads exactly its body. A byte left over gives `FormatError::Length` (`Reader::end`), and a word not below q gives `FormatError::NonCanonical`. No decoder skips a field it does not know, and none reads a second version.

**Options.**
- (a) Keep the header and the decoders' refusals as they are. New kinds take the next numbers: 5 for the run package (decision 3) and 6 for a decider key (decision 4), if they get a header.
- (b) Give "another known kind" its own error, so a caller who passes an accumulator where a key belongs learns what it passed.
- (c) A longer header, such as a fourth magic byte or a body length. Every body's length follows from the kind and the key, so a length field would store a value the decoder derives.

**Recommendation: (a).** The header is 4.4% of a 113-byte verifier key and 0.03% to 0.05% of the other kinds at v1 (inferred). (b) helps only a caller that mixes up its own stored byte strings, and it adds an error variant that every caller must handle.

### 2. The bodies

**Today (read).** No body stores a value the decoder can derive. The tags, the proof length and the accumulator's digest are recomputed from the key (`wire.rs`, module documentation).

**The verifier key** (`VerifierKey::to_bytes` and `VerifierKey::from_bytes` in `crates/protogalattice/src/step/mod.rs`; kind 1):

| Field | Bytes | Content | The decoder refuses, with `FormatError::Invalid` |
|---|---|---|---|
| κ | 4 | LE4 | κ outside 1 to 29 (`StepShape::new`) |
| b | 4 | LE4, Π_NC's range | b outside 1 to 2 |
| L | 4 | LE4, the most folds | L outside 1 to 2^16 |
| ℓ₁ | 4 | LE4, log₂ of the square CCS's rows and columns | ℓ₁ outside 1 to 30 (`CcsSummary::new`) |
| s | 4 | LE4, the matrix count | s = 0 |
| term count | 4 | LE4 | 0 |
| each term | 12 + 4·\|S_j\| | its coefficient (LE8), \|S_j\| (LE4), then each matrix index (LE4) | an empty term, or an index of s or more |
| w | 4 | LE4, the state width | 2w ≥ 2^ℓ₁ |
| each matrix | 4 + 16 per cell | its count of public cells (LE4), then each cell's row (LE4), column (LE4) and value (LE8) | a row of 2^ℓ₁ or more, or a column outside 1 to 2w |
| `pgl/pp` | 32 | 4 LE8 words | |

The cells are each matrix's cells in the public columns, in the CCS's order, which `pgl/pp` also hashes (`ccsWords`). The decoder neither sorts nor merges them, so each Rust value has one byte string. Two keys whose cells differ only in order are two keys with the same public term. A key is 113 bytes for an R1CS at w = 0, whatever its κ and ℓ₁, 193 bytes for `stateCCS` (w = 1, 5 public cells) and 4,481 bytes for the golden circuit (w = 16, 272 public cells) (measured).

**The accumulator** (`Accumulator::to_bytes` and `Accumulator::from_bytes`; kind 2) is the fold index (LE4), then `accBytes` of the instance:

| Field | Ring elements | Field elements | Content |
|---|---|---|---|
| index | | | LE4, the folds taken |
| `cm` | κ | | the commitment |
| `r` | | 2ℓ₁ | the carried point, each element of E as its constant coordinate, then its `√7` coordinate |
| `Y` | 2(s + 1) | | the claims, `Y_0` first |
| `β` | t | | |
| `e`, `u` | 1 each | | |

That is `4 + 8·((κ + 2(s + 1) + t + 2)·42 + 2ℓ₁)` bytes: 14,484 at v1, and 5,076 at κ = 2, ℓ₁ = 2 and s = 3, which with the header is the measured 5,081. The decoder takes every size from the key and recomputes the digest under the key's accumulator tag. A size that does not fit is `FormatError::Length`. It does not check the index against L, since the step verifier does (`Reject::IndexAtCap`).

**The commitment** (`Commitment::to_bytes`; kind 3) is `RqC.encodeVec` of κ ring elements, 336κ bytes: 9,744 at v1, and 672 at κ = 2, which with the header is the measured 677.

**The step bundle** (`StepBundle::to_bytes` and `StepBundle::write`; kind 4) is `encodeBundle`'s bytes. They are the output state (w LE8 words), the fresh commitment (κ ring elements), then the proof, exactly `proofLen` bytes of `encodeProof` (`SPEC.md` section 4.4). That is `8w + 336κ + proofLen` bytes: 17,984 at v1, 16,320 for the golden circuit, and 7,576 for `stateCCS`, which with the header is the measured 7,581. The decoder does not decode the proof. The step verifier does, as in Lean, where `decodeBundle` takes the proof as bytes and `fsVerify` decodes it.

**Options.** Three bodies are Lean's encodings already: the commitment is `RqC.encodeVec`, the bundle is `encodeBundle`, and the accumulator after its index is `accBytes`. The verifier key has no Lean counterpart, since Lean's step verifier takes the whole CCS (`SPEC.md`, Algorithm 3). So the one choice is the key's layout:
- (a) As today.
- (b) The profile, then `ccsWords` of the public part of the CCS as LE8 words, then `pgl/pp`. One word list would then describe a CCS on the wire and in `pgl/pp`. Its counts, rows and columns take 8 bytes instead of 4: 161 bytes for an R1CS at w = 0 and 6,729 for the golden circuit (inferred). It checks nothing more, because `pgl/pp` hashes every cell and the key holds only the public ones (DR-014, Open).

**Recommendation: (a)**, the four bodies as they are.

### 3. The run package's framing

**Today (read).** The package is Lean's body alone (`encodeRunPackage`; `SPEC.md` section 4.6): `n` as one LE8 word, the n bundles' bodies, then the final witness, m ring elements. Rust writes it with `Writer::raw` and reads it with `Reader::raw` (`run/mod.rs`). Nothing in it names a decider key. The verifier decodes the whole package before checking any step under its key; the witness at v1 is 2,818,572,288 bytes (`AUDIT.md`, known issue 1). For a nonempty package, each step's transcript absorbs that key's `pgl/pp`. An empty package has no step transcript: with matching dimensions, the zero-witness package is accepted under any decider key when the final state equals the initial state (Lean, `VerifyRunEmpty`). That acceptance expresses an empty run, not which key produced its bytes.

**The profile is not fully bound (inferred).** `StepShape::new` accepts both b = 1 and b = 2. For the same CCS, seed, κ and L, those profiles have identical `pgl/pp`: `StepShape::param_words` fixes the fresh-witness bound B at 1 and does not include b, and neither `setup::setup_words` nor `setup::pp_digest` adds b (`crates/protogalattice/src/shape.rs`, `crates/protogalattice/src/setup.rs`). This equality needs no hash collision. The proof layout and final norm bound still depend on b. Thus `pgl/pp` alone does not distinguish every accepted decider key.

**Options.**
- (a) No framing. A caller that stores packages frames them itself.
- (b) The 5-byte header, kind 5, before Lean's body.
- (c) The header, then the decider key's `pgl/pp` (32 bytes), then Lean's body. `pgl/pp` binds the seed, κ, m, the CCS with its state width and the parameter words (`SPEC.md`, Algorithm 1; `PPBindsSetup`). The verifier compares it with its key's after 37 bytes and rejects a different digest with `encoding`, before it decodes the witness. Equal digests do not establish equal b.
- (d) As (c), with the shape in clear (κ, b, ℓ₁, s, the degree, w and L). It repeats values the decider key already holds; checking b would also distinguish the two profiles above.

Under (b), (c) or (d) the bundles inside the package keep their bare bodies, since their sizes come from the key and a header each would add 5 bytes per step that say nothing new. The framing can live in Lean, so that `encodeRunPackage` and `decodeRunPackage` write and check it and the vectors pin it, or in Rust only, around Lean's body.

**Owner choice for profile identity (unresolved).**
- (i) Restrict framed run packages to b = 2, checking the key's profile before reading a package. Within that wire version and fixed b, use `pgl/pp` as the key reference, subject to its hash-binding assumption. The small κ = 2 vector keys also have b = 2. This is a new restriction, not an existing constructor check.
- (ii) Support both b values and distinguish them in the framing or a new key identifier. The owner must accept the exact layout before implementation. Changing `pgl/pp` itself would also change the step's transcript inputs and require an amendment to DR-011, updated Lean definitions and proofs, and regenerated vectors; it is not implied by accepting a wire header.
- (iii) Keep (c) with its narrower guarantee: reject a different digest early, while the caller supplies and trusts b separately. Key lookup must then include that trusted b, rather than use `pgl/pp` alone. A package made with another b has no guaranteed refusal after 37 bytes.

**Recommendation: (c), in Lean, conditional on that owner choice.** Its header and digest cost 37 bytes: 0.0000013% of a 64-step package at v1, 2,819,723,272 bytes, and 2.7% of `stateCCS`'s empty package, 1,352 bytes (inferred). Option (ii) may change this layout and cost. A version matters most on the package, the kind Starstream stores in bulk. Comparing the digest is a consistency check before decoding the body; it does not authenticate the claimed key. In a nonempty run the step transcripts already absorb `pgl/pp`; an empty run has no such step check. A framing in Rust only would put a second format around Lean's, and the vectors would not pin it. This draft leaves (i), (ii) and (iii) for the owner.

### 4. The decider key

**Today (read).** No byte form. `DeciderKey::new(ccs, profile, seed)` derives `pgl/pp`, the tags, the verifier key and the commitment key (`run/mod.rs`). Lean's `DeciderKey` is the seed and the CCS with its state width, with the proof `DeciderKey.two_w_lt`, and the profile is an input of `verifyRun` (`Exec/Run/Verify.lean`).

**Options.**
- (a) No byte form. A verifier builds the key from inputs it trusts anyway, its own CCS, the profile and the seed (`AUDIT.md`, "Who holds what").
- (b) Kind 6: the header, κ, b and L (LE4 each), the 32-byte seed, then `ccsWords` as LE8 words. Lean already decodes that list uniquely (`decodeCCS`, `ccsWords_injective`), and `pgl/pp` hashes the same words, so a decoder recomputes `pgl/pp` from what it read. It is 24 bytes per cell: the golden circuit's 10,684 words are 85,472 bytes (read, `vectors/golden/poseidon2/circuit.json`, `ccs_words`), and one cell per row in each of 3 matrices at 2^23 rows is 603,979,776 bytes (inferred).
- (c) A reference only, under decision 3's chosen profile identity policy. A caller can look up its trusted key by `pgl/pp` within a fixed wire version and b. If both b values remain supported without a new identifier, the lookup also needs the caller's trusted b; the package's digest alone is ambiguous.

**Recommendation: (a), with (c) only after decision 3's profile identity choice.** A key read from a file is only as trusted as the file, so a byte form adds transport, not trust. Starstream builds one relation per batch size in code (`crates/DESIGN.md`, Usage), so it holds the CCS without a file. If a deployment later ships keys as files, (b) is the format to take, since it adds no encoding of a CCS that Lean does not have.

### 5. The version policy

**Today (read).** One version byte, `wire::VERSION` = 1, is shared by the four kinds. No rule says when it changes, and DR-015's change did not change it.

**Options for the rule.**
- (a) One version for every kind. It changes when the layout or the meaning of any kind's bytes changes: a field added, removed, moved or resized, a size the decoder derives from the key, or the protocol that gives the bytes their meaning, such as the transcript or the fold. A build reads only its own version and refuses every other with `FormatError::Version(v)`. It keeps no decoder for an old version. Stored bytes of an old version are re-proved or dropped, outside the library.
- (b) A version per kind, changed only when that kind's bytes change. A key would stay readable across a change to the accumulator alone. The accumulator, the commitment and the bundle are read under a key, so a key change also changes what they mean, and (b) needs a table of which versions go together.
- (c) (a) or (b), with decoders kept for earlier versions. Two decoders for one kind are the parallel variants the owner's rule excludes.

**Recommendation: (a).** The kinds are read together under one key, so one number describes them, and a reader needs no compatibility table (inferred).

**DR-015's change without a new version.**
- (i) Keep 1, and define version 1 as this record's layouts. That is correct only if no bytes of the layouts before DR-015 were stored outside this repository, which only the owner can say.
- (ii) Change to 2 when this record is accepted and implemented. Every kind then starts at 2, the package included. The four previously framed kinds, with valid magic and the expected kind, fail with `FormatError::Version(1)`. Legacy raw run packages have no version byte: their LE8 count fails the magic check with `FormatError::Header`, which the public run verifier reports as `RunReject::Encoding`.

**Recommendation: (ii).** It changes one constant, and the rule then holds from the first version a record pins.

### 6. Decode limits and the security profile

**Today (read).** `StepShape::new` (`crates/protogalattice/src/shape.rs`) refuses κ outside 1 to 29, b outside 1 to 2 and L outside 1 to 2^16. `CcsSummary::new` (`crates/protogalattice/src/ccs.rs`) refuses ℓ₁ outside 1 to 30 (`ccs::MAX_LOG_SIZE`, so that m indexes with u32 on wasm32) and 2w ≥ 2^ℓ₁, so w is below 2^29. Every key passes through both, whether it comes from `VerifierKey::from_bytes`, `VerifierKey::new`, `Setup::new` or `DeciderKey::new`. Nothing else bounds the matrix count s, the degree, the term count or the cell count except the key's length.

v1's claims cover less (`AUDIT.md`, threat model): κ = 29, b = 2, at most 64 folds (DR-002, `V1FoldChain`; since DR-020, 64 light folds per slot, `V1BoundedChain`), and the shapes in `V1BindShape` (`formal/tests/V1/Binding.lean`), which are ℓ₁ ≤ 23, s ≤ 3 and `mergedUnits 6 ℓ₁ 2 deg` ≤ 255. Since `mergedUnits 6 ℓ₁ 2 deg` is `38 + ℓ₁·(1 + max(4, deg + 1))` (`Proofs/Folding/Merged/Count.lean`), the unit budget is `ℓ₁·(1 + max(4, deg + 1)) ≤ 217`.

| Value | Bound today | Bound from v1's claims | What a larger value costs a verifier |
|---|---|---|---|
| κ | 1 to 29 | 29; the κ = 2 vector keys are outside the claimed security profile | bounded since PR #9 |
| b | 1 to 2 | 2 | bounded since PR #9 |
| L | 1 to 2^16 | 1 to 64 | nothing the decoders allocate (inferred) |
| ℓ₁ | 1 to 30 | 1 to 23 | nothing the key's decoder allocates. m sizes only the package's witness, which the package's length bounds (inferred) |
| s | at least 1 | 1 to 3 | 4 bytes of key per matrix add 672 bytes to every accumulator, 168 times their size. 1 MiB of empty matrices, s = 2^18, gives accumulators of 176 MB (inferred) |
| degree | at least 1 | the unit budget: 7 at ℓ₁ = 23, 25 at ℓ₁ = 8, 215 at ℓ₁ = 1 | above degree 3, 4 bytes of key per degree add 16ℓ₁ bytes to each proof, which the bundle's length bounds (inferred) |
| w | below 2^29 | below 2^22, from ℓ₁ ≤ 23 | 4 bytes of key for any w. The states are the bundle's and the caller's bytes (inferred) |
| terms, cells | none | none | linear in the key's length |

Under the proposed resource limits, with κ ≤ 29 and b ≤ 2, the largest accumulator is v1's own, 14,484 bytes of body. The largest proof is 10,224 bytes, at ℓ₁ = 1, s = 3, b = 2 and degree 215, and at ℓ₁ = 23 it is 9,712 bytes, at degree 7 (inferred). The run and golden vectors are inside these resource limits: κ is 2 or 29, b is 2, m at most 2^23, s 2 or 3 and L 64 (read, the vectors), and the golden circuit, of degree 7 at ℓ₁ = 8, spends 110 units (inferred). This does not put the small vector keys inside the claimed security profile.

**Options.**
- (a) Today's bounds.
- (b) Add s ≤ 3 alone, the one value whose cost grows faster than the key's bytes.
- (c) Add the shape and fold limits from v1's claims: ℓ₁ ≤ 23, s ≤ 3, the unit budget and L ≤ 64, in the two constructors that hold today's bounds. `ccs::MAX_LOG_SIZE` becomes 23, so each value keeps one bound. This option leaves the existing ranges κ = 1 to 29 and b = 1 to 2 unchanged.

**Recommendation: (c), as resource limits.** A decoded key then fixes at most 14,484 bytes of accumulator body and 10,224 bytes of proof whatever its length (inferred). It can still be outside v1's security profile: κ = 1, b = 2, ℓ₁ = 2, s = 3, degree 2 and L = 64 passes all these limits. Successful decoding therefore does not establish the claims in `AUDIT.md`. The caller must still select κ = 29 and b = 2, in addition to satisfying the shape and fold limits, unless the owner chooses library enforcement below. The κ = 2 fixtures test conformance, not security at a smaller rank. A larger shape needs a new record, and `ccs::MAX_LOG_SIZE`, which the crate exports, changes its value.

**Owner choice for security profile enforcement (unresolved).**
- (i) Keep the general constructors and decoders, and require callers relying on v1's claims to validate κ = 29 and b = 2. Document that obligation at the public entry points.
- (ii) Enforce κ = 29 and b = 2 in the production entry points. Before implementation, the owner must specify which constructors and decoders enforce this and how the small κ = 2 test fixtures remain representable outside that path.

Accepting the resource limits selects neither policy. Decision 3 separately settles which b values framed packages support; the two choices must agree. This draft leaves (i) and (ii) for the owner.

### 7. Vectors

**Today (read).** Lean emits each linked run's package (`package` and `package_len` in `vectors/run/run.json` and `vectors/golden/poseidon2/run.json`), and `vectors/run_check.py` and `vectors/golden_check.py` decode it. The other kinds have no vector. Rust round-trips them (`crates/pgl-conformance/tests/wire.rs`), and the fuzz targets assert the round trip (`fuzz/README.md`). A round trip passes for any format, so nothing outside Rust pins those bytes.

**Options.**
- (a) Lean defines and emits every kind. It has three bodies and the package already (`RqC.encodeVec`, `encodeBundle`, `accBytes`, `encodeRunPackage`). It needs the header and the verifier key's body, which read only values the vectors hold: the profile, ℓ₁, the terms, w, the public cells and `pgl/pp`. Each run case gains the hex of its key and of each step's input accumulator, fresh commitment and bundle. A new family, `vectors/wire/`, holds one decoder rejection for each refusal of decisions 1, 2 and 6, named by the error (`header`, `version`, `length`, `non_canonical`, `invalid`). The Python checkers rebuild every byte from the case's other fields.
- (b) The Python checkers write the bytes from the existing fields, and Rust compares. Lean does not change, but the formats then have no normative source, against `SPEC.md` section 1.
- (c) Rust writes the files, and `vectors/MANIFEST.sha256` pins them. That catches a change but not a mistake, since Rust would check itself.

**Recommendation: (a).** Every other format in v1 is pinned this way (`SPEC.md` section 8), and an auditor then has one source for each byte.

## Consequences

If the owner accepts the recommendations and settles the profile choices in decisions 3 and 6:

- **Lean.** The header and the verifier key's body. `encodeRunPackage` and `decodeRunPackage` gain the header and `pgl/pp`, and `RunPackageRoundTrip` and the run verifier's targets (`VerifyRunAccepts`, `VerifyRunRejectReason`, `VerifyRunEmpty`, `VerifyRunComplete`) are proved again on them.
- **Vectors.** Under decision 3(c), every package grows by 37 bytes and is emitted again; a different profile identity layout must be priced separately. `encoding_check` gains a value for the header, the run cases gain each kind's bytes, and `vectors/wire/` is new. `run_check.py` and `golden_check.py` check the framing. Cases for keys differing only in b pin the chosen profile policy, and empty-run cases cover the new digest check.
- **Rust.** `wire::VERSION` becomes 2 and the run package becomes kind 5. `run/mod.rs` writes and checks the chosen framing and profile policy. `StepShape::new` and `CcsSummary::new` take decision 6's resource bounds; security profile enforcement follows the owner's separate choice. `wire.rs`'s module documentation cites this record. `crates/pgl-conformance/tests/wire.rs` compares each kind with the vectors, and the fuzz targets' inputs follow the new package.
- **Records.** DR-014 decision 8 points here, and its Open item on the framing closes. `SPEC.md` section 4 gains the header, the four bodies and the package's framing. `crates/DESIGN.md` open questions 2 and 9 and `AUDIT.md` known issue 3 and its owner decision 9 drop the framing.
- **Starstream** can persist the five kinds from the commit that implements the accepted choices. Previously framed version-1 values fail with `FormatError::Version(1)` after valid magic and kind. Legacy raw run packages fail header validation and are reported as `RunReject::Encoding`.

## Verification

- **The field tables (read).** Each is read from the kind's encoder and decoder (`VerifierKey::to_bytes`, `VerifierKey::from_bytes` and the like) and from `Reader::new`, at commit `8975c40`, and from Lean's `encodeBundle`, `accBytes` and `encodeRunPackage`.
- **The sizes (measured, 2026-10-31).** `fuzz/examples/seed_corpus.rs` encodes the vectors' values: 113 bytes for the keys of `m2_three_steps` and `m4_two_steps`, 193 for `m4_state_three_steps`, 4,481 for the golden circuit's, and, on `m4_state_three_steps`, 5,081 for each accumulator, 677 for each commitment and 7,581 for each bundle. The tables give each of these. The sizes at v1 come from the same tables with `SPEC.md`'s 8,240-byte proof and 1,810-element accumulator (inferred).
- **The unit budget (inferred).** From `mergedUnits`'s definition. At ℓ₁ = 23 it gives 153 units for an R1CS and 245 at degree 7, as `V1BindKnowledge`'s statement says, and 268 at degree 8.
- **The review counterexamples (inferred).** At commit `43be9429`, changing only b from 1 to 2 changes neither the parameter words nor the inputs of `setup::pp_digest`, but changes the proof layout. The κ = 1 example in decision 6 passes every proposed resource limit while remaining outside `AUDIT.md`'s security profile. These are the reasons for the two unresolved owner choices.
- **Documentation checks.** This draft changes no Lean, no Rust and no vector. Its gates are `formal/scripts/doc_names.py`, `formal/scripts/spec.py` and `formal/scripts/check.sh`; the first needs the built Lean targets.

## Open

- **A verifier key from an untrusted party.** The key's bytes carry `pgl/pp` and the public cells, and a light client cannot check that they belong together (DR-014, Open; `AUDIT.md`, owner decision 3). This record pins the bytes, not whom to trust.

## What the owner decides

1. **The header.** `PGL`, a kind byte and a version byte, with today's refusals (recommended), or a distinct error for another known kind.
2. **The verifier key's body.** As today (recommended), or the public part of the CCS as `ccsWords`.
3. **The run package.** The header and `pgl/pp` before Lean's body, defined in Lean (recommended subject to item 9), the header alone, the header with the shape in clear, or no framing.
4. **The decider key.** No byte form (recommended), or kind 6 with the profile, the seed and `ccsWords`.
5. **The version rule.** One version for every kind, changed on any change to a layout or to the protocol behind it, with no decoder for an old version (recommended), or a version per kind.
6. **DR-015's change.** Version 2 when this record is accepted and implemented (recommended), or version 1 if no bytes of the layouts before DR-015 were stored outside the repository.
7. **Decode limits.** Resource limits of ℓ₁ ≤ 23, s ≤ 3, the 255-unit budget and L ≤ 64, in the constructors (recommended), s ≤ 3 alone, or today's bounds. These limits alone do not enforce κ = 29 and b = 2.
8. **Vectors.** Lean emits every kind and a family of decoder rejections (recommended), the Python checkers write them, or Rust writes them.
9. **Profile identity for packages (unresolved).** Restrict framed packages to b = 2; support both b values with an explicitly accepted framing or identifier that distinguishes them; or retain the 37-byte framing with a caller-supplied, trusted b and only a different-digest rejection guarantee. Decision 3 gives the consequences. No change to `pgl/pp` is authorized by the framing recommendation alone.
10. **Security-profile enforcement (unresolved).** Keep κ = 29 and b = 2 as caller obligations, or enforce them in production entry points with an explicit policy for the κ = 2 test fixtures (decision 6). This choice must agree with item 9 and remains separate from the resource limits.
