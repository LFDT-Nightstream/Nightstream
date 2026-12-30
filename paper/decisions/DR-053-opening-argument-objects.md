# DR-053: The opening argument's verifier and the final proof's bytes as Lean objects

Status: **Proposed**, 2026-12-29, pending the owner's acceptance and cryptographic review. Nothing here changes Rust. Lean gains the byte format of an opening proof and of the final proof of the two-slot direct close, the opening verifier as a list of steps with its game and its replay from bytes, the numbers of grinding, the Fiat-Shamir step of a verifier with two transcripts as a proposition, and, since the second entry of the changelog, the final verifier that reads bytes with the composition for it proved. Since the third entry, the steps, the grinding plan, the commitment profiles and the size sums of the three planned rows are Lean values, and Lean's decoder was run against Akita's on real proofs (sections 10 and 11). **The opening verifier's algebra for the row of the direct close is not modelled, and no soundness of the opening argument is proved.** On 2026-12-30 the record was corrected after the top theorem's restatement in the ideal-permutation model and after a review, two prototypes and an estimator run, all outside this repository (sections 4, 6, 7, 9, 10 and 13).

The record marks where each claim comes from. "Read" means the cited source line says it. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record or the measurement report gives. "Assumed" means the record chose it because no source fixes it. "Inferred" means the record derives it and nothing checks it.

## Summary

The final verifier in Lean (`Argued.directCloseFinalVerify`) takes its commitments, its opening argument, its key, its tags and its proof decoder as parameters. DR-047 lists this as open item (d). This record reads the pinned opening verifier's Rust source and turns what it shows into Lean objects.

- **The byte format is modelled.** An opening proof is a list of items of four kinds, and its decoder is canonical (Lean, `OpeningStream.stream`, `OpeningStream.stream_exact`). The final proof is a type with a decoder from bytes and an encoder (Lean, `OpeningFinalProof.decode_iff`, `OpeningFinalProof.encode_injective`).
- **The format bound is a theorem, and it is above 80,000 B.** A final proof is `alignedWireBytes + 959 +` the opening proof (Lean, `OpeningFinalProof.length_encode`). With the largest opening proof of the three planned rows it is 82,724 B, 82,740 B and 82,211 B (Lean, `pinned_length_le`; the rows' three sums are proved in `pinned_sizes`). What gives 80,000 B is a fact about the prover's payload and nonces, stated as `OpeningFinalProof.Within`. On the map with one accumulator a row with a smaller terminal budget makes it a property of the format (section 4).
- **The verifier is modelled as an interface.** Its steps, its game and its replay from bytes are Lean objects for any list of steps (Lean, `OpeningVerifier.game`, `OpeningVerifier.verify_iff`). The lists of steps of the three planned rows are values (section 10). The checks inside the stages, the terminal check, the bad sets and the transcript are parameters.
- **Two mismatches are stated.** The pinned verifier draws the opening's challenges on its own Keccak transcript. Lean's final verifier on bytes (`OpeningInstance.Row.verify`) runs the opening verifier on a second transcript. At fixed functions its Fiat-Shamir step is the proposition `fiat_shamir_two_transcripts`, the hypothesis of `Row.byte_final_composition`. **Since 2026-12-30 that proposition is no hypothesis of the top theorem.** `two_slot_ivc_sound` is in the ideal-permutation model. Its outer step is proved (`two_transcripts_uniform_le_sim`) and it assumes the inner step, `IdealRow.InnerStep` (DR-052, section 1). Grinding puts a term linear in the adversary's queries of the inner oracle into the error of that inner step (`OpeningVerifier.groundCost_le`, `Row.ground`). The inner step is not proved, and nothing derives the grinding term.
- **The composition for the verifier that reads bytes is proved** at a fixed permutation (Lean, `byte_composition`, `Row.byte_final_composition`). `two_slot_ivc_sound` of DR-052 is about the same verifier with its two oracles uniform (`IdealRow.verify`), and its proof is `IdealRow.ideal_composition`.
- **The 471 B commitment is not the tree's rank-17 commitment.** It is a profile of 215 B and 32 coefficients of a rank-one compression map, over other rings.

## 1. Sources

| Source | Revision | Where it was read |
|---|---|---|
| ProtogaLattice Rust | branch base `7ff4b3a6` | `crates/protogalattice/src/` |
| Akita, the pinned verifier | `d50f700` | the Cargo checkout of the pinned revision, `crates/` |
| Jolt transcript | `25d87ba` | the Cargo checkout, `crates/jolt-transcript/src/` |
| spongefish | 0.8.0 | not read here; `AkitaRootSponge.preamble` and its file model its Keccak duplex for the first draw of a root |
| Akita, the prover's fork | `bee78ecd` | **not read** |
| Schedule rows f29_p25, f29_p26 | planner artifacts of the size measurement | read as JSON, not run |

The dependency was not built or run. Its text was treated as data.

**No Rust source implements the two-slot direct close.** The codec of `lifecycle/compressed/codec.rs` has kinds 15 to 17. So the row, the order of the final proof's items and the outer transcript of the direct close are fixed by no source. Each is labelled assumed where it appears.

## 2. Source map of the verifier path

Paths in the first column are under `crates/protogalattice/src/` for the first block and under Akita's `crates/` after it.

### The caller

| Function | What it checks | Lean |
|---|---|---|
| `compress/verifier.rs:42-107`, `verify()` | Shapes and lengths before any transcript work; each commitment's length at lines 68-70. | Not modelled for the direct close. |
| `compress/verifier.rs:116-138`, `draws()` | Replays the Poseidon2 transcript. The session is `key_phase.value(proof.key_value)`. | `outer` of `twoTranscriptAccepts`, a parameter. |
| `compress/transcript.rs:266-274`, `Key::value()` | Absorbs the key value, squeezes 4 words, and returns the label and the words' 8 little-endian bytes each. Label at line 56, word count at line 57. | `OpeningVerifier.sessionBytes`, `OpeningVerifier.sessionBytes_injective`. Read. |
| `compress/verifier.rs:142-188`, `checks()` | The sum-checks, then the opening verifier on the openings, the proof and the session. | Not modelled for the direct close. |
| `compress/akita.rs:205-211`, `commitment()` | Decodes a commitment and requires that it encodes back to the same bytes. | `CompressedProfile.read_iff`. |
| `compress/akita/verifier.rs:33-50`, `Verifier::new()` | Resolves the catalog row, sizes the public matrix, derives it from the fixed seed, and checks it against the setup's prefixes. | Not modelled for the direct close. Six key30 rows of kind 15 have models. |
| `compress/akita/verifier.rs:93-116`, `verify()` | Each commitment's profile equals the row's. Builds one group of claims for each polynomial: point, one value, commitment. Calls `batched_verify()` in the Lagrange basis. | `OpeningVerifier.Statement`. The profile check is `CompressedProfile.read`. |

### The opening verifier

| Function | What it checks | Lean |
|---|---|---|
| `akita-verifier/src/fold/verify.rs:39-54`, `batched_verify()` | Opens the channel on the session and the proof, runs the verifier, and requires the end of the proof. | `OpeningVerifier.verify`; the end of the string is `Codec.exact`. Read. |
| `akita-transcript/src/proof_stream.rs:245`, `new_verifier_channel()`; `:263`, `bind_instance()` | The transcript starts from the session id, the session's bytes, the protocol tag and the instance descriptor. | `AkitaRootSponge.preamble`, `OpeningVerifier.openingPreamble`. Read. |
| `fold/verify.rs:93-256`, `verify_on_state()` | Setup policy. Claims are well formed. Each group's commitment has the terminal length of its compression plan (131-141). The batch's profiles equal the row's (142-156). The root fold's profile (167-186). Ring dimensions of the schedule. The row digest is admitted (188). Binds the instance descriptor (193-202). Starts the grinding plan (203). Root (224), suffix (235). The plan is fully consumed (250). | Interface only. The steps are the parameter of `OpeningVerifier.verify`. |
| `fold/root.rs:16-182`, `verify_root()` | The opening method is subring coefficient packing. Absorbs each group's commitment digest (61-69) and point (72-76). Checks the root prefix. Absorbs the claimed values (86-90). Receives the opening payload as field elements (92-101). Then one fold (162). | Not modelled for this row. `start` of `twoTranscriptAccepts` stands for the absorbed public input. |
| `fold/mod.rs:93-254`, `verify_fold()` | In order: fold response (110), fold challenges (111), next witness (119), ring switch (120), relation claim, stage 1 (140), opening semantics, stage 2 replay (166), setup batching (174-223), stage 3 (224-237), stage 2 validation (238). | Order of the first three: `OpeningVerifier.levelSteps`. Read. The rest: the parameter `stages`. |
| `akita-types/src/transcript_grinding/replay.rs:589-603` | Reads the fold-response nonce, requires that it fits its bits, then checks the proof of work of the fold challenges. | `OpeningVerifier.responseSlot`, then a `grind` step. Read. |
| `fold/challenges.rs:13-41` | One sparse fold-challenge message for each group, in group order. | A `draw` step of a parameter type. The sparse codec's distribution is not modelled. |
| `fold/mod.rs:260-318` | Receives the next witness: field elements, and for the terminal a 32-byte digest. | `recv` steps. |
| `stages/ring_switch.rs`, `stage1.rs`, `stage2.rs`, `stage3.rs`, `physical_l2_norm.rs`, `opening_claims/` | The ring switch, three sum-check stages, the norm check and the claim reduction. Ground challenges at `ring_switch.rs:72,77,82` and `stage1.rs:103,263,276,285,292`. | **Not modelled for this row.** Modelled for six key30 rows of kind 15 (`formal/README.md`, the Akita files). |
| `fold/suffix.rs:283`, `verify_suffix()` | Loops `verify_fold()` over the recursive folds, then the terminal. | The concatenation of levels. Interface only. |
| `fold/terminal.rs:17`, `verify_terminal_suffix()` | Shapes. The extension claim of the terminal. `e` field elements (120) and their digest. Fold response (136). Fold challenges (143). The response as one bounded payload (144-148). The infinity-norm cap (149). The ring relations (156) and the trace (171). | Order and item kinds: `OpeningVerifier.terminalSteps`. Read. The cap, the relations and the trace: the parameter `check`. **Not modelled for this row.** |
| `akita-types/src/transcript_grinding/replay.rs:183-240` | A ground challenge is a proof of work and then the challenge message. | `OpeningVerifier.ground`. Read. |
| Jolt `verifier.rs:100-121`, `check_grind()` | Reads a canonical LEB128 nonce of at most `2^(bits+7) − 1`, absorbs it as one word, squeezes 8 bytes, accepts if the low `bits` bits are zero. | `OpeningVerifier.grindSlot`, `OpeningVerifier.grindAccepts`, `OpeningVerifier.replay`. Read. |
| `replay.rs:634`, `finish()`; `:542`, `check_eof()` | The grinding plan is consumed, and the proof has no byte left. | The list of steps is fixed, and `Codec.exact` refuses a trailing byte. |

**Summary of the map.** Modelled for any row: item formats, the stream, the format bound, the replay of a proof of work, the session. Modelled already for six key30 rows only: the commitment's format, the Keccak preamble, the root weights, the fold response, the successor, the ring switch, the stages and the terminal. Interface only for the row of the direct close: the list of steps, the stage algebra, the terminal check, the bad sets. Not modelled anywhere: the prover's commit map, the planner that derives a row, and the distribution of the challenge codecs for this row.

## 3. The bytes of an opening proof

An opening proof has no frame. The verifier reads it front to back and the row fixes the next item (Read: `akita-transcript/src/proof_stream.rs:40-44`). Four kinds of item occur.

| Item | Bytes on the wire | Source | Lean |
|---|---|---|---|
| a group of `n` field elements | `8n`, each little-endian and below `q` | `proof_stream.rs:727-742` | `Slot.fields` |
| a group of `n` extension elements | `16n`, two coordinates each | `proof_stream.rs:389-427` | `Slot.fields` of `2n` |
| a byte string of fixed length | its length; a field digest is 32 | `proof_stream.rs:559-576`; `proof_stream/digest.rs:14` | `Slot.bytes` |
| a bounded payload | 4 bytes of length, little-endian, then at most `max` bytes; refused above `max` | `proof_stream.rs:593-633` | `Slot.bounded` |
| a nonce | canonical LEB128, at most `⌈bits/7⌉` bytes for a fold response and `(bits+13)/7` for a proof of work | `proof_stream/nonce.rs:87-123`; Jolt `pow.rs:80-98` | `Slot.nonce` |

**Where the size varies.** Field groups and fixed strings have one size for a row. Two things vary with the prover's data.

- **Nonces.** A nonce takes 1 byte below 128 and more above. The row f29_p25 has nonces of at most 1,107 B in all, and f29_p26 of at most 1,140 B (Measured: the report's planner output).
- **The terminal response.** It is one bounded payload, Rice coded, of at most 24,576 B on both rows (Read: `fold/terminal.rs:144-148`; the cap from the rows' artifacts).

Every other byte is fixed by the row: 51,796 B on f29_p25 and 51,988 B on f29_p26 (Measured; the grouping is the report's). Akita's own bound adds the same total in another grouping, with the terminal's field elements, digest and length inside the terminal term (Read: `akita-schedules/src/runtime.rs:690-701`; `akita-params/src/layout/proof_size.rs:25-62`).

Lean, in `Proofs/Compression/Opening/Stream.lean`:

- `OpeningStream.Slot.codec` is the canonical codec of one item, and `OpeningStream.stream` of a list.
- `OpeningStream.stream_exact`: a string decodes, with nothing left, exactly when it is the encoding of the value. `OpeningStream.encode_injective`: the encoder is injective.
- `OpeningStream.stream_length_le`: an encoding is at most `maxBytes`, and `OpeningStream.maxBytes_split` writes that as fixed bytes, payload caps and nonce caps. `OpeningStream.fixedBytes_le_length`: every encoding holds the fixed bytes.

No list of items of a row is derived in Lean. The three sums of a row enter as hypotheses.

## 4. The bytes of a commitment and of the final proof

### A commitment

Read: `akita-types/src/proof/commitment.rs:131-216`, the writer of a committed group, and `:228-240`, its size.

| Field | Bytes |
|---|---|
| version | 1 |
| number of variables, number of polynomials | 8 + 8 |
| live ring elements for a claim, positions in a block, live blocks | 8 + 8 + 8 |
| outer slice count | 8 |
| inner log basis, inner digits | 4 + 8 |
| inner matrix: modulus tag, policy tag, role tag, table digest, ring dimension, output rank, input width, coefficient bound | 1 + 1 + 1 + 32 + 4 + 8 + 8 + 16 = 71 |
| outer log basis, outer digits | 4 + 8 |
| outer matrix, same fields | 71 |
| rows: coefficients only, no length prefix | 256 |

The header is 215 B (Computed; Lean, `CompressedProfile.header_size`). The rows are the output of the compression chain, which ends at 256 B, 32 coefficients of 8 B (Read: `akita-params/src/compression.rs:25`, `COMPRESSION_TARGET_BYTES = 256`). So a commitment is 471 B (Lean, `CompressedProfile.encoded_size`). Its size does not vary. The verifier requires the profile of the row and a canonical encoding, so the 215 B are a constant of the row and carry no information.

### The final proof

Assumed: the order below. It follows the writer of kind 17 (`lifecycle/compressed/codec.rs:77-104`). The item formats are read from the same file.

| Item | Bytes | Format read from |
|---|---|---|
| header: `PGL`, kind, version | 5 | `support/wire.rs:77-80` |
| hosted kinds, one bit each | 1 | assumed |
| messages before the main sum-check | 8 for each element of `ℤ_q`, 16 for each element of the opening field | `codec.rs:219-222` |
| first commitment | 8 of length, 471 | `codec.rs:235-238` |
| main commitment | 8 of length, 471 | same |
| main sum-check | 8 of count, 32 a round | `codec.rs:224-229` |
| values of the committed tables | 16 each | `codec.rs:219-222` |
| opening proof | 8 of length, then the stream of section 3 | `codec.rs:235-238` |

Lean, in `Proofs/Compression/Opening/FinalProof.lean`:

- `OpeningFinalProof.Format` holds the parameters, and `OpeningFinalProof.FinalProof` is the decoded proof.
- `OpeningFinalProof.decode_iff`: the decoder returns a proof exactly on that proof's encoding. `OpeningFinalProof.decode_encode` is the round trip, and `OpeningFinalProof.encode_injective` is injectivity.
- `OpeningFinalProof.length_encode`: the length is `alignedWireBytes` of the shape and the tables, plus 1, plus 958, plus the opening proof. This agrees with the count of `rAlignedFree_output` and with the 958 B of `AlignedMap.admitted`.
- `OpeningFinalProof.FinalProof.wire` reads the `AlignedWire` that a decoded proof holds.

The messages before the main sum-check are in the order of `SplitOutside.fields`. Lean does not show that this is the order in which a verifier would absorb them; no source fixes that.

### The bound, and what 80,000 B needs

**The format bound** (Lean, `OpeningFinalProof.length_encode_le`): a final proof is at most `alignedWireBytes + 959 + maxBytes slots`.

| Map | Outside the opening | Commitments | Largest opening | Format bound | Within 80,000 B when the opening is at most |
|---|---|---|---|---|---|
| one block of `2^26` | 4,062 | 958 | 77,704 | 82,724 | 74,980 |
| two blocks of `2^25` | 4,078 | 958 | 77,704 | 82,740 | 74,964 |
| one accumulator | 3,774 | 958 | 77,479 | 82,211 | 75,268 |

Lean: `onMap_limit` for the last column, and `pinned_length_le` for the format bound of the three rows, with the sums proved (`pinned_sizes`, section 10). These are one byte above `alignedMap_format_bound`, which leaves out the byte of hosted kinds.

**The verifier enforces the format bound and nothing tighter** (Read: each payload against its cap at `proof_stream.rs:619-633`, each nonce against its bits; no check of a total length exists in the verifier path). Honest proofs were measured below 80,000 B: the opening proof was at most 74,783 B on the first map against the 74,980 B that the limit leaves (Measured: `AlignedMap.measured`, less 958). In the sample of 954 openings of 2026-12-30 it was at most 74,805 B on that map (Measured: DR-052, section 9).

**The fact that would give 80,000 B.** On the first map the payload and the nonces may take 25,716 B, and the limit leaves 22,992 B for them (Lean, `honest_fact`). So the needed fact is: *the terminal response's Rice coding and the nonces of an honest proof take at most 22,992 B together*. It is a statement about the distribution of the prover's response and of its grinding search. Lean states it as `OpeningFinalProof.Within`, and `OpeningFinalProof.within_limit` turns it into the bound. Nothing proves it. On the three planned rows it is a probability statement about the honest prover and no property of the format.

**Corrected 2026-12-30: on one map it can be a property of the format, and on all three a property of the prover** (prototype report, outside this repository).

- **One accumulator.** A row whose terminal budget is 22,365 B in place of 24,576 B has a format bound of 80,000 B exactly (Computed: 51,796 + 1,107 + 22,365 + 4,732). 40 of 40 openings on that row were accepted by Akita's verifier with no refused terminal attempt, and the largest response was 22,214 B (Measured). The row has another digest than the planned one. That the honest prover finds a response under the budget stays a measurement.
- **Both accumulators.** No budget of the row does this. At the worst nonces the limit leaves 21,852 and 21,836 B for the response. The mean honest response is 22,152 B (Measured). The 21,836 B is proved in a Lean file outside the tree.
- **All three.** The length becomes a property of the prover by construction once its terminal search knows the limit (section 13, recommendation B). No prover has that search.

**A bound for every accepted proof needs a check.** A verifier that also refuses a string above 80,000 B accepts only strings within it (Lean, `withinLimit_iff`). That check costs no soundness. It costs completeness for honest proofs outside `Within`. No Rust source has the check.

## 5. The opening verifier as a game

Lean, in `Proofs/Compression/Opening/Verifier.lean`.

**Inputs.** The key is the verifier's setup. The statement is one claim for each group: the commitment's 32 coefficients, a point, and one value for each polynomial (`OpeningVerifier.Claim`, `OpeningVerifier.Statement`; Read: `compress/akita/verifier.rs:105-112`). The seed of the transcript is the session of 64 B (`OpeningVerifier.sessionBytes`).

**Steps.** `OpeningVerifier.Step` has three constructors.

- `recv`: an item of section 3 from the prover.
- `grind`: a nonce of a proof of work, with its number of bits.
- `draw`: a challenge of a finite type.

`OpeningVerifier.Trace` is a transcript, and `OpeningVerifier.game` is the interactive game with a final check of the transcript. A nonce is a message in the game: the interactive verifier does not read it.

**The verifier on bytes.** `OpeningVerifier.Channel` is the transcript's interface: absorb an item, squeeze a challenge, squeeze the 8 bytes of a proof of work. `OpeningVerifier.replay` runs a stream's values on it, and `OpeningVerifier.verify` decodes, replays and checks. `OpeningVerifier.verify_iff`: it accepts exactly the encodings of values whose replay passes the check. `OpeningVerifier.replay_values`: the items of the replayed transcript are the stream's values.

**The terminal check** is the parameter `check`. For the pinned verifier it is the conjunction of every stage's check and of the terminal's norm cap, ring relations and trace (section 2). It is not written in Lean for this row.

**What is assumed.** The bad set of each draw (`OpeningVerifier.Bad`) is a parameter. The source defines none: bad sets belong to the soundness proof of ePrint 2026/1983, which is not formalised. The channel is not instantiated with Keccak.

## 6. Mismatch (a): two transcripts

**What the source shows.** The outer verifier draws its challenges on a Poseidon2 transcript with the domain of `compress/transcript.rs:54`. It squeezes 4 words and passes them, after a 32-byte label, as the session (Read: `transcript.rs:34-36`, `266-274`). The opening verifier draws its challenges on a Keccak duplex that starts from that session (Read: `akita-transcript/src/lib.rs:52-53`). The opening verifier also absorbs the commitments' digests, the points and the values (Read: `fold/root.rs:61-90`).

**What Lean's final verifier does.** `Committed.finalResult` compiles the whole committed game, the moves of `argue` included, on one sponge, and reads a list of field elements. `fiat_shamir_fixed` is the Fiat-Shamir hypothesis for that verifier.

**The hypothesis that the real verifier needs.** Lean, in `Proofs/Compression/Opening/Transcripts.lean`:

- `fiat_shamir_bytes` is `fiat_shamir_fixed` with the verifier a parameter: a relation between a byte string and a view. `fiat_shamir_fixed_iff_bytes` shows that `fiat_shamir_fixed` is its instance at the verifier of field elements on one sponge.
- `twoTranscriptAccepts` is the relation of the real verifier. The string decodes as a final proof. The outer game, compiled on the outer sponge, ends in a draw of the 4 session words (`sessionGame`), and its leaf is the opening verifier's verdict on the opening proof's bytes. So the outer verifier returns the view and that verdict. In the first version of this record the outer verifier was a free function `outer` that returned the view and the words. It is now the compiled game of a family of committed protocols, one for each string of opening bytes.
- `withinLimit` adds the check of the length to a relation.
- `fiat_shamir_two_transcripts` is `fiat_shamir_bytes` at that relation. **It is a hypothesis. Nothing proves it.** `Committed.final_uniform_le_sim` does not give it over uniform functions either, because that theorem compiles one game on one sponge. Since 2026-12-30 the outer half over a uniform permutation is a theorem (`two_transcripts_uniform_le_sim`). The top theorem assumes the inner step `IdealRow.InnerStep` in place of this proposition (DR-052, section 6, row 5).

It asserts three things beyond `fiat_shamir_fixed`.

1. The opening's challenges come from a second fixed function. That function reads the outer transcript only through 4 words of `ℤ_q`, about 256 bits. Two outer transcripts with the same 4 words give the opening verifier the same first state, unless the absorbed public input differs. Inferred: the outer function must therefore be collision resistant at those 4 words, in addition to its role as a source of challenges.
   - **Corrected 2026-12-30** (Inferred): in the ideal model the link is one term near `(73 N)² / 2^256`, a clash among the session draws of the hybrid game. It is negligible and it is not where bits are lost. It belongs inside `IdealRow.InnerStep`. No lemma checks the formula.
   - **The absorbed public input, now listed** (Read by the prototype report: `akita-transcript/src/proof_stream.rs:228-271`, `akita-verifier/src/fold/verify.rs:193-202`, `akita-verifier/src/fold/root.rs:61-90`, `akita-types/src/instance_descriptor/mod.rs:110-268`). Before the first prover message the opening's transcript absorbs: a session tag that is a constant of Akita; the session bytes; a protocol tag and the instance descriptor of 328 B; for each group a 32-byte SHA3 digest of the commitment's canonical bytes; each group's point; and the claimed values.
   - The descriptor holds the field's characteristic and extension degrees, the digest of the setup seed, the row digest, the digest of the effective schedule, the binding of the grinding plan and the layout of the call. The three descriptors are equal in their first 136 bytes (Measured).
   - **It names the commitments by a SHA3 digest and nothing of the outer statement.** Apart from the session bytes it holds no 32-byte seed, no step count, no `z0` or `zn`, no byte of hosted kinds and no sum-check round (Read). It does not absorb the commitments' bytes or the public matrix. So the opening's transcript binds a commitment under the collision resistance of a third hash, beside Keccak and Poseidon2 (Inferred).
2. The opening's ground challenges are sound against a bounded number of hash calls and not against a number of restorations (section 7).
3. The proof is bytes with nonces and a payload of variable length.

**The composition** (Lean, `byte_composition` in `Transcripts.lean`, `Row.byte_final_composition` in `ByteVerifier.lean`). `final_composition` uses `fiat_shamir_fixed` in one place, to pass from the machine to a family of provers of the committed game. `byteForged_le` is that step for `fiat_shamir_bytes`. `byte_composition` is the composition with that step: from the step for bytes at any relation `accepts`, the opening assumption, the costs of the stages, the lift, the bound on the table game and the agreement of the bad views, the chance of `ByteForged accepts` is at most `finalBound`.

**What changed from the first version of this record.** There `byte_composition` was a definition: the conclusion alone, with no hypothesis. As a proposition it is false in general, for example at a relation that accepts everything. It is renamed `ByteSound`. `byte_composition` is now the theorem that concludes `ByteSound` from the four statements. The two further changes that the first version listed are made:

- **The verifier reads bytes.** `Row.verify` reads `List UInt8` through `OpeningFinalProof.decode`, and its event is `Row.Break` (`Row.break_iff` identifies it with `ByteForged`). `Argued.directCloseFinalVerify` is unchanged and is no longer the verifier of the top theorem.
- **The steps and bad sets are supplied by one structure**, `OpeningInstance.Row`. The committed game of the opening assumption is the game of the row's steps (`OpeningInstance.argueGame`), with the opening's draws as moves with the row's bad sets.

**One codec for every string of opening bytes** (Lean, `Game.erase`, `Codec.unerase`, `DirectCloseCoin.Argued.fine_real_erase`, `OpeningInstance.sessionShape_eq`, `OpeningInstance.calls_sessionCodec`). The outer game at the opening bytes `o` differs from the outer game at other bytes only in its leaves. A codec depends on the shape of a game and not on its leaves. So the row holds one codec of one shape, and the codec of the outer transcript does not depend on the opening proof.

`fiat_shamir_bytes` holds at the error 1 where the class holds a family, and is false at a factor below 1 or a negative error (Lean, `fiat_shamir_bytes_one`, `fiat_shamir_bytes_false`).

## 7. Mismatch (b): grinding

**What the nonces are for.** There are two kinds.

- **A proof of work before a challenge** (Read: `replay.rs:183-240`; Jolt `verifier.rs:100-121`). The prover must find a nonce whose hash has `bits` low zero bits before the transcript yields the challenge. A cheating prover who retries a challenge pays `2^bits` hash calls for each try. The number of bits is the least `b ≤ 57` with `loss · 2^128 ≤ |C| · 2^b`, where `loss` bounds the bad challenges (Read: Jolt `grind_bits.rs:168-194`; `akita-params/src/transcript_grinding.rs:16`). Lean: `OpeningVerifier.GrindCovers`, and `OpeningVerifier.grind_error` shows that the bad density times the share of passing words is then at most `2^-128`. `OpeningVerifier.grind_passes`: `2^(64-bits)` of the `2^64` words pass.
- **The fold-response nonce** (Read: `akita-params/src/transcript_grinding.rs:19-21` and `59-69`; `replay.rs:589-595`). It is the counter of the honest prover's rejection search for a response within the norm bound, at most `2^12` tries. **Corrected 2026-12-30**: at the terminal the search also refuses a response whose Rice coding is longer than the row's byte budget, and one with a coefficient outside the range of `i16` (Read: the prover's fork at `bee78ec`, `akita-cpu-backend/src/opaque/fold.rs:101-107` and line 84). So the honest prover already enforces a length, the row's 24,576 B. The verifier checks that the nonce fits 12 bits and absorbs it. No hash is checked against it. Inferred: it gives a cheating prover up to `2^12` transcripts for one fold response. Lean: `OpeningVerifier.responseSlot`.

**Where the soundness accounting carries them.** Read: Jolt `grind_bits.rs:1-20` argues in the random oracle model that each hash call yields a bad challenge with probability at most `2^-128`. So the error of the ground challenges is at most `calls · sites / 2^128` (Lean, `OpeningVerifier.groundCost_le`, from `OpeningVerifier.GrindCovers` at each site). This term has three properties that Lean's composition does not have a place for.

1. It is linear in the adversary's hash calls. `finalBound` has `(n + 1) · Σ ε` with `n` a number of restorations of the committed game's prover, and the draws' densities `ε` are those of ungrounded challenges. Inferred: a ground challenge may have a density above the `2^-119` of the composition's draws, because only the product with the passing share is bounded. So the ground draws cannot enter the premise on the draws' sizes with their own densities.
2. It is an argument in the random oracle model about the opening's hash. At a fixed function it is part of `fserr` of `fiat_shamir_two_transcripts`, and the profile `attack` must bound the calls. Until 2026-12-30 `two_slot_ivc_sound` did this at a hypothesis `fs`, with the machine's work as the bound on its hash calls. Since the restatement the calls are a parameter: the error of its hypothesis `step` (`IdealRow.InnerStep`) is `X.fserr + P.row.ground inner`, where `Row.ground` is `groundCost` at the row's sites and `inner` bounds the adversary's queries of the inner oracle. With at most `2^26` proofs of work, the hypothesis `grinds` of `two_slot_ivc_sound_within`, the term is at most `inner / 2^102` (Lean, `Row.ground_le`, `v1Ground_le`). The term is an allowance inside an assumed step. Nothing derives it.
3. The fold-response search multiplies the transcripts available at each level by `2^12`. **Corrected 2026-12-30** (Read: ePrint 2026/1983, section 10.1, as the review quotes it): the paper says that the nonce is not a filter and that every nonce probe is an oracle query that counts toward `Q`. No loss factor accounts for the `2^12` attempts. The earlier sentence here inferred that the planner's `loss` did.

**No proof-of-work credit at fold challenges** (2026-12-30; Read, with the weight Computed).

- The planned rows price each of the 8 fold sites of a row at `2^-128` with a proof-of-work credit (Lean, `sparseSite`, `GrindCovers`, the field `covered`; section 10).
- ePrint 2026/1983 says that its stated bounds take no credit for proof of work, and that a fold term is not reduced by it: a fold term bounds the failure to collect sibling transcripts and is no membership in a bad set fixed before the first query (Read: section 10 and page 71).
- The weight that the paper supports at the first fold is the number of coordinates over the size of the challenge set: `768 / 2^128 = 2^-118.42` a query on the two maps with both accumulators, and `640 / 2^128 = 2^-118.68` on the third (Computed).
- With no such credit the sums over a row's sites are `2^-114.70` to `2^-114.99` (Measured by a script of the review).
- So `Row.ground_le` bounds a number that no theorem ties to the fold error. No attack on the gap was found. The known attack on a fold guesses one coordinate's challenge and pays the proof of work, about `2^128.4` hash calls (Inferred). The gap is between proof and attack and is no break.

The grinding plan of each planned row, which fixes the bits of each site, is a Lean value since the third entry of the changelog (section 10).

## 8. Instantiation of the final verifier's parameters

Lean, in `Proofs/Compression/Opening/Instance.lean` and `Proofs/Compression/Opening/ByteVerifier.lean`, and at `v1FreeReduced` in `tests/V1R/TwoSlotROpeningInstance.lean` (`v1OpeningVerify_eq`) and `tests/V1R/TwoSlotIvcSound.lean` (`V1Row`).

**Status: instantiated in the top theorem.** `two_slot_ivc_sound` of DR-052 is stated for `IdealRow.verify`, which is `OpeningInstance.Row.verify` with the outer permutation and the opening verifier's channel given by two uniform oracles. Everything that this record could not define is a field of one structure, `OpeningInstance.Row`, and each field is documented there as an interface.

| Parameter | Status | Definition | What is left, as fields of `OpeningInstance.Row` |
|---|---|---|---|
| `Com₁`, `Com₂` | defined | `OpeningInstance.Com`, 32 coefficients | nothing |
| `key` | defined | `OpeningInstance.fixedKey` at `Row.key` | `Key`, `key`. The setup seed is a constant (Read: `akita-types/src/proof/setup.rs:220-226`), so one key serves every seed. **The key does not depend on the 32-byte seed.** **Corrected 2026-12-30: the constant is our caller's choice, not the library's.** The seed is a field of Akita's setup descriptor that our verifier fills with `sample_akita_setup_seed()` (Read: `protogalattice/src/compress/akita/verifier.rs:42-43, 59-60`), and the prover's setup calls the same function (Read: the fork's `akita-cpu-backend/src/setup/prover.rs:51`). Akita's transcript absorbs the digest of whatever seed the descriptor holds (Read: `akita-types/src/instance_descriptor/mod.rs:186-195`). A key that depends on the seed is a change of our caller and of the fork's setup. It needs no change of the opening protocol |
| `commit₁`, `commit₂` | defined over an interface | `OpeningInstance.commitFirst`, `OpeningInstance.commitMain`, as `Row.commitFirst`, `Row.commitMain` | `Table₁`, `Table₂`, `table₁`, `table₂`, `commit₁`, `commit₂`. **The commit map is in the prover's crates, which were not read.** |
| `argue` | defined over an interface | `OpeningInstance.argueGame`, as `Row.argue` | `bad`, `check`. `steps` is a value on the three planned rows (section 10) |
| The opening verifier on bytes | defined over an interface | `OpeningVerifier.verify`, as `Row.verdict` | `State`, `channel`, `descriptor`, `start` |
| The grinding plan | a value on the three planned rows | `Row.ground` reads it | Nothing as a field: `sites`, `bits` and `covered` are values and proofs (section 10). The plan's losses are Akita's numbers and are derived from no bad set |
| The format | defined over an interface | `OpeningFinalProof.Format`, as `Row.format` | On the three planned rows all are values, except the two bytes of kind and version in `header` (section 10). The items of the opening proof are those of `steps` |
| `tag` | an interface | none | `tag`, a function of the seed. No Rust source for the direct close fixes one, and **nothing makes it read the seed** |
| `cod` | replaced | `Row.outerCodec`, from `Row.codec` | `codec`, a codec of the outer game's shape, and `elements`, the field elements that the outer transcript reads of a decoded proof. Nothing makes `elements` read every byte |

**The mismatch of `cod`, and how it is resolved.** The type of `cod` was a codec of the committed game into field elements, and the earlier final verifier read `bytesOfElems` of a list of field elements.

- The real proof is no such string. An encoded final proof is a string of whole 8-byte words only if its opening proof's length is 4 modulo 8 (Lean, `OpeningInstance.encode_not_words`), and that length varies.
- A codec of the game makes the compiled verifier draw the opening's challenges on the outer sponge. The real verifier draws them on Keccak.

The verifier of the top theorem takes the change of interface that the first version of this record proposed. It reads `List UInt8` through `OpeningFinalProof.decode`. It compiles only the game outside the opening argument on the outer sponge, with the codec `Row.codec`. It takes the opening verifier as `OpeningVerifier.verify`, seeded by the 4 squeezed words. That verifier is `twoTranscriptAccepts` with a check of the length. At fixed functions its Fiat-Shamir hypothesis is `fiat_shamir_two_transcripts`. The top theorem has the two functions uniform and assumes `IdealRow.InnerStep` in its place (DR-052, section 1).

**The limit.** `Row.verify` refuses a string above a limit, and the top theorem is at 80,000 B. So every accepted string has at most 80,000 B (Lean, `Row.verify_length`, `accepted_length`). The limit was chosen over the format bound, because the format bound of the measured rows is above 80,000 B (section 4). The cost is that an honest proof above the limit is refused, and `OpeningFinalProof.Within` is the fact about a proof that avoids it (Lean, `withinLimit_of_within`).

**A row at which the verifier accepts** (Lean, `tests/V1R/TwoSlotIvcSoundToy.lean`). `v1ToyRow` is a value of the structure with no step, a check that accepts, constant commit maps and a chosen codec. Its verifier accepts a string at every seed (`v1ToyRow_accepting`) and is broken (`v1ToyRow_broken`). It shows that the structure is inhabited and that the verifier on bytes accepts bytes. It is not a planned row. `OpeningInstance.Interfaces.row` builds the row of a planned row from a choice of the fields that stay interfaces (section 10); no such choice is made, so the toy is still the only closed value of the structure.

## 9. The commitment and the Module-SIS instances

**What the 471 B commitment is.** Read: `akita-types/src/proof/commitment.rs:57-61` and `131-216`; `akita-params/src/compression.rs:25-28`; `akita-params/src/sis/compression.rs:10`.

- It is not a rank-17 vector over `F_q[X]/(X^64 + 1)`. That commitment, `Ajtai.commit`, is 17 ring elements of 64 coefficients, 8,704 B (Computed).
- It is a two-layer commitment, inner then outer, followed by a chain of two rank-one compression maps with coefficient bound 1 that ends at 256 B. At 8 B a coefficient the last map's ring dimension is 32. The 256 B are the last map's output.
- The modulus is the same `q = 2^64 − 59` (Read: the modulus tag of the profile). The rings differ: dimensions 2048 and 128 at the root for the rows below.
- So binding of the 471 B commitment rests on the inner matrix, the outer matrix and both compression maps. Lean's `Ajtai.solution_of_two_openings`, against `Params.ModuleSISGame.solution`, is about another commitment and does not apply. This is DR-047's open item (e).

**The instances for a final table of `2^29` cells with one group committed before.** No Rust source pins a row for the direct close. The table below is the row f29_p25 of the size measurement, read from the planner's artifact. Every matrix uses the modulus `2^64 − 59` and the policy tag that the source names Quantum169BitADPS16. The numbers of this table are parameters of the row and no security estimates. The estimates are in the second table of this section.

| Level | Matrix | Ring dimension | Rank | Width | Bound |
|---|---|---|---|---|---|
| root, group of `2^25` | inner | 2048 | 1 | 512 | ℓ∞ 16,642,998,148 |
| root, group of `2^25` | outer | 128 | 1 | 5,632 | ℓ∞ 7 |
| root, group of `2^29` | inner | 2048 | 1 | 2,048 | ℓ∞ 27,380,416,308 |
| root, group of `2^29` | outer | 128 | 1 | 22,528 | ℓ∞ 7 |
| root | opening | 128 | 1 | 16,896 | ℓ∞ 7 |
| fold 1, first group | inner | 256 | 5 | 1,280 | ℓ∞ 427,818,804 |
| fold 1, first group | outer | 128 | 1 | 14,080 | ℓ∞ 7 |
| fold 1, second group | inner | 256 | 3 | 2,048 | ℓ∞ 835,380 |
| fold 1, second group | outer | 128 | 1 | 9,900 | ℓ∞ 7 |
| fold 1 | opening | 128 | 1 | 4,708 | ℓ∞ 7 |
| fold 2 | inner | 128 | 6 | 2,048 | ℓ∞ 835,380 |
| fold 2 | outer | 128 | 1 | 4,884 | ℓ∞ 7 |
| fold 2 | opening | 128 | 1 | 814 | ℓ∞ 7 |
| fold 3 | inner | 64 | 10 | 1,024 | ℓ∞ 835,380 |
| fold 3 | outer | 64 | 2 | 6,160 | ℓ∞ 7 |
| fold 3 | opening | 64 | 2 | 616 | ℓ∞ 7 |
| fold 4 | inner | 64 | 7 | 1,024 | ℓ2² 8,796,093,022,208 |
| fold 4 | outer | 64 | 2 | 1,001 | ℓ∞ 31 |
| fold 4 | opening | 64 | 2 | 143 | ℓ∞ 31 |
| fold 5 | inner | 64 | 8 | 512 | ℓ2² 35,184,372,088,832 |
| fold 5 | outer | 64 | 3 | 616 | ℓ∞ 63 |
| fold 5 | opening | 64 | 2 | 77 | ℓ∞ 63 |
| fold 6 | inner | 64 | 8 | 256 | ℓ2² 70,368,744,177,664 |
| fold 6 | outer | 64 | 3 | 616 | ℓ∞ 63 |
| fold 6 | opening | 64 | 2 | 77 | ℓ∞ 63 |
| terminal | inner | 64 | 8 | 256 | ℓ2² 70,368,744,177,664 |

Each compressed commitment adds two rank-one compression maps with coefficient bound 1. The row f29_p26 differs at the root: its first group has `2^26` cells and an outer width of 11,264, and its opening matrix has width 22,528.

The root profiles of the three rows are Lean values (`OpeningPinned.OneBlock.first` and its neighbours, section 10), generated from the planner's files. The header that Lean writes for each is the 215 bytes of a measured commitment (Lean, `pinned_headers`).

**The community lattice estimator on 28 of these instances, 2026-12-30** (Measured: the output of the script `opening_instances.py` of the review's estimator folder, outside this repository, on the public `lattice-estimator` under Sage; the checkout that the script imports is at commit `6876cd0`). Each instance is flattened to plain SIS: `n` is the ring dimension times the rank and `m` the ring dimension times the width. An ℓ∞ bound `b` is turned into the Euclidean bound `b · √m` over the full width. An ℓ2 bound is used as it is. The cost models are the tool's ADPS16, classical and quantum.

| Instance | `n` | `m` | `log₂` of the Euclidean bound | ADPS16 classical | ADPS16 quantum | Block size |
|---|---|---|---|---|---|---|
| root, group of `2^25`, inner | 2,048 | 1,048,576 | 43.95 | 216.37 | 196.37 | 741 |
| root, group of `2^25`, outer | 128 | 720,896 | 12.54 | 150.67 | 136.74 | 516 |
| root, group of `2^26`, outer (f29_p26) | 128 | 1,441,792 | 13.04 | 134.90 | 122.43 | 462 |
| root, group of `2^29`, inner | 2,048 | 4,194,304 | 45.67 | 195.06 | 177.02 | 668 |
| **root, group of `2^29`, outer** | 128 | 2,883,584 | 13.54 | **121.18** | **109.98** | 415 |
| root, opening | 128 | 2,162,688 | 13.33 | 126.44 | 114.75 | 433 |
| **root, opening (f29_p26)** | 128 | 2,883,584 | 13.54 | **121.18** | **109.98** | 415 |
| fold 1, first group, inner | 1,280 | 327,680 | 37.83 | 171.70 | 155.82 | 588 |
| fold 1, first group, outer | 128 | 1,802,240 | 13.20 | 130.23 | 118.19 | 446 |
| fold 1, second group, inner | 768 | 524,288 | 29.17 | 173.74 | 157.68 | 595 |
| fold 1, second group, outer | 128 | 1,267,200 | 12.94 | 137.53 | 124.82 | 471 |
| fold 1, opening | 128 | 602,624 | 12.41 | 155.05 | 140.72 | 531 |
| fold 2, inner | 768 | 262,144 | 28.67 | 182.21 | 165.36 | 624 |
| fold 2, outer | 128 | 625,152 | 12.43 | 154.18 | 139.92 | 528 |
| fold 2, opening | 128 | 104,192 | 11.14 | 208.49 | 189.21 | 714 |
| fold 3, inner | 640 | 65,536 | 27.67 | 156.22 | 141.78 | 535 |
| fold 3, outer | 128 | 394,240 | 12.10 | 166.15 | 150.78 | 569 |
| fold 3, opening | 128 | 39,424 | 10.44 | 248.20 | 225.25 | 850 |
| fold 4, inner | 448 | 65,536 | 21.50 | 191.55 | 173.84 | 656 |
| fold 4, outer | 128 | 64,064 | 12.94 | 137.82 | 125.08 | 472 |
| fold 4, opening | 128 | 9,152 | 11.53 | 189.51 | 171.99 | 649 |
| fold 5, inner | 512 | 32,768 | 22.50 | 202.94 | 184.18 | 695 |
| fold 5, outer | 192 | 39,424 | 13.61 | 209.95 | 190.53 | 719 |
| fold 5, opening | 128 | 4,928 | 12.11 | 165.86 | 150.52 | 568 |
| fold 6, inner | 512 | 16,384 | 23.00 | 191.26 | 173.58 | 655 |
| fold 6, outer | 192 | 39,424 | 13.61 | 209.95 | 190.53 | 719 |
| fold 6, opening | 128 | 4,928 | 12.11 | 165.86 | 150.52 | 568 |
| terminal, inner | 512 | 16,384 | 23.00 | 191.26 | 173.58 | 655 |

What these numbers are and are not.

- **The weakest instance is 121.18 classical and 109.98 quantum bits.** It is the outer matrix of the group of `2^29` at the root, on all three rows, and the opening matrix at the root of f29_p26.
- **The conversion is conservative.** It gives the attacker the whole Euclidean budget `7 · √m` where the commitment asks every coefficient to be at most 7. A vector of that length would have coefficients near 300 on the attacked columns (Inferred, from the review).
- **The run does not reproduce the library's own label of 169 bits.** Every matrix has the policy tag Quantum169BitADPS16. The planner's gate is "ADPS16 quantum, LGSA shape, coefficient infinity norm, at least 169 bits", and it reads 169.07 for every matrix at a block size of 638 (Read by the review: `akita-params/src/sis/generated_sis_table/mod.rs:3-10` and the policy audit file beside it). The two models differ by about 60 bits on one matrix. The true cost lies between them and nothing fixes where. No estimate in the infinity norm was run, and what the label measures was not examined further (DR-052, limitation 13).
- **The two compression maps of each commitment are not estimated.** They are not in the script. A hand computation of the review puts them near 172 and 148 conservative bits (Inferred, no tool run).
- **The list is that of the script.** It has the matrices of f29_p25, the outer matrix of the group of `2^26` and the opening matrix of f29_p26. A matrix of f29_p26 or f29_p25x2 that differs from these and is not listed was not run.
- **No ring or module structure is modelled.** The estimate is of flattened SIS. The planner's own review file says the same of its table (Read by the review).
- **These are estimates of a model and no proof of hardness.** The kernel term of DR-052 needs about 158 to 164 bits plus the logarithm of the queries through the published reduction (DR-052, section 4). No figure here reaches that at the weakest instance.

## 10. The three planned rows as Lean values

**Where the rows come from.** No Rust source of the tree selects a row for the direct close. The planner wrote one schedule file for each aligned map during the size measurement of DR-052, section 9: f29_p26, f29_p25x2 and f29_p25, each with a final table of `2^29` cells. "Pinned" below means pinned to those three files and to Akita `d50f700`. It does not mean that Rust registers them.

**The pipeline.** Each step is a script, and each output is checked against its input by `--check`.

1. `vectors/opening_rows_emit.py` writes `vectors/opening_rows/{one_block,two_tables,one_accumulator}.json`. A vector holds the schedule file verbatim, and what Akita derives and logs on it: the row digest, the grinding plan (`akita-params`, `derive_transcript_grinding_plan_from_public_shape`), the three size numbers of `expanded_schedule_proof_bound`, the context records of the verifier while it accepts the opening of seed 1 (feature `logging-transcript` of `akita-transcript`), and the 215 bytes before the coefficients of that opening's two commitments. The Rust side is the test `tests::opening_differential` of the branch `nico/opening-differential`.
2. `formal/scripts/opening_rows.py` writes one Lean module for each vector under `Proofs/Compression/Opening/Pinned/`. `formal/scripts/check.sh` runs it with `--check`.

**What is derived from what** (Inferred where marked).

- The order and the sizes of the items, the bits of each proof of work and the bytes squeezed for each challenge come from the verifier's records on one accepted opening. The schedule file fixes them through Akita's code, and this record did not rederive them from the file by an independent program. That the records of one accepted opening are the row's order for every opening is Inferred from the source's statement that the schedule fixes the next item (`proof_stream.rs:40-44`). 2026-12-30: a grammar written from the Rust source reproduces every record of the three logs, 2,292, 2,292 and 2,229 records (Measured by the review, on the same three openings of seed 1). With it the order is Read from the source, with two exceptions that the source makes explicit: the length of the terminal payload and the wire width of a nonce. The order of the proofs of work and the challenges follows Akita's plan, which is trusted.
- The sites of the grinding plan come from Akita's plan on the file. The generator checks that the plan's bits, in the plan's order, are the bits of the records' proofs of work.
- The two profiles and the payload's cap come from the schedule file itself.

**The steps.** A row has 1,682 steps on the first two maps and 1,635 on the third: 1,121 and 1,090 items, of which 559 and 543 are nonces of proofs of work and 8 are fold-response nonces, and 561 and 545 challenges (Lean, `pinned_grinds`, `pinned_draws`). The grammar of the review counts 1,122 records on the first two maps where this record counts 1,121 items: it counts the length of the terminal payload and the payload as two records, and this record counts them as one item (Measured; a difference of bookkeeping and no error). There are 8 levels. Levels 0 to 6 are `claims ++ levelSteps`, and the last is `terminalSteps`, so the order that section 5 read from the source is the order of the records. A challenge is the step `squeeze bytes`, the type of the bytes that the transcript squeezes; the map from those bytes to the verifier's challenge is not modelled.

**Not in the steps.** The verifier absorbs 48 public strings between the items (47 on the third map), for example the claims of a level. `OpeningVerifier.replay` absorbs items only. **Corrected 2026-12-30: 41 of the 48 strings are not functions of the public input** (40 of 47 on the third map; Measured by the classification of the review's grammar, which is written from the Rust source). The verifier computes them from earlier items and earlier challenges. Seven are fixed by the statement and the setup: the instance binding, two commitment digests, two root points, the root openings and the slot id of Stage 3. The earlier sentence here said that all were functions of the public input, so that a channel whose state counts the items could absorb them. That was wrong. The interface must read the transcript so far, as the parameter `between` of `OpeningKeccak.channel` does (section 12). Seven of the derived strings a map need the verifier's relation algebra, so `between` cannot be a closed Lean value without that part of `check` (Read by the review: `stages/stage2.rs:374-377`).

**The size sums** (Lean, `oneBlock_checked`, `twoTables_checked`, `oneAccumulator_checked`, `pinned_sizes`). They were hypotheses of `format_bound`. Lean computes each sum from the row's items and proves it equal to Akita's number.

| Map | Schedule | Fixed bytes | Payload cap | Nonce cap | Largest opening | Format bound of the final proof | Against 80,000 B |
|---|---|---|---|---|---|---|---|
| one block of `2^26` | f29_p26 | 51,988 | 24,576 | 1,140 | 77,704 | 82,724 | 2,724 above |
| two tables of `2^25` | f29_p25x2 | 51,988 | 24,576 | 1,140 | 77,704 | 82,740 | 2,740 above |
| one accumulator | f29_p25 | 51,796 | 24,576 | 1,107 | 77,479 | 82,211 | 2,211 above |

The format bound of the final proof is `pinned_length_le`. It is above 80,000 B on every map, as section 4 said with the sums assumed. So 80,000 B is the verifier's limit and a fact about honest proofs (`OpeningFinalProof.Within`), and no property of the format. That holds of these three rows. Section 4 has the exception for the map with one accumulator.

**The grinding plan** (Lean, the fields `bits` and `covered` of `Checked`). A site of a challenge of the opening field has `q^2` values (`fieldSite`); the site of a level's fold challenges has `2^128` or `2^129` values (`sparseSite`). Every site satisfies `GrindCovers` at 128 bits with Akita's loss and bits, and the bits are those of the steps. The loss of a site is Akita's number: Lean derives it from no bad set. The 8 `sparseSite` entries of a row take a proof-of-work credit that the paper's proof does not give (section 7).

**The profiles** (Lean, `OpeningFinalProof.GroupProfile`, `GroupProfile.header`, `GroupProfile.header_one`, `pinned_headers`). The second word of a commitment's header is the number of polynomials of its group. `CompressedProfile.header` has it as the constant 1, which is right for every registered v1 row. The first commitment of the map with two tables is one commitment to a group of 2 polynomials of `2^25`, and its header holds 2, so the format of the final proof refused that commitment. This is an error of the Lean model that the real bytes showed. The fix is in the two-slot format only: its two profiles are now of the type `GroupProfile`, a profile of `CompressedProfile.Profile` and a number of polynomials, and a group of one has the header of `CompressedProfile.Profile` (`GroupProfile.header_one`). `CompressedProfile.Profile` and the v1 statements that reach it are unchanged. With it, the header that Lean writes for each of the six profiles is the 215 bytes of the measured commitment.

**The runs of draws** (Lean, `Row.runsLe_items`, `Interfaces.row_runs`). `Row.runsLe` bounds a run by the draws of a whole path, which is 617 or more on these rows. Each row starts with an item and has no three challenges in a row, so the committed game's runs are those of the outer game: at most `draws + 3`, which is the 72 of the hypothesis `runs` of `two_slot_ivc_sound_within` at `draws = 69`. The hypothesis `grinds` of the same theorem holds as well (`Interfaces.row_grinds`). Since 2026-12-30 neither is a hypothesis of `two_slot_ivc_sound`.

**Values and interfaces of `OpeningInstance.Row` on a planned row** (Lean, `OpeningInstance.Interfaces`, `Interfaces.row`).

| Fields | Now |
|---|---|
| `steps`, `sites`, `bits`, `covered`, `first`, `main`, `slotsFit` | values and proofs, generated from the vectors |
| `kinds`, `kindsFit`, `shape`, `tables` | values, from the aligned map |
| `nonResidue` | the value 2: the opening field is `F_q[u]/(u^2 − 2)` (Read: Akita's type TwoNr) |
| `header`, `headerSize` | `PGL`, then a kind and a version that are parameters. Assumed: no source fixes them for the direct close |
| `Key`, `key`, `Table₁`, `Table₂`, `table₁`, `table₂`, `commit₁`, `commit₂` | interfaces |
| `bad`, `check` | interfaces. Stage 1 without the norm check is a Lean function, tested on real bytes and not wired into `check` (section 12). No bad set is a value |
| `State`, `channel`, `start` | values at `OpeningInstance.KeccakInterfaces`: the Keccak transcript of section 12, with the public strings between the items as the interface `between` |
| `descriptor` | interface |
| `tag`, `codec`, `elements` | interfaces. The direct close's outer part has no Rust |

## 11. The differential test of the decoder on real bytes

Measured, 2026-12-29. The harness, the logs and a report are outside this repository (`differential/REPORT.md` of the measurement folder). The direct close's outer part has no Rust, so this is a test of the opening proof stream only, not of the final proof's outer bytes.

**What ran.** The opening proofs of seed 1 on the three maps, 74,720, 74,728 and 74,536 B, and 53,867 altered strings.

- Lean: `formal/scripts/opening_stream_check.lean` under the interpreter. It decodes with `OpeningStream.stream` at the row's items and requires the end of the string. The items are the lists `OneBlock.items`, `TwoTables.items` and `OneAccumulator.items`, which Lean proves equal to `slots steps` (`Checked.items`); a program cannot evaluate a step that holds a challenge's type.
- Rust: the test `opening_differential` of the branch `nico/opening-differential` at `092ff5f4`. Akita returns one error kind for a string that does not decode and for a failed check (Read: `AkitaError::InvalidProof`). So the test has a pass that only decodes, built from Akita's own atoms on spongefish's reader, with a copy of Jolt's private reader for the nonce of a proof of work. The verifier itself gives accept or reject, and its log gives the number of items it reached.
- Altered strings, for each map: all 8 single-bit flips of 2,000 positions, which hold every byte of a nonce and of the payload's length; 285 truncations, 7 extensions, 100 insertions and 100 deletions; and edits aimed at each rule: a nonce at its bound, above it, padded, continued, too wide; the payload's length and the payload changed; a field element at `q − 1`, `q`, `q + 1` and `2^64 − 1`.

**The unaltered proofs.** On each map Lean decodes the proof, its re-encoding is the same bytes, and the boundaries of all items (1,121, 1,121 and 1,090) are those of the Rust reader.

**The altered strings.**

| Map | Strings | Lean refuses, Rust does not decode | Lean decodes, Rust decodes and rejects | Lean decodes, Rust accepts | Lean refuses, Rust decodes | Lean decodes, Rust's decoding refuses |
|---|---|---|---|---|---|---|
| one block of `2^26` | 17,955 | 2,000 | 15,907 | 48 | 0 | 0 |
| two tables of `2^25` | 17,956 | 1,976 | 15,934 | 46 | 0 | 0 |
| one accumulator | 17,956 | 1,981 | 15,923 | 52 | 0 | 0 |

- Every string that Lean refuses, Rust refuses (5,957 of 5,957), and the first refused item is the same in both.
- Every string that Rust accepts, Lean decodes (146 of 146). Each of the 146 is the proof itself: the edit wrote the value that was there. No altered string was accepted.
- **Decoder disagreements: 0.** The 47,764 strings that Lean decodes and Rust rejects are rejected at a check, not at decoding.

**How far the decoding pass stands for Akita's readers.** Akita logs an item's record before it reads the item (Read: `proof_stream.rs:732-740`). On all 5,957 refused strings the verifier's log stops at the refused item (5,764) or before it at a failed check (193), and never after. On 10,274 of the decodable and rejected strings the verifier's log holds every item, so Akita's own readers read the whole string. For the other 37,490 a check failed before the end, and only the pass says that the rest decodes.

**Limits.** One proof a map and a sample of mutants. The order of the items is that of the verifier's log on these proofs, so the test is of each item's codec and of the end of the string, not of the order. Nothing is tested of the checks.

**No fix of the stream model was needed.** The real bytes showed one error elsewhere in the model, the number of polynomials in the header of a commitment of the final proof (section 10). The regression vectors are `pinned_headers` and the measured nonces of `tests/V1R/TwoSlotROpeningPinned.lean`.

## 12. The transcript, Stage 1 and the checks on real bytes

2026-12-30. Labels: **proved** is a Lean theorem, **measured** is a run on this machine, **read** is read from source, **inferred** is concluded from a measurement.

**The interface changed.** A challenge step is now its squeezed bytes: `Step.draw (bytes : ℕ)`, with `Tape bytes := Fin bytes → Fin 256`. Before, a step held an arbitrary type and a count, and no channel could be written for it. `Channel.squeeze` returns a tape. The map from the bytes to the verifier's challenge belongs to the check (open item (l)).

**The transcript is a Lean value** (`Proofs/Compression/Opening/Keccak.lean`). `OpeningKeccak.channel` is `OpeningVerifier.Channel` at the transcript that the pinned verifier runs. Read: spongefish 0.8.0 `duplex_sponge.rs` (`DuplexSponge<KeccakF1600, 200, 136>` in overwrite mode), Akita `akita-transcript/src/proof_stream.rs` and `proof_stream/channel.rs`, Jolt `jolt-transcript/src/verifier.rs:100-121` and `pow.rs`. An item is absorbed as whole 8-byte words, a proof of work absorbs the nonce's word and squeezes 8 bytes, and the challenge after it continues the same run of squeezes. The public strings that the verifier absorbs between the items are the parameter `between`, a function of the transcript so far. `OpeningKeccak.boundChannel` carries `between` in the state, so one channel serves every statement (proved: `replay_bound`, `verify_bound`).

**The channel test** (measured; `formal/scripts/opening_channel_check.lean`). A copy of Akita `d50f700` and Jolt `25d87ba` with one log line at each absorb and squeeze of the verifier's transcript, and no other change, verified the three openings of seed 1. The copy's record of the row is byte-identical to the unpatched verifier's. Lean replayed each opening on `OpeningKeccak.channel` at the pinned steps, with the descriptor and the public strings taken from the log.

| Map | Challenges the same | Words of proofs of work the same | Public strings taken from the log |
|---|---|---|---|
| one table of `2^26` | 561 of 561 | 559 of 559 | 48 |
| two tables of `2^25` | 561 of 561 | 559 of 559 | 48 |
| one accumulator | 545 of 545 | 543 of 543 | 47 |

The first public string is the instance binding. Lean's `AkitaRootSponge.preamble` at the session string and the 328-byte descriptor of the log ends with the logged bytes on the three maps.

**Stage 1 is a Lean function** (`Proofs/Compression/Opening/StageOne.lean`, `OpeningStageOne.accepts`, `productStages`, `leafAccepts`). Read: `akita-verifier/src/stages/stage1.rs`, `akita-params/src/layout/digit_range.rs`, `akita-sumcheck/src/single.rs:7-15`, `akita-types/src/proof/stage1.rs:26-49`, `jolt-poly/src/omitted_constant.rs`, and the challenge codec `jolt-transcript/src/challenge.rs:188-215` (`OpeningStageOne.pool`). It covers the product stages of every level and the leaf stage of a level that is not secured by the Euclidean norm. The levels secured by the Euclidean norm (5 and 6 on the three maps, and 4 on the accumulator's) end Stage 1 with `stages/physical_l2_norm.rs`, which is not modelled.

**The Stage 1 test** (measured; `formal/scripts/opening_stage_one_check.lean`). The script names the entries of Lean's transcript by the verifier's own records of the row (`rows/<map>.txt`).

| Map | Levels | Leaf check accepts | Product stages accept, norm level | Claims before a stage equal to the absorbed public string |
|---|---|---|---|---|
| one table of `2^26` | 7 | 5 of 5 | 2 of 2 | 12 of 12 |
| two tables of `2^25` | 7 | 5 of 5 | 2 of 2 | 12 of 12 |
| one accumulator | 7 | 4 of 4 | 3 of 3 | 9 of 9 |

- The number of ring coordinates of the equality point is not derived in Lean. Read: it is the base-2 logarithm of the relation's coefficient block (`akita-params/src/layout/relation_address.rs:171`). The script tries every number from 0 to the number of rounds, and exactly one accepts at each of the 21 levels: 6, or 7 at levels 1 and 4 of the two maps without an accumulator (inferred from that run).
- 33 of the 143 public strings are derived in Lean and equal the log: the claim before each Stage 1 stage. The other 110 are taken from the log.

**The mutant test of the transcript and the proofs of work** (measured; `formal/scripts/opening_mutant_check.lean`). Lean replayed the 53,867 altered strings of section 11 on its transcript, each from the saved state before the first changed item, reading the items one by one, with the public strings of the unaltered run. The Rust side is the verdicts of section 11: the number of items that Akita's verifier logged before it stopped.

| Outcome | one table | two tables | accumulator | all |
|---|---|---|---|---|
| Both stop at the same failed proof of work | 12,343 | 12,376 | 12,245 | 36,964 |
| Both stop at the same refused item | 1,901 | 1,877 | 1,861 | 5,639 |
| Both stop at the last item, whose length is altered | 44 | 43 | 42 | 129 |
| Rust accepts and Lean passes (the unaltered proof) | 48 | 46 | 52 | 146 |
| Rust stops at a check, before the proof of work where Lean stops; no public string in between | 205 | 203 | 235 | 643 |
| Rust stops before Lean; a public string lies in between | 11 | 16 | 12 | 39 |
| Lean's proof of work fails before Rust stops; a public string lies in between | 8 | 9 | 14 | 31 |
| Lean passes every proof of work, Rust stops earlier at a check | 0 | 2 | 0 | 2 |
| Lean passes every proof of work, Rust rejects after the last item | 1,022 | 1,003 | 942 | 2,967 |
| Lean passes every proof of work and refuses the payload's coding (`AkitaTerminalCheck.payload`), Rust rejects after the last item | 97 | 121 | 108 | 326 |
| Change in the terminal payload, not run in Lean | 2,276 | 2,260 | 2,445 | 6,981 |

- **No altered string that Rust rejects passes a proof of work that Rust fails, and none is accepted by Rust.** On 42,878 strings the two stop at the same place.
- **The 31 strings where Lean stops first are the limit of the test, not of the channel** (inferred). On each, the changed nonce passes its proof of work on both sides, and a public string that the verifier computes from the changed transcript lies before Lean's stop. Lean absorbed the string of the unaltered run there. The 39 of the row above have the same cause or a failed check; the run does not tell them apart.
- **The 643 and the 2 are checks that the replay does not run.** Rust stops right after an item, at a check, and Lean goes on to the next proof of work. 326 of them are changes in the last items of Stage 1, treated below.
- **The 2,967 and the 6,981 need the terminal check.** The run on changes of the payload was stopped for its cost, after the 3,293 strings of the two rows above, most of them changes of the payload (the interpreter takes about 1.5 s a string under load); the 6,981 left were skipped by the script's `stream` mode. The honest payload decodes with `AkitaTerminalCheck.payload` on the three maps, so the coding of the key30 terminal is that of these rows (measured).

**The mutant test of Stage 1** (measured; `opening_stage_one_check.lean` with the mutants). For each altered string whose change lies in an item of children's claims or in a range image, Lean reran the level's Stage 1 on the changed item with the other entries of the unaltered run. That is exact: these items come before the next proof of work, so nothing else of the transcript has changed when the verifier checks them.

| Outcome | all three maps |
|---|---|
| Lean's Stage 1 rejects, and Rust stops at that item | 326 |
| The item's codec refuses, in Lean and in Rust | 23 |
| Lean's product stages accept, Rust stops at that item | 12 |

The 12 are changes of the range image of a level secured by the Euclidean norm (level 5 of the first map, level 6 of the accumulator's). That item belongs to the norm check, which is not modelled, and Lean's product stages do not read it. No altered string disagrees on a modelled check.

**Model errors found by the real bytes: none in the channel and none in Stage 1.** The first runs matched. One error of the test harness was found and fixed: the verifier's records hold an item of no atoms on the norm levels, which is no item of the stream.

**The bad challenges of a Stage 1 round** (proved; `Proofs/Compression/Opening/StageOneBound.lean`). The claim after a round is a polynomial in the round's challenge. Two different round messages of the same degree `d` give the same next claim at no more than `d` challenges (`OpeningStageOne.advance_agree_card_le`, from `agree_card_le` over any field). The degrees on the pinned rows are 2 and 4. This is a count of elements of the opening field. It is not yet a value of `OpeningVerifier.Bad`, which is a set of tapes: that needs the count of the tapes that `pool` maps to one element. `AkitaPoolCount.multiplicity` proves such a count for the pool of three elements of the key30 rows, and none is proved for the pools of one element (32 bytes) and of a point (up to 27 elements) of these rows.

**No bad set of another challenge and no lattice assumption is stated here.** The ring-switch, Stage 2, Stage 3, the extension-opening reduction, the norm check and the terminal check are not modelled for these rows, so their bad sets are not defined. The assumptions of the commitment are those of section 9, unchanged.

**What `OpeningInstance.Row` holds now** (`OpeningInstance.KeccakInterfaces`, `KeccakInterfaces.interfaces`, proved: `KeccakInterfaces.row_channel`).

| Fields | Now |
|---|---|
| `State`, `channel`, `start` | values: `OpeningKeccak.Bound`, `boundChannel`, `boundStart` at the statement's `between` |
| `between` (new, in `KeccakInterfaces`) | interface: the public strings after each prefix of the transcript, as a function of the statement. Lean derives 33 of 143 of them on the measured runs, in a script and not in this field |
| `descriptor` | interface. The 328 bytes of each row are in the log and are not a generated Lean value |
| `check` | interface. `OpeningStageOne.accepts` is one conjunct of it and is not wired in: the pinned steps carry no names of their entries, and the script takes the names from the verifier's records |
| `bad` | interface |
| the others | as in section 10 |

**`Row.Accepting` is not proved, and this work does not give it.** The honest proof of seed 1 passes every proof of work on Lean's transcript and passes Lean's Stage 1 on the three maps (measured, by the interpreter). That is a run and not a theorem: it is at the log's public strings, and `Row.Accepting` is a statement about a prover for every seed. A proof by evaluation would also need `check` and `between` as values.

**Where the model stops.** In the verifier's order: the transcript, the proofs of work, the challenge codec and Stage 1 without the norm check are modelled and tested. Not modelled for these rows: the statement's public strings (commitment digests, points, openings), the extension-opening reduction, the fold-challenge decoding, the ring-switch, the norm check, Stage 2, Stage 3, the terminal check beyond the decoding of its payload, and the commit maps. The key30 model under `Implementation/Compression/Akita/` has each of these for its own rows and its own reader; it was not adapted.

**The logging copy is not in a repository.** It is two library checkouts with log lines, under `nightstream-design-scratch/top-theorem/differential/transcript-log/`, used through a `[patch]` file. No Rust of this repository changed.

## 13. Two recommendations of the prototypes, 2026-12-30

**Neither is decided.** Both come from a prototype report outside this repository. Both prototypes are throwaway and changed no tracked branch. The numbers are the report's, with its labels. Whether and when Rust changes is the owner's decision (DR-052, section 15).

### A. The outer transcript absorbs the opening's descriptor and both commitments

Recommended: the outer Poseidon2 transcript absorbs the opening's 328-byte instance descriptor before its first challenge, and each commitment's 32 coefficients before the challenges that follow that commitment.

| Option | Extra proof bytes | Words absorbed | Extra permutation calls | Extra verifier time, median |
|---|---|---|---|---|
| Descriptor, as a 32-byte digest | 0 | 6 | 0 to 1 | 1.1 µs |
| Descriptor, as its 328 bytes | 0 | 48 | 4 | 4.3 µs |
| Two commitments, as 471 bytes each | 0 | 138 | 10 to 12 | 12.6 µs |
| Two commitments, as 32 coefficients each | 0 | 64 | 4 to 6 | 5.9 µs |
| Descriptor digest and 2 × 471 bytes | 0 | 144 | 10 to 13 | 12.8 µs |
| **Descriptor bytes and 2 × 32 coefficients, recommended** | **0** | **112** | **8 to 10** | **10.0 µs** |

- **The calls and times are measured** on the Rust duplex at rate 12. One call of the permutation takes 0.93 µs. The range of calls is over the 12 positions at which an existing absorb phase can end. The opening verifier alone takes 7.1 to 7.7 ms on an idle host, so the recommended option adds about 0.14% (Measured).
- **Extra proof bytes are 0 for every option** (Computed). The commitments are in the final proof once, and the descriptor is a constant of the row that the verifier holds.
- **Absorbing the commitments is a soundness condition** (Inferred). The point at which the tables are opened is an outer challenge. A transcript that draws it before it has read the commitments lets a prover choose the tables after the point. The v1 Rust transcript already absorbs both commitments (Read: `protogalattice/src/compress/transcript.rs:157-161`). In Lean the outer transcript reads `Row.elements`, which is any function of the decoded proof.
- **Absorbing the descriptor binds the outer challenges to the opening's key and row** (Read and Measured). The descriptor holds the digest of the setup seed and the row digest.
- **What it leaves.** The key stays one constant for every 32-byte seed. The link from the outer transcript to the opening's transcript stays 4 words. With both absorbs, every public input of the opening's transcript is a function of what the outer transcript absorbed, so the link is one collision term of a sponge with 4 capacity words, about `N² / 2^257` for `N` calls of an ideal permutation (Inferred; not proved in Lean).
- **What the measurement does not show.** No two-slot outer transcript exists in Rust. The baseline's own calls are not measured, and the position of each absorb is unknown. That is why the calls are a range.

### B. The 80,000 B check stays a refusal, and the prover's terminal search gets the same check

Recommended: keep `Row.verify` with its refusal above 80,000 B, and give the honest prover's terminal fold-response search one more test, the bytes of the whole final proof against the limit.

| Statement | Verdict | Numbers |
|---|---|---|
| A deterministic bound under 80,000 B holds for an honest prover | False | The honest prover refuses a response only above the caps that the verifier enforces. Its longest proof is the format bound: 82,724, 82,740 and 82,211 B (Read and Computed). The norm cap implies at most 24,578 B of coded response. 80,000 B leaves 21,852, 21,836 and 22,365 B at the worst nonces |
| It holds if the prover retries on a proof that is too long | True, recommended | The retry is one more step of the terminal search, which the prover already runs and the verifier already admits. First attempt over the limit: 0 of 318 on each map (Measured). Fitted: `2^-64`, `2^-56` and `2^-491` (Inferred). One refused attempt costs 3.0 ms (Measured, on a loaded host) |
| Only a probabilistic bound holds | True of the prover as it stands | The same probabilities, as a failure of completeness with no recovery: the prover is deterministic (Measured) |

- **The search that knows the limit is not built.** It needs a patched copy of the prover's fork. The prototype stood in for it with a smaller budget in the row (Measured, 40 openings a budget, each accepted by Akita's verifier on the same row):

| Map and budget | Refused terminal attempts: total, mean, largest | Accepted share of attempts | Share of the 318 free responses within the budget |
|---|---|---|---|
| One table of `2^26`, 22,150 B | 43, 1.1, 8 | 0.482 | 0.447 |
| One table of `2^26`, 22,110 B | 710, 17.8, 58 | 0.053 | 0.063 |
| One table of `2^26`, 22,080 B | 15,897, 397, 1,791 | 0.003 | 0.003 |
| One accumulator, 22,365 B | 0 | 1.000 | 1.000 |

- **A terminal attempt is nearly a fresh draw** (fitted): a new nonce redraws 28 B of the 29 B of spread.
- **What Lean would prove.** One lemma about the honest prover: the acceptance test of the search implies `OpeningFinalProof.Within`, so `withinLimit_of_within` applies to every output. Such a lemma is proved in a Lean file outside the tree, for a search over a parameter that stands for the prover's tests. Soundness is untouched. Completeness is then conditional on the search finding a response in `2^12` attempts, and the probability that it does stays measured.
- **Two other routes, not recommended by the report.** A row with one accumulator and a terminal budget of 22,365 B needs no refusal, and changes that row's digest (section 4). Another coding of the response would bound it at 21,780 B (Computed in the review): its pieces are proved outside the tree and not assembled, it needs a fork of the verifier, and its margin on the row is 56 B.
- **Limits.** One host, one build, one captured witness tiled over the step slots, with 20.5% real cells. The three rows are registered by no Rust. The bytes outside the opening are Lean's count.

## What Lean proves

| Declaration | Statement |
|---|---|
| `OpeningStream.stream_exact` | The stream's decoder accepts exactly the encodings. |
| `OpeningStream.stream_length_le`, `OpeningStream.maxBytes_split`, `OpeningStream.fixedBytes_le_length` | The format bound of a stream and its three parts. |
| `OpeningFinalProof.decode_iff`, `OpeningFinalProof.decode_encode`, `OpeningFinalProof.encode_injective` | The final proof's decoder is canonical. |
| `OpeningFinalProof.length_encode`, `OpeningFinalProof.length_encode_le`, `OpeningFinalProof.length_encode_ge` | The length of a final proof, its format bound and its fixed part. |
| `OpeningFinalProof.within_limit`, `OpeningFinalProof.within_of_limit` | `Within` is exactly what a limit needs. |
| `OpeningVerifier.verify_iff`, `OpeningVerifier.replay_values` | The verifier on bytes accepts exactly the encodings whose replay passes the check. |
| `OpeningVerifier.grind_passes`, `OpeningVerifier.grind_error`, `OpeningVerifier.groundCost_le` | The numbers of grinding. |
| `OpeningVerifier.sessionBytes_injective` | The session determines the 4 words. |
| `fiat_shamir_fixed_iff_bytes` | `fiat_shamir_fixed` is the step for bytes at one verifier. |
| `byteForged_le` | The step for bytes turns a bound on the committed game into a bound on the machine. |
| `byte_composition` | **The composition for a verifier that reads bytes**: the step for bytes, the opening assumption, the lift and the bound on the table game give `finalBound` for `ByteForged`. |
| `Row.byte_final_composition` | The same for `Row.verify` of a row, with the event `Row.Break`. |
| `twoTranscriptAccepts_length` | Every string that the verifier with two transcripts accepts is within the format bound. |
| `Row.verify_length`, `Row.verify_eq_true_iff`, `Row.break_iff` | Every string that the final verifier accepts is within the limit and is the encoding of a final proof. Its break is `ByteForged` at its relation. |
| `Game.callsFrom_unerase`, `Game.calls_cast`, `OpeningInstance.sessionShape_eq`, `OpeningInstance.calls_sessionCodec`, `DirectCloseCoin.Argued.fine_real_erase` | One codec of the outer game serves every string of opening bytes, with the same number of calls. |
| `Row.calls_outer`, `Row.restorations_le`, `Row.runsLe` | The outer verifier's calls, and the runs of draws of the committed game with the steps' challenges added. |
| `Row.ground_le`, `Row.ground_nonneg`, `OpeningVerifier.game_drawsLe` | The grinding term of a row, and the draws of the game of a list of steps. |
| `DirectCloseCoin.Argued.fine_winning`, `TGame.protocol_real_winning` | The committed game can be won where the opening argument can be won at every view. |
| `OpeningInstance.encode_not_words` | The byte format is no string of field elements. |
| `OpeningPinned.oneBlock_checked`, `OpeningPinned.twoTables_checked`, `OpeningPinned.oneAccumulator_checked` | On each planned row: the three size sums are Akita's, the plan's bits are those of the steps, every site is covered at 128 bits, the steps start with an item and no three challenges are in a row. |
| `OpeningPinned.pinned_sizes`, `OpeningPinned.PinnedRow.maxBytes_eq`, `OpeningPinned.pinned_length_le` | The largest opening is 77,704, 77,704 and 77,479 B, and no final proof of a planned row is longer than 82,724, 82,740 and 82,211 B. |
| `OpeningPinned.pinned_grinds`, `OpeningPinned.pinned_draws`, `OpeningPinned.pinned_headers` | The counts of proofs of work and of challenges, and the profiles' headers against measured commitments. |
| `OpeningFinalProof.GroupProfile.header_size`, `OpeningFinalProof.GroupProfile.header_one`, `OpeningFinalProof.GroupProfile.read_iff`, `OpeningFinalProof.GroupProfile.encoded_size` | The commitment of a group of polynomials is 471 bytes with a canonical reader, and a group of one has the header of `CompressedProfile.Profile`. |
| `OpeningPinned.game_runsLe`, `OpeningPinned.game_runsLe_message`, `TGame.protocol_real_runsLe`, `Argued.final_runsLe_items`, `Row.runsLe_items` | The committed game of a row whose opening starts with an item has the runs of the outer game. |
| `OpeningInstance.Interfaces.row_grinds`, `OpeningInstance.Interfaces.row_runs` | The hypotheses `grinds` and `runs` of `two_slot_ivc_sound_within` at a planned row. |
| `OpeningKeccak.squeeze_fst`, `OpeningKeccak.work_fst`, `OpeningKeccak.absorb_events`, `OpeningKeccak.replay_bound`, `OpeningKeccak.verify_bound`, `OpeningInstance.KeccakInterfaces.row_channel` | The Keccak channel returns what the sponge squeezes and records the transcript in order; the channel that carries the statement's public strings has the verifier of the statement's channel; a planned row at `KeccakInterfaces` runs it. |
| `OpeningStageOne.agree_card_le`, `OpeningStageOne.eval_abovePolynomial`, `OpeningStageOne.advance_agree_card_le` | Two different Stage 1 round messages of degree `d` give the same next claim at no more than `d` challenges. |

Every theorem has a line of `#audit_axioms` in `tests/V1R/TwoSlotROpeningStream.lean`, `TwoSlotROpeningFinalProof.lean`, `TwoSlotROpeningVerifier.lean`, `TwoSlotROpeningInstance.lean`, `TwoSlotROpeningPinned.lean`, `TwoSlotROpeningChannel.lean` or `TwoSlotIvcSoundToy.lean`.

## Open items

**(a) Narrowed. The rows of the direct close are pinned to the planner's files, not to Rust.** The steps, the grinding plan, the profiles and the size sums of the three planned rows are Lean values (section 10). Left: no Rust source selects a row for a final table of `2^29` with a group committed before, so nothing ties the rows to a deployed verifier, and the order of the items is that of one accepted opening's records.

**(b) Narrowed. The opening verifier's algebra for that row is modelled through Stage 1 only.** The challenge codec and Stage 1 without the norm check are Lean functions that accept the three real openings (section 12). Left: every later check, listed in section 12, and the wiring of Stage 1 into `check`, which needs names for the entries of the pinned steps. The existing Lean model covers six key30 rows of kind 15.

**(c) `fiat_shamir_two_transcripts` is a hypothesis at fixed functions, and since 2026-12-30 it is no hypothesis of the top theorem.** The outer step is proved over a uniform permutation, with `73 · N` restorations of its simulator (`two_transcripts_uniform_le_sim`, `IdealRow.viewChance_le_hybrid`). The top theorem assumes the inner step, `IdealRow.InnerStep`, which needs a cryptographer's review. Item 1 of section 6, the 4 session words as the only link, is inside that step as a term near `(73 N)² / 2^256` (Inferred). The number of restorations that the inner step is assumed at is not derived.

**(d) Closed.** The composition for the verifier that reads bytes is proved at a fixed permutation (`byte_composition`, `Row.byte_final_composition`). `two_slot_ivc_sound` is about the same verifier with two uniform oracles and is proved by `IdealRow.ideal_composition`.

**(i) The opening verifier's hash calls are not counted.** `OpeningVerifier.Channel` has no count, so `Row.calls` is the outer transcript's calls only.

**(j) Narrowed. No row with a real opening argument is known to meet the top theorem's hypotheses.** A planned row meets `grinds` and `runs`, the hypotheses of `two_slot_ivc_sound_within` (`Interfaces.row_grinds`, `Interfaces.row_runs`). The top theorem asks `IdealRow.Accepting`, which may be false at a planned row (DR-052, ledger row 17), and its hypothesis `opening` cannot hold at a real row as the first table is typed (DR-052, ledger row 2). `Row.Accepting` and the four assumed statements are not shown at it: they need the interfaces of section 10, of which the state, the channel and the first state are now values (section 12). The only closed value of `OpeningInstance.Row` in Lean is still the toy with no step, a broken verifier.

**(k) Narrowed. The public strings that the opening verifier absorbs between the items are the interface `between`** of `OpeningInstance.KeccakInterfaces`. With the strings of the verifier's log, Lean's transcript gives every challenge of the three real openings. Lean derives 33 of the 143 strings (section 12). 41 of the 48 strings of a map are computed from earlier items and challenges, and are no functions of the public input (section 10).

**(l) Narrowed. A challenge is modelled as its squeezed bytes.** The map from the bytes to field challenges is `OpeningStageOne.pool`. Left: the map to a fold challenge, and the count of the tapes of one challenge, which a bad set of tapes needs.

**(e) 80,000 B for honest proofs is a measured fact on the three planned rows.** `OpeningFinalProof.Within` is the statement. A proof needs the distribution of the terminal response's coding and of the nonces. On the map with one accumulator a row with a terminal budget of 22,365 B makes it a property of the format (section 4). Section 13 has the recommendation for the other two.

**(f) The commit map was not read.** The prover's fork is outside what this record read. `commit₁` and `commit₂` take it as a parameter.

**(g) Narrowed. The planner's accounting of the fold-response search was not read.** The paper was: every nonce probe counts as a query, and no loss factor accounts for the `2^12` attempts (section 7, item 3).

**(h) The order of the final proof's items and the byte of hosted kinds are assumed.**

## Changelog

- 2026-12-30: **corrections after the top theorem's restatement and from a review, two prototypes and an estimator run.** The summary, sections 6, 7, 8 and 10, the table of what Lean proves and open items (c), (d) and (j) no longer call `fiat_shamir_two_transcripts` or `fs` a hypothesis of the top theorem: that theorem assumes `IdealRow.InnerStep`, and `grinds` and `runs` are hypotheses of `two_slot_ivc_sound_within`. Section 4: the length is a property of the format on the map with one accumulator at a terminal budget of 22,365 B. Section 6: the session link as a term, and the list of the public input that the opening's transcript absorbs. Section 7: the fold-response search also refuses on the coded length and on the `i16` range; no loss factor accounts for the `2^12` attempts; the paper's proof gives no proof-of-work credit at fold sites. Section 8: the constant setup seed is our caller's choice. Section 9: the community estimator's output on 28 instances, weakest 121.18 classical and 109.98 quantum bits under a conservative conversion, with its caveats. Section 10: 41 of the 48 public strings are no functions of the public input, which corrects a sentence of this record; the count of 1,121 items against 1,122 records. New section 13: two recommendations of the prototypes, not decided. Open items (e), (g) and (k) updated.
- 2026-12-30: **the opening transcript is Keccak in Lean, and Stage 1 is a Lean function, both run on real bytes** (section 12). `Step.draw` now holds a number of squeezed bytes. New modules `Proofs/Compression/Opening/Keccak.lean`, `StageOne.lean` and `StageOneBound.lean`; `OpeningInstance.KeccakInterfaces` in `Pinned/Rows.lean`; scripts `formal/scripts/opening_channel_check.lean`, `opening_mutant_check.lean` and `opening_stage_one_check.lean`; audits in `tests/V1R/TwoSlotROpeningChannel.lean`. Open items (b), (k) and (l) are narrowed. The checks after Stage 1, the norm check, the bad sets as sets of tapes and the commit maps are open.
- 2026-12-29: **the three planned rows as Lean values, and the decoder run on real bytes.** New modules under `Proofs/Compression/Opening/Pinned/`: `Steps`, `Runs`, `Rows` and the generated `Pinned.OneBlock`, `Pinned.TwoTables`, `Pinned.OneAccumulator`; new vectors `vectors/opening_rows/` with the emitter `vectors/opening_rows_emit.py` and the generator `formal/scripts/opening_rows.py`. The three size sums that `format_bound` took as hypotheses are proved (`pinned_sizes`), and with them the format bounds 82,724, 82,740 and 82,211 B (`pinned_length_le`). The grinding plan's bits and coverage are proved for each row. `Row.runsLe_items` gives the hypothesis `runs` of the top theorem at a planned row. The two profiles of `OpeningFinalProof.Format` and of `OpeningInstance.Row` are of the new type `OpeningFinalProof.GroupProfile`, which holds the number of polynomials of a commitment's group: a fix that the measured commitment of the map with two tables showed. `CompressedProfile.Profile` is unchanged. `OpeningStream.Slot` derives decidable equality. Measured: Lean's decoder and Akita's readers agree on the three openings of seed 1 and on 53,867 altered strings, with no disagreement. Changed in this record: the status line, the summary, sections 4, 8 and 9, new sections 10 and 11, the table of what Lean proves, open items (a) and (j), new open items (k) and (l).
- 2026-12-29: **the final verifier on bytes, and the composition proved.** New module `Proofs/Compression/Opening/ByteVerifier.lean`: `OpeningInstance.Row`, `Row.verify`, `Row.Break`, `Row.Accepting`, `Row.byte_final_composition`. `byte_composition` is proved; the earlier definition of that name, a conclusion with no hypothesis, is renamed `ByteSound`. `twoTranscriptAccepts` loses its free function `outer` and takes a family of committed protocols indexed by the opening bytes. `fiat_shamir_two_transcripts` gains the limit. `two_slot_ivc_sound` of DR-052 is stated for `Row.verify`. Changed in this record: the status line, the summary, sections 6, 7 and 8, the table of what Lean proves, open items (c) and (d), new open items (i) and (j).
- 2026-12-29: first version.

## References

- DR-047, open items (d) and (e): the opening verifier and the Module-SIS inventory.
- DR-050: `fiat_shamir_fixed` and the final composition.
- DR-051, sections 21 and 22: the bytes outside the opening argument and the measured ranges.
- ePrint 2026/1983: the opening argument.
