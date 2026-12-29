# DR-053: The opening argument's verifier and the final proof's bytes as Lean objects

Status: **Proposed**, 2026-12-29, pending the owner's acceptance and cryptographic review. Nothing here changes Rust. Lean gains the byte format of an opening proof and of the final proof of the two-slot direct close, the opening verifier as a list of steps with its game and its replay from bytes, the numbers of grinding, the Fiat-Shamir step of a verifier with two transcripts as a proposition, and, since the second entry of the changelog, the final verifier that reads bytes with the composition for it proved. **The opening verifier's algebra for the row of the direct close is not modelled, and no soundness of the opening argument is proved.**

The record marks where each claim comes from. "Read" means the cited source line says it. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that another record or the measurement report gives. "Assumed" means the record chose it because no source fixes it. "Inferred" means the record derives it and nothing checks it.

## Summary

The final verifier in Lean (`Argued.directCloseFinalVerify`) takes its commitments, its opening argument, its key, its tags and its proof decoder as parameters. DR-047 lists this as open item (d). This record reads the pinned opening verifier's Rust source and turns what it shows into Lean objects.

- **The byte format is modelled.** An opening proof is a list of items of four kinds, and its decoder is canonical (Lean, `OpeningStream.stream`, `OpeningStream.stream_exact`). The final proof is a type with a decoder from bytes and an encoder (Lean, `OpeningFinalProof.decode_iff`, `OpeningFinalProof.encode_injective`).
- **The format bound is a theorem, and it is above 80,000 B.** A final proof is `alignedWireBytes + 959 +` the opening proof (Lean, `OpeningFinalProof.length_encode`). With the largest opening proof of the measured rows it is 82,724 B and 82,211 B (Lean, `format_bound`, with the rows' three sums as hypotheses). What gives 80,000 B is a fact about the prover's payload and nonces, stated as `OpeningFinalProof.Within`.
- **The verifier is modelled as an interface.** Its steps, its game and its replay from bytes are Lean objects for any list of steps (Lean, `OpeningVerifier.game`, `OpeningVerifier.verify_iff`). The list of steps of the row of the direct close, the checks inside the stages and the terminal check are parameters.
- **Two mismatches are stated, and the top theorem now carries both as hypotheses.** The pinned verifier draws the opening's challenges on its own Keccak transcript. Lean's final verifier on bytes (`OpeningInstance.Row.verify`) runs the opening verifier on a second transcript, and its Fiat-Shamir step is the hypothesis `fiat_shamir_two_transcripts`. Grinding puts a term linear in the adversary's hash calls into that hypothesis's error (`OpeningVerifier.groundCost_le`, `Row.ground`). Neither is proved.
- **The composition for the verifier that reads bytes is proved** (Lean, `byte_composition`, `Row.byte_final_composition`), and `two_slot_ivc_sound` of DR-052 is stated for that verifier.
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

Lean: `onMap_limit` for the last column, `format_bound` for the first and third rows with the row's sums as hypotheses. The second row is computed. These are one byte above `alignedMap_format_bound`, which leaves out the byte of hosted kinds.

**The verifier enforces the format bound and nothing tighter** (Read: each payload against its cap at `proof_stream.rs:619-633`, each nonce against its bits; no check of a total length exists in the verifier path). Honest proofs were measured below 80,000 B: the opening proof was at most 74,783 B on the first map against the 74,980 B that the limit leaves (Measured: `AlignedMap.measured`, less 958).

**The fact that would give 80,000 B.** On the first map the payload and the nonces may take 25,716 B, and the limit leaves 22,992 B for them (Lean, `honest_fact`). So the needed fact is: *the terminal response's Rice coding and the nonces of an honest proof take at most 22,992 B together*. It is a statement about the distribution of the prover's response and of its grinding search. Lean states it as `OpeningFinalProof.Within`, and `OpeningFinalProof.within_limit` turns it into the bound. Nothing proves it. It is a probability statement about the honest prover and no property of the format.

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
- `fiat_shamir_two_transcripts` is `fiat_shamir_bytes` at that relation. **It is a hypothesis. Nothing proves it.** `Committed.final_uniform_le_sim` does not give it over uniform functions either, because that theorem compiles one game on one sponge.

It asserts three things beyond `fiat_shamir_fixed`.

1. The opening's challenges come from a second fixed function. That function reads the outer transcript only through 4 words of `ℤ_q`, about 256 bits. Two outer transcripts with the same 4 words give the opening verifier the same first state, unless the absorbed public input differs. Inferred: the outer function must therefore be collision resistant at those 4 words, in addition to its role as a source of challenges.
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
- **The fold-response nonce** (Read: `akita-params/src/transcript_grinding.rs:19-21` and `59-69`; `replay.rs:589-595`). It is the counter of the honest prover's rejection search for a response within the norm bound, at most `2^12` tries. The verifier checks that it fits 12 bits and absorbs it. No hash is checked against it. Inferred: it gives a cheating prover up to `2^12` transcripts for one fold response. Lean: `OpeningVerifier.responseSlot`.

**Where the soundness accounting carries them.** Read: Jolt `grind_bits.rs:1-20` argues in the random oracle model that each hash call yields a bad challenge with probability at most `2^-128`. So the error of the ground challenges is at most `calls · sites / 2^128` (Lean, `OpeningVerifier.groundCost_le`, from `OpeningVerifier.GrindCovers` at each site). This term has three properties that Lean's composition does not have a place for.

1. It is linear in the adversary's hash calls. `finalBound` has `(n + 1) · Σ ε` with `n` a number of restorations of the committed game's prover, and the draws' densities `ε` are those of ungrounded challenges. Inferred: a ground challenge may have a density above the `2^-119` of the composition's draws, because only the product with the passing share is bounded. So the ground draws cannot enter the premise on the draws' sizes with their own densities.
2. It is an argument in the random oracle model about the opening's hash. At a fixed function it is part of `fserr` of `fiat_shamir_two_transcripts`, and the profile `attack` must bound the calls. `two_slot_ivc_sound` does this: the error of its hypothesis `fs` is `X.fserr + P.ground (v1Work k)`, where `P.ground` is `groundCost` at the row's sites and `v1Work k` is the machine's work, which bounds its hash calls. With at most `2^26` proofs of work the term is at most `work / 2^102` (Lean, `Row.ground_le`, `v1Ground_le`). The term is an allowance inside an assumed step. Nothing derives it at a fixed function.
3. The fold-response search multiplies the transcripts available at each level by `2^12`. Inferred: the planner's `loss` accounts for it; this record did not verify that in the planner's source.

Not modelled: the grinding plan of the row, which fixes the bits of each site.

## 8. Instantiation of the final verifier's parameters

Lean, in `Proofs/Compression/Opening/Instance.lean` and `Proofs/Compression/Opening/ByteVerifier.lean`, and at `v1FreeReduced` in `tests/V1R/TwoSlotROpeningInstance.lean` (`v1OpeningVerify_eq`) and `tests/V1R/TwoSlotIvcSound.lean` (`V1Row`).

**Status: instantiated in the top theorem.** `two_slot_ivc_sound` of DR-052 is stated for `OpeningInstance.Row.verify`. Everything that this record could not define is a field of one structure, `OpeningInstance.Row`, and each field is documented there as an interface.

| Parameter | Status | Definition | What is left, as fields of `OpeningInstance.Row` |
|---|---|---|---|
| `Com₁`, `Com₂` | defined | `OpeningInstance.Com`, 32 coefficients | nothing |
| `key` | defined | `OpeningInstance.fixedKey` at `Row.key` | `Key`, `key`. Akita's setup seed is a constant (Read: `akita-types/src/proof/setup.rs:220-226`), so one key serves every seed. **The key does not depend on the 32-byte seed.** |
| `commit₁`, `commit₂` | defined over an interface | `OpeningInstance.commitFirst`, `OpeningInstance.commitMain`, as `Row.commitFirst`, `Row.commitMain` | `Table₁`, `Table₂`, `table₁`, `table₂`, `commit₁`, `commit₂`. **The commit map is in the prover's crates, which were not read.** |
| `argue` | defined over an interface | `OpeningInstance.argueGame`, as `Row.argue` | `steps`, `bad`, `check` |
| The opening verifier on bytes | defined over an interface | `OpeningVerifier.verify`, as `Row.verdict` | `State`, `channel`, `descriptor`, `start` |
| The grinding plan | an interface | `Row.ground` reads it | `sites`, `bits`, `covered`: each site is covered at 128 bits, and the plan's numbers are checked against nothing |
| The format | defined over an interface | `OpeningFinalProof.Format`, as `Row.format` | `header`, `headerSize`, `kinds`, `kindsFit`, `shape`, `tables`, `first`, `main`, `slotsFit`, `nonResidue`. The items of the opening proof are those of `steps` |
| `tag` | an interface | none | `tag`, a function of the seed. No Rust source for the direct close fixes one, and **nothing makes it read the seed** |
| `cod` | replaced | `Row.outerCodec`, from `Row.codec` | `codec`, a codec of the outer game's shape, and `elements`, the field elements that the outer transcript reads of a decoded proof. Nothing makes `elements` read every byte |

**The mismatch of `cod`, and how it is resolved.** The type of `cod` was a codec of the committed game into field elements, and the earlier final verifier read `bytesOfElems` of a list of field elements.

- The real proof is no such string. An encoded final proof is a string of whole 8-byte words only if its opening proof's length is 4 modulo 8 (Lean, `OpeningInstance.encode_not_words`), and that length varies.
- A codec of the game makes the compiled verifier draw the opening's challenges on the outer sponge. The real verifier draws them on Keccak.

The verifier of the top theorem takes the change of interface that the first version of this record proposed. It reads `List UInt8` through `OpeningFinalProof.decode`. It compiles only the game outside the opening argument on the outer sponge, with the codec `Row.codec`. It takes the opening verifier as `OpeningVerifier.verify`, seeded by the 4 squeezed words. That verifier is `twoTranscriptAccepts` with a check of the length, and its Fiat-Shamir hypothesis is `fiat_shamir_two_transcripts`.

**The limit.** `Row.verify` refuses a string above a limit, and the top theorem is at 80,000 B. So every accepted string has at most 80,000 B (Lean, `Row.verify_length`, `accepted_length`). The limit was chosen over the format bound, because the format bound of the measured rows is above 80,000 B (section 4). The cost is that an honest proof above the limit is refused, and `OpeningFinalProof.Within` is the fact about a proof that avoids it (Lean, `withinLimit_of_within`).

**A row at which the verifier accepts** (Lean, `tests/V1R/TwoSlotIvcSoundToy.lean`). `v1ToyRow` is a value of the structure with no step, a check that accepts, constant commit maps and a chosen codec. Its verifier accepts a string at every seed (`v1ToyRow_accepting`) and is broken (`v1ToyRow_broken`). It shows that the structure is inhabited and that the verifier on bytes accepts bytes. It is not the pinned row, and no value of the structure for the pinned row exists (open item (a)).

## 9. The commitment and the Module-SIS instances

**What the 471 B commitment is.** Read: `akita-types/src/proof/commitment.rs:57-61` and `131-216`; `akita-params/src/compression.rs:25-28`; `akita-params/src/sis/compression.rs:10`.

- It is not a rank-17 vector over `F_q[X]/(X^64 + 1)`. That commitment, `Ajtai.commit`, is 17 ring elements of 64 coefficients, 8,704 B (Computed).
- It is a two-layer commitment, inner then outer, followed by a chain of two rank-one compression maps with coefficient bound 1 that ends at 256 B. At 8 B a coefficient the last map's ring dimension is 32. The 256 B are the last map's output.
- The modulus is the same `q = 2^64 − 59` (Read: the modulus tag of the profile). The rings differ: dimensions 2048 and 128 at the root for the rows below.
- So binding of the 471 B commitment rests on the inner matrix, the outer matrix and both compression maps. Lean's `Ajtai.solution_of_two_openings`, against `Params.ModuleSISGame.solution`, is about another commitment and does not apply. This is DR-047's open item (e).

**The instances for a final table of `2^29` cells with one group committed before.** No Rust source pins a row for the direct close. The table below is the row f29_p25 of the size measurement, read from the planner's artifact. Every matrix uses the modulus `2^64 − 59` and the policy tag that the source names Quantum169BitADPS16. The numbers are parameters of the row. They are no security estimates, and this record did not evaluate any instance's hardness.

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

The root profiles of both rows are Lean values in the test file (`first25`, `first26`, `final29`). They are data read from the artifacts and are checked by no Rust test in the tree.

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

Every theorem has a line of `#audit_axioms` in `tests/V1R/TwoSlotROpeningStream.lean`, `TwoSlotROpeningFinalProof.lean`, `TwoSlotROpeningVerifier.lean`, `TwoSlotROpeningInstance.lean` or `TwoSlotIvcSoundToy.lean`.

## Open items

**(a) The row of the direct close is not pinned.** No Rust source selects a row, a grinding plan or a list of items for a final table of `2^29` with a group committed before. The Lean objects take them as parameters.

**(b) The opening verifier's algebra for that row is not modelled.** The stages and the terminal check are the parameter `check`. The existing Lean model covers six key30 rows of kind 15.

**(c) `fiat_shamir_two_transcripts` is a hypothesis**, and it is now the hypothesis `fs` of the top theorem. It needs a cryptographer's review. Item 1 of section 6, the 4 session words as the only link, is the part with no counterpart in `fiat_shamir_fixed`. The number of restorations it is stated at has the form of the proved count on one sponge, and no theorem gives that count for two transcripts.

**(d) Closed.** The composition for the verifier that reads bytes is proved (`byte_composition`, `Row.byte_final_composition`), and `two_slot_ivc_sound` is stated for it.

**(i) The opening verifier's hash calls are not counted.** `OpeningVerifier.Channel` has no count, so `Row.calls` is the outer transcript's calls only.

**(j) No row with a real opening argument is known to meet the top theorem's hypotheses.** The only value of `OpeningInstance.Row` in Lean is a toy with no step, and it is a broken verifier.

**(e) 80,000 B for honest proofs is a measured fact.** `OpeningFinalProof.Within` is the statement. A proof needs the distribution of the terminal response's coding and of the nonces.

**(f) The commit map was not read.** The prover's fork is outside what this record read. `commit₁` and `commit₂` take it as a parameter.

**(g) The planner's accounting of the fold-response search was not read.**

**(h) The order of the final proof's items and the byte of hosted kinds are assumed.**

## Changelog

- 2026-12-29: **the final verifier on bytes, and the composition proved.** New module `Proofs/Compression/Opening/ByteVerifier.lean`: `OpeningInstance.Row`, `Row.verify`, `Row.Break`, `Row.Accepting`, `Row.byte_final_composition`. `byte_composition` is proved; the earlier definition of that name, a conclusion with no hypothesis, is renamed `ByteSound`. `twoTranscriptAccepts` loses its free function `outer` and takes a family of committed protocols indexed by the opening bytes. `fiat_shamir_two_transcripts` gains the limit. `two_slot_ivc_sound` of DR-052 is stated for `Row.verify`. Changed in this record: the status line, the summary, sections 6, 7 and 8, the table of what Lean proves, open items (c) and (d), new open items (i) and (j).
- 2026-12-29: first version.

## References

- DR-047, open items (d) and (e): the opening verifier and the Module-SIS inventory.
- DR-050: `fiat_shamir_fixed` and the final composition.
- DR-051, sections 21 and 22: the bytes outside the opening argument and the measured ranges.
- ePrint 2026/1983: the opening argument.
