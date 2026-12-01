import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Placed
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Proved

/-! # Claims: the join of the byte verifier for `key30.aks` and its completeness

The join of the Lean byte verifier `Spec.Compression.Akita.Replay.verifyOpen` to the verifier of
the opening claims `Spec.Compression.Akita.Key30.Tower.accepts`, in the direction from the opening
verifier to the bytes and as an equivalence, and the acceptance of the bytes of the model honest
prover, for each of the two rows of the schedule file `crates/ns-compress/artifacts/key30.aks` of
the shipped key of `2^19` blocks (Akita, ePrint 2026/1983, revision of 2026-11-23, Figure 4,
Section 8.2, Section 9, Lemma 9.1, Lemma 10.7 and Theorem 10.9; Akita revision `d50f700`;
`SPEC.md` Algorithm 10 and section 9; `SECURITY_MODEL.md` adversary 6 and trust item 7;
`decisions/akita-compression.md`, differences (g), (w), (y) and (z)). The direction from the bytes
to the opening verifier is `Spec.Compression.Akita.Replay.verifyProof_accepts30`.

- `key30_verify_complete_bytes`: for data that fit the script, `verifyOpen` accepts the bytes
  `Spec.Compression.Akita.Replay.encodeProof` of the placed messages of the data when a transcript
  presents these bytes and `Key30.Tower.accepts` accepts it, and the conditions of the code that
  the model does not have hold.
- `key30_verify_iff_placed`: `verifyOpen` accepts a proof exactly when the public input has its
  checked shape and its script and the proof is `encodeProof` of placed data with the hypotheses
  of `key30_verify_complete_bytes`.
- `key30_verify_complete_honest`: the bytes of the model honest prover with the response nonce
  search of Akita Lemma 10.7 fit the script, and `verifyOpen` accepts them, under three events.
- Limits: no probability. The two joins are not a completeness theorem:
  `Spec.Compression.Akita.Replay.placedAccepts30_iff` shows that for data that fit the script
  their hypotheses hold exactly when `verifyOpen` accepts the bytes, and they have no nonce
  search (the nonces are in the data). `Spec.Compression.Akita.Replay.Pools` states that each draw
  of challenges gives its challenges. At a draw of field challenges, the pool of the code can have
  too few words below `q`: an abort cause of the code that Akita Theorem 10.9 with (155) does not
  count. At a draw of fold challenges, it is abort cause (1) of (155).
  `Spec.Compression.Akita.Replay.Payload30` is the byte budget of the response `z`, 24,576 bytes for
  `key30.aks`, which is a part of the response grind of the code; a response below the norm cap
  can need more bytes (`tests/AkitaEncode30Run.lean`). `key30_verify_complete_honest` has the
  search, and its three events are hypotheses with no bound, so it is not Akita Theorem 10.9. The
  verifier is `verifyOpen` on the setup array of the public input, not
  `Spec.Compression.Akita.Replay.verifyProof` on the seed. The wire type is
  `Spec.Compression.Akita.Key30.Wire r E` and the reader is
  `Spec.Compression.Akita.Extract.Page.read`. `Spec.Compression.Akita.Replay.Registered30` is an
  open premise: `key30_verify_iff_placed` uses it only in the direction from acceptance, and
  `key30_verify_complete_honest` uses it in the direction to acceptance.
- Guard against a vacuous statement: `Spec.Compression.Akita.Replay.verifyOpen_placed30` gives
  each hypothesis of `key30_verify_complete_bytes` from a proof that `verifyOpen` accepts, and the
  executed run `tests/AkitaSound30Run.lean` executes an accept of `verifyOpen` on the two proof
  vectors of `key30.aks`. No closed term in the kernel has the hypotheses of a claim of this
  file. -/

namespace NightstreamFPrime.Claims.AkitaComplete30

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix)
open NightstreamFPrime.Spec.Compression.Akita.Replay

/-- The converse join of the byte verifier for a row `r` of
`crates/ns-compress/artifacts/key30.aks` (Akita Section 8.2 and Section 9, ePrint 2026/1983,
revision of 2026-11-23; the converse of `Replay.verifyProof_accepts30`). For a public input `pubV`
with the layout `layout30 r`, its checked statement shape (`shaped`, `points`, `values`), its
script (`scripted`) and the setup prefixes of the folds and of the terminal (`expanded`,
`terminalSetup`), and for data `data` that fit the script (`fit`, `Replay.Encode.DataFit`: field
words below `q`, the shortest LEB128 form of each nonce, the byte budgets), `Replay.verifyOpen`
accepts the bytes `Replay.encodeProof pubV.ops messages` of the placed messages
`messages = (Replay.Encode.place pubV.ops.toList 0 data).toArray` when a transcript `point` of
`Replay.tower30` presents these bytes (`presents`, `Replay.Presents30`) and `Key30.Tower.accepts`
accepts it (`accepts`). The challenges of the transcript are the challenges that the replay derives
from the bytes. `pools`, `payload` and `digests` are conditions of the code that the model does not
have: each squeeze of a field challenge and each draw of the fold challenges of a group gives its
challenges (`Replay.Pools`), the payload of the response `z` decodes (`Replay.Payload30`), and the
two digests of the proof are the digests of the last blocks `tLast` and `eLast`
(`Replay.Digests30`).
Limits. The statement has no probability. `Replay.placedAccepts30_iff` shows that for data that
fit the script these hypotheses hold exactly when `verifyOpen` accepts the bytes. So this claim is
the converse join of `Replay.verifyProof_accepts30`, not a completeness theorem; the completeness
for the model honest prover is `key30_verify_complete_honest`. It has no nonce search: the data
hold the work nonces and the response nonces, and
`presents` with `accepts` makes them pass. At a draw of field challenges, `pools` excludes an abort
cause of the code that Akita Theorem 10.9 with (155) does not count: the pool of the code can have
fewer than `2·len` words below `q`. At a draw of the fold challenges of a group, it excludes abort
cause (1) of (155), a sampler that gives no challenge. `payload` is the byte budget of the response
`z`, 24,576 bytes for `key30.aks`, which is a part of the response grind of the code. A response
below the norm cap can need more bytes (`tests/AkitaEncode30Run.lean`), and
`Replay.Golomb.decode_encode` gives `payload` when the payload is the Golomb code of a response
with `Replay.Golomb.Fits`. The verifier is `verifyOpen` on the setup array of `pubV`, not
`Replay.verifyProof` on the seed. The wire type is
`Key30.Wire r E` and the reader is `Extract.Page.read`. Guard against a vacuous statement:
`Replay.verifyOpen_placed30` gives each hypothesis from a proof that `verifyOpen` accepts, and the
executed run `tests/AkitaSound30Run.lean` executes an accept on the two proof vectors. No closed
term in the kernel has these hypotheses. -/
theorem key30_verify_complete_bytes
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (block : (Key30.root r).Block → Coord)
    (block₁ : (Key30.level₁ r).Block → Coord)
    (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
    (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
    (block₄ : Fin Key30.level₄.shape.blocks → Coord)
    (block₅ : Fin Key30.level₅.shape.blocks → Coord)
    (block₆ : Fin Key30.level₆.shape.blocks → Coord)
    (blockL : Fin Key30.terminal.blocks → Coord)
    (pubV : Public)
    (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    (shaped : pubV.shaped = true)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pubV.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pubV.groups.flatMap (·.value)).size = 3)
    (data : List Data)
    (fit : Encode.DataFit pubV.ops data)
    (pools : Pools pubV (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 data).toArray)
      (Encode.place pubV.ops.toList 0 data).toArray)
    (payload : Payload30 pubV (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 data).toArray)
      (Encode.place pubV.ops.toList 0 data).toArray)
    (digests : Digests30 pubV (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 data).toArray)
      (Encode.place pubV.ops.toList 0 data).toArray tLast eLast)
    (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total)
    (presents : Presents30 member pubV
      (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 data).toArray)
      (Encode.place pubV.ops.toList 0 data).toArray tLast eLast block block₁ block₂ block₃ block₄
      block₅ block₆ blockL point)
    (accepts : (tower30 member pubV block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pubV) Extract.Page.read point) :
    verifyOpen pubV (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 data).toArray) =
      .verdict .accept :=
  verifyOpen_accept_of_tower30 tLast eLast layout shaped scripted terminalSetup expanded points
    values fit pools payload digests presents accepts

/-- The two directions of the join of the byte verifier for a row `r` of
`crates/ns-compress/artifacts/key30.aks` (Akita Section 8.2, Section 9 and Lemma 9.1, ePrint
2026/1983, revision of 2026-11-23). `Replay.verifyOpen` accepts a proof `proof` for `pubV` exactly
when the public input has its checked shape (`Public.shaped`) and its script, and the proof is
`Replay.encodeProof` of the placed messages of data `data` with the hypotheses of
`key30_verify_complete_bytes` (`Replay.PlacedAccepts30`: `Replay.Encode.DataFit`, `Replay.Pools`,
`Replay.Payload30`, and last blocks with `Replay.Digests30` and a transcript of `total` stages with
`Replay.Presents30` that `Key30.Tower.accepts` accepts). So an accepted proof has one byte form:
the encoding of the data of its messages. The direction to `PlacedAccepts30` is
`Replay.verifyOpen_placed30`, from `Replay.verifyProof_accepts30`. Only this direction uses
`registered`, the injective block maps into 28 coordinates or more (`injective` to `injectiveL`,
`slots`) and the 587 stages (`inside`). The other direction is `key30_verify_complete_bytes`.
Limits. The statement has no probability. The right side is not a completeness theorem: it is the
acceptance in another form, and it has no nonce search (the nonces are in the data). The
completeness for the model honest prover is `key30_verify_complete_honest`. At a draw of field challenges, `Replay.Pools` excludes an abort cause
of the code that Akita Theorem 10.9 with (155) does not count, and `Replay.Payload30` is the byte
budget of the response `z` (24,576
bytes for `key30.aks`, a part of the response grind of the code), which a response below the norm
cap can exceed (`tests/AkitaEncode30Run.lean`). The verifier is `verifyOpen` on the setup array of
`pubV`, not `Replay.verifyProof` on the seed. The wire type is `Key30.Wire r E` and the reader is
`Extract.Page.read`. Open premise: `registered`, the premise of Akita Lemma 9.1 that the rows
`Public.setupRows` of the verification key are the commitment of the Lean algorithm to the setup
prefix. Guard against a vacuous statement: the executed run `tests/AkitaSound30Run.lean` executes
an accept of `verifyOpen` on the two proof vectors, so the left side occurs; it does not check
`registered`, and no closed term in the kernel has the hypotheses. -/
theorem key30_verify_iff_placed
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (block : (Key30.root r).Block → Coord)
    (block₁ : (Key30.level₁ r).Block → Coord)
    (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
    (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
    (block₄ : Fin Key30.level₄.shape.blocks → Coord)
    (block₅ : Fin Key30.level₅.shape.blocks → Coord)
    (block₆ : Fin Key30.level₆.shape.blocks → Coord)
    (blockL : Fin Key30.terminal.blocks → Coord)
    (pubV : Public)
    (proof : ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pubV.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pubV.groups.flatMap (·.value)).size = 3)
    (registered : Registered30 r pubV)
    (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord)
    (inside : 587 ≤ total) :
    verifyOpen pubV proof = .verdict .accept ↔
      pubV.shaped = true ∧ script pubV.layout pubV.plan = .ok pubV.ops ∧
        ∃ data : List Data,
          proof = encodeProof pubV.ops (Encode.place pubV.ops.toList 0 data).toArray ∧
          PlacedAccepts30 E total member pubV block block₁ block₂ block₃ block₄ block₅ block₆
            blockL data :=
  verifyOpen_accept_iff_placed30 layout terminalSetup expanded points values registered injective
    injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL slots inside

/-- Completeness of the byte verifier for the model honest prover of a row `r` of
`crates/ns-compress/artifacts/key30.aks` (Akita Lemma 10.7 and Theorem 10.9 with (146), (150),
(153) and (155), ePrint 2026/1983, revision of 2026-11-23; Akita revision `d50f700`; the form with
explicit binders of `Replay.key30_verify_complete_search`). The prover is `Key30.honest30` on
`Replay.tower30` with the response nonce search of Akita Lemma 10.7 on the challenge table
`Replay.codeTableB30` of its own bytes, with the work nonces `Replay.workB30`, for the tables
`tables` at the points `places` of the statement of `pubV` (`live`, `lengths`, `stated`). For a
public input `pubV` with the layout `layout30 r`, its checked statement shape (`shaped`, `points`,
`values`), its script (`scripted`), the setup prefixes of the folds and of the terminal
(`expanded`, `terminalSetup`), the digest SHA3-256 (`default`), the premise `registered` and a byte
budget `zMax` below `2^32` (`small`), under three events the data `Replay.bytesOf30` of this prover
fit the script (`Replay.Encode.DataFit`) and `Replay.verifyOpen` accepts their encoding.
Limits. The statement has no probability. The three events are hypotheses, and Lean has no bound
for them: `searched` (`Key30.Admitted30`: at each of the 8 fold stages some response nonce below
`2^12` is admitted; with the probe `Replay.codeProbe30` it includes the sampler event of Akita
(150) and the byte budget of the response `z`), `found` (`Replay.PowFound30`, the work event of
(153)) and `fields` (`Replay.PoolsField30`: each draw of field challenges gives its challenges, an
abort cause of the code that (155) does not count). So this is not Akita Theorem 10.9. The prover
is the model prover of `tower30`, not the algorithm of the code inside a level: its messages
inside a level are an accepted continuation of the model. The verifier is `verifyOpen` on the
setup array of `pubV`, not `Replay.verifyProof` on the seed. `registered` (`Replay.Registered30`)
is an open premise, and this claim uses it in the direction to acceptance: completeness needs a
correct verification key (Akita Lemma 9.1). The setup prefix of the statement is `Replay.flat30`,
the table of `pubV.setupFor (2 ^ 23)`, which is zero when this has no value. No hypothesis excludes
that case, because the largest setup count of a fold is `2^21` (`Replay.fold30_reach`); there
`registered` is about the zero table, and the claim is true but is not about a verification key of
the code. The order of the model game differs from the order of the code at four places, with no
effect on a verdict: the root checks the end of its fused sum-check before Stage 3 and the code
after the end of Stage 3; the model checks the tensor opening before the draw of `η` and the code
after it; levels 5 and 6 check the response energy `E_resp` before the norm rounds and the code
after them; the code absorbs the opening payloads of the claims of the root and of level 1 at the
stages 0 and 86, one stage before the model reads these claims. Guard against a vacuous
statement: no closed term in the kernel has all the hypotheses. `Key30.admitted30_zero` gives
`Admitted30` only for the zero setup prefix, the zero tables and the probe that holds for each
nonce, not for `codeProbe30`. The executed runs `tests/AkitaSound30Run.lean` and
`tests/AkitaEncode30Run.lean` execute an accept of `verifyOpen` and the payload of `z` on the two
proof vectors of the code prover, and `Replay.powFound30_of_accept` and
`Replay.poolsField30_of_accept` give `found` and `fields` from each accepted proof. -/
theorem key30_verify_complete_honest
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    [nonemptyCoord : Nonempty Coord]
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (pubV : Public)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    (shaped : pubV.shaped = true)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pubV.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pubV.groups.flatMap (·.value)).size = 3)
    (registered : Registered30 r pubV)
    (default : pubV.digest = Keccak.sha3_256)
    (small : zMax < 2 ^ 32)
    (block : (Key30.root r).Block → Coord)
    (block₁ : (Key30.level₁ r).Block → Coord)
    (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
    (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
    (block₄ : Fin Key30.level₄.shape.blocks → Coord)
    (block₅ : Fin Key30.level₅.shape.blocks → Coord)
    (block₆ : Fin Key30.level₆.shape.blocks → Coord)
    (blockL : Fin Key30.terminal.blocks → Coord)
    (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord)
    (total : ℕ)
    (long : 587 ≤ total)
    {tables : Fin 3 → Table}
    {places : Fin 3 → List E}
    (live : ∀ g cell, 2 ^ ![30, r.vars, 26] g ≤ cell → tables g cell = 0)
    (lengths : ∀ g, (places g).length = ![30, r.vars, 26] g)
    (stated : ∀ s : Replayer,
      (noteOf30 (E := E) r pubV s (fun _ => 0) 0).commit =
          (base30 r pubV tables places).data.commit ∧
        (noteOf30 (E := E) r pubV s (fun _ => 0) 0).value =
          (base30 r pubV tables places).data.value ∧
        (noteOf30 (E := E) r pubV s (fun _ => 0) 0).point =
          (base30 r pubV tables places).data.point)
    (searched : Key30.Admitted30
      (search30 E member pubV block block₁ block₂ block₃ block₄ block₅ block₆ blockL total tables
        places)
      (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV))
    (found : PowFound30 pubV
      (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 (bytesOf30 r pubV
        (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅ block₆
          blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV))
        (workB30 E r pubV (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃
          block₄ block₅ block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)))
        fun j => ((Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅
          block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)
            j).nonce : ℕ))).toArray)
      (Encode.place pubV.ops.toList 0 (bytesOf30 r pubV
        (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅ block₆
          blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV))
        (workB30 E r pubV (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃
          block₄ block₅ block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)))
        fun j => ((Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅
          block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)
            j).nonce : ℕ))).toArray)
    (fields : PoolsField30 pubV
      (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 (bytesOf30 r pubV
        (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅ block₆
          blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV))
        (workB30 E r pubV (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃
          block₄ block₅ block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)))
        fun j => ((Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅
          block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)
            j).nonce : ℕ))).toArray)
      (Encode.place pubV.ops.toList 0 (bytesOf30 r pubV
        (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅ block₆
          blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV))
        (workB30 E r pubV (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃
          block₄ block₅ block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)))
        fun j => ((Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅
          block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)
            j).nonce : ℕ))).toArray) :
    Encode.DataFit pubV.ops (bytesOf30 r pubV
        (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅ block₆
          blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV))
        (workB30 E r pubV (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃
          block₄ block₅ block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)))
        fun j => ((Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅
          block₆ blockL total tables places)
          (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)
            j).nonce : ℕ)) ∧
      verifyOpen pubV
        (encodeProof pubV.ops (Encode.place pubV.ops.toList 0 (bytesOf30 r pubV
          (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄ block₅ block₆
            blockL total tables places)
            (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV))
          (workB30 E r pubV (Key30.honest30 (search30 E member pubV block block₁ block₂ block₃
            block₄ block₅ block₆ blockL total tables places)
            (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)))
          fun j => ((Key30.honest30 (search30 E member pubV block block₁ block₂ block₃ block₄
            block₅ block₆ blockL total tables places)
            (codeTableB30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL pubV)
              j).nonce : ℕ))).toArray) = .verdict .accept :=
  verifyOpen_accept_honest30_summed E member pubV block block₁ block₂ block₃ block₄ block₅ block₆
    blockL total layout shaped scripted terminalSetup expanded points values registered default
    injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ injectiveL slots
    long live lengths stated searched found fields small

end NightstreamFPrime.Claims.AkitaComplete30
