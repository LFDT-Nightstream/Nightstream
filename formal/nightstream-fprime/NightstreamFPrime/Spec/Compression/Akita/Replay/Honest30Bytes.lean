import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestBytes
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Placed

/-! The bytes of given wire messages of the model for a row of `key30.aks` (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 8.2, Section 9 with (136)
and Section 10.3; `Key30.Wire` of `Key30Accept.lean`).

The reading operations of the stage `k` (`stageAt`) read the wire message `k`: the payloads and the
terminal data from its `Note`, the messages of the checks from its cells (`Extract.Cell.message`
of the type of the move of `pathAt30`), and the nonces from the inputs `work` and `respond` of
the stage. The model has no work nonce, and its response nonce is not an input of the replay.

- `payloadRows`: the ring elements of a payload; `payloadOf_none`, `payloadOf_some`: `payloadOf`
  reads the payload back from their canonical words. `fieldRows30`: the ring elements of the words of
  `.fields key count`: the opening payload of the claim of the level, the commitment of the next
  level, the sent blocks of the state `t` and of the partials `e` of the terminal.
- `cellIndex30`, `extRow30`, `exts30`: the elements of `.exts key count` from the cell of the
  move: the rounds of the plain sum-checks (`plainPath`, without the coefficient 1) and of the
  range proof (`eqCodePath`), the claims of the children, the pairs of the tensor reduction and
  of the norm check, and the single values.
- `digest30`: the field digests of the last blocks of `t` and `e`. `zOf30`: the centered
  coefficients of the response of the terminal, and the payload is `Golomb.encode` of them.
- `datum30`, `bytesOf30`: the datum of each reading operation and the data of the script.
- `Fit30`: the conditions of `Encode.DataFit` that are not true by construction: the ranges of
  the nonces, digests of 32 bytes and the byte budget of the payload of `z`. `dataFit_bytesOf30`.
  Canonical words and the counts of the operations are true by construction. `fit30_zero`: a
  closed instance for the nonces and the digest.
- `stateBefore_bytesOf30`: on the bytes of `bytesOf30`, after a run without a stop before the
  reading operation `c`, the replay reads at its counter the message with the datum `datum30` of
  the wire message of the stage of `c`. `core_bytesOf30`: the step stores this datum.
  `fields_bytesOf30`, `recorded_bytesOf30`: the state after the step of `.fields` and of `.exts`
  has these words and elements at the key, and `into_exts30`: `Ext.into` maps the elements back
  to the elements of the wire message. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The ring elements of a payload as a sequence, with 0 after the last element, and their
degree. -/
noncomputable def payloadRows : (chain : Option ChainShape) → (d n : ℕ) → Payload d n chain →
    (d' : ℕ) × (ℕ → Rq d')
  | none, d, n, p => ⟨d, fun j => if h : j < n then p ⟨j, h⟩ else 0⟩
  | some c, _, _, p => ⟨c.secondDegree, fun j => if h : j < c.secondRank then p ⟨j, h⟩ else 0⟩

/-- `payloadOf` reads a payload without compression maps back from the canonical words of its
ring elements, when the count of the words is at least `d·n`. -/
theorem payloadOf_none {d n count : ℕ} [NeZero d] (p : Payload d n none) (fits : d * n ≤ count) :
    payloadOf none d n
      (ringWords (payloadRows none d n p).1 (payloadRows none d n p).2 count) = p := by
  funext j
  show ringOf d (ringWords d (fun j => if h : j < n then p ⟨j, h⟩ else 0) count) j = p j
  rw [ringOf_ringWords _ (le_trans (Nat.mul_le_mul_left d (Nat.succ_le_of_lt j.isLt)) fits)]
  simp

/-- `payloadOf` reads a payload with compression maps back from the canonical words of the ring
elements of its second map, when the count of the words is at least their count. -/
theorem payloadOf_some {d n count : ℕ} (c : ChainShape) [NeZero c.secondDegree]
    (p : Payload d n (some c)) (fits : c.secondDegree * c.secondRank ≤ count) :
    payloadOf (some c) d n
      (ringWords (payloadRows (some c) d n p).1 (payloadRows (some c) d n p).2 count) = p := by
  funext j
  show ringOf c.secondDegree (ringWords c.secondDegree
    (fun j => if h : j < c.secondRank then p ⟨j, h⟩ else 0) count) j = p j
  rw [ringOf_ringWords _
    (le_trans (Nat.mul_le_mul_left c.secondDegree (Nat.succ_le_of_lt j.isLt)) fits)]
  simp

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)

section Fields

/-- The last block of the state `t` of the terminal of a note. -/
noncomputable def lastRows30 (note : Key30.Note r E) : ℕ → Rq Key30.terminal.innerDegree :=
  fun i => if h : Key30.terminal.blocks - 1 < Key30.terminal.blocks ∧ i < Key30.terminal.innerRank
    then note.state ⟨Key30.terminal.blocks - 1, h.1⟩ ⟨i, h.2⟩ else 0

/-- The last block of the partials `e` of the terminal of a note. -/
noncomputable def lastPartial30 (note : Key30.Note r E) : Rq Key30.terminal.innerDegree :=
  if h : Key30.terminal.blocks - 1 < Key30.terminal.blocks
  then note.partials ⟨Key30.terminal.blocks - 1, h⟩ else 0

/-- The ring elements of the words of the reading operation `.fields key` in a note: the opening
payload of the claim of the level `ℓ` for `opening_payload`, the commitment of the level `ℓ + 1`
for `next_witness`, the blocks of the state `t` of the terminal for `terminal_t` (the element
`i·n_A + j` is the row `j` of the block `i`), and the blocks of the partials `e` for
`terminal.e`. `ringWords` cuts them to the count of the operation, so the last block of `t` and of
`e` is not sent. -/
noncomputable def fieldRows30 (note : Key30.Note r E) (key : Key) : (d : ℕ) × (ℕ → Rq d) :=
  match key.level, key.site with
  | 0, "opening_payload" => payloadRows _ _ _ note.claim.openPayload
  | 1, "opening_payload" => payloadRows _ _ _ note.claim₁.openPayload
  | 2, "opening_payload" => payloadRows _ _ _ note.claim₂.openPayload
  | 3, "opening_payload" => payloadRows _ _ _ note.claim₃.openPayload
  | 4, "opening_payload" => payloadRows _ _ _ note.claim₄.openPayload
  | 5, "opening_payload" => payloadRows _ _ _ note.claim₅.openPayload
  | 6, "opening_payload" => payloadRows _ _ _ note.claim₆.openPayload
  | 0, "next_witness" => payloadRows _ _ _ note.commit₁
  | 1, "next_witness" => payloadRows _ _ _ note.commit₂
  | 2, "next_witness" => payloadRows _ _ _ note.commit₃
  | 3, "next_witness" => payloadRows _ _ _ note.commit₄
  | 4, "next_witness" => payloadRows _ _ _ note.commit₅
  | 5, "next_witness" => payloadRows _ _ _ note.commit₆
  | 6, "terminal_t" => ⟨Key30.terminal.innerDegree, fun j =>
      if h : j / Key30.terminal.innerRank < Key30.terminal.blocks ∧
          j % Key30.terminal.innerRank < Key30.terminal.innerRank
      then note.state ⟨j / Key30.terminal.innerRank, h.1⟩ ⟨j % Key30.terminal.innerRank, h.2⟩
      else 0⟩
  | 7, "terminal.e" => ⟨Key30.terminal.innerDegree, fun j =>
      if h : j < Key30.terminal.blocks then note.partials ⟨j, h⟩ else 0⟩
  | _, _ => ⟨1, fun _ => 0⟩

/-- The digest of the reading operation `.digest key`: the field digest of the last block of `t`
and of `e` of the terminal of the note, and 32 zero bytes for another key. -/
noncomputable def digest30 (note : Key30.Note r E) (key : Key) : ByteArray :=
  match key.level, key.site with
  | 6, "terminal_t_last_block_digest" => rowsDigestOf Key30.terminal pub.digest (lastRows30 r note)
  | 7, "terminal.e_last_block_digest" => ringDigest pub.digest (lastPartial30 r note)
  | _, _ => ByteArray.mk (Array.replicate 32 0)

/-- The centered coefficients of the response `z` of the terminal of a note, in the order of
`zSource`: the coefficient `k` of the element `(x, u)` is at `(x·δ + u)·d + k`. -/
noncomputable def zOf30 (note : Key30.Note r E) : Array ℤ :=
  Array.ofFn (n := Key30.terminal.blockLength * Key30.terminal.sourceDigits *
      Key30.terminal.innerDegree) fun i =>
    let c := i.val / Key30.terminal.innerDegree
    if h : c / Key30.terminal.sourceDigits < Key30.terminal.blockLength ∧
        c % Key30.terminal.sourceDigits < Key30.terminal.sourceDigits
    then (coeffOf (note.response (⟨c / Key30.terminal.sourceDigits, h.1⟩,
      ⟨c % Key30.terminal.sourceDigits, h.2⟩)) (i.val % Key30.terminal.innerDegree)).valMinAbs
    else 0

end Fields

section Cells

/-- The cell of the wire message with the message of the reading operation with the key `key`:
the cell 1 for `stage3.setup_claim` (after `witness_evaluation`) and for `tensor.partials` (after
`witness_evaluation` of the level before), the cell 2 for the first round of Stage 3, and the
cell 0 otherwise. -/
def cellIndex30 (key : Key) : ℕ :=
  if key.site = "stage3.setup_claim" ∨ key.site = "tensor.partials" then 1
  else if key.site = "stage3.round" ∧ key.index = some 0 then 2 else 0

/-- The cell `i` of a wire message, and a cell of zeros for `i ≥ 4`. -/
def cellAt30 (wire : Key30.Wire r E) (i : ℕ) : Extract.Cell E 8 3029804899 :=
  if inside : i < 4 then wire.cells ⟨i, inside⟩ else (fun _ => 0, 0)

/-- The elements of `E` of the reading operation `.exts key count` from the cell of its move: a
round of a plain sum-check is the move `Fin (count + 1) → E` of `plainPath` without its
coefficient 1, a round of the range proof is the move `Fin count → E` of `eqCodePath`, the claims
of the children are the move `Fin count → E` of `treeFull`, `tensor.partials` is the pair of
`tensorFull`, `norm.virtual_evaluations` and `range.image` of a level on the Euclidean route are
the pair of `normFull`, and each other message is one element. -/
noncomputable def extRow30 (wire : Key30.Wire r E) (key : Key) (count : ℕ) : ℕ → E :=
  let cell := cellAt30 r wire (cellIndex30 key)
  if key.site.endsWith ".round" then
    if key.site.startsWith "range." then
      fun i => if h : i < count then cell.message (Fin count → E) ⟨i, h⟩ else 0
    else
      fun i => if h : i < count then
        cell.message (Fin (count + 1) → E) ⟨if i = 0 then 0 else i + 1, by split <;> omega⟩
      else 0
  else if key.site.endsWith ".children" then
    fun i => if h : i < count then cell.message (Fin count → E) ⟨i, h⟩ else 0
  else if key.site = "tensor.partials" then
    fun i => if i = 0 then (cell.message (E × E)).1 else (cell.message (E × E)).2
  else if key.site = "norm.virtual_evaluations" then fun _ => (cell.message (E × E)).1
  else if key.site = "range.image" ∧
      ((pub.layout.folds[key.level]?).map Fold.euclidean).getD false = true then
    fun _ => (cell.message (E × E)).2
  else fun _ => cell.message E

/-- The canonical elements of `Ext` of the reading operation `.exts key count`. -/
noncomputable def exts30 (wire : Key30.Wire r E) (key : Key) (count : ℕ) : Array Ext :=
  Array.ofFn (n := count) fun i => extOf (extRow30 r pub wire key count i)

end Cells

section Data

/-- The datum of the reading operation `op` from the wire message `wire` of its stage and the
nonces `work` and `respond` of the stage: the canonical words of `fieldRows30`, the canonical
elements of `exts30`, the number of the cell for `E_resp`, `digest30`, `Golomb.encode` of
`zOf30` for the payload of `z`, and the nonces in their shortest form. -/
noncomputable def datum30 (wire : Key30.Wire r E) (work respond : ℕ) : Op → Data
  | .fields key count => .fields (ringWords (fieldRows30 r wire.data key).1
      (fieldRows30 r wire.data key).2 count)
  | .exts key count => .exts (exts30 r pub wire key count)
  | .integer key => .integer (cellAt30 r wire (cellIndex30 key)).2
  | .digest key => .bytes (digest30 r pub wire.data key)
  | .bounded _ _ => .bytes (Golomb.encode pub.layout.terminal.params (zOf30 r wire.data))
  | .work .. => .nonce work true
  | .foldNonce .. => .nonce respond true
  | _ => .fields #[]

/-- The data of the reading operations of `pub.ops` from the wire messages `wires` and the nonces
`work` and `respond` of each stage: the datum `datum30` of the operation `c` reads the wire
message and the nonces of the stage `stageAt pub.ops.toList c`. -/
noncomputable def bytesOf30 (wires : ℕ → Key30.Wire r E) (work respond : ℕ → ℕ) : List Data :=
  Encode.honestData pub.ops fun c op =>
    datum30 r pub (wires (stageAt pub.ops.toList c)) (work (stageAt pub.ops.toList c))
      (respond (stageAt pub.ops.toList c)) op

/-- The conditions of `Encode.DataFit` for `bytesOf30` that are not true by construction: the work
nonce of a stage is below `2^(bits + 7)` for the bits of its work, the response nonce of a stage
is below `2^32`, the digest of `pub` has 32 bytes, and the payload of `z` of the stage of the
operation `.bounded key most` has at most `most` bytes (and fewer than `2^32`). -/
structure Fit30 (wires : ℕ → Key30.Wire r E) (work respond : ℕ → ℕ) : Prop where
  works : ∀ c site level bits, pub.ops[c]? = some (.work site level bits) → bits ≠ 0 →
    work (stageAt pub.ops.toList c) < 2 ^ (bits + 7)
  responds : ∀ c level width, pub.ops[c]? = some (.foldNonce level width) →
    respond (stageAt pub.ops.toList c) < 2 ^ 32
  digests : ∀ bytes, (pub.digest bytes).size = 32
  payload : ∀ c key most, pub.ops[c]? = some (.bounded key most) →
    (Golomb.encode pub.layout.terminal.params
      (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size ≤ most ∧
    (Golomb.encode pub.layout.terminal.params
      (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size < 2 ^ 32

variable {r pub}

omit [Degree2 E] in
theorem size_digest30 (digests : ∀ bytes, (pub.digest bytes).size = 32) (note : Key30.Note r E)
    (key : Key) : (digest30 r pub note key).size = 32 := by
  unfold digest30
  split
  · exact digests _
  · exact digests _
  · rfl

omit [Degree2 E] in
theorem lt_cell (wire : Key30.Wire r E) (i : ℕ) : ((cellAt30 r wire i).2 : ℕ) < 2 ^ 128 :=
  lt_trans (cellAt30 r wire i).2.isLt (by norm_num)

/-- The data `bytesOf30` have `Encode.DataFit` under `Fit30`. -/
theorem dataFit_bytesOf30 {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}
    (fit : Fit30 r pub wires work respond) :
    Encode.DataFit pub.ops (bytesOf30 r pub wires work respond) := by
  refine Encode.dataFit_honestData fun c op at_ reading => ?_
  cases op with
  | fields key count =>
      simp only [datum30, Encode.dataFits, Bool.and_eq_true, beq_iff_eq]
      exact ⟨size_ringWords _ _ _, canonical_ringWords _ _ _⟩
  | exts key count =>
      simp only [datum30, exts30, Encode.dataFits, Bool.and_eq_true, beq_iff_eq]
      refine ⟨Array.size_ofFn, ?_⟩
      rw [Array.all_eq_true]
      intro i inside
      rw [Array.getElem_ofFn, Bool.and_eq_true]
      exact canonical_extOf _
  | integer key =>
      simp only [datum30, Encode.dataFits, decide_eq_true_eq]
      exact lt_cell _ _
  | digest key =>
      simp only [datum30, Encode.dataFits, beq_iff_eq]
      exact size_digest30 fit.digests _ _
  | bounded key most =>
      simp only [datum30, Encode.dataFits, Bool.and_eq_true, decide_eq_true_eq]
      exact fit.payload c key most at_
  | work site level bits =>
      have positive : bits ≠ 0 := by simpa [Op.reads] using reading
      simp only [datum30, Encode.dataFits, Bool.and_eq_true, bne_iff_ne, ne_eq,
        decide_eq_true_eq, Bool.and_true]
      exact ⟨positive, fit.works c site level bits at_ positive⟩
  | foldNonce level width =>
      simp only [datum30, Encode.dataFits, Bool.true_and, decide_eq_true_eq]
      exact fit.responds c level width at_
  | _ => simp [Op.reads] at reading

omit [Degree2 E] in
/-- A closed instance of the nonce and digest conditions of `Fit30`: the zero nonces, and a digest
with 32 bytes, for example 32 zero bytes. -/
theorem fit30_zero (wires : ℕ → Key30.Wire r E)
    (digests : ∀ bytes, (pub.digest bytes).size = 32)
    (payload : ∀ c key most, pub.ops[c]? = some (.bounded key most) →
      (Golomb.encode pub.layout.terminal.params
        (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size ≤ most ∧
      (Golomb.encode pub.layout.terminal.params
        (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size < 2 ^ 32) :
    Fit30 r pub wires (fun _ => 0) (fun _ => 0) :=
  ⟨fun _ _ _ _ _ _ => by positivity, fun _ _ _ _ => by norm_num, digests, payload⟩

/-- The digest of 32 zero bytes has 32 bytes for each input. -/
theorem size_zero32 (bytes : ByteArray) :
    ((fun _ : ByteArray => ByteArray.mk (Array.replicate 32 0)) bytes).size = 32 := rfl

/-- The replay of the bytes of `bytesOf30`, after a run without a stop before the reading
operation `c`, reads at its counter the message with the datum `datum30` of the wire message and
the nonces of the stage of `c`: the message fits the operation, and the bytes that the step absorbs
are `Encode.write` of it. -/
theorem stateBefore_bytesOf30 {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}
    (fit : Fit30 r pub wires work respond) {c : ℕ} {op : Op} (at_ : pub.ops[c]? = some op)
    (reading : op.reads = true)
    (before : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok ()) :
    ∃ m, (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray[(stateBefore
        pub (encodeProof pub.ops
          (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
        c).next]? = some m ∧
      m.data = datum30 r pub (wires (stageAt pub.ops.toList c)) (work (stageAt pub.ops.toList c))
        (respond (stageAt pub.ops.toList c)) op ∧
      Encode.fits op m = true ∧
      (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray).extract
        m.offset (m.offset + m.size) = Encode.write op m :=
  stateBefore_honestData pub (dataFit_bytesOf30 fit) at_ reading before

/-- The step of the reading operation `c` on the bytes of `bytesOf30`, after a run without a stop
up to and with `c`, stores the datum `datum30` of the wire message and the nonces of the stage of
`c` in the core of the state. -/
theorem core_bytesOf30 {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}
    (fit : Fit30 r pub wires work respond) {c : ℕ} {op : Op} (at_ : pub.ops[c]? = some op)
    (reading : op.reads = true)
    (ran : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take (c + 1)) (channelStart pub)).1 = .ok ()) :
    core (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
        (c + 1)) =
      store op (datum30 r pub (wires (stageAt pub.ops.toList c)) (work (stageAt pub.ops.toList c))
          (respond (stageAt pub.ops.toList c)) op)
        (core (stateBefore pub (encodeProof pub.ops
          (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
          (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
          c)) :=
  core_honestData pub (dataFit_bytesOf30 fit) at_ reading ran

/-- The elements of `exts30` map back to the elements of the wire message under `Ext.into`. -/
theorem into_exts30 (wire : Key30.Wire r E) (key : Key) (count : ℕ) :
    (exts30 r pub wire key count).toList.map (Ext.into (E := E)) =
      (List.range count).map (extRow30 r pub wire key count) := by
  apply List.ext_getElem (by simp [exts30])
  intro i inside _
  simp [exts30, into_extOf]

/-- After the step of `.fields key count` at `c` on the bytes of `bytesOf30`, the state has the
canonical words of `fieldRows30` of the wire message of the stage of `c` at `key`. -/
theorem fields_bytesOf30 {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}
    (fit : Fit30 r pub wires work respond) {c : ℕ} {key : Key} {count : ℕ}
    (at_ : pub.ops[c]? = some (.fields key count))
    (ran : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take (c + 1)) (channelStart pub)).1 = .ok ()) :
    (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
        (c + 1)).fields.get? key =
      some (ringWords (fieldRows30 r (wires (stageAt pub.ops.toList c)).data key).1
        (fieldRows30 r (wires (stageAt pub.ops.toList c)).data key).2 count) := by
  have cored := congrArg Core.fields (core_bytesOf30 fit at_ rfl ran)
  have entry := congrFun cored key
  simp only [core, store, datum30, Function.update_self] at entry
  exact entry

/-- After the step of `.exts key count` at `c` on the bytes of `bytesOf30`, the recorded values of
`key` end with `exts30` of the wire message of the stage of `c`. -/
theorem recorded_bytesOf30 {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}
    (fit : Fit30 r pub wires work respond) {c : ℕ} {key : Key} {count : ℕ}
    (at_ : pub.ops[c]? = some (.exts key count))
    (ran : (runFrom pub (encodeProof pub.ops
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
      (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray
      (pub.ops.zipIdx.toList.take (c + 1)) (channelStart pub)).1 = .ok ()) :
    recordedIn (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
        (c + 1)) key =
      recordedIn (stateBefore pub (encodeProof pub.ops
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray)
        (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond)).toArray pub.ops
        c) key ++ exts30 r pub (wires (stageAt pub.ops.toList c)) key count := by
  have cored := congrArg Core.recorded (core_bytesOf30 fit at_ rfl ran)
  have entry := congrFun cored key
  simp only [core, store, datum30, Function.update_self] at entry
  exact entry

end Data

end NightstreamFPrime.Spec.Compression.Akita.Replay
