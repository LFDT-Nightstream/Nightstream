import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Facts
import NightstreamFPrime.Spec.Compression.Akita.Replay.Path30Final

/-! The read-backs of `note30` on the bytes of given wire messages of a row of `key30.aks` (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 9 with (136) and
Section 10.3).

- `stateBefore_held`: a key that no operation from `c` to `c'` writes has the same values before
  `c` and before `c'`, also after a stop. `read_limitAt`: an operation of the stage `k` is before
  `limitAt k`.
- `fieldBacks30`, `backFits30`, `fieldBacks30_of`: the closed table of the `.fields` operations
  that `note30` reads, each with its stage and the index of the state of `note30` that reads it:
  the opening payloads of the levels 0 to 6 and the commitments of the levels 1 to 6 on the state
  before the `fused.end` of the level of the claim, and the sent blocks of `t` and `e` on the state
  before the terminal. No operation between the two indices writes the key.
- `fields_back30`: on the bytes of `bytesOf30`, after a run with no stop before `limitAt k`, the
  state of `note30` has the words of the wire message of the stage `k` at the key.
  `payload_back30`: `payloadOf` reads the payload of the wire message back from them.
- `openPayload30₀_back` to `openPayload30₆_back`, `commit30₁_back` to `commit30₆_back`,
  `commits30₁_back`: the opening payloads and the commitments of `note30` are those of the wire
  messages of their stages 0, 2, 86, 88, 166, 167, 236, 237, 319, 320, 398, 399 and 492.
  `commits30₀_of`: the commitment of the setup prefix is the one of `Registered30`.
  `state30_back`, `partials30_back`: the state and the partials of the terminal are those of the
  wire messages 493 and 586, when `tLast` and `eLast` are their last blocks. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Held

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- A key that no operation from `c` to `c' ≥ c` writes has the same recorded values, field
message, integer and bytes before `c` and before `c'`, also after a stop. -/
theorem stateBefore_held (ops : Array Op) {c c' : ℕ} (le : c ≤ c') {key : Key}
    (free : ∀ y ∈ (ops.zipIdx.toList.take c').drop c, key ∉ y.1.writes) :
    recordedIn (stateBefore pub proof messages ops c') key =
        recordedIn (stateBefore pub proof messages ops c) key ∧
      (stateBefore pub proof messages ops c').fields.get? key =
        (stateBefore pub proof messages ops c).fields.get? key ∧
      (stateBefore pub proof messages ops c').integers.get? key =
        (stateBefore pub proof messages ops c).integers.get? key ∧
      (stateBefore pub proof messages ops c').derived.bytes.get? key =
        (stateBefore pub proof messages ops c).derived.bytes.get? key := by
  have cut : ops.zipIdx.toList.take c' =
      ops.zipIdx.toList.take c ++ (ops.zipIdx.toList.take c').drop c := by
    conv_lhs => rw [← List.take_append_drop c (ops.zipIdx.toList.take c')]
    rw [List.take_take, Nat.min_eq_left le]
  unfold stateBefore
  rw [cut, runFrom_append]
  rcases runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub) with
    ⟨_ | _, s₁⟩
  · exact ⟨rfl, rfl, rfl, rfl⟩
  · exact (runFrom_grows pub proof messages _ s₁).same key fun inside => by
      obtain ⟨y, member, found⟩ := List.mem_flatMap.mp inside
      exact free y member found

end Held

/-- An operation of the stage `k` is before `limitAt k`. -/
theorem read_limitAt (ops : List Op) {c : ℕ} {op : Op} (at_ : ops[c]? = some op) :
    c + 1 ≤ limitAt ops (stageAt ops c) :=
  le_limitAt ops _ (List.getElem?_eq_some_iff.mp at_).1 fun _ lt _ _ _ =>
    stageAt_mono ops (Nat.le_of_lt_succ lt)

theorem erase_fields {op : Op} {key : Key} {count : ℕ} (same : op.erase = .fields key count) :
    op = .fields key count := by
  cases op <;> first | (cases same; rfl) | cases same

theorem erase_exts {op : Op} {key : Key} {count : ℕ} (same : op.erase = .exts key count) :
    op = .exts key count := by
  cases op <;> first | (cases same; rfl) | cases same

theorem erase_bounded {op : Op} {key : Key} {most : ℕ} (same : op.erase = .bounded key most) :
    ∃ most', op = .bounded key most' := by
  cases op <;> first | (cases same; exact ⟨_, rfl⟩) | cases same

/-- The ring elements of a sent block of `t` or `e` from the canonical words of `ringWords`, when
its words are among the `count` words. -/
theorem toRq_ring_ringWords {d : ℕ} [NeZero d] (v : ℕ → Rq d) {count i : ℕ}
    (fits : d * (i + 1) ≤ count) : Poly.toRq d (Poly.ring d (ringWords d v count) i) = v i := by
  have positive : 0 < d := Nat.pos_of_ne_zero (NeZero.ne d)
  refine ext_coeff fun k small => ?_
  rw [Poly.toRq_ring_coeff _ _ small]
  have inside : i * d + k < count := by rw [Nat.mul_succ] at fits; rw [Nat.mul_comm]; omega
  have div : (i * d + k) / d = i := by
    rw [Nat.mul_comm, Nat.mul_add_div positive, Nat.div_eq_of_lt small, Nat.add_zero]
  have mod : (i * d + k) % d = k := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt small]
  unfold Poly.get
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem (by rw [size_ringWords]; exact inside),
    Option.getD_some]
  simp only [ringWords, Array.getElem_ofFn, div, mod]
  rw [toZq_fqOf, coeffOf, dite_eq_right (NeZero.ne d)]

section Table

/-- The least count of the words of the read-backs of the terminal: the 4 sent blocks of `t`
(`8·64` words each) and of `e` (64 words each). -/
def fieldsNeed30 (key : Key) : ℕ :=
  match key.level, key.site with
  | 6, "terminal_t" => 2048
  | 7, "terminal.e" => 256
  | _, _ => 0

/-- The check of one read-back on the skeleton of `layout30 r`: the operation `c` is
`.fields key count` with `fieldsNeed30 key ≤ count` in the stage `k`, and no operation from `c + 1`
to `target` writes `key`. -/
def backFits30 (r : Key30.Row) (c : ℕ) (key : Key) (k target : ℕ) : Bool :=
  match (skeleton (layout30 r 0 0))[c]? with
  | some (.fields key' count) => decide (key' = key) && decide (fieldsNeed30 key ≤ count) &&
      decide (stageAt (skeleton (layout30 r 0 0)) c = k) &&
      heldOn (layout30 r 0 0) (c + 1) target [key]
  | _ => false

/-- The `.fields` operations that `note30` reads `(c, key, k, target)`: the operation `c` of the
stage `k`, and the index `target` of the state of `note30` that reads it. The opening payload of
the claim of each level and the commitment of the next level are on the state before the
`fused.end` of the level of the claim; the sent blocks of `t` and `e` are on the state before the
terminal. -/
def fieldBacks30 (r : Key30.Row) : List (ℕ × Key × ℕ × ℕ) :=
  [(7, ⟨0, "opening_payload", none⟩, 0, fusedIndex (layout30 r 0 0) 0),
    (15, ⟨0, "next_witness", none⟩, 2, fusedIndex (layout30 r 0 0) 1),
    (280, ⟨1, "opening_payload", none⟩, 86, fusedIndex (layout30 r 0 0) 1),
    (287, ⟨1, "next_witness", none⟩, 88, fusedIndex (layout30 r 0 0) 2),
    (530, ⟨2, "opening_payload", none⟩, 166, fusedIndex (layout30 r 0 0) 2),
    (534, ⟨2, "next_witness", none⟩, 167, fusedIndex (layout30 r 0 0) 3),
    (750, ⟨3, "opening_payload", none⟩, 236, fusedIndex (layout30 r 0 0) 3),
    (754, ⟨3, "next_witness", none⟩, 237, fusedIndex (layout30 r 0 0) 4),
    (1014, ⟨4, "opening_payload", none⟩, 319, fusedIndex (layout30 r 0 0) 4),
    (1018, ⟨4, "next_witness", none⟩, 320, fusedIndex (layout30 r 0 0) 5),
    (1266, ⟨5, "opening_payload", none⟩, 398, fusedIndex (layout30 r 0 0) 5),
    (1270, ⟨5, "next_witness", none⟩, 399, fusedIndex (layout30 r 0 0) 6),
    (1568, ⟨6, "opening_payload", none⟩, 492, fusedIndex (layout30 r 0 0) 6),
    (1572, ⟨6, "terminal_t", none⟩, 493, 1877),
    (1871, ⟨7, "terminal.e", none⟩, 586, 1877)]

theorem fieldBacks30_w26 :
    (fieldBacks30 Key30.w26).all (fun x => backFits30 Key30.w26 x.1 x.2.1 x.2.2.1 x.2.2.2) =
      true := by
  decide +kernel

theorem fieldBacks30_w27 :
    (fieldBacks30 Key30.w27).all (fun x => backFits30 Key30.w27 x.1 x.2.1 x.2.2.1 x.2.2.2) =
      true := by
  decide +kernel

theorem fieldBacks30_of {r : Key30.Row} (member : r ∈ Key30.rows) :
    (fieldBacks30 r).all (fun x => backFits30 r x.1 x.2.1 x.2.2.1 x.2.2.2) = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact fieldBacks30_w26
  · exact fieldBacks30_w27

/-- A site of a reading operation `.exts` whose elements are single elements of the cell 0 of the
wire message (`extRow30`, `cellIndex30`). -/
def singleSite (site : String) : Bool :=
  !(site.endsWith ".round") && !(site.endsWith ".children") && site != "tensor.partials" &&
    site != "norm.virtual_evaluations" && site != "range.image" &&
    site != "stage3.setup_claim" && site != "stage3.round"

/-- The check of one first-value read-back on the skeleton of `layout30 r`: the operation `c` is
`.exts key count` with `1 ≤ count` in the stage `k`, its site is `singleSite`, and no other
operation before `target` writes `key`. -/
def extFits30 (r : Key30.Row) (c : ℕ) (key : Key) (k target : ℕ) : Bool :=
  match (skeleton (layout30 r 0 0))[c]? with
  | some (.exts key' count) => decide (key' = key) && decide (1 ≤ count) &&
      decide (stageAt (skeleton (layout30 r 0 0)) c = k) && singleSite key.site &&
      frees ((skeleton (layout30 r 0 0)).zipIdx.take c) [key] [] &&
      heldOn (layout30 r 0 0) (c + 1) target [key]
  | _ => false

/-- The `.exts` operations whose first value `note30` reads `(c, key, k, target)`: the values of
the two claims of level 1, the values of the claims of the levels 2 and 3, the final claims of the
tensor reductions of the levels 4 to 6 and of the terminal. -/
def extBacks30 (r : Key30.Row) : List (ℕ × Key × ℕ × ℕ) :=
  [(200, ⟨0, "witness_evaluation", none⟩, 63, fusedIndex (layout30 r 0 0) 0),
    (274, ⟨0, "stage3.prefix_evaluation", none⟩, 86, fusedIndex (layout30 r 0 0) 0),
    (526, ⟨1, "witness_evaluation", none⟩, 166, fusedIndex (layout30 r 0 0) 1),
    (746, ⟨2, "witness_evaluation", none⟩, 236, fusedIndex (layout30 r 0 0) 2),
    (1011, ⟨4, "tensor.final_claims", none⟩, 319, fusedIndex (layout30 r 0 0) 4),
    (1263, ⟨5, "tensor.final_claims", none⟩, 398, fusedIndex (layout30 r 0 0) 5),
    (1565, ⟨6, "tensor.final_claims", none⟩, 492, fusedIndex (layout30 r 0 0) 6),
    (1868, ⟨7, "tensor.final_claims", none⟩, 586, 1877)]

theorem extBacks30_w26 :
    (extBacks30 Key30.w26).all (fun x => extFits30 Key30.w26 x.1 x.2.1 x.2.2.1 x.2.2.2) =
      true := by
  decide +kernel

theorem extBacks30_w27 :
    (extBacks30 Key30.w27).all (fun x => extFits30 Key30.w27 x.1 x.2.1 x.2.2.1 x.2.2.2) =
      true := by
  decide +kernel

theorem extBacks30_of {r : Key30.Row} (member : r ∈ Key30.rows) :
    (extBacks30 r).all (fun x => extFits30 r x.1 x.2.1 x.2.2.1 x.2.2.2) = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact extBacks30_w26
  · exact extBacks30_w27

/-- The payload of `z`: the operation 1876 of the skeleton of `layout30 r` is the `.bounded`
operation of `terminal.z` of the level 7, in the stage 587. -/
def zFits30 (r : Key30.Row) : Bool :=
  match (skeleton (layout30 r 0 0))[1876]? with
  | some (Op.bounded key _) => decide (key = ⟨7, "terminal.z", none⟩) &&
      decide (stageAt (skeleton (layout30 r 0 0)) 1876 = 587)
  | _ => false

theorem zFits30_w26 : zFits30 Key30.w26 = true := by decide +kernel

theorem zFits30_w27 : zFits30 Key30.w27 = true := by decide +kernel

theorem zFits30_of {r : Key30.Row} (member : r ∈ Key30.rows) : zFits30 r = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact zFits30_w26
  · exact zFits30_w27

end Table

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ}

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

section Fields

/-- On the bytes of `bytesOf30`, after a run with no stop before `limitAt k`, the state of the
read-back `(c, key, k, target)` of `fieldBacks30` has the words of `fieldRows30` of the wire
message `k` at `key`, with the count of the operation `c`. -/
theorem fields_back30 (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (fit : Fit30 r pub wires work respond) {c : ℕ} {key : Key} {k target : ℕ}
    (listed : (c, key, k, target) ∈ fieldBacks30 r) (ran : ranTo k) :
    ∃ count, pub.ops[c]? = some (.fields key count) ∧ fieldsNeed30 key ≤ count ∧
      (stateBefore pub placedProof placedMsgs pub.ops target).fields.get? key =
        some (ringWords (fieldRows30 r (wires k).data key).1
          (fieldRows30 r (wires k).data key).2 count) := by
  have checked : backFits30 r c key k target = true :=
    List.all_eq_true.mp (fieldBacks30_of member) _ listed
  unfold backFits30 at checked
  split at checked
  next key' count found =>
    rw [Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true] at checked
    obtain ⟨⟨⟨same, need⟩, staged⟩, held⟩ := checked
    rw [of_decide_eq_true same] at found
    have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.fields key count) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain rfl : op = .fields key count := erase_fields erasedOp
    have stage : stageAt pub.ops.toList c = k := by
      rw [← stageAt_erase, erased]
      exact of_decide_eq_true staged
    have limit := read_limitAt pub.ops.toList (c := c) (by rw [Array.getElem?_toList]; exact at_)
    rw [stage] at limit
    have ran' := runFrom_take_ok pub _ _ _ (c + 1) _ ran
    rw [List.take_take, Nat.min_eq_left limit] at ran'
    have stored := fields_bytesOf30 fit at_ ran'
    rw [stage] at stored
    unfold heldOn at held
    obtain ⟨le, free⟩ := Bool.and_eq_true_iff.mp held
    have kept := (stateBefore_held pub placedProof placedMsgs pub.ops (of_decide_eq_true le)
      (frees_writes (joined_frees erased target (c + 1) [key] [] free) List.mem_cons_self)).2.1
    exact ⟨count, at_, of_decide_eq_true need, kept.trans stored⟩
  next => cases checked

/-- `payloadOf` reads the payload `p` of the wire message `k` back from the state of the read-back
`(c, key, k, target)`, when `fieldRows30` of `key` is the payload `p`. -/
theorem payload_back30 (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (fit : Fit30 r pub wires work respond) {c : ℕ} {key : Key} {k target : ℕ}
    (listed : (c, key, k, target) ∈ fieldBacks30 r) (ran : ranTo k) {chain : Option ChainShape}
    {d n : ℕ} [NeZero d] {p : Payload d n chain}
    (rows : fieldRows30 r (wires k).data key = payloadRows chain d n p)
    (size : payloadNeed30 r key = payloadSize d n chain) :
    payloadOf chain d n (((stateBefore pub placedProof placedMsgs pub.ops target).fields.get?
      key).getD #[]) = p := by
  obtain ⟨count, at_, -, held⟩ := fields_back30 member erased fit listed ran
  have need := payloads30 member erased at_
  rw [held, Option.getD_some, rows]
  exact payloadOf_rows chain p (by rw [← size]; exact need)

omit [Degree2 E] in
/-- `extRow30` of a reading operation of a `singleSite` is the element of the cell 0. -/
theorem extRow30_single (wire : Key30.Wire r E) {key : Key} (single : singleSite key.site = true)
    (count i : ℕ) : extRow30 r pub wire key count i = (wire.cells 0).message E := by
  unfold singleSite at single
  rw [Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true,
    Bool.and_eq_true] at single
  obtain ⟨⟨⟨⟨⟨⟨round, children⟩, partials⟩, virtual⟩, image⟩, setup⟩, stage3⟩ := single
  have index : cellIndex30 key = 0 := by
    unfold cellIndex30
    rw [ite_eq_right (by rintro (h | h); exacts [bne_iff_ne.mp setup h, bne_iff_ne.mp partials h]),
      ite_eq_right (by rintro ⟨h, -⟩; exact bne_iff_ne.mp stage3 h)]
  unfold extRow30
  rw [index, ite_eq_right (by intro h; rw [h] at round; exact absurd round (by decide)),
    ite_eq_right (by intro h; rw [h] at children; exact absurd children (by decide)),
    ite_eq_right (bne_iff_ne.mp partials), ite_eq_right (bne_iff_ne.mp virtual),
    ite_eq_right (by rintro ⟨h, -⟩; exact bne_iff_ne.mp image h), cellAt30, dite_eq_left (by decide)]
  rfl

/-- On the bytes of `bytesOf30`, after a run with no stop before `limitAt k`, the first value of
the read-back `(c, key, k, target)` of `extBacks30` on its state is the element of the cell 0 of
the wire message `k`. -/
theorem exts_back30 (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (fit : Fit30 r pub wires work respond) {c : ℕ} {key : Key} {k target : ℕ}
    (listed : (c, key, k, target) ∈ extBacks30 r) (ran : ranTo k) :
    ((firstIn (stateBefore pub placedProof placedMsgs pub.ops target) key).into : E) =
      ((wires k).cells 0).message E := by
  have checked : extFits30 r c key k target = true :=
    List.all_eq_true.mp (extBacks30_of member) _ listed
  unfold extFits30 at checked
  split at checked
  next key' count found =>
    rw [Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true,
      Bool.and_eq_true] at checked
    obtain ⟨⟨⟨⟨⟨same, one⟩, staged⟩, single⟩, fresh⟩, held⟩ := checked
    rw [of_decide_eq_true same] at found
    have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.exts key count) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain rfl : op = .exts key count := erase_exts erasedOp
    have stage : stageAt pub.ops.toList c = k := by
      rw [← stageAt_erase, erased]
      exact of_decide_eq_true staged
    have limit := read_limitAt pub.ops.toList (c := c) (by rw [Array.getElem?_toList]; exact at_)
    rw [stage] at limit
    have ran' := runFrom_take_ok pub _ _ _ (c + 1) _ ran
    rw [List.take_take, Nat.min_eq_left limit] at ran'
    have stored := recorded_bytesOf30 fit at_ ran'
    rw [stage, recorded_fresh pub placedProof placedMsgs pub.ops
      (frees_writes (joined_frees_take erased c [key] [] fresh) List.mem_cons_self),
      Array.empty_append] at stored
    unfold heldOn at held
    obtain ⟨le, free⟩ := Bool.and_eq_true_iff.mp held
    have kept := (stateBefore_held pub placedProof placedMsgs pub.ops (of_decide_eq_true le)
      (frees_writes (joined_frees erased target (c + 1) [key] [] free) List.mem_cons_self)).1
    have positive : 0 < count := of_decide_eq_true one
    unfold firstIn
    rw [kept, stored, exts30, Array.getElem?_eq_getElem (by rw [Array.size_ofFn]; exact positive),
      Array.getElem_ofFn, Option.getD_some, into_extOf, extRow30_single _ single]
  next => cases checked

/-- After the step of `.bounded key most` at `c` on the bytes of `bytesOf30`, the state has
`Golomb.encode` of `zOf30` of the wire message of the stage of `c` at `key`. -/
theorem bounded_bytesOf30 (fit : Fit30 r pub wires work respond) {c : ℕ} {key : Key} {most : ℕ}
    (at_ : pub.ops[c]? = some (.bounded key most))
    (ran : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take (c + 1))
      (channelStart pub)).1 = .ok ()) :
    (stateBefore pub placedProof placedMsgs pub.ops (c + 1)).derived.bytes.get? key =
      some (Golomb.encode pub.layout.terminal.params
        (zOf30 r (wires (stageAt pub.ops.toList c)).data)) := by
  have cored := congrArg Core.bytes (core_bytesOf30 fit at_ rfl ran)
  have entry := congrFun cored key
  simp only [core, store, datum30, Function.update_self] at entry
  exact entry

end Fields

omit [Field E] [Algebra Zq E] [Degree2 E] in
theorem fused30_index {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice) (ℓ : ℕ) :
    fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
  rw [layout, fusedIndex30]

variable (member : r ∈ Key30.rows) {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops) (fit : Fit30 r pub wires work respond)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
include member layout scripted fit

section Payloads

/-- The opening payload of the root claim of `note30` is the one of the wire message 0. -/
theorem openPayload30₀_back (ran : ranTo 0) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim.openPayload =
      (wires 0).data.claim.openPayload := by
  have : NeZero (Key30.root r).openDegree := ⟨by show (256 : ℕ) ≠ 0; decide⟩
  show payloadOf (Key30.root r).chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 0)).fields.get? ⟨0, "opening_payload", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 0) rfl)
    ran rfl rfl

/-- The commitment of the witness of level 1 of `note30` is the one of the wire message 2. -/
theorem commit30₁_back (ran : ranTo 2) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commit₁ = (wires 2).data.commit₁ := by
  have : NeZero ((Key30.level₁ r).shape 1).outerDegree := ⟨by show (256 : ℕ) ≠ 0; decide⟩
  show payloadOf ((Key30.level₁ r).shape 1).chain _ _ (((stateBefore pub placedProof placedMsgs
    pub.ops (fusedIndex pub.layout 1)).fields.get? ⟨0, "next_witness", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 1) rfl)
    ran rfl rfl

/-- The commitment of the group 1 of level 1 of `note30` is the one of the wire message 2. -/
theorem commits30₁_back (ran : ranTo 2) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commits 1 =
      (wires 2).data.commit₁ :=
  commit30₁_back member layout scripted fit tLast eLast ran

omit member layout scripted fit in
/-- The commitment of the setup prefix of `note30` is the one of `Registered30`. -/
theorem commits30₀_of (registered : Registered30 r pub) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commits 0 =
      (commit (Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape 0))
        (flat30 pub)).1 :=
  registered

/-- The opening payload of the claim of level 1 of `note30` is the one of the wire message 86. -/
theorem openPayload30₁_back (ran : ranTo 86) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₁.openPayload =
      (wires 86).data.claim₁.openPayload := by
  have : NeZero (Key30.level₁ r).openDegree := ⟨by show (256 : ℕ) ≠ 0; decide⟩
  show payloadOf (Key30.level₁ r).chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 1)).fields.get? ⟨1, "opening_payload", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 2) rfl)
    ran rfl rfl

/-- The commitment of level 2 of `note30` is the one of the wire message 88. -/
theorem commit30₂_back (ran : ranTo 88) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commit₂ = (wires 88).data.commit₂ := by
  have : NeZero (Key30.level₂ r).shape.outerDegree := ⟨by show (128 : ℕ) ≠ 0; decide⟩
  show payloadOf (Key30.level₂ r).shape.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 2)).fields.get? ⟨1, "next_witness", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 3) rfl)
    ran rfl rfl

/-- The opening payload of the claim of level 2 of `note30` is the one of the wire message 166. -/
theorem openPayload30₂_back (ran : ranTo 166) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₂.openPayload =
      (wires 166).data.claim₂.openPayload := by
  have : NeZero (Key30.level₂ r).opening.openDegree := ⟨by show (128 : ℕ) ≠ 0; decide⟩
  show payloadOf (Key30.level₂ r).opening.chain _ _ (((stateBefore pub placedProof placedMsgs
    pub.ops (fusedIndex pub.layout 2)).fields.get? ⟨2, "opening_payload", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 4) rfl)
    ran rfl rfl

/-- The commitment of level 3 of `note30` is the one of the wire message 167. -/
theorem commit30₃_back (ran : ranTo 167) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commit₃ =
      (wires 167).data.commit₃ := by
  have : NeZero (Key30.level₃ r).shape.outerDegree := ⟨by show (128 : ℕ) ≠ 0; decide⟩
  show payloadOf (Key30.level₃ r).shape.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 3)).fields.get? ⟨2, "next_witness", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 5) rfl)
    ran rfl rfl

/-- The opening payload of the claim of level 3 of `note30` is the one of the wire message 236. -/
theorem openPayload30₃_back (ran : ranTo 236) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₃.openPayload =
      (wires 236).data.claim₃.openPayload := by
  have : NeZero (Key30.level₃ r).opening.openDegree := ⟨by show (128 : ℕ) ≠ 0; decide⟩
  show payloadOf (Key30.level₃ r).opening.chain _ _ (((stateBefore pub placedProof placedMsgs
    pub.ops (fusedIndex pub.layout 3)).fields.get? ⟨3, "opening_payload", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 6) rfl)
    ran rfl rfl

/-- The commitment of level 4 of `note30` is the one of the wire message 237. -/
theorem commit30₄_back (ran : ranTo 237) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commit₄ =
      (wires 237).data.commit₄ := by
  have : NeZero Key30.level₄.shape.outerDegree := ⟨by decide⟩
  show payloadOf Key30.level₄.shape.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 4)).fields.get? ⟨3, "next_witness", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 7) rfl)
    ran rfl rfl

/-- The opening payload of the claim of level 4 of `note30` is the one of the wire message 319. -/
theorem openPayload30₄_back (ran : ranTo 319) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₄.openPayload =
      (wires 319).data.claim₄.openPayload := by
  have : NeZero Key30.level₄.opening.openDegree := ⟨by decide⟩
  show payloadOf Key30.level₄.opening.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 4)).fields.get? ⟨4, "opening_payload", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 8) rfl)
    ran rfl rfl

/-- The commitment of level 5 of `note30` is the one of the wire message 320. -/
theorem commit30₅_back (ran : ranTo 320) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commit₅ =
      (wires 320).data.commit₅ := by
  have : NeZero Key30.level₅.shape.outerDegree := ⟨by decide⟩
  show payloadOf Key30.level₅.shape.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 5)).fields.get? ⟨4, "next_witness", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 9) rfl)
    ran rfl rfl

/-- The opening payload of the claim of level 5 of `note30` is the one of the wire message 398. -/
theorem openPayload30₅_back (ran : ranTo 398) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₅.openPayload =
      (wires 398).data.claim₅.openPayload := by
  have : NeZero Key30.level₅.opening.openDegree := ⟨by decide⟩
  show payloadOf Key30.level₅.opening.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 5)).fields.get? ⟨5, "opening_payload", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 10) rfl)
    ran rfl rfl

/-- The commitment of level 6 of `note30` is the one of the wire message 399. -/
theorem commit30₆_back (ran : ranTo 399) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).commit₆ =
      (wires 399).data.commit₆ := by
  have : NeZero Key30.level₆.shape.outerDegree := ⟨by decide⟩
  show payloadOf Key30.level₆.shape.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 6)).fields.get? ⟨5, "next_witness", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 11) rfl)
    ran rfl rfl

/-- The opening payload of the claim of level 6 of `note30` is the one of the wire message 492. -/
theorem openPayload30₆_back (ran : ranTo 492) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₆.openPayload =
      (wires 492).data.claim₆.openPayload := by
  have : NeZero Key30.level₆.opening.openDegree := ⟨by decide⟩
  show payloadOf Key30.level₆.opening.chain _ _ (((stateBefore pub placedProof placedMsgs pub.ops
    (fusedIndex pub.layout 6)).fields.get? ⟨6, "opening_payload", none⟩).getD #[]) = _
  rw [fused30_index layout]
  exact payload_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 12) rfl)
    ran rfl rfl

end Payloads

section Terminal

/-- The state `t` of the terminal of `note30` is the one of the wire message 493, when `tLast` is
its last block. -/
theorem state30_back (ran : ranTo 493) (last : tLast = lastRows30 r (wires 493).data) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).state = (wires 493).data.state := by
  have erased := erased30 layout scripted
  obtain ⟨count, -, need, held⟩ := fields_back30 member erased fit
    (List.mem_of_getElem? (i := 13) rfl) ran
  have need' : 2048 ≤ count := need
  have size : pub.ops.size - 1 = 1877 := by rw [size_skeleton erased, skeleton30_length member]
  have rows : fieldRows30 r (wires 493).data ⟨6, "terminal_t", none⟩ =
      ⟨Key30.terminal.innerDegree, fun j =>
        if h : j / Key30.terminal.innerRank < Key30.terminal.blocks ∧
            j % Key30.terminal.innerRank < Key30.terminal.innerRank
        then (wires 493).data.state ⟨j / Key30.terminal.innerRank, h.1⟩
          ⟨j % Key30.terminal.innerRank, h.2⟩
        else 0⟩ := rfl
  rw [rows] at held
  dsimp only at held
  funext i j
  have hj : (j : ℕ) < 8 := j.isLt
  show stateOf Key30.terminal (terminalMessagesIn (stateBefore pub placedProof placedMsgs pub.ops
    (pub.ops.size - 1)) 7) tLast i j = _
  unfold stateOf
  split_ifs with small
  · have hi : (i : ℕ) < 4 := small
    show Poly.toRq Key30.terminal.innerDegree (Poly.ring Key30.terminal.innerDegree
      (((stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1)).fields.get?
        ⟨6, "terminal_t", none⟩).getD #[]) (i * Key30.terminal.innerRank + j)) = _
    rw [size, held, Option.getD_some,
      toRq_ring_ringWords _ (by show 64 * (↑i * 8 + ↑j + 1) ≤ count; omega)]
    have div : (↑i * Key30.terminal.innerRank + ↑j) / Key30.terminal.innerRank = (i : ℕ) := by
      show (↑i * 8 + ↑j) / 8 = (i : ℕ)
      omega
    have mod : (↑i * Key30.terminal.innerRank + ↑j) % Key30.terminal.innerRank = (j : ℕ) := by
      show (↑i * 8 + ↑j) % 8 = (j : ℕ)
      omega
    rw [dite_eq_left ⟨by rw [div]; exact i.isLt, by rw [mod]; exact j.isLt⟩]
    congr 1
    · exact Fin.ext div
    · exact Fin.ext mod
  · have top : (i : ℕ) = Key30.terminal.blocks - 1 := by have := i.isLt; omega
    rw [last]
    unfold lastRows30
    rw [dite_eq_left ⟨by decide, j.isLt⟩]
    congr 1
    exact Fin.ext top.symm

/-- The partials `e` of the terminal of `note30` are those of the wire message 586, when `eLast`
is their last block. -/
theorem partials30_back (ran : ranTo 586) (last : eLast = lastPartial30 r (wires 586).data) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).partials =
      (wires 586).data.partials := by
  have erased := erased30 layout scripted
  obtain ⟨count, -, need, held⟩ := fields_back30 member erased fit
    (List.mem_of_getElem? (i := 14) rfl) ran
  have need' : 256 ≤ count := need
  have size : pub.ops.size - 1 = 1877 := by rw [size_skeleton erased, skeleton30_length member]
  have rows : fieldRows30 r (wires 586).data ⟨7, "terminal.e", none⟩ =
      ⟨Key30.terminal.innerDegree, fun j =>
        if h : j < Key30.terminal.blocks then (wires 586).data.partials ⟨j, h⟩ else 0⟩ := rfl
  rw [rows] at held
  dsimp only at held
  funext i
  show partialsOf Key30.terminal (terminalMessagesIn (stateBefore pub placedProof placedMsgs
    pub.ops (pub.ops.size - 1)) 7) eLast i = _
  unfold partialsOf
  split_ifs with small
  · have hi : (i : ℕ) < 4 := small
    show Poly.toRq Key30.terminal.innerDegree (Poly.ring Key30.terminal.innerDegree
      (((stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1)).fields.get?
        ⟨7, "terminal.e", none⟩).getD #[]) i) = _
    rw [size, held, Option.getD_some,
      toRq_ring_ringWords _ (by show 64 * (↑i + 1) ≤ count; omega)]
    rw [dite_eq_left i.isLt]
  · have top : (i : ℕ) = Key30.terminal.blocks - 1 := by have := i.isLt; omega
    rw [last]
    unfold lastPartial30
    rw [dite_eq_left (by decide)]
    congr 1
    exact Fin.ext top.symm

end Terminal

section Values

/-- The value of the claim of the setup prefix of level 1 of `note30` (`s_{ρ_S}`) is the element of
the cell 0 of the wire message 86. -/
theorem values30₀_back (ran : ranTo 86) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).values 0 =
      ((wires 86).cells 0).message E := by
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 0))
    ⟨0, "stage3.prefix_evaluation", none⟩).into = _
  rw [fused30_index layout]
  exact exts_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 1) rfl) ran

/-- The value of the claim of the witness of level 1 of `note30` (`v_W`) is the element of the
cell 0 of the wire message 63. -/
theorem values30₁_back (ran : ranTo 63) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).values 1 =
      ((wires 63).cells 0).message E := by
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 0))
    ⟨0, "witness_evaluation", none⟩).into = _
  rw [fused30_index layout]
  exact exts_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 0) rfl) ran

/-- The value of the claim of level 2 of `note30` is the element of the cell 0 of the wire
message 166. -/
theorem value30₂_back (ran : ranTo 166) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₂.value =
      ((wires 166).cells 0).message E := by
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 1))
    ⟨1, "witness_evaluation", none⟩).into = _
  rw [fused30_index layout]
  exact exts_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 2) rfl) ran

/-- The value of the claim of level 3 of `note30` is the element of the cell 0 of the wire
message 236. -/
theorem value30₃_back (ran : ranTo 236) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₃.value =
      ((wires 236).cells 0).message E := by
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 2))
    ⟨2, "witness_evaluation", none⟩).into = _
  rw [fused30_index layout]
  exact exts_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 3) rfl) ran

/-- The value of the claim of level 4 of `note30` (the final claim of its tensor reduction) is the
element of the cell 0 of the wire message 319. -/
theorem value30₄_back (ran : ranTo 319) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₄.value =
      ((wires 319).cells 0).message E := by
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 4))
    ⟨4, "tensor.final_claims", none⟩).into = _
  rw [fused30_index layout]
  exact exts_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 4) rfl) ran

/-- The value of the claim of level 5 of `note30` is the element of the cell 0 of the wire
message 398. -/
theorem value30₅_back (ran : ranTo 398) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₅.value =
      ((wires 398).cells 0).message E := by
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 5))
    ⟨5, "tensor.final_claims", none⟩).into = _
  rw [fused30_index layout]
  exact exts_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 5) rfl) ran

/-- The value of the claim of level 6 of `note30` is the element of the cell 0 of the wire
message 492. -/
theorem value30₆_back (ran : ranTo 492) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).claim₆.value =
      ((wires 492).cells 0).message E := by
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 6))
    ⟨6, "tensor.final_claims", none⟩).into = _
  rw [fused30_index layout]
  exact exts_back30 member (erased30 layout scripted) fit (List.mem_of_getElem? (i := 6) rfl) ran

/-- The value of the statement of the terminal of `note30` (the final claim of its tensor
reduction) is the element of the cell 0 of the wire message 586. -/
theorem valueL30_back (ran : ranTo 586) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).statement.value =
      ((wires 586).cells 0).message E := by
  have erased := erased30 layout scripted
  have size : pub.ops.size - 1 = 1877 := by rw [size_skeleton erased, skeleton30_length member]
  show (firstIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1))
    ⟨7, "tensor.final_claims", none⟩).into = _
  rw [size]
  exact exts_back30 member erased fit (List.mem_of_getElem? (i := 7) rfl) ran

end Values

section Response

omit [Degree2 E] member layout scripted fit in
/-- `zSource` of the centered coefficients `zOf30` of the response of a note is the response. -/
theorem zSource_zOf30 (note : Key30.Note r E) :
    zSource Key30.terminal (zOf30 r note) = note.response := by
  funext xu
  obtain ⟨x, u⟩ := xu
  refine ext_coeff fun k small => ?_
  have hx : (x : ℕ) < 256 := x.isLt
  have hu : (u : ℕ) < 1 := u.isLt
  have hk : k < 64 := small
  have index : ((x : ℕ) * Key30.terminal.sourceDigits + u) * Key30.terminal.innerDegree + k =
      (x : ℕ) * 64 + k := by
    show ((x : ℕ) * 1 + u) * 64 + k = (x : ℕ) * 64 + k
    omega
  unfold zSource zRing
  rw [Poly.coeff_toRq _ small, Poly.get_ofFn _ small, Fq.toZq_ofInt, index]
  unfold zOf30
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem (by
      rw [Array.size_ofFn]
      show (x : ℕ) * 64 + k < 256 * 1 * 64
      omega),
    Array.getElem_ofFn, Option.getD_some]
  dsimp only
  rw [dite_eq_left (by
      show ((x : ℕ) * 64 + k) / 64 / 1 < 256 ∧ ((x : ℕ) * 64 + k) / 64 % 1 < 1
      omega),
    ZMod.coe_valMinAbs, coeffOf, dite_eq_right (NeZero.ne _)]
  congr 1
  · congr 1
    refine Prod.ext (Fin.ext ?_) (Fin.ext ?_)
    · show ((x : ℕ) * 64 + k) / 64 / 1 = x
      omega
    · show ((x : ℕ) * 64 + k) / 64 % 1 = u
      omega
  · show ((x : ℕ) * 64 + k) % 64 = k
    omega

/-- The response `z` of the terminal of `note30` is the one of the wire message 587, when the
centered coefficients of this response fit the Golomb code of the layout (`Golomb.Fits`). -/
theorem response30_back (ran : ranTo 587)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true) :
    (note30 (E := E) r pub placedProof placedMsgs tLast eLast).response =
      (wires 587).data.response := by
  have erased := erased30 layout scripted
  have size : pub.ops.size - 1 = 1876 + 1 := by
    rw [size_skeleton erased, skeleton30_length member]
  have checked := zFits30_of member
  unfold zFits30 at checked
  split at checked
  next key most found =>
    rw [Bool.and_eq_true] at checked
    obtain ⟨same, staged⟩ := checked
    rw [of_decide_eq_true same] at found
    have mapped : (pub.ops.toList.map Op.erase)[1876]? =
        some (.bounded ⟨7, "terminal.z", none⟩ most) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain ⟨most', rfl⟩ := erase_bounded erasedOp
    have stage : stageAt pub.ops.toList 1876 = 587 := by
      rw [← stageAt_erase, erased]
      exact of_decide_eq_true staged
    have limit := read_limitAt pub.ops.toList (c := 1876) (by rw [Array.getElem?_toList]; exact at_)
    rw [stage] at limit
    have ran' := runFrom_take_ok pub _ _ _ (1876 + 1) _ ran
    rw [List.take_take, Nat.min_eq_left limit] at ran'
    have stored := bounded_bytesOf30 fit at_ ran'
    rw [stage] at stored
    show zSource Key30.terminal ((Golomb.decode pub.layout.terminal.params
      (bytesIn (stateBefore pub placedProof placedMsgs pub.ops (pub.ops.size - 1))
        ⟨7, "terminal.z", none⟩)).getD #[]) = _
    rw [size, bytesIn, stored, Option.getD_some, Golomb.decode_encode fits, Option.getD_some,
      zSource_zOf30]
  next => cases checked

end Response

end NightstreamFPrime.Spec.Compression.Akita.Replay
