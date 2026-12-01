import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Root
import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodePlace

/-! Theorem B of the join, direction "←", for a row of `key30.aks`, and the byte-level
completeness of the byte verifier for the bytes of placed data (Akita revision `d50f700`,
`verify_fold` of `fold/mod.rs`, `verify_stage3` of `stages/stage3.rs`, `fold/terminal.rs`; ePrint
2026/1983, revision of 2026-11-23, Figure 4, Section 8.2 and Section 9; the converse of
`verifyProof_accepts30`).

- `checks30_of_accepts`: on a transcript that presents the bytes of a proof of `layout30 r` and
  that `Key30.Tower.accepts` accepts, the step of each check has no stop when the run before it
  has none: `fused.end` of the root (`level30_ok₀`), of the levels 1 and 2 (`level30_ok₁₂`), and
  `fused.end`, `tensor.opening` and `tensor.end` of the levels 3 to 6 (`level30_ok₃₆`); the range
  checks and `stage3.end` from the draws of the game of level 6 (`early30_ok`).
- `verifyProof_accept_of_tower30`: with `Pools`, `Payload30` and `Digests30`, the conjuncts that
  the model does not have, `runProof` accepts a proof that decodes with no byte left.
- `verifyProof_iff_tower30`: for the last blocks `Last30`, `runProof` accepts exactly when the
  layout takes the plan, `Pools` and `Payload30` hold and `Key30.Tower.accepts` accepts.
- `verifyOpen_accept_of_tower30`: the byte verifier `verifyOpen` accepts the bytes
  `encodeProof` of the messages that `Encode.place` makes from data with `Encode.DataFit`, when a
  transcript presents these bytes and `Key30.Tower.accepts` accepts it. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows}
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

section Bytes

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- Theorem B "←" for the checks of the script: on a transcript that presents the bytes of a proof
of `layout30 r` and that `Key30.Tower.accepts` accepts, the step of each check has no stop when
the run before it has none. The steps of `fused.end` (276, 527, 747, 949, 1204, 1509, 1812),
`tensor.opening` (954, 1209, 1514, 1817) and `tensor.end` (1012, 1264, 1566, 1869) are from the
links of the levels of the model. The steps of `stage3.end` (275) and of the checks of the range
proofs (109 to 1753) are from the draws of the game of level 6. `expanded`: the setup prefixes of
the folds exist. `points` and `values`: the shape of the public statement. -/
theorem checks30_of_accepts {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : Presents30 member pub proof messages tLast eLast block block₁ block₂ block₃ block₄
      block₅ block₆ blockL point)
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point)
    {c : ℕ} {key : Key} {check : Check} (at_ : pub.ops[c]? = some (.check key check))
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) :
    (((step pub proof messages c (.check key check)).run).run
      (stateBefore pub proof messages pub.ops c)).1 = .ok () := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, layout, skeleton30]
  obtain ⟨at0, at1, at2, at3, at4, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0 at1 at2 at3 at4 at5 at6
  obtain ⟨fusedList, openingList, tensorList, stage3List, -, rangeList⟩ := checks30_lists member
  have ok₀ := level30_ok₀ _ (tower30_shared member pub) pub proof messages tLast eLast layout
    scripted aligned points values (expanded 0) rfl presents accepts
  have ok₁₂ := level30_ok₁₂ _ (tower30_shared member pub) pub proof messages tLast eLast layout
    scripted aligned expanded rfl presents accepts
  have ok₃₆ := level30_ok₃₆ _ (tower30_shared member pub) pub proof messages tLast eLast layout
    scripted aligned expanded rfl presents accepts
  rw [at0] at ok₀
  rw [at1, at2] at ok₁₂
  rw [at3, at4, at5, at6] at ok₃₆
  have early : ∀ c ≤ 1753,
      (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
      ∀ key check, pub.ops[c]? = some (.check key check) →
        (((step pub proof messages c (.check key check)).run).run
          (stateBefore pub proof messages pub.ops c)).1 = .ok () := fun _ le =>
    early30_ok _ (tower30_shared member pub) pub proof messages tLast eLast layout scripted rfl
      presents accepts le
  have small : ∀ i ∈ ((sk30 r).filter fun x => isRangeOp x.1).map (·.2), i ≤ 1753 := by
    rw [rangeList]
    decide
  cases check with
  | fused level F =>
      have inside := mem30_of erased (p := isFusedOp) at_ rfl
      rw [fusedList] at inside
      simp only [List.mem_cons, List.not_mem_nil, or_false] at inside
      rcases inside with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · exact ok₀ before _ at_
      · exact ok₁₂.1 before _ at_
      · exact ok₁₂.2 before _ at_
      · exact ok₃₆ 949 (by decide) before _ at_
      · exact ok₃₆ 1204 (by decide) before _ at_
      · exact ok₃₆ 1509 (by decide) before _ at_
      · exact ok₃₆ 1812 (by decide) before _ at_
  | tensorOpening p v q =>
      have inside := mem30_of erased (p := isOpeningOp) at_ rfl
      rw [openingList] at inside
      simp only [List.mem_cons, List.not_mem_nil, or_false] at inside
      rcases inside with rfl | rfl | rfl | rfl
      · exact ok₃₆ 954 (by decide) before _ at_
      · exact ok₃₆ 1209 (by decide) before _ at_
      · exact ok₃₆ 1514 (by decide) before _ at_
      · exact ok₃₆ 1817 (by decide) before _ at_
  | tensor lv count p q =>
      have inside := mem30_of erased (p := isTensorOp) at_ rfl
      rw [tensorList] at inside
      simp only [List.mem_cons, List.not_mem_nil, or_false] at inside
      rcases inside with rfl | rfl | rfl | rfl
      · exact ok₃₆ 1012 (by decide) before _ at_
      · exact ok₃₆ 1264 (by decide) before _ at_
      · exact ok₃₆ 1566 (by decide) before _ at_
      · exact ok₃₆ 1869 (by decide) before _ at_
  | stage3 lv plan =>
      have inside := mem30_of erased (p := isStage3Op) at_ rfl
      rw [stage3List] at inside
      obtain rfl := List.mem_singleton.mp inside
      exact early 275 (by decide) before _ _ at_
  | range lv base arities p =>
      exact early c (small c (mem30_of erased (p := isRangeOp) at_ rfl)) before _ _ at_
  | rangeNorm lv leaf limit arities p =>
      exact early c (small c (mem30_of erased (p := isRangeOp) at_ rfl)) before _ _ at_
  | stage nodes arity weights output children =>
      exact early c (small c (mem30_of erased (p := isRangeOp) at_ rfl)) before _ _ at_
  | energy energy limit =>
      exact early c (small c (mem30_of erased (p := isRangeOp) at_ rfl)) before _ _ at_

/-- Theorem B of the join, direction "←", for a row of `key30.aks`: a proof of `layout30 r` that
decodes with no byte left is accepted by `runProof` when `Key30.Tower.accepts` accepts a
transcript that presents its bytes (`Presents30`) and the conjuncts that the model does not have
hold. `pools`: the squeezes of field challenges and the draws of fold challenges give challenges.
`payload`: the payload of `z` decodes. `digests`: the digests of the proof are those of the last
blocks of the transcript. `terminalSetup` and `expanded`: the setup prefixes exist. `points` and
`values`: the shape of the public statement. -/
theorem verifyProof_accept_of_tower30 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (decoded : decode pub.ops proof = .ok (messages, 0))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (pools : Pools pub proof messages) (payload : Payload30 pub proof messages)
    (digests : Digests30 pub proof messages tLast eLast)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : Presents30 member pub proof messages tLast eLast block block₁ block₂ block₃ block₄
      block₅ block₆ blockL point)
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point) :
    runProof pub proof = .verdict .accept := by
  have aligned := decode_aligned decoded
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, layout, skeleton30]
  have worked := works30_of_accepts pub proof messages tLast eLast layout scripted pools presents
    accepts
  refine (verifyProof_accept_iff30 member pub proof layout scripted terminalSetup).mpr
    ⟨messages, decoded, ?_⟩
  rcases stop : (replay pub pub.ops proof messages).1 with _ | st
  · rfl
  · exfalso
    obtain ⟨op, at_, before, stepped⟩ := replay_stop_at pub proof messages pub.ops stop
    rcases st with ⟨i, site⟩ | ⟨i, site⟩ | k
    · unfold works at worked
      rw [stop] at worked
      cases worked
    · simp only [Stop.op] at at_ before stepped
      rcases step_reject pub proof messages i op _ stepped with ⟨key, check, rfl, -⟩ |
        ⟨level, rfl, found⟩
      · have ok := checks30_of_accepts pub proof messages tLast eLast layout scripted aligned
          expanded points values presents accepts at_ before
        rw [stepped] at ok
        cases ok
      · have inside := mem30_of erased (p := isTerminalOp) at_ rfl
        rw [(checks30_lists member).2.2.2.2.1] at inside
        have size : pub.ops.size - 1 = 1877 := by
          rw [(script30_frames member (layout ▸ scripted)).size]
        obtain rfl : i = pub.ops.size - 1 := (List.mem_singleton.mp inside).trans size.symm
        have last := (script30 member (layout ▸ scripted)).2.1
        rw [at_] at last
        cases last
        obtain ⟨-, -, -, -, -, -, -, -, -, passed⟩ := accepts
        obtain ⟨out, accepted⟩ := terminal30_of_last pub proof messages tLast eLast member layout
          scripted terminalSetup aligned payload
          (last30_of_passed _ (tower30_shared member pub) pub proof messages tLast eLast digests
            rfl presents passed) before
        unfold terminalValue at found
        dsimp only at found
        rw [terminalSetup, Option.map_some, accepted] at found
        cases found
    · exact replay_matches30 member layout scripted decoded terminalSetup k stop

/-- Theorem B of the join for a row of `key30.aks` as an equivalence: for a proof of `layout30 r`
that decodes with no byte left, last blocks `Last30` of the terminal of the code and a transcript
that presents the bytes with them, `runProof` accepts exactly when the layout takes the plan, the
conjuncts `Pools` and `Payload30` hold and `Key30.Tower.accepts` accepts the transcript.
`registered`, the premise of Akita Lemma 9.1, is used only for the direction "→". -/
theorem verifyProof_iff_tower30 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (decoded : decode pub.ops proof = .ok (messages, 0))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3) (registered : Registered30 r pub)
    (last : Last30 (E := E) pub proof messages tLast eLast)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : Presents30 member pub proof messages tLast eLast block block₁ block₂ block₃ block₄
      block₅ block₆ blockL point) :
    runProof pub proof = .verdict .accept ↔
      script pub.layout pub.plan = .ok pub.ops ∧ Pools pub proof messages ∧
        Payload30 pub proof messages ∧
        (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
          586).accepts (tower30_shared member pub) Extract.Page.read point := by
  constructor
  · intro accepted
    obtain ⟨scripted, ends, -⟩ := verifyProof_script30 member layout accepted
    exact ⟨scripted, pools_of_accept scripted ends terminalSetup accepted decoded,
      payload30_guard member layout accepted terminalSetup decoded,
      presents30_accepts pub proof messages tLast eLast layout accepted terminalSetup decoded
        expanded points values registered last presents⟩
  · rintro ⟨scripted, pools, payload, accepts⟩
    exact verifyProof_accept_of_tower30 pub proof messages tLast eLast layout scripted
      terminalSetup expanded decoded points values pools payload last.digests presents accepts

end Bytes

variable (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- Byte-level completeness of the byte verifier for a row of `key30.aks` (the converse of
`verifyProof_accepts30`): for a public input with the layout `layout30 r`, the checked shape and
the setup prefixes, and data `data` with `Encode.DataFit`, the byte verifier `verifyOpen` accepts
the bytes `encodeProof pub.ops messages` of the placed messages
`messages = (Encode.place pub.ops.toList 0 data).toArray`, when a transcript presents these bytes
(`Presents30`) and `Key30.Tower.accepts` accepts it. The challenges of the transcript are the
challenges that the replay derives from the bytes. The data hold the work nonces and the response
nonces: the statement does not search for them. `pools`, `payload` and `digests` are the
conjuncts that the model does not have. -/
theorem verifyOpen_accept_of_tower30 {zMax rice : ℕ} {pub : Public}
    (layout : pub.layout = layout30 r zMax rice) (shaped : pub.shaped = true)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    {data : List Data} (fit : Encode.DataFit pub.ops data)
    (pools : Pools pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
      (Encode.place pub.ops.toList 0 data).toArray)
    (payload : Payload30 pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
      (Encode.place pub.ops.toList 0 data).toArray)
    (digests : Digests30 pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
      (Encode.place pub.ops.toList 0 data).toArray tLast eLast)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : Presents30 member pub
      (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray)
      (Encode.place pub.ops.toList 0 data).toArray tLast eLast block block₁ block₂ block₃ block₄
      block₅ block₆ blockL point)
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point) :
    verifyOpen pub (encodeProof pub.ops (Encode.place pub.ops.toList 0 data).toArray) =
      .verdict .accept :=
  (verifyOpen_accept_iff pub _).mpr ⟨shaped,
    verifyProof_accept_of_tower30 pub _ _ tLast eLast layout scripted terminalSetup expanded
      (decode_encode_place fit) points values pools payload digests presents accepts⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
