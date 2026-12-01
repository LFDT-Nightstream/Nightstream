import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Exists
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverse

/-! Theorem B of the join, direction "←", for a row of `key30.aks`: the works (Akita revision
`d50f700`, `VerifierTranscript::check_grind`, `read_fold_response`, `VerifierFoldDraw`; ePrint
2026/1983, revision of 2026-11-23, (146) and Figure 4, step 2).

- `Pools`: the step of each squeeze of field challenges and of each draw of fold challenges has no
  stop (`decodePool` and `foldChallenges` give challenges). The model does not have these stops,
  and Akita Theorem 10.9 does not count the stop of `decodePool`. `pools_of_accept`: an accepted
  proof has `Pools`.
- `index30_of`, `mem30_of`: the index of an operation in `pub.ops` is an entry of the indices of
  its kind in the skeleton of `layout30 r`. `nonceIndices30_length`: the skeleton has 8 response
  nonces.
- `works30_of_stepOk`: with `Pools`, the steps of the 587 works and of the 8 response nonces give
  the works of the replay.
- `stepOk30_of_accepts`: on a transcript that presents the bytes and that `Key30.Tower.accepts`
  accepts, the step of each work and of each response nonce has no stop.
  `works30_of_accepts`: with `Pools`, the works of the replay hold on such a transcript. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

/-- The pools of the code give challenges: the step of the replay at each squeeze of field
challenges (`decodePool`) and at each draw of the fold challenges of a group (`foldChallenges`)
has no stop. -/
def Pools (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop :=
  ∀ c op, pub.ops[c]? = some op → isPool op = true → StepOk pub proof messages c

/-- An accepted proof has `Pools`. -/
theorem pools_of_accept {pub : Public} {proof : ByteArray}
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (ends : endsFit pub.ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) : Pools pub proof messages :=
  fun c _ _ _ => stepOk_of_accept scripted ends terminalSetup accepted decoded c

variable {r : Key30.Row}

/-- The index of an operation whose erased form has `p`, in operations whose erased forms are the
skeleton of `layout30 r`, is an entry of the indices of `p` in the skeleton. -/
theorem index30_of {ops : Array Op} (erased : ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    {p : Op → Bool} {c : ℕ} {op : Op} (at_ : ops[c]? = some op) (holds : p op.erase = true) :
    ∃ k < (((sk30 r).filter fun x => p x.1).map (·.2)).length,
      (((sk30 r).filter fun x => p x.1).map (·.2)).getD k 0 = c := by
  have entry : (skeleton (layout30 r 0 0))[c]? = some op.erase := by
    rw [← erased, List.getElem?_map, Array.getElem?_toList, at_]
    rfl
  have member : c ∈ ((sk30 r).filter fun x => p x.1).map (·.2) :=
    List.mem_map.mpr ⟨(op.erase, c), List.mem_filter.mpr
      ⟨List.mem_of_getElem? (i := c) (by rw [List.getElem?_zipIdx, entry]; simp), holds⟩, rfl⟩
  obtain ⟨k, inside, same⟩ := List.getElem_of_mem member
  exact ⟨k, inside, by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem inside, same]
    rfl⟩

/-- The index of an operation whose erased form has `p`, in operations whose erased forms are the
skeleton of `layout30 r`, is a member of the indices of `p` in the skeleton. -/
theorem mem30_of {ops : Array Op} (erased : ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    {p : Op → Bool} {c : ℕ} {op : Op} (at_ : ops[c]? = some op) (holds : p op.erase = true) :
    c ∈ ((sk30 r).filter fun x => p x.1).map (·.2) := by
  have entry : (skeleton (layout30 r 0 0))[c]? = some op.erase := by
    rw [← erased, List.getElem?_map, Array.getElem?_toList, at_]
    rfl
  exact List.mem_map.mpr ⟨(op.erase, c), List.mem_filter.mpr
    ⟨List.mem_of_getElem? (i := c) (by rw [List.getElem?_zipIdx, entry]; simp), holds⟩, rfl⟩

theorem nonceIndices30_w26 : (nonceIndices30 Key30.w26).length = 8 := by decide +kernel

theorem nonceIndices30_w27 : (nonceIndices30 Key30.w27).length = 8 := by decide +kernel

/-- The skeleton of `layout30 r` has one response nonce for each of its 8 folds. -/
theorem nonceIndices30_length (member : r ∈ Key30.rows) : (nonceIndices30 r).length = 8 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact nonceIndices30_w26
  · exact nonceIndices30_w27

/-- With `Pools`, the steps of the 587 works and of the 8 response nonces of a script of
`layout30 r` without a stop give the works of the replay. -/
theorem works30_of_stepOk (member : r ∈ Key30.rows) {zMax rice : ℕ} {pub : Public}
    {proof : ByteArray} {messages : Array Message} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (worked : ∀ k < 587, StepOk pub proof messages ((workIndices30 r).getD k 0))
    (nonces : ∀ j < 8, StepOk pub proof messages ((nonceIndices30 r).getD j 0))
    (pools : Pools pub proof messages) : works pub pub.ops proof messages = true := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, layout, skeleton30]
  rcases stop : (replay pub pub.ops proof messages).1 with _ | (⟨i, site⟩ | ⟨i, site⟩ | i)
  · unfold works
    rw [stop]
  · exfalso
    obtain ⟨op, at_, -, stepped⟩ := replay_stop_at pub proof messages pub.ops stop
    simp only [Stop.op] at at_ stepped
    have grinds := step_noWork pub proof messages i op _ stepped
    have ok : StepOk pub proof messages i := by
      cases op with
      | work site level bits =>
          obtain ⟨k, inside, same⟩ := index30_of erased (p := isWork) at_ rfl
          have below : k < 587 := by
            have h : k < (workIndices30 r).length := inside
            rwa [workIndices30_length member] at h
          have known := worked k below
          rwa [show (workIndices30 r).getD k 0 = i from same] at known
      | foldNonce level width =>
          obtain ⟨k, inside, same⟩ := index30_of erased (p := isFoldNonce) at_ rfl
          have below : k < 8 := by
            have h : k < (nonceIndices30 r).length := inside
            rwa [nonceIndices30_length member] at h
          have known := nonces k below
          rwa [show (nonceIndices30 r).getD k 0 = i from same] at known
      | challenge key count => exact pools i _ at_ rfl
      | squeeze level group G => exact pools i _ at_ rfl
      | _ => cases grinds
    have ran := ok op at_
    rw [stepped] at ran
    cases ran
  · unfold works
    rw [stop]
  · unfold works
    rw [stop]

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- Theorem B "←" for the works (Akita (146) and Figure 4, step 2): on a transcript that presents
the bytes of a proof of a row of `key30.aks` and that `Key30.Tower.accepts` accepts, the step of
the replay at each of the 587 works and at each of the 8 response nonces has no stop. The checks
of the model are the work bits of the two `RootLinked`, `Tier.Decodes` of each level and
`Terminal.Passed`, and the nonce of the response search of each fold. -/
theorem stepOk30_of_accepts
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point) :
    (∀ k < 587, StepOk pub proof messages ((workIndices30 r).getD k 0)) ∧
      ∀ j < 8, StepOk pub proof messages ((nonceIndices30 r).getD j 0) := by
  obtain ⟨s0, n0, f0, b0, c0⟩ := zeroth30_numbers o shared
  obtain ⟨⟨s1, n1, -, b1, c1⟩, ⟨s2, n2, -, b2, c2⟩, ⟨s3, n3, -, b3, c3⟩, ⟨s4, n4, -, b4, c4⟩,
    ⟨s5, n5, -, b5, c5⟩, s6, n6, -, b6, c6⟩ := numbers30 o shared
  have long := presents.long
  subst tower
  obtain ⟨⟨-, rooted⟩, ⟨-, d0, -⟩, ⟨-, rooted₁⟩, ⟨-, d1, -⟩, ⟨-, d2, -⟩, ⟨-, d3, -⟩, ⟨-, d4, -⟩,
    ⟨-, d5, -⟩, ⟨-, d6, -⟩, passed⟩ := accepts
  refine ⟨fun k below => ?_, fun j below => ?_⟩
  · obtain ⟨⟨reply, wire⟩, found⟩ : ∃ entry, point.rest[k]? = some entry :=
      ⟨_, List.getElem?_eq_getElem (by omega)⟩
    have answered : point.reply k = some reply := by simp [Prefix.reply, found]
    refine (presents.work k below reply answered).mp ?_
    by_cases h0 : k = 0
    · subst h0
      obtain ⟨-, -, -, -, other, at_, work⟩ := rooted
      obtain rfl := Option.some.inj (at_.symm.trans answered)
      exact (congrArg (fun n => other none ∈ Extract.workZeros (CodeSlot E) n) rootBits30.1).mp
        work
    by_cases h1 : k < 86
    · exact Tier.works_of_decodes _ d0 (bits := fun k => bits30.flatten.getD k 0) s0 n0 b0 c0
        (by omega) (by omega) answered
    by_cases h86 : k = 86
    · subst h86
      obtain ⟨-, -, -, -, other, at_, work⟩ := rooted₁
      rw [f0] at at_
      obtain rfl := Option.some.inj (at_.symm.trans answered)
      exact (congrArg (fun n => other none ∈ Extract.workZeros (CodeSlot E) n) rootBits30.2).mp
        work
    by_cases h2 : k < 166
    · exact Tier.works_of_decodes _ d1 (bits := fun k => bits30.flatten.getD k 0) s1 n1 b1 c1
        (by omega) (by omega) answered
    by_cases h3 : k < 236
    · exact Tier.works_of_decodes _ d2 (bits := fun k => bits30.flatten.getD k 0) s2 n2 b2 c2
        (by omega) (by omega) answered
    by_cases h4 : k < 319
    · exact Tier.works_of_decodes _ d3 (bits := fun k => bits30.flatten.getD k 0) s3 n3 b3 c3
        (by omega) (by omega) answered
    by_cases h5 : k < 398
    · exact Tier.works_of_decodes _ d4 (bits := fun k => bits30.flatten.getD k 0) s4 n4 b4 c4
        (by omega) (by omega) answered
    by_cases h6 : k < 492
    · exact Tier.works_of_decodes _ d5 (bits := fun k => bits30.flatten.getD k 0) s5 n5 b5 c5
        (by omega) (by omega) answered
    by_cases h7 : k < 586
    · exact Tier.works_of_decodes _ d6 (bits := fun k => bits30.flatten.getD k 0) s6 n6 b6 c6
        (by omega) (by omega) answered
    obtain rfl : k = 586 := by omega
    obtain ⟨other, at_, work, -⟩ := passed.decodes
    obtain rfl := Option.some.inj (at_.symm.trans answered)
    have bitsEq : Extract.Terminal.foldBits (tower30 (E := E) member pub block block₁ block₂ block₃
        block₄ block₅ block₆ blockL total 586).terminal = bits30.flatten.getD 586 0 := by
      simp only [Extract.Terminal.foldBits]
      decide +kernel
    rw [← bitsEq]
    exact work
  · interval_cases j
    · exact (presents.nonce 0 (by decide)).mp (Tier.tried_of_decodes _ d0 s0)
    · exact (presents.nonce 1 (by decide)).mp (Tier.tried_of_decodes _ d1 s1)
    · exact (presents.nonce 2 (by decide)).mp (Tier.tried_of_decodes _ d2 s2)
    · exact (presents.nonce 3 (by decide)).mp (Tier.tried_of_decodes _ d3 s3)
    · exact (presents.nonce 4 (by decide)).mp (Tier.tried_of_decodes _ d4 s4)
    · exact (presents.nonce 5 (by decide)).mp (Tier.tried_of_decodes _ d5 s5)
    · exact (presents.nonce 6 (by decide)).mp (Tier.tried_of_decodes _ d6 s6)
    · exact (presents.nonce 7 (by decide)).mp passed.tried

/-- On a transcript that presents the bytes of a proof of `layout30 r` (`Presents30`) and that
`Key30.Tower.accepts` accepts, with `Pools`, the works of the replay hold. -/
theorem works30_of_accepts {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (pools : Pools pub proof messages)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : Presents30 member pub proof messages tLast eLast block block₁ block₂ block₃ block₄
      block₅ block₆ blockL point)
    (accepts : (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586).accepts (tower30_shared member pub) Extract.Page.read point) :
    works pub pub.ops proof messages = true := by
  obtain ⟨worked, nonces⟩ := stepOk30_of_accepts _ (tower30_shared member pub) pub proof messages
    tLast eLast rfl presents accepts
  exact works30_of_stepOk member layout scripted worked nonces pools

end NightstreamFPrime.Spec.Compression.Akita.Replay
