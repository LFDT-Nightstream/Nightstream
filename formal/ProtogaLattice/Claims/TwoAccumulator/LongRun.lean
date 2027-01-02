import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotAdditiveInstance

/-! # Long runs of the two-slot IVC from the additive knowledge assumption on one fold -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame
open ProtogaLattice.Params.TwoSlot (limit digitRange)

/-- `OpenSecurity.two_slot_additive_fold_knowledge` gives the fold's knowledge soundness
`Assumption1` at the same error, for the pending folds of the stages in the class and the
extractors that take such a stage one overhead up, into the class. These two classes forget the
stage, so they are not closed under an extraction. The class `inClass` is over profiles and
stages, and `additive_fold_classes` names one with stages at which the assumption holds. -/
theorem assumption1_of_additive_fold {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) {βf β : ℕ}
    {lay : (kind : CircuitKind) → X.Layout kind} {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} {ε : ℝ}
    (fold : OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c ε) :
    Assumption1 X.scheme (X.relations βf β lay) (FoldOfStage wire inClass)
      (Prepends X.scheme (X.relations βf β lay) wire inClass c) ε :=
  Exec.IVC.LaneTwoSlotIVC.assumption1_of_additive_fold fold

/-- With an error below one, `OpenSecurity.two_slot_additive_fold_knowledge` gives every accepted
fold claim an opening of both instances or a Module-SIS solution, once the class holds the claim
as a hardwired stage (`hardwired`: one tape, the claim, and the fold pending at step 1) at a
profile within which one machine computes that stage. The constant machine does when the control
holds the encoded claim and pending fold plus 14 units and the time is at least `n + 2`
transitions at every input length `n` (`hardwired_admitted`). The assumption is therefore false
at bounds where some accepted fold has neither. -/
theorem opening_of_additive_fold {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) {βf β : ℕ}
    {lay : (kind : CircuitKind) → X.Layout kind} {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} {ε : ℝ}
    (fold : OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c ε)
    (small : ε < 1) (P : MachineProfile) (claim : Claim X.types (Slots X.shape.AccWitness))
    (f : FoldClaim X.types) (allowed : inClass P (hardwired claim f))
    (computed : stageAdmitted P wire (hardwired claim f))
    (accepted : f.Accepted X.scheme (X.relations βf β lay)) :
    ∃ o, f.Extracted (X.relations βf β lay) o :=
  Exec.IVC.LaneTwoSlotIVC.opening_of_additive_fold fold small P claim f allowed computed accepted

/-- The limit of `OpenSecurity.two_slot_additive_fold_knowledge`. For a key with more Boolean
inputs than commitments and a Module-SIS bound `β ≥ 1`, some vector is a break of the relations,
a Module-SIS solution of the key at `β`. Every break `v` gives the assumption with error zero for
every class that holds a stage one machine computes and every overhead that keep the class and
within which a machine writes `v` over
each pending fold of a stage of the class. No class excludes that extractor, so the assumption
says nothing unless the overhead is below that vector's size. The premise on the machine that
writes `v` is a hypothesis here. `additive_fold_classes` proves it at a class of table
machines. -/
theorem additive_fold_of_kernel {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool)) :
    (∃ v : X.shape.Break, (X.relations βf β lay).breaks v) ∧
      ∀ v : X.shape.Break, (X.relations βf β lay).breaks v →
        ∀ (wire : StageWire X.types)
          (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
          (c : MachineProfile),
          (∃ P st, inClass P st ∧ stageAdmitted P wire st) →
          (∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)), inClass P st →
            stageAdmitted P wire st →
            inClass (P.plus c 1) (st.next X.scheme (X.relations βf β lay) (breakReport st v)) ∧
              stageAdmitted (P.plus c 1) wire
                (st.next X.scheme (X.relations βf β lay) (breakReport st v))) →
          OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c 0 :=
  Exec.IVC.LaneTwoSlotIVC.additive_fold_of_kernel X βf β lay hβ wide

/-- `OpenSecurity.two_slot_additive_fold_knowledge` holds at the error 1 at a class that holds a
stage one machine computes and that some extractor keeps. -/
theorem additive_fold_one {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) {βf β : ℕ}
    {lay : (kind : CircuitKind) → X.Layout kind} {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} (member : ∃ P st, inClass P st ∧ stageAdmitted P wire st)
    (kept : ∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)),
      inClass P st → stageAdmitted P wire st → ∃ E : NifsExtractor st.nifs,
        inClass (P.plus c 1) (st.next X.scheme (X.relations βf β lay) E) ∧
          stageAdmitted (P.plus c 1) wire (st.next X.scheme (X.relations βf β lay) E)) :
    OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c 1 :=
  Exec.IVC.LaneTwoSlotIVC.additive_fold_one member kept

/-- `OpenSecurity.two_slot_additive_fold_knowledge` is false at the empty class, for every
overhead and every error. -/
theorem additive_fold_false_of_empty {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (wire : StageWire X.types)
    (c : MachineProfile) (ε : ℝ) :
    ¬ OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire (fun _ _ => False) c ε :=
  Exec.IVC.LaneTwoSlotIVC.additive_fold_false_of_empty X βf β lay wire c ε

/-- `OpenSecurity.two_slot_additive_fold_knowledge` is false at a negative error. -/
theorem additive_fold_false_of_neg {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (wire : StageWire X.types)
    (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
    (c : MachineProfile) {ε : ℝ} (neg : ε < 0) :
    ¬ OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c ε :=
  Exec.IVC.LaneTwoSlotIVC.additive_fold_false_of_neg X βf β lay wire inClass c neg

/-- `OpenSecurity.two_slot_additive_fold_knowledge` holds at a class with stages. Take a key with
more Boolean inputs than commitments, a Module-SIS bound `β ≥ 1` and stage encodings `base`, with
tapes encoded by their index. For every stage, in particular the first stage of every adversary,
some `bits` and `width` give: the assumption with error zero and no overhead at `tableClass`,
the class of the profile `FiniteStageAdvance.boundedProfile bits width`, a table over the inputs
of at most `bits` bits, and of the stages of `stageBounded`, which have at most `2^bits` tapes
and reach only records of at most `width` bits; the stage in that class; and one machine within
that profile that computes the stage. The extractor writes one kernel vector of the key, which
counts as an extraction, and the machine is a table over every record the stage reaches. The
claim says that the assumption is satisfiable at a class with stages, not that an extractor
finds its output. -/
theorem additive_fold_classes {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (base : StageWire X.types) (st : Stage X.types (Slots X.shape.AccWitness)) :
    ∃ bits width,
      OpenSecurity.two_slot_additive_fold_knowledge X βf β lay (StageIndexedTape.wire base)
        (tableClass X.scheme (X.relations βf β lay) base bits width) ⟨0, 0, 0⟩ 0 ∧
      tableClass X.scheme (X.relations βf β lay) base bits width
        (FiniteStageAdvance.boundedProfile bits width) st ∧
      stageAdmitted (FiniteStageAdvance.boundedProfile bits width) (StageIndexedTape.wire base)
        st :=
  X.additive_fold_classes βf β lay hβ wide base st

/-- DR-020, section 5, and DR-018, items 3 and 5. Knowledge soundness of the two-slot IVC over the
lane steps for claims of at most `n` steps at any `n`, conditional on
`OpenSecurity.two_slot_additive_fold_knowledge` in place of `Assumption1` and of closure. It takes
both step circuits sound for their layouts, a cap of at most `64`, an honest bound at depth `64`
that fits `K` digits, and an adversary whose first stage is in the class at `P` and one machine
within `P` computes. Then `n` extractors keep the stage after `k` of them within `P.plus c k`,
the last stage is in the class at `P.plus c n`, one machine within `P.plus c n` computes it, and
at most an `n · ε` share of its tapes carry an accepted claim without a valid extraction. A break
counts as a valid extraction, so the conclusion bounds nothing about a run once the control of
`P.plus c n` holds a kernel vector of the key. The statement is for one fixed key. -/
theorem knowledge_sound_of_additive_fold {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (lay : (kind : CircuitKind) → X.Layout kind)
    (sound : ∀ (kind : CircuitKind), X.StepSound kind (lay kind))
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (βf β : ℕ) {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} {ε : ℝ}
    (fold : OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c ε)
    (P : MachineProfile) (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (start : inClass P (A.stage X.scheme fun _ _ W => W))
    (hs : stageAdmitted P wire (A.stage X.scheme fun _ _ W => W))
    (hn : ∀ (tape : A.Tape), (A.claim tape).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Within wire P c 0 ∧ inClass (P.plus c n) ch.last ∧
        stageAdmitted (P.plus c n) wire ch.last ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape :=
  Exec.IVC.LaneTwoSlotIVC.knowledgeSound_of_additive_fold lay sound hcap fits βf β fold P A n
    start hs hn

end ProtogaLattice.Claims.TwoAccumulator
