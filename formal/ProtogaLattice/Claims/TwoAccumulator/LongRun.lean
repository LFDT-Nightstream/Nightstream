import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotLongRun

/-! # Long runs of the two-slot IVC from the additive knowledge assumption on one fold -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame
open ProtogaLattice.Params.TwoSlot (limit digitRange)

/-- `OpenSecurity.two_slot_additive_fold_knowledge` gives the fold's knowledge soundness
`Assumption1` at the same error, for the pending folds of the stages in the class and the
extractors that take such a stage one overhead up. These two classes forget the stage, so they
are not closed under an extraction. -/
theorem assumption1_of_additive_fold {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) {βf β : ℕ}
    {lay : (kind : CircuitKind) → X.Layout kind} {wire : StageWire X.types}
    {inClass : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (fold : OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c ε) :
    Assumption1 X.scheme (X.relations βf β lay) (FoldOfStage wire inClass)
      (Prepends X.scheme (X.relations βf β lay) wire inClass c) ε :=
  Exec.IVC.LaneTwoSlotIVC.assumption1_of_additive_fold fold

/-- With an error below one, `OpenSecurity.two_slot_additive_fold_knowledge` gives every accepted
fold claim an opening of both instances or a Module-SIS solution, once a profile of the class
holds the claim as a hardwired stage: control of at least the encoded claim and pending fold plus
14 units, and time of at least `n + 2` transitions at every input length `n`. The assumption is
therefore false at bounds where some accepted fold has neither. -/
theorem opening_of_additive_fold {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) {βf β : ℕ}
    {lay : (kind : CircuitKind) → X.Layout kind} {wire : StageWire X.types}
    {inClass : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (fold : OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c ε)
    (small : ε < 1) (P : MachineProfile) (allowed : inClass P)
    (claim : Claim X.types (Slots X.shape.AccWitness)) (f : FoldClaim X.types)
    (accepted : f.Accepted X.scheme (X.relations βf β lay))
    (space : (wire.stage.encode (claim, .fold 1 claim.z0 claim.zn [] f)).length + 14 ≤ P.control)
    (time : ∀ (n : ℕ), n + 2 ≤ P.time.eval n) :
    ∃ o, f.Extracted (X.relations βf β lay) o :=
  Exec.IVC.LaneTwoSlotIVC.opening_of_additive_fold fold small P allowed claim f accepted space
    time

/-- The limit of `OpenSecurity.two_slot_additive_fold_knowledge`. For a key with more Boolean
inputs than commitments and a Module-SIS bound `β ≥ 1`, some vector is a break of the relations,
a Module-SIS solution of the key at `β`. Every break `v` gives the assumption with error zero for
every class and every overhead within which a machine writes `v` over each pending fold of a
stage of the class. No class excludes that extractor, so the assumption says nothing unless the
overhead is below that vector's size. The premise on the machine that writes `v` is a hypothesis:
no claim builds that machine. -/
theorem additive_fold_of_kernel {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool)) :
    (∃ v : X.shape.Break, (X.relations βf β lay).breaks v) ∧
      ∀ v : X.shape.Break, (X.relations βf β lay).breaks v →
        ∀ (wire : StageWire X.types) (inClass : MachineProfile → Prop) (c : MachineProfile),
          (∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)), inClass P →
            stageAdmitted P wire st → stageAdmitted (P.plus c 1) wire
              (st.next X.scheme (X.relations βf β lay) (breakReport st v))) →
          OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c 0 :=
  Exec.IVC.LaneTwoSlotIVC.additive_fold_of_kernel X βf β lay hβ wide

/-- DR-020, section 5, and DR-018, items 3 and 5. Knowledge soundness of the two-slot IVC over the
lane steps for claims of at most `n` steps at any `n`, conditional on
`OpenSecurity.two_slot_additive_fold_knowledge` in place of `Assumption1` and of closure. It takes
both step circuits sound for their layouts, a cap of at most `64`, an honest bound at depth `64`
that fits `K` digits, an adversary whose first stage one machine within `P` computes, and the
profiles `P.plus c k` in the class for `k < n`. Then `n` extractors keep the stage after `k` of
them within `P.plus c k`, one machine within `P.plus c n` computes the last stage, and at most an
`n · ε` share of its tapes carry an accepted claim without a valid extraction. A break counts as
a valid extraction, so the conclusion bounds nothing about a run once the control of `P.plus c n`
holds a kernel vector of the key. The statement is for one fixed key. -/
theorem knowledge_sound_of_additive_fold {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (lay : (kind : CircuitKind) → X.Layout kind)
    (sound : ∀ (kind : CircuitKind), X.StepSound kind (lay kind))
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (βf β : ℕ) {wire : StageWire X.types} {inClass : MachineProfile → Prop} {c : MachineProfile}
    {ε : ℝ} (fold : OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire inClass c ε)
    (P : MachineProfile) (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (within : ∀ k < n, inClass (P.plus c k))
    (hs : stageAdmitted P wire (A.stage X.scheme fun _ _ W => W))
    (hn : ∀ (tape : A.Tape), (A.claim tape).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Within wire P c 0 ∧ stageAdmitted (P.plus c n) wire ch.last ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape :=
  Exec.IVC.LaneTwoSlotIVC.knowledgeSound_of_additive_fold lay sound hcap fits βf β fold P A n
    within hs hn

end ProtogaLattice.Claims.TwoAccumulator
