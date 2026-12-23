import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotComplete

/-! # The two-slot IVC over the lane steps: state hash, knowledge soundness and completeness -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Math

/-- Two different inputs of the two-slot state hash, with iterations and depths below `q`, that have
one hash give a collision of DR-008's sponge on their elements, or of the accumulator digest on
two different accumulators of one slot. The hash covers both slots, both depths and the circuit
that ran last. -/
theorem state_hash_binds {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    [NeZero q] [Fact (Nat.Prime q)] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (a b : HashInput X.types) (hab : a ≠ b) (ha : a.iteration < q)
    (hb : b.iteration < q)
    (hda : ∀ (slot : CircuitKind), a.running.schedule.depths.get slot < q)
    (hdb : ∀ (slot : CircuitKind), b.running.schedule.depths.get slot < q)
    (h : X.stateHash a = X.stateHash b) :
    X.stateElems a ≠ X.stateElems b ∧
        Duplex.hash X.sponge X.stateTag (X.stateElems a) X.w =
          Duplex.hash X.sponge X.stateTag (X.stateElems b) X.w ∨
      ∃ slot,
        a.running.slots.get slot ≠ b.running.slots.get slot ∧
          X.digest (a.running.slots.get slot) = X.digest (b.running.slots.get slot) :=
  Exec.IVC.LaneTwoSlotIVC.stateHash_binds X a b hab ha hb hda hdb h

/-- DR-020, section 5, and DR-018, items 3 and 5. Lemma 17's conclusion for the two-slot IVC over
the lane steps, for claims of at most `n` steps at any `n`. It assumes the fold's knowledge
soundness `Assumption1` with error `ε` for the scheme's relations at `Params.TwoSlot.gamma K`,
and `Closed` for the stage class. It also takes both step circuits sound for their layouts, a
cap of at most `64` and an honest bound at depth `64` that fits `K` digits. Then some chain of
efficient extractors fails on at most an `n · ε` share of its last stage's tapes. No hypothesis
reads the number of refreshes. -/
theorem lane_knowledge_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (lay : (kind : CircuitKind) → X.Layout kind)
    (sound : ∀ (kind : CircuitKind), X.StepSound kind (lay kind))
    (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : Params.TwoSlot.limit X.K Params.TwoSlot.cap ≤ Params.TwoSlot.digitRange X.K)
    (βf β : ℕ) {Admitted : NifsAdversary X.types → Prop}
    {StageAdmitted :
      Stage X.types (Slots X.shape.AccWitness) → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop}
    {ε : ℝ} (hA : Assumption1 X.scheme (X.relations βf β lay) Admitted Efficient ε)
    (hcl : Closed X.scheme (X.relations βf β lay) Admitted StageAdmitted Efficient)
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (hs : StageAdmitted (Adversary.stage X.scheme (fun _ _ W => W) A))
    (hn : ∀ (t_1 : A.Tape), (A.claim t_1).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay)
        (Adversary.stage X.scheme (fun _ _ W => W) A) n,
      Chain.Efficient Efficient ch ∧
        ↑(Stage.failures X.scheme (X.relations βf β lay) X.finalCheck
                ch.last).card ≤
          ↑n * ε * ↑(Fintype.card ch.last.Tape) :=
  Exec.IVC.LaneTwoSlotIVC.knowledgeSound X lay sound hcap fits βf β hA hcl A n hs hn

/-- DR-020, sections 2 and 5, and DR-018, items 1 and 5. The honest prover's final proof, with both
slot witnesses, is accepted for every valid run of at most `bound < q` steps, through every
refresh on the way. It takes a field of at most `2^64` and at least `5` elements, a layout of `M
≥ N` slots, `b ≥ 2`, a challenge set that holds every sampled challenge with `T (b − 1) ≤ 128`,
a cap of at most `64`, an honest bound at depth `64` that fits `K` digits, and both step
circuits complete for their layouts. -/
theorem lane_complete {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q)
    (hM : N ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ Params.TwoSlot.expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : Params.TwoSlot.limit X.K Params.TwoSlot.cap ≤ Params.TwoSlot.digitRange X.K)
    (lay : (kind : CircuitKind) → X.Layout kind)
    (hlay : ∀ (kind : CircuitKind), X.StepComplete kind (lay kind)) {bound : ℕ}
    (hbound : bound < q) : X.scheme.Complete X.finalCheck ((X.prover lay).prove X.config) bound :=
  Exec.IVC.LaneTwoSlotIVC.complete X hq h5 hM hb Ch hC hT hcap fits lay hlay hbound

end ProtogaLattice.Claims.TwoAccumulator
