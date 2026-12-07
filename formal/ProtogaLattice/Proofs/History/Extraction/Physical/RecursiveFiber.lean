import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveKnowledge
import ProtogaLattice.Proofs.History.Extraction.Stage.Decoded.Closure

/-!
# Physical tapes for an accepted application

HyperNova Appendix H.3, Lemma 18. Restricting the setup-dependent attacker to
an accepted application preserves the original random bits of each tape.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveFiber

open Protocols.IVC OutputSupport DecodedStageClosure PhysicalRecursiveStage PhysicalRecursiveKnowledge

attribute [local irreducible] DecodedStageClosure.tapes

variable (wire : Wire) (d : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : Seed) (a : Application)

private def restrict {α : Type} (base : Encoding α) (s : Finset α) [DecidablePred (· ∈ s)] :
    Encoding (↥s) where
  encode r := base.encode r.val
  decode bs := (base.decode bs).bind fun r => if h : r ∈ s then some ⟨r,h⟩ else none
  canonical bs r := by
    constructor
    · intro ok
      obtain ⟨v,decoded,eq⟩ := Option.bind_eq_some_iff.mp ok
      split at eq
      · cases Option.some.inj eq
        exact (base.canonical bs v).mp decoded
      · contradiction
    · intro eq
      rw [(base.canonical bs r.val).mpr eq]
      simp [r.property]

open Classical in
noncomputable def tape : Encoding (↥(tapes wire d A z a)) :=
  restrict (StageProduct.coinEncoding _ (Equiv.refl _)) (tapes wire d A z a)

theorem tape_bytes (r : ↥(tapes wire d A z a)) :
    (tape wire d A z a).encode r = List.ofFn r.val := rfl

noncomputable def conditionalProfile (p : MachineProfile) (factor : ℕ) : MachineProfile :=
  ⟨p.control, 0, Polynomial.C factor * p.time⟩

/-- Restriction to an accepted application can increase mean running time by its inverse
probability. Every retained tape runs the same machine on the same bits. -/
theorem restrict_machine {β : Type} (out : Encoding β) (f : Tape bits z → β)
    (p : MachineProfile) (factor : ℕ) (active : (tapes wire d A z a).Nonempty)
    (density : Fintype.card (Tape bits z) ≤ factor * (tapes wire d A z a).card)
    (full : TapeMachine p (StageProduct.coinEncoding _ (Equiv.refl _)) out f) :
    Nonempty (TapeMachine (conditionalProfile p factor) (tape wire d A z a) out (fun r => f r.val)) := by
  classical
  refine ⟨⟨full.machine, full.finiteAlphabet, full.control, fun r => full.steps r.val,
    fun r => full.computes r.val, ?_⟩⟩
  intro n fits
  have width := fits ⟨active.choose, active.choose_spec⟩
  rw [tape_bytes, List.length_ofFn] at width
  have original := full.expected n (fun r => by
    change (List.ofFn r).length ≤ n
    rwa [List.length_ofFn])
  have subsetCost : (∑ r : ↥(tapes wire d A z a), full.steps r.val) ≤ ∑ r, full.steps r := by
    change (∑ r ∈ (tapes wire d A z a).attach, full.steps r.val) ≤ _
    rw [Finset.sum_attach]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ (tapes wire d A z a)) (fun _ _ _ => Nat.zero_le _)
  refine (subsetCost.trans original).trans ((Nat.mul_le_mul_left _ density).trans_eq ?_)
  simp [conditionalProfile, Fintype.card_coe, mul_left_comm, mul_assoc, mul_comm]

theorem history (active : (tapes wire d A z a).Nonempty)
    (sw : StageWire (a.lane (List.ofFn z)).types) (p : MachineProfile)
    (project : MachineProfile → MachineProfile) (advance : MachineProfile → MachineProfile → MachineProfile) (ε : ℝ)
    (fold : FoldKnowledge (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) sw ε)
    (closed : Closure (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) sw project advance)
    (initial : StageAt p sw ((adversary wire d A z a active).stage (a.scheme (List.ofFn z)) fun _ _ w => w)
      (tape wire d A z a)) :
    ∃ ch : Chain (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
        ((adversary wire d A z a active).stage (a.scheme (List.ofFn z)) fun _ _ w => w) (min d 64),
      Realized (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) sw advance ch p (tape wire d A z a) ∧
      ((ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))).card : ℝ) ≤
        (min d 64) * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card := by
  apply clearHistory a (List.ofFn z) sw fold closed _ p _ _ initial
  intro r accepted
  exact le_min (claim_ok wire d A z a active r).2.1 (ClearVerifierDepth.accepted_steps _ _ _ accepted)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveFiber
