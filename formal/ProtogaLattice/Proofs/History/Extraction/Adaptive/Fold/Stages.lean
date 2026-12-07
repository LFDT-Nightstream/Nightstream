import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Selection
import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Singleton.Extraction

/-!
# Adaptive fixed-hash fold extraction from fixed-setup A1 on the attack support
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FoldSelection

open Protocols.IVC OutputSupport

abbrev Wires := (z : Seed) → (a : Application) → StageWire (a.lane (List.ofFn z)).types

def width (sw : Wires) (z : Seed) (v : (a : Application) × FoldClaim (a.lane (List.ofFn z)).types) :=
  ((sw z v.1).fold.encode (some v.2)).length

noncomputable def foldCap (wire : Wire) (attack : MachineProfile) (sw : Wires) :=
  Finset.univ.sup fun z : Seed => (decoded attack (wire.claim (List.ofFn z))).sup (width sw z)

set_option maxRecDepth 5000 in
theorem fits {wire : Wire} {attack : MachineProfile} (sw : Wires) (z : Seed)
    (v : (a : Application) × FoldClaim (a.lane (List.ofFn z)).types) (h : v ∈ decoded attack (wire.claim (List.ofFn z))) :
    width sw z v ≤ foldCap wire attack sw :=
  (Finset.le_sup (f:=width sw z) h).trans (Finset.le_sup
    (f:=fun z : Seed => (decoded attack (wire.claim (List.ofFn z))).sup (width sw z)) (Finset.mem_univ z))

def StageKnowledge (wire : Wire) (attack : MachineProfile) (sw : Wires) (ext : MachineProfile) (ε : ℝ) : Prop :=
  ∀ (z : Seed) (a : Application), (∃ c, ⟨a,c⟩ ∈ decoded attack (wire.claim (List.ofFn z)) ∧
      c.Accepted (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))) →
    Assumption1 (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
      (foldAdmitted (ConstantOutput.profile (foldCap wire attack sw)) (sw z a)) (extractorEfficient ext (sw z a)) ε

attribute [local irreducible] decoded foldCap

theorem supported (wire : Wire) (attack : MachineProfile) (sw : Wires) (ext : MachineProfile) (ε : ℝ)
    (small : ε < 1) (a1 : StageKnowledge wire attack sw ext ε) : BoundedSuccess (unopenable wire) attack 0 := by
  classical
  intro bits A admitted
  have empty (z : Seed) : (Finset.univ.filter fun r => unopenable wire (List.ofFn z) (A (seedBits (List.ofFn z)) r)) = ∅ := by
    apply Finset.filter_false_of_mem
    rintro r _ ⟨a,c,ok,valid,missing⟩
    have mem := decoded_output admitted z r _ ok
    exact missing (SingletonFoldExtraction.extracted_within _ _ (sw z a) _ ext (a1 z a ⟨c,mem,valid⟩) small c valid
      (Nat.add_le_add_right (fits sw z ⟨a,c⟩ mem) 14) (fun n => by simp [ConstantOutput.profile,Polynomial.eval_add]))
  simp only [evidenceChance,empty,Finset.card_empty,Nat.cast_zero,zero_div,Finset.sum_const_zero,le_refl]

theorem adaptive_from_stages (wire : Wire) (attack : MachineProfile) (sw : Wires) (ext : MachineProfile) (ε : ℝ)
    (small : ε < 1) (a1 : StageKnowledge wire attack sw ext ε) : security wire attack 0 :=
  (characterization wire attack 0).mpr (supported wire attack sw ext ε small a1)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FoldSelection
