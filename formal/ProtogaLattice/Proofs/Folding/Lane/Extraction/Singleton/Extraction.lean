import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-!
# Pointwise extraction from fixed-setup A1 for admitted singleton claims
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SingletonFoldExtraction

open Protocols.IVC

variable {T : Types}

def adversary (c : FoldClaim T) : NifsAdversary T where
  Tape := Unit
  claim _ := some c

theorem admitted (wire : StageWire T) (profile : MachineProfile) (c : FoldClaim T)
    (space : (wire.fold.encode (some c)).length+14 ≤ profile.control)
    (time : ∀ n, n+2 ≤ profile.time.eval n) :
    foldAdmitted profile wire (adversary c) := by
  refine ⟨fun _ _ => wire.fold.encode (some c), ConstantOutput.admitted_within _ _ space time, ?_⟩
  intro t
  rfl

/-- A1 with loss below one gives an extracted opening pair or break for an accepted constant
claim whose singleton adversary meets the fold admission predicate. -/
theorem extracted (S : Scheme T) (R : Relations T)
    {Admitted : NifsAdversary T → Prop}
    {Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop} {ε : ℝ}
    (a1 : Assumption1 S R Admitted Efficient ε) (loss : ε < 1)
    (c : FoldClaim T) (allowed : Admitted (adversary c)) (accepted : c.Accepted S R) :
    ∃ o : T.RunningWitness × T.FreshWitness ⊕ T.Break, c.Extracted R o := by
  classical
  obtain ⟨E,_,bound⟩ := a1 (adversary c) allowed
  by_contra h
  have all : E.failures S R = Finset.univ := by
    ext d
    simp only [NifsExtractor.failures,Finset.mem_filter,Finset.mem_univ,true_and,iff_true]
    exact ⟨c,rfl,accepted,fun result => h ⟨_,result⟩⟩
  rw [all,Finset.card_univ] at bound
  have pos : (0 : ℝ) < Fintype.card ((adversary c).Tape × E.Coins) := by positivity
  have strict := mul_lt_mul_of_pos_right loss pos
  rw [one_mul] at strict
  exact (not_lt_of_ge bound) strict

theorem extracted_within (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (foldCost extractCost : MachineProfile) {ε : ℝ}
    (a1 : Assumption1 S R (foldAdmitted foldCost wire) (extractorEfficient extractCost wire) ε)
    (loss : ε < 1) (c : FoldClaim T) (accepted : c.Accepted S R)
    (space : (wire.fold.encode (some c)).length+14 ≤ foldCost.control)
    (time : ∀ n, n+2 ≤ foldCost.time.eval n) :
    ∃ o : T.RunningWitness × T.FreshWitness ⊕ T.Break, c.Extracted R o :=
  extracted S R a1 loss c (admitted wire foldCost c space time) accepted

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SingletonFoldExtraction
