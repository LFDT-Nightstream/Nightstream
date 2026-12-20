import W24FieldReadoutScalar

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]

def shape (E : Type) (vars batch rest : ℕ) : List Type :=
  E :: (Fin vars → E) :: (Fin batch → E) :: scalars E rest

theorem fold (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (w : Table) : Success (foldCheck R b support bin w)
      (shape E R.vars R.batch (rangeDraws R.vars b + (R.vars + 1 + binDraws bin))) := by
  unfold foldCheck
  refine ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ?_⟩⟩⟩
  refine scalarBind (m := R.vars + 1 + binDraws bin) (range b R.vars support w _) rfl ?_
  exact fun _ => binary bin _ fun _ => ⟨_, rfl, fun _ => fused _ _ _ _ _ _ _ _ _⟩

theorem foldSq (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (limit : ℕ) (kernel : ℕ → ℕ → Zq) (w : Table) :
    Success (foldCheckSq R b support bin limit kernel w)
      (shape E R.vars R.batch (treeDraws R.vars (R.vars + 1) (rangeArities b) +
        (R.vars + 1 + binDraws bin + 1))) := by
  unfold foldCheckSq
  refine ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ?_⟩⟩⟩
  refine scalarBind (m := R.vars + 1 + binDraws bin + 1)
    (tree _ R.vars w _ (normLeaf _ R.vars limit kernel support w) _ _ _ _ _) rfl ?_
  exact fun _ => ⟨_, rfl, fun _ => binary bin _ fun _ =>
    ⟨_, rfl, fun _ => fused _ _ _ _ _ _ _ _ _⟩⟩

theorem root (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (w : Table) (ν : ℕ) (flat : Table) (scan : SetupScan R ν flat) :
    Success (offloadCheck R b support bin w ν flat scan)
      (shape E R.vars R.batch (rangeDraws R.vars b + (R.vars + ν + 1 + binDraws bin))) := by
  unfold offloadCheck
  refine ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ⟨_, rfl, fun _ => ?_⟩⟩⟩
  refine scalarBind (m := R.vars + ν + 1 + binDraws bin) (range b R.vars support w _) rfl ?_
  refine fun _ => binary bin _ fun _ => ⟨_, rfl, fun _ => ?_⟩
  refine scalarBind (m := ν) (plain _ _ R.vars [] _) rfl fun _ _ _ => branch ?_ reject
  exact scalarBind (m := 0) (setup ν flat _ _) rfl fun _ => pure _

theorem joined [Degree2 E] {g : Game (Option (List E × E))} {vars batch n : ℕ}
    (first : Success g (shape E vars batch n)) (ν : ℕ) (w : Table) :
    Success (g.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck ν w r2 v) (shape E vars batch (n + (ν + 1))) := by
  unfold shape
  rw [scalars_add]
  exact successBind first rfl fun _ => tensor ν w _ _

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.fold
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.foldSq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.root
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.joined

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
