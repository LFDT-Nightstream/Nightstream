import ProtogaLattice.Proofs.Compression.Batch.Running
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # Recording the public boundaries of an honest v1 proof -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Protocols.IVC Exec Exec.IVC
open LaneIVC
set_option maxRecDepth 4096
attribute [local irreducible] LaneIVC.stateHash LaneIVC.ppElems LaneIVC.fold
  Params.nega64ChallengeSet negaChallenges Duplex.hash LaneIVC.pp
attribute [local instance high] Circuit.neZero_64
local notation "Q" => Params.v1Modulus

variable {r κ n l e s p t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneIVC Q r 64 64 κ n l e s p t)

structure Run where
  last : Fin 64
  initial : X.types.State
  advice : ℕ → X.types.Witness

namespace Run

variable (run : Run X)

def state : ℕ → X.types.State
  | 0 => run.initial
  | i+1 => X.F (state i) (run.advice i)

def Valid : Prop := ∀ i ≤ run.last.val, X.valid (run.state X i) (run.advice i)

variable (lay : X.Layout)

def stage : ℕ → ProverState X
  | 0 => X.startState run.initial
  | i+1 => X.proveStep lay run.initial i (stage i) (run.advice i)

def path : Trace X.types where
  last := run.last
  boundary i :=
    let a := run.stage X lay i.val
    ⟨a.zi,a.run.acc,a.fresh⟩
  proof i := if i.val = 0 then X.zeroProof else (X.fold (run.stage X lay i.val)).1

noncomputable def cells (i : Fin 64) : Fin (2^l) → NegaQ Q 64 :=
  if i ≤ run.last then fun j => RqC.toRq ((run.stage X lay (i.val+1)).w j) else 0

theorem stage_state (i : ℕ) : (run.stage X lay i).zi = run.state X i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [stage,state,← ih]
    rfl

theorem in_challenge : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := by
  rw [Params.nega64ChallengeSet_C]
  exact fun _ h => h

variable (base : X.b = 2) (cap : X.L = 64) (writes : X.FPrimeComplete lay)
  (valid : run.Valid X)

include base cap writes valid in
theorem honest (i : ℕ) (hi : i ≤ run.last.val) :
    Honest Params.nega64ChallengeSet run.initial (i+1) (run.stage X lay (i+1)) := by
  have ok : X.valid (run.stage X lay i).zi (run.advice i) := by
    rw [stage_state]
    exact valid i hi
  rw [stage]
  induction i with
  | zero =>
    exact proveStep_zero_honest base.ge Params.nega64ChallengeSet lay writes run.initial _ ok
  | succ i ih =>
    have prev := ih (by omega) (by rw [stage_state]; exact valid _ (by omega))
    exact proveStep_honest (by decide : Q ≤ 2^64) (by decide) le_rfl base.ge
      Params.nega64ChallengeSet in_challenge (by rw [cap]; decide) lay writes run.initial
      (by rw [stage]; exact prev) (by omega) (by rw [cap]; omega) _ ok

include base cap writes valid in
theorem checked : (run.path X lay).Checked X.scheme := by
  intro i hi
  change i ≤ run.last at hi
  change (if i.val = 0 then (run.stage X lay (i.val+1)).run.acc = X.scheme.default
    else X.scheme.verify X.ppElems (i.val - 1) (run.stage X lay i.val).run.acc
      (run.stage X lay i.val).fresh ((run.path X lay).proof i) =
        some (run.stage X lay (i.val+1)).run.acc)
  rw [stage]
  by_cases hz : i.val = 0
  · simp only [hz,↓reduceIte,proveStep]
    rfl
  · have h := run.honest X lay base cap writes valid (i.val - 1) (by omega)
    rw [Nat.sub_add_cancel (by omega)] at h
    have fold := fold_honest (by decide : Q ≤ 2^64) (by decide) le_rfl base.ge
      Params.nega64ChallengeSet in_challenge run.initial h (by omega) (by rw [cap]; omega)
    simp only [hz,↓reduceIte,path,proveStep]
    exact fold.1

include base cap writes valid in
theorem transition (i : Fin 64) (hi : i ≤ run.last) :
    let H := run.path X lay
    X.scheme.Transition (H.input X.scheme i (run.advice i.val)) (H.output X.scheme i) := by
  let H := run.path X lay
  have ok := run.honest X lay base cap writes valid i.val hi
  have check := run.checked X lay base cap writes valid i hi
  have app : X.valid (run.stage X lay i.val).zi (run.advice i.val) :=
    by rw [stage_state]; exact valid _ hi
  refine ⟨app,?_,ok.out,?_⟩
  · change (run.stage X lay (i.val+1)).zi = X.F (run.stage X lay i.val).zi (run.advice i.val)
    rw [stage]
    rfl
  by_cases hz : i.val = 0
  · rw [ite_eq_left hz] at check
    have eq : i = 0 := Fin.ext hz
    exact Or.inl ⟨hz,by subst i; rfl,check⟩
  · rw [ite_eq_right hz] at check
    have before := run.honest X lay base cap writes valid (i.val-1) (by omega)
    rw [Nat.sub_add_cancel (by omega)] at before
    exact Or.inr ⟨Nat.pos_of_ne_zero hz,before.out,check⟩

end Run
end ProtogaLattice.RoK.Batch
