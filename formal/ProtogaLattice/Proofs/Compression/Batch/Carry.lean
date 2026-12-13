import ProtogaLattice.Proofs.Compression.Batch.Stages

/-! # The public transcript recomputes the prover's actual running witness -/

namespace ProtogaLattice.RoK.Batch.Run

open Math Protocols Protocols.IVC Exec Exec.IVC LaneIVC
open scoped Matrix

set_option maxRecDepth 4096
attribute [local instance high] Circuit.neZero_64
attribute [local irreducible] LaneIVC.stateHash LaneIVC.ppElems LaneIVC.fold
  Params.nega64ChallengeSet negaChallenges Duplex.hash LaneIVC.pp laneChallenges
local notation "Q" => Params.v1Modulus

variable {r κ n l e s p t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneIVC Q r 64 64 κ n l e s p t)

theorem fold_value (a : ProverState X) (hf : a.fresh.1 = X.key *ᵥ a.w) :
    let stmt : LaneStatement Q r 64 κ n l s p t X.dk.cs.w :=
      ⟨X.pp,a.run.index,a.run.acc,a.fresh.1,a.fresh.2⟩
    let c := (laneChallenges X.xof stmt (X.fold a).1).c
    (fun j => RqC.toRq ((X.fold a).2.w j)) =
      (fun j => RqC.toRq (a.run.w j)) + RqC.toRq c • (fun j => RqC.toRq (a.w j)) := by
  dsimp only
  rw [X.fold_eq (by decide),hf]
  funext j
  exact (RqC.toRq_add _ _).trans (congrArg (_ + ·) (RqC.toRq_mul _ _))

variable (run : Run X) (lay : X.Layout)
  (base : X.b = 2) (cap : X.L = 64) (writes : X.FPrimeComplete lay) (valid : run.Valid X)

theorem active (i : Fin 64) (hi : i ≤ run.last) :
    run.cells X lay i = fun j => RqC.toRq ((run.stage X lay (i.val+1)).w j) :=
  ite_eq_left hi

include base cap writes valid in
theorem running (i : ℕ) (hi : i ≤ run.last.val) :
    accumulate (weight X (run.path X lay)) (run.cells X lay) i =
      fun j => RqC.toRq ((run.stage X lay (i+1)).run.w j) := by
  induction i with
  | zero =>
    rw [accumulate]
    funext j
    exact (RqC.toRq_zero (q := Q) (N := 64)).symm
  | succ i ih =>
    have before := run.honest X lay base cap writes valid i (by omega)
    have idx : (run.stage X lay (i+1)).run.index = i := by simpa using before.index
    let a : Fin 64 := ⟨i,by omega⟩
    let b : Fin 64 := ⟨i+1,by omega⟩
    have fa : Fin.ofNat 64 i = a := Fin.ext (Nat.mod_eq_of_lt a.isLt)
    have fb : Fin.ofNat 64 (i+1) = b := Fin.ext (Nat.mod_eq_of_lt b.isLt)
    have hz : b.val ≠ 0 := Nat.succ_ne_zero _
    have h := fold_value X (run.stage X lay (i+1)) before.fresh
    dsimp only at h
    rw [idx] at h
    rw [accumulate,ih (by omega),fa,run.active X lay a (by exact (Nat.le_of_succ_le hi))]
    have next : (run.stage X lay (i+1+1)).run = (X.fold (run.stage X lay (i+1))).2 := by
      rw [stage]
      simp only [proveStep,Nat.succ_ne_zero,↓reduceIte]
    rw [next,weight,fa,fb]
    have pr : (run.path X lay).proof b = (X.fold (run.stage X lay (i+1))).1 := by
      simp only [path,hz,↓reduceIte]
      rfl
    rw [pr]
    exact h.symm

include base cap writes valid in
theorem written (i : Fin 64) (hi : i ≤ run.last) :
    let H := run.path X lay
    let z := lay.write (H.input X.scheme i (run.advice i.val)) (H.output X.scheme i)
    run.cells X lay i = fun j => RqC.toRq (X.lay.encodeLaneC z j) := by
  let H := run.path X lay
  let a := run.stage X lay i.val
  let fo := if i.val = 0 then (X.zeroProof,laneInitState) else X.fold a
  have next : run.stage X lay (i.val+1) = X.proveStep lay run.initial i.val a (run.advice i.val) :=
    by rw [stage]
  have out := (run.honest X lay base cap writes valid i.val hi).out
  have pr : H.proof i = fo.1 := by
    by_cases z : i.val = 0 <;> simp only [H,path,fo,z,↓reduceIte,a]
  have eq : H.output X.scheme i =
      ⟨X.F a.zi (run.advice i.val),fo.2.acc,
        X.stateHash ⟨X.ppElems,i.val+1,run.initial,X.F a.zi (run.advice i.val),fo.2.acc⟩⟩ := by
    change Protocols.IVC.Output.mk (run.stage X lay (i.val+1)).zi
      (run.stage X lay (i.val+1)).run.acc (X.scheme.out (run.stage X lay (i.val+1)).fresh) = _
    have e : X.scheme.out (run.stage X lay (i.val+1)).fresh =
        X.stateHash ⟨X.ppElems,i.val+1,run.initial,(run.stage X lay (i.val+1)).zi,
          (run.stage X lay (i.val+1)).run.acc⟩ := out
    rw [e,next]
    rfl
  dsimp only
  rw [run.active X lay i hi,next,eq,Trace.input,pr]
  rfl

end ProtogaLattice.RoK.Batch.Run
