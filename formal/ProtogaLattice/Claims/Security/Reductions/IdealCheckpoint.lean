import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Full

/-! # Adaptive checkpoint extraction for the ideal message verifier -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK ChallengeWords HistoryAdaptiveFork.ChosenFile
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

open Exec.IVC.InteractiveGame.Checkpoint.Ideal

variable {I : Type} {seed : List UInt8} (A : StrategyTree I) (stmt : I → Statement seed)
  (m n : ℕ)

theorem ideal_checkpoint_acceptance (T : I × Key → Word) :
    ((program stmt (finiteTree A)).run (restrictTable (support A) T)).key.isSome = true ↔
      Accepts A stmt T :=
  Ideal.selects A stmt T

theorem ideal_checkpoint_length (T : I × Key → Word) :
    ((verifier stmt (support A) (A.run T)).trace (restrictTable (support A) T)).length = 33 :=
  Ideal.reads A stmt T

theorem ideal_checkpoint_original (T : I × Key → Word) (t : Adaptive.Tapes ↥(support A) m n) (e : Opening (2^19))
    (out : (recover A stmt m n T t).1 = some e) :
    Accepts A stmt T ∧ recovered seed (stmt (A.run T).1) (openingEncoding.encode e) :=
  Ideal.original A stmt m n T t e out

theorem ideal_checkpoint_support (T U : I × Key → Word) (eq : ∀ i k, k ∈ support A → T (i,k) = U (i,k)) :
    A.run T = A.run U ∧ (Accepts A stmt T ↔ Accepts A stmt U) ∧
      ∀ t, recover A stmt m n T t = recover A stmt m n U t :=
  Ideal.agree A stmt m n T U eq

variable [Fintype I] (q : ℕ) (limit : A.QueryBound q)
include limit

theorem ideal_checkpoint_loss :
    mean m n (fun (J : Adaptive.Grid I ↥(support A)) t =>
      let T := extendTable (Function.uncurry J)
      if Accepts A stmt T ∧ (recover A stmt m n T t).1 = none then (1:ℝ) else 0) ≤
        Adaptive.lossBound q m n :=
  Ideal.full_loss A stmt m n q limit

theorem ideal_checkpoint_executions :
    mean m n (fun (J : Adaptive.Grid I ↥(support A)) t =>
      ((recover A stmt m n (extendTable (Function.uncurry J)) t).2:ℝ)) ≤ 3*(q:ℝ)+4 :=
  Ideal.full_executions A stmt m n q limit

theorem ideal_checkpoint_queries :
    (program stmt (finiteTree A)).QueryBound (q+33) ∧
    mean m n (fun (J : Adaptive.Grid I ↥(support A)) t =>
      (((recover A stmt m n (extendTable (Function.uncurry J)) t).2 * (q+33):ℕ):ℝ)) ≤
      (3*(q:ℝ)+4) * (q+33) :=
  Ideal.full_queries A stmt m n q limit

end ProtogaLattice.Claims.Security
