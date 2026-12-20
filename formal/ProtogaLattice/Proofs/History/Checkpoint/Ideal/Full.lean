import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Support

/-! # Checkpoint recovery on the prover's full message space -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

variable {I : Type} {seed : List UInt8} (A : StrategyTree I) (stmt : I → Statement seed)
  (m n : ℕ)

noncomputable def recover (T : I × Key → Word) (t : Adaptive.Tapes ↥(support A) m n) :=
  extract stmt (finiteTree A) m n (restrictTable (support A) T) t

theorem original (T : I × Key → Word) (t : Adaptive.Tapes ↥(support A) m n) (e : Opening (2^19))
    (out : (recover A stmt m n T t).1 = some e) :
    Accepts A stmt T ∧ recovered seed (stmt (A.run T).1) (openingEncoding.encode e) := by
  obtain ⟨ok,h⟩ := evidence stmt (finiteTree A) m n (restrictTable (support A) T) t e out
  rw [finiteTree,restrict_run] at h
  exact ⟨(restrict_accepts A stmt T).mp ok,h⟩

theorem selects (T : I × Key → Word) :
    ((program stmt (finiteTree A)).run (restrictTable (support A) T)).key.isSome = true ↔
      Accepts A stmt T :=
  (acceptance stmt (finiteTree A) _).trans (restrict_accepts A stmt T)

theorem reads (T : I × Key → Word) :
    ((verifier stmt (support A) (A.run T)).trace (restrictTable (support A) T)).length = 33 :=
  trace_length stmt (A.run T) _ (support_fits A T)

theorem agree (T U : I × Key → Word) (eq : ∀ i k, k ∈ support A → T (i,k) = U (i,k)) :
    A.run T = A.run U ∧ (Accepts A stmt T ↔ Accepts A stmt U) ∧
      ∀ t, recover A stmt m n T t = recover A stmt m n U t := by
  have h : restrictTable (support A) T = restrictTable (support A) U :=
    funext fun k => eq k.1 k.2 k.2.property
  refine ⟨?_,?_,fun t => ?_⟩
  · rw [← restrict_run A (Subset.refl _) T,← restrict_run A (Subset.refl _) U,h]
  · rw [← restrict_accepts,← restrict_accepts A stmt U,h]
  · rw [recover,recover,h]

theorem recover_extend (T : Addr I (support A) → Word) (t : Adaptive.Tapes ↥(support A) m n) :
    recover A stmt m n (extendTable T) t = extract stmt (finiteTree A) m n T t := by
  have eq : restrictTable (support A) (extendTable T) = T := by
    funext k
    exact answers_at T k.1 k.2
  rw [recover,eq]

noncomputable def mean {I K : Type} [Fintype I] [Fintype K] (m n : ℕ)
    (f : Adaptive.Grid I K → Adaptive.Tapes K m n → ℝ) : ℝ :=
  𝔼 J, 𝔼 t, f J t

variable [Fintype I] (q : ℕ) (limit : A.QueryBound q)
include limit

theorem full_loss :
    mean m n (fun (J : Adaptive.Grid I ↥(support A)) t =>
      let T := extendTable (Function.uncurry J)
      if Accepts A stmt T ∧ (recover A stmt m n T t).1 = none then (1:ℝ) else 0) ≤
        Adaptive.lossBound q m n := by
  have h := loss stmt (finiteTree A) m n q (restrict_bound A _ q limit)
  unfold mean
  refine le_trans (le_of_eq (expect_congr rfl fun J _ => expect_congr rfl fun t _ => ?_)) h
  simp only [recover_extend,extend_accepts]

theorem full_executions :
    mean m n (fun (J : Adaptive.Grid I ↥(support A)) t =>
      ((recover A stmt m n (extendTable (Function.uncurry J)) t).2:ℝ)) ≤ 3*(q:ℝ)+4 := by
  unfold mean
  simp only [recover_extend]
  exact executions stmt (finiteTree A) m n q (restrict_bound A _ q limit)

theorem full_queries :
    (program stmt (finiteTree A)).QueryBound (q+33) ∧
    mean m n (fun (J : Adaptive.Grid I ↥(support A)) t =>
      (((recover A stmt m n (extendTable (Function.uncurry J)) t).2 * (q+33):ℕ):ℝ)) ≤
      (3*(q:ℝ)+4) * (q+33) := by
  unfold mean
  simp only [recover_extend]
  exact query_allowance stmt (finiteTree A) m n q (restrict_bound A _ q limit)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
