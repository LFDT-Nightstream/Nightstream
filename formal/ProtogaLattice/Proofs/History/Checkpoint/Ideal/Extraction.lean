import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Trace

/-! # Extracting evidence from accepting v1 ideal-verifier runs -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

variable {I : Type} {D : Finset Key} {seed : List UInt8} (stmt : I → Statement seed)
  (P : Prover I D) (m n : ℕ)

noncomputable def extract (T : Addr I D → Word) (t : Adaptive.Tapes ↥D m n) :=
  Adaptive.extract stmt (program stmt P) (checked stmt P) (binding stmt P) m n (Function.curry T) t

theorem evidence (T : Addr I D → Word) (t : Adaptive.Tapes ↥D m n) (e : Opening (2^19))
    (out : (extract stmt P m n T t).1 = some e) :
    Accepted stmt P T ∧ recovered seed (stmt (P.run T).1) (openingEncoding.encode e) := by
  obtain ⟨i,k,h,ok⟩ := Adaptive.evidence stmt (program stmt P) (checked stmt P)
    (binding stmt P) m n (Function.curry T) t e out
  have hi : (P.run T).1 = i := (selected stmt P (Function.curry T) i k h).1
  rw [hi]
  refine ⟨(acceptance stmt P T).mp ?_,ok⟩
  change (Adaptive.verdict (program stmt P) (Function.curry T)).key.isSome = true
  rw [h]
  rfl

theorem miss_eq (T : Addr I D → Word) (t : Adaptive.Tapes ↥D m n) :
    (if Accepted stmt P T ∧ (extract stmt P m n T t).1 = none then (1:ℝ) else 0) =
    Adaptive.failure stmt (program stmt P) (checked stmt P) (binding stmt P) m n (Function.curry T) t := by
  have eq : (Adaptive.row (program stmt P) (Function.curry T)).isSome = true ↔ Accepted stmt P T := by
    rw [← acceptance,Adaptive.row,Option.isSome_map]
    rfl
  unfold Adaptive.failure
  simp only [Bool.and_eq_true,eq,Option.isNone_iff_eq_none]
  unfold extract
  split <;> simp_all

noncomputable local instance (priority := high) (D : Finset Key) (x y : ↥D) :
    Decidable (x = y) := Classical.propDecidable _

variable [Fintype I] (q : ℕ) (limit : P.QueryBound q)
include limit

theorem loss :
    (𝔼 J : Adaptive.Grid I ↥D, 𝔼 t : Adaptive.Tapes ↥D m n,
      if Accepted stmt P (Function.uncurry J) ∧ (extract stmt P m n (Function.uncurry J) t).1 = none then (1:ℝ) else 0) ≤
        Adaptive.lossBound q m n := by
  have bound := Adaptive.separate_loss stmt m n (book I D) final P (verifier stmt D) q limit
    (one_row stmt P) (one_key stmt P) (checked stmt P) (binding stmt P) (visits stmt P)
    (scheduled stmt P) (logs stmt P) separate
  refine le_trans (le_of_eq (expect_congr rfl fun J _ => ?_)) bound
  exact expect_congr rfl fun t _ => miss_eq stmt P m n (Function.uncurry J) t

theorem executions :
    (𝔼 J : Adaptive.Grid I ↥D, 𝔼 t : Adaptive.Tapes ↥D m n, ((extract stmt P m n (Function.uncurry J) t).2:ℝ)) ≤ 3*(q:ℝ)+4 := by
  have bound := Adaptive.executions stmt m n final P (verifier stmt D) q limit (one_row stmt P)
    (one_key stmt P) (checked stmt P) (binding stmt P) (visits stmt P)
  exact bound

theorem query_allowance :
    (program stmt P).QueryBound (q+33) ∧
    (𝔼 J : Adaptive.Grid I ↥D, 𝔼 t : Adaptive.Tapes ↥D m n, (((extract stmt P m n (Function.uncurry J) t).2 * (q+33):ℕ):ℝ)) ≤
      (3*(q:ℝ)+4) * (q+33) := by
  refine ⟨queries stmt P q limit,?_⟩
  simp only [Nat.cast_mul,Nat.cast_add,Nat.cast_ofNat,← Finset.expect_mul]
  exact mul_le_mul_of_nonneg_right (executions stmt P m n q limit) (by positivity)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
