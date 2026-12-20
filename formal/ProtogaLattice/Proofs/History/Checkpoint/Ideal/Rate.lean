import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Experiment

/-! # Fixed-candidate error on the original byte distribution and the cost of a timeout -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

open HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype
open scoped BigOperators
attribute [local irreducible] Hit fails Good candidate trial result attempt BadRead

variable {a : Application} {seed : List UInt8} {Ω : Type} [Fintype Ω] [Nonempty Ω]
  (A : Prover a seed) (H G : Ω → Environment) (s : Statement seed) (n : ℕ)

noncomputable def hitRate (w : Openings) := 𝔼 i, indicator (BadRead A (H i) s w)

noncomputable def worstRead := sSup (insert 0 (Set.range (hitRate A H s)))

theorem bounded : BddAbove (insert 0 (Set.range (hitRate A H s))) := by
  refine ⟨1,?_⟩
  rintro r (eq | ⟨w,rfl⟩)
  · rw [eq]; norm_num
  · exact expect_le univ_nonempty fun i _ => by unfold indicator; split <;> norm_num

theorem read_le (w : Openings) : hitRate A H s w ≤ worstRead A H s :=
  le_csSup (bounded A H s) (.inr ⟨w,rfl⟩)

omit [Nonempty Ω] in
theorem read_bound (ε : ℝ) (pos : 0 ≤ ε) (pointwise : ∀ w, hitRate A H s w ≤ ε) :
    worstRead A H s ≤ ε := by
  unfold worstRead
  apply csSup_le (Set.insert_nonempty _ _)
  rintro r (eq | ⟨w,rfl⟩)
  · rw [eq]; exact pos
  · exact pointwise w

omit [Nonempty Ω] in
theorem charged (w : Openings) : fixedHit (draw A H G s) w ≤ hitRate A H s w := by
  unfold fixedHit hitRate
  refine expect_le_expect fun i _ => ?_
  unfold indicator
  split
  next h =>
    obtain ⟨y,ok,hit⟩ := h
    rw [ite_eq_left (located A (H i) (G i) s y ok w hit)]
  next => split <;> norm_num

theorem recovery_loss :
    (𝔼 i, 𝔼 t : Tape Ω n, missing A H G s n i t) ≤
      (𝔼 i, indicator (NoPair A H G s i)) + (𝔼 i, indicator (Alias A H G s i)) +
        worstRead A H s + 1/((n:ℝ)+1) := by
  have ready : Allowed (draw A H G s) := fun i y ok => allowed A (H i) (G i) s y ok
  have nonneg : 0 ≤ worstRead A H s := le_csSup (bounded A H s) (.inl rfl)
  have h := weighted (draw A H G s) n (worstRead A H s) nonneg ready
    (fun w => (charged A H G s w).trans (read_le A H s w))
  simp only [split_miss,expect_add_distrib,Fintype.expect_const]
  linarith only [h]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
