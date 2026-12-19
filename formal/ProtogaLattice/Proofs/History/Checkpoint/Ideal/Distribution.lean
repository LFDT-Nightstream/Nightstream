import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Bounds

/-! # Selecting the predecessor after the first mixed execution -/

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

variable {a : Application} {seed : List UInt8} {Ω : Type}
  (A : Prover a seed) (H G : Ω → Environment) (n : ℕ)

noncomputable def run (i : Ω) (t : Tape Ω n) : Option (Opening (2^19)) × ℕ :=
  match result A (H i) with
  | none => (none,0)
  | some r => extract A H G (statement a seed r.1) n i t

theorem original_evidence (i : Ω) (t : Tape Ω n) (e : Opening (2^19))
    (out : (run A H G n i t).1 = some e) :
    ∃ r, result A (H i) = some r ∧ recovered seed (statement a seed r.1) (openingEncoding.encode e) := by
  unfold run at out
  split at out
  · contradiction
  next r h =>
    obtain ⟨u,ok,_,found⟩ := evidence A H G _ n i t e out
    exact ⟨u,ok,found⟩

noncomputable def unpaired (i : Ω) :=
  indicator ((result A (H i)).isSome = true ∧ attempt A (H i) (G i) = none)

noncomputable def aliasLoss (i : Ω) :=
  indicator (∃ x, attempt A (H i) (G i) = some x ∧ DigestCollision x)

noncomputable def failure (i : Ω) (t : Tape Ω n) :=
  indicator ((result A (H i)).isSome = true ∧ (run A H G n i t).1 = none)

theorem selected_loss (i : Ω) (t : Tape Ω n) (r : Submission a seed) (h : result A (H i) = some r) :
    failure A H G n i t ≤ unpaired A H G i + aliasLoss A H G i +
      lost (draw A H G (statement a seed r.1)) n i t := by
  let s := statement a seed r.1
  have sel : Selected A (H i) s := ⟨r,h,rfl⟩
  have eq : failure A H G n i t = missing A H G s n i t := by
    simp [failure,run,missing,sel,h,s]
  have first : indicator (NoPair A H G s i) = unpaired A H G i := by
    simp [NoPair,unpaired,sel,h]
  have aliasLe : indicator (Alias A H G s i) ≤ aliasLoss A H G i := by
    unfold aliasLoss indicator
    split
    next yes =>
      obtain ⟨x,hit,_,dup⟩ := yes
      rw [ite_eq_left (show ∃ x, attempt A (H i) (G i) = some x ∧ DigestCollision x from ⟨x,hit,dup⟩)]
    next => split <;> norm_num
  rw [eq,split_miss,first]
  exact add_le_add (add_le_add le_rfl aliasLe) le_rfl

variable [Fintype Ω]

noncomputable def active :=
  univ.biUnion fun i => ((result A (H i)).map (fun r => statement a seed r.1)).toFinset

theorem reaches (i : Ω) (r : Submission a seed) (ok : result A (H i) = some r) :
    statement a seed r.1 ∈ active A H := by
  exact mem_biUnion.mpr ⟨i,mem_univ _,by simp [ok]⟩

theorem decompose (i : Ω) (t : Tape Ω n) :
    failure A H G n i t ≤ unpaired A H G i + aliasLoss A H G i +
      ∑ s ∈ active A H, lost (draw A H G s) n i t := by
  have pos (s : Statement seed) (_ : s ∈ active A H) : 0 ≤ lost (draw A H G s) n i t := by
    unfold lost; split <;> norm_num
  cases h : result A (H i) with
  | none =>
    have aliasPos : 0 ≤ aliasLoss A H G i := by unfold aliasLoss indicator; split <;> norm_num
    have zero : failure A H G n i t = 0 := by simp [failure,h,indicator]
    rw [zero]
    exact add_nonneg (add_nonneg (by simp [unpaired,indicator,h]) aliasPos) (sum_nonneg pos)
  | some r =>
    exact (selected_loss A H G n i t r h).trans
      (add_le_add le_rfl (single_le_sum pos (reaches A H i r h)))

variable [Nonempty Ω]

theorem loss :
    (𝔼 i, 𝔼 t, failure A H G n i t) ≤
      (𝔼 i, unpaired A H G i) + (𝔼 i, aliasLoss A H G i) +
        ∑ s ∈ active A H, (worstRead A H s + 1/((n:ℝ)+1)) := by
  refine le_trans (expect_le_expect fun i _ => expect_le_expect fun t _ => decompose A H G n i t) ?_
  simp only [expect_add_distrib,Fintype.expect_const,expect_sum_comm]
  refine add_le_add le_rfl (sum_le_sum fun s _ => ?_)
  exact weighted (draw A H G s) n (worstRead A H s) (le_csSup (bounded A H s) (.inl rfl))
    (fun i y ok => allowed A (H i) (G i) s y ok) (fun w => (charged A H G s w).trans (read_le A H s w))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
