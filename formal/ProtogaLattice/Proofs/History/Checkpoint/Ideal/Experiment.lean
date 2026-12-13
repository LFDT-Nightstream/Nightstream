import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Fallback

/-! # Repeated byte forks for one predecessor statement -/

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
attribute [local irreducible] Hit fails Good candidate trial result attempt

variable {a : Application} {seed : List UInt8} {Ω : Type}
  (A : Prover a seed) (H G : Ω → Environment) (s : Statement seed) (n : ℕ)

noncomputable def draw (i : Ω) := trial A (H i) (G i) s

noncomputable def extract (i : Ω) (t : Tape Ω n) := Checkpoint.run (draw A H G s) n i t

theorem evidence (i : Ω) (t : Tape Ω n) (e : Opening (2^19))
    (out : (extract A H G s n i t).1 = some e) :
    ∃ r, result A (H i) = some r ∧ statement a seed r.1 = s ∧
      recovered seed (statement a seed r.1) (openingEncoding.encode e) := by
  have first : ∃ y, draw A H G s i = some y := by
    cases h : draw A H G s i with
    | some y => exact ⟨_,rfl⟩
    | none => simp only [extract,Checkpoint.run,h,reduceCtorEq] at out
  obtain ⟨y,hy⟩ := first
  obtain ⟨r,ok,eq⟩ := first_statement A (H i) (G i) s y hy
  refine ⟨r,ok,eq,?_⟩
  rw [eq]
  exact Checkpoint.sound (draw A H G s) (below_cap A (H i) (G i) s y hy) n i t e out

def NoPair (i : Ω) : Prop := Selected A (H i) s ∧ attempt A (H i) (G i) = none

def Alias (i : Ω) : Prop :=
  ∃ x, attempt A (H i) (G i) = some x ∧ input x = s ∧ DigestCollision x

noncomputable def indicator (p : Prop) : ℝ := if p then 1 else 0

noncomputable def missing (i : Ω) (t : Tape Ω n) :=
  indicator (Selected A (H i) s ∧ (extract A H G s n i t).1 = none)

theorem split_miss (i : Ω) (t : Tape Ω n) :
    missing A H G s n i t =
      indicator (NoPair A H G s i) + indicator (Alias A H G s i) + lost (draw A H G s) n i t := by
  have iff := available A (H i) (G i) s
  unfold missing NoPair Alias lost acceptsDraw
  simp only [indicator,Bool.and_eq_true,Option.isNone_iff_eq_none,extract,draw,iff]
  cases h : attempt A (H i) (G i) with
  | none =>
    simp only [reduceCtorEq,false_and,exists_false,ite_false,add_zero,and_true]
    have no : trial A (H i) (G i) s = none := by rw [trial,h]; rfl
    simp [Checkpoint.run,draw,no]
  | some x =>
    have sel := selected A (H i) (G i) s x h
    simp only [sel,Option.some.injEq,exists_eq_left',reduceCtorEq,and_false,ite_false,zero_add]
    by_cases eq : input x = s
    · by_cases coll : DigestCollision x
      · have no : trial A (H i) (G i) s = none := by
          rw [trial,h,Option.bind_some,project,dite_eq_left eq,dite_eq_right (not_not.mpr coll)]
        simp [eq,coll,Checkpoint.run,draw,no]
      · simp [eq,coll]
    · simp [eq]

variable [Fintype Ω] [Nonempty Ω]

theorem executions :
    (𝔼 i : Ω, 𝔼 t : Tape Ω n, ((2:ℝ) + 2 * ((extract A H G s n i t).2:ℝ))) ≤ 4 := by
  simp only [extract,expect_add_distrib,Fintype.expect_const,← Finset.mul_expect]
  linarith only [paid (draw A H G s) n]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
