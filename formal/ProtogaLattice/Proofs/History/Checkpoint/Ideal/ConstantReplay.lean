import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantFork

/-! # No private evidence can be emitted without a successful fork comparison -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost
open CheckpointFullOutput
open CheckpointPairFuel (limit)
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "full" => recover a seed A slack m n N k (bitPrice slack k)
attribute [local irreducible] retained recover singleTape joinForks second

local notation "R" => retained a seed A slack m
theorem no_join (miss : ∀ (i j : Sample slack m) (x y : Fork a seed A),
    R i = some x → R j = some y → joinForks x y = none)
    (p : World) (cap : ℕ) (t : Word cap) :
    (singleTape a seed A slack m n N k p cap t).join = none := by
  by_contra hit
  let g : Option (Option (ReturnProof a seed)) → ℝ := fun x => indicator (x.join ≠ none)
  have pos : 0 < 𝔼 s, g (singleTape a seed A slack m n N k p cap s) := by
    apply expect_pos'
    · intro s _
      unfold g indicator
      split <;> simp
    · exact ⟨t,mem_univ _,by simp [g,indicator,hit]⟩
  rw [single_law] at pos
  have empty (i : Sample slack m) (s : Retry.Tape (Coins slack m N k) n) :
      (full i s).1 = none := by
    rw [recover_value]
    cases h : route a seed A slack m i with
    | none => rfl
    | some key =>
      obtain ⟨x,hx,_⟩ := (retained_route a seed A slack m i key).mp h
      simp only [Option.bind_some,resume,prefer,hx,miss i i x x hx hx]
      cases second a seed A slack m n N k key i s with
      | none => rfl
      | some v =>
        simp only [Option.bind_some,joinLog,hx]
        cases hy : R (rebuild a seed slack m v) with
        | none => rfl
        | some y => exact miss i _ x y hx hy
  have zero (r : Bits slack m) (s : Retry.Tape (Coins slack m N k) n) :
      g (if (full (p,r) s).2 ≤ cap then some (full (p,r) s).1 else none) = 0 := by
    split <;> simp [g,indicator,empty]
  simp only [zero,Fintype.expect_const,lt_self_iff_false] at pos

variable (c : Profile) (key : KeyInput) (stage : Stage key) (i : Fin 64)
local notation "row" => atFold key stage i
local notation "salt" => List.ofFn key.seed
local notation "P" => evidencePlan key.app salt (row) 16 c.retries c.retries budget 4

theorem fixed_emitted (r : CheckpointBlockChosen.Row key.app salt)
    (fixed : CheckpointFixedRow.Returns key.app salt (row) r) (p : World) (w : Word c.width) :
    emitted c key stage i p w = none := by
  by_contra hit
  obtain ⟨e,out⟩ := Option.ne_none_iff_exists.mp hit
  obtain ⟨v,got,eq⟩ := Option.bind_eq_some_iff.mp out.symm
  obtain ⟨_,q,real⟩ := realized blockCodec 6 (P (unpack c w).1) (compatible key stage i p)
    c.fuel (unpack c w).2 v got
  have law := congrArg Prod.fst real
  rw [Lazy.record,Prod.fst,evidence_value,
    no_join _ _ _ _ _ _ _ _ (fixed_join r fixed 16 c.retries)] at law
  cases (show (none : Option (ReturnProof key.app salt)) = some e from law.trans eq)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
