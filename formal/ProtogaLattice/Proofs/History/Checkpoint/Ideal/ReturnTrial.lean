import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnEvidence

/-! # Stopping at the first pair with the original initial visit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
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
open FinalResponse
attribute [local irreducible] candidate Good certificate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "V" => visited a seed A slack m
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m

noncomputable def labels (i : Sample slack m) := (R i).bind invalidLabel

abbrev ReturnTape (k : VisitKey) := Retry.Tape ↥(pool V k) n

variable (k : VisitKey) (i : Sample slack m)
local notation "T" => ReturnTape a seed A slack m n k

noncomputable def resumePair (t : T) : Option (ReturnProof a seed) × ℕ :=
  match R i with
  | none => (none,0)
  | some x =>
    match joinForks x x with
    | some e => (some e,0)
    | none =>
      let pair := seek V S n k t
      (pair.1.bind (fun j => (R j.val).bind (joinForks x)),pair.2)

theorem return_sound (hit : S i = some k) (t : T) (e : ReturnProof a seed)
    (out : (resumePair a seed A slack m n k i t).1 = some e) :
    ∃ r, result A (initial a seed slack m i) = some r ∧ Proves (statement a seed r.1) e := by
  obtain ⟨x,hx,_⟩ := (retained_route a seed A slack m i k).mp hit
  refine ⟨x.val.first,(retained_origin a seed A slack m i x hx).2.1,?_⟩
  simp only [resumePair,hx] at out
  cases early : joinForks x x with
  | some u =>
    simp only [early] at out
    exact join_sound x x (.inl rfl) e (early.trans out)
  | none =>
    simp only [early] at out
    obtain ⟨j,found,pair⟩ := Option.bind_eq_some_iff.mp out
    obtain ⟨y,hy,got⟩ := Option.bind_eq_some_iff.mp pair
    have same := hit.trans (seek_selected V S n k t j found).symm
    exact join_sound x y (route_match a seed A slack m i x j.val y hx hy same) e got

noncomputable def missedReturn :=
  𝔼 t, indicator ((resumePair a seed A slack m n k i t).1 = none)

theorem missed_return (hit : S i = some k) :
    missedReturn a seed A slack m n k i ≤ unresolved V S (labels a seed A slack m) n k i := by
  obtain ⟨x,hx,_⟩ := (retained_route a seed A slack m i k).mp hit
  apply expect_le_expect
  intro t _
  have pos (u : Option ↥(pool V k)) : 0 ≤ Retry.miss
      (repeatsAt V (labels a seed A slack m) k (labels a seed A slack m i)) u := by
    cases u with
    | none => exact zero_le_one
    | some j => rw [Retry.miss]; split <;> norm_num
  unfold indicator
  split
  next miss =>
    simp only [resumePair,hx] at miss
    cases early : joinForks x x with
    | some u => simp [early] at miss
    | none =>
      simp only [early] at miss
      cases found : (seek V S n k t).1 with
      | none => exact le_rfl
      | some j =>
        obtain ⟨y,hy,_⟩ := (retained_route a seed A slack m j.val k).mp (seek_selected V S n k t j found)
        simp only [found,Option.bind_some,hy] at miss
        obtain ⟨yes,eq⟩ := join_miss x y miss
        simp [Retry.miss,repeatsAt,sameLabel,labels,hx,hy,eq,yes]
  next => exact pos _

noncomputable def returnFailure :=
  dropped a seed A slack m i + atReturn S (missedReturn a seed A slack m n) i

noncomputable def returnPrice (price : Sample slack m → ℕ) :=
  𝔼 t, (prefixCost (fun j : pool V k => price j.val) n t
    (resumePair a seed A slack m n k i t).2 : ℝ)

theorem return_price (price : Sample slack m → ℕ) :
    returnPrice a seed A slack m n k i price ≤ searchPrice V S price n k i := by
  apply expect_le_expect
  intro t _
  unfold resumePair
  split
  · simp [prefix_zero]
  next =>
    split
    · simp [prefix_zero]
    · exact le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
