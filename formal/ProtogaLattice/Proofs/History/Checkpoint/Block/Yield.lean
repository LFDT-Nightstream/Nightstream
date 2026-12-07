import ProtogaLattice.Proofs.History.Checkpoint.Block.Opening


/-! # Recovery probability for the final block selected by the original checked submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockYield
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointPermutation
open CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock RoK.SelectedCheckpoint
open Finset Fintype
open scoped BigOperators
local notation "q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

open scoped Classical in
noncomputable def siteYield (x : Block) (s : Site Block (Option (Submission a seed))) (p : World) (n : ℕ) : ℝ :=
  if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < q^5 then
    let start : Completion s.before := ⟨p,live.1⟩
    𝔼 ys, if (attempt start live.2.1 live.2.2 (report a seed x s.next s.before) n ys).isSome then (1:ℝ) else 0
  else 0

open scoped Classical in
noncomputable def recovered (A : Producer a seed) (p : World) (n : ℕ) : ℝ :=
  let B := forward (checkedProgram a seed A)
  match B.run (RoK.PermQuery.answer p) with
  | none => 0
  | some r => if escape a seed A p then 0 else
      let x := finalInput a seed r.1 p
      match (inspect x B []).run (RoK.PermQuery.answer p) with
      | .found s => siteYield a seed x s p n
      | _ => 0

theorem option_total {T V : Type} [Fintype T] [Nonempty T] (f : T → Option V) :
    (𝔼 t, if (f t).isSome then (1:ℝ) else 0) + (𝔼 t, if (f t).isNone then (1:ℝ) else 0) = 1 := by
  rw [← expect_add_distrib,← Fintype.expect_const (ι := T) (1:ℝ)]
  apply expect_congr rfl
  intro t _
  cases f t <;> norm_num

attribute [local irreducible] CheckpointBlockFamily.available hub attempt in
theorem site_total (x : Block) (s : Site Block (Option (Submission a seed))) (p : World) (n : ℕ) :
    siteYield a seed x s p n + (siteStats a seed x s p n).1 = 1 := by
  classical
  unfold siteYield siteStats
  split
  · rename_i live
    let start : Completion s.before := ⟨p,live.1⟩
    let b := key x s.before start
    have free : b ∉ s.before.map Prod.snd := hub_free (p x) s.before live.2.2
    let : Nonempty (CheckpointBlockFamily.UnusedWords b s.before) :=
      ⟨⟨finalWords b,CheckpointBlockFamily.original_available (b := b) free⟩⟩
    exact option_total (fun ys => attempt start live.2.1 live.2.2 (report a seed x s.next s.before) n ys)
  · norm_num

noncomputable def accepted (A : Producer a seed) (p : World) : ℝ :=
  if ((forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p)).isSome then 1 else 0

open HistoryCheckpointBytes OracleComp in
theorem accepted_original (A : Producer a seed) (p : World) :
    accepted a seed A p = 1 ↔ ∃ r : Submission a seed,
      evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r ∧
      checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2 := by
  unfold accepted checkedProgram
  rw [forward_run,guard_value]
  constructor
  · intro yes
    cases got : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) with
    | none => simp [got] at yes
    | some r => exact ⟨r,(verified_row a seed p A r).mp got⟩
  · rintro ⟨r,result⟩
    rw [(verified_row a seed p A r).mpr result]
    rfl

theorem total (A : Producer a seed) (p : World) (n : ℕ) :
    recovered a seed A p n + (selected a seed A p n).1 = accepted a seed A p := by
  classical
  unfold recovered CheckpointBlockChosen.selected accepted
  simp only [record_value,escape]
  cases out : (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) with
  | none => norm_num
  | some r =>
    simp only [Option.isSome_some,ite_true]
    by_cases escaped : escape a seed A p <;> simp only [escape] at escaped
    · norm_num [escaped]
    · cases (inspect (finalInput a seed r.1 p) (forward (checkedProgram a seed A)) []).run (RoK.PermQuery.answer p) with
      | found s => simpa [escaped] using site_total a seed (finalInput a seed r.1 p) s p n
      | previous | inverse | absent => norm_num [escaped]

theorem adaptive_opening_yield (A : Producer a seed) (N n : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < q^5) :
    (𝔼 p : World, accepted a seed A p) - (capacityLoss N + N * loss N n) ≤
      (𝔼 p : World, recovered a seed A p n) ∧ (𝔼 p : World, (selected a seed A p n).2) ≤ N := by
  obtain ⟨miss,work⟩ := selected_retry a seed A N n budget room
  have eq := Finset.expect_congr (s := (univ : Finset World)) rfl fun p _ => total a seed A p n
  rw [expect_add_distrib] at eq
  exact ⟨by linarith,work⟩
end ProtogaLattice.Exec.IVC.CheckpointBlockYield
