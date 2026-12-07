import ProtogaLattice.Proofs.History.Checkpoint.Block.Yield

/-! # Charging a measured event at a selected block of the original accepted file -/

namespace ProtogaLattice.Exec.IVC.CheckpointStageCharge
open AdaptiveFoldGame
open CheckpointBlockChosen CheckpointBlockVisit CheckpointPermutation CheckpointBlockVisits
  CheckpointBlockExposure CheckpointBlockWork CheckpointFinalBlock AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
open RoK.SelectedCheckpoint RoK.PermQuery OracleComp Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)
variable (address : File a seed → World → Block)
abbrev Meter := Measure (Option (Submission a seed))

open scoped Classical in
noncomputable def measured (A : Producer a seed) (charge : Meter a seed) (p : World) : ℝ :=
  let B := forward (checkedProgram a seed A)
  match B.run (answer p) with
  | none => 0
  | some r => if escape a seed A p then 0 else
      let x := address r.1 p
      match (inspect x B []).run (answer p) with
      | .found s => if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5 then
          charge x s.next s.before live.2.1 live.2.2 ⟨p,live.1⟩ else 0
      | _ => 0

theorem point (A : Producer a seed) (charge : Meter a seed) (nonneg : ∀ x k h f r p, 0 ≤ charge x k h f r p)
    (p : Completion []) :
    measured a seed address A charge p.val ≤ charges charge (forward (checkedProgram a seed A)) [] p := by
  classical
  let B := forward (checkedProgram a seed A)
  have pos := charges_nonneg charge nonneg B [] p
  unfold measured
  dsimp only
  rw [← show B = forward (checkedProgram a seed A) from rfl]
  cases out : B.run (answer p.val) with
  | none => simpa only [B,out] using pos
  | some row =>
    dsimp only
    split
    · exact pos
    · let x := address row.1 p.val
      simp only [← show x = address row.1 p.val from rfl]
      generalize hit : (inspect x B []).run (answer p.val) = found
      cases found with
      | previous | absent | inverse => exact pos
      | found s =>
        dsimp only
        split
        next live =>
          have site := hit
          rw [inspect,ite_eq_right (by simp)] at site
          have bound := located_charge charge nonneg x _ [] p s live.1 site
          simpa only [atQuery,dite_eq_left live.2.1,dite_eq_left live.2.2] using bound
        next => exact pos

theorem original_mean (A : Producer a seed) (charge : Meter a seed)
    (pos : ∀ x k h f r p, 0 ≤ charge x k h f r p) (rate : ℝ) (nonneg : 0 ≤ rate)
    (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5)
    (fixedSite : ∀ x k h (fresh : x ∉ h.map Prod.fst) (fits : h.length < Q^5),
      Nonempty (Completion h) → h.length ≤ N → (𝔼 p, charge x k h fresh fits p) ≤ rate) :
    (𝔼 p : World, measured a seed address A charge p) ≤ N*rate := by
  have bounded := (mixed_bound a seed _ _ budget)
  let base := emptyCompletion.symm (Equiv.refl Block)
  have all := charges_bound charge rate nonneg N room fixedSite _ [] base N bounded (by simp)
  have eq := Fintype.expect_equiv emptyCompletion.symm (measured a seed address A charge) (fun p => measured a seed address A charge p.val) (fun _ => rfl)
  exact eq.le.trans
    ((expect_le_expect (s := univ) (fun p _ => point a seed address A charge pos p)).trans all)

theorem measured_sub (A : Producer a seed) (u v : Meter a seed) (p : World) :
    measured a seed address A (fun x k h f r w => u x k h f r w - v x k h f r w) p =
      measured a seed address A u p - measured a seed address A v p := by
  classical
  unfold measured
  dsimp only
  cases out : (forward (checkedProgram a seed A)).run (answer p) with
  | none => exact (sub_self _).symm
  | some r =>
    by_cases esc : escape a seed A p
    · simp [esc]
    · simp only [ite_eq_right esc]
      cases site : (inspect (address r.1 p) (forward (checkedProgram a seed A)) []).run (answer p) with
      | found s => dsimp only; split <;> simp_all only [sub_self]
      | previous | inverse | absent => exact (sub_self _).symm

theorem retained (A : Producer a seed) (before after : Meter a seed) (value : World → ℝ)
    (original : ∀ p, value p = measured a seed address A before p)
    (subset : ∀ x k h f r p, after x k h f r p ≤ before x k h f r p)
    (rate : ℝ) (nonneg : 0 ≤ rate) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5)
    (fixed : ∀ x k h (f : x ∉ h.map Prod.fst) (r : h.length < Q^5),
      Nonempty (Completion h) → h.length ≤ N →
      (𝔼 p, before x k h f r p) - (𝔼 p, after x k h f r p) ≤ rate) :
    (𝔼 p, value p) - N*rate ≤ 𝔼 p, measured a seed address A after p := by
  let missing : Meter a seed := fun x k h f r p => before x k h f r p - after x k h f r p
  have miss := original_mean a seed address A missing (fun x k h f r p => sub_nonneg.mpr (subset x k h f r p))
    rate nonneg N budget room (fun x k h f r live size => by
      dsimp only [missing]
      rw [expect_sub_distrib]
      exact fixed x k h f r live size)
  simp_rw [missing,measured_sub] at miss
  rw [expect_sub_distrib] at miss
  simp_rw [original]
  linarith only [miss]

end ProtogaLattice.Exec.IVC.CheckpointStageCharge
