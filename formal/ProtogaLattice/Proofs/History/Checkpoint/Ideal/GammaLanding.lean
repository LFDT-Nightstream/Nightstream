import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaBalance
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaBudget

/-! # Charging an adaptive gamma return once across all possible initial visits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound mixed_bound)
open RoK.SelectedCheckpoint (inspect)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open CheckpointInitialBlock (absorbedOps rawInput)
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (n : ℕ)
local notation "pick" => selected a seed A
local notation "keys" => stageKeys a seed A (absorbedOps a seed)

noncomputable def landing (p : World) (t : Retry.Tape E n) : Option World :=
  (pick p).bind fun k => (attempt a seed A n p t).1.map (edit k.1 p)

theorem landing_none (p : World) (t : Retry.Tape E n) :
    landing a seed A n p t = none ↔ (attempt a seed A n p t).1 = none := by
  unfold landing attempt
  cases pick p <;> simp

theorem landing_some (p : World) (t : Retry.Tape E n) (q : World)
    (hit : landing a seed A n p t = some q) :
    ∃ k g, pick p = some k ∧ (attempt a seed A n p t).1 = some g ∧ edit k.1 p g = q := by
  obtain ⟨k,h,rest⟩ := Option.bind_eq_some_iff.mp hit
  obtain ⟨g,ok,eq⟩ := Option.map_eq_some_iff.mp rest
  exact ⟨k,g,h,ok,eq⟩

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Q^5) (cost : World → ℝ) (pos : ∀ q, 0 ≤ cost q)

include budget room pos in
theorem landing_mean :
    (𝔼 p, 𝔼 t, ((landing a seed A n p t).map cost).getD 0) ≤ 𝔼 q, cost q := by
  have queried := CheckpointInitialBlock.query a seed
  have cover := key_cover a seed A (fun _ => True) (absorbedOps a seed) queried
  let rate := arrivalAt a seed A n cost
  have first (p : World) : (𝔼 t, ((landing a seed A n p t).map cost).getD 0) =
      atReturn pick rate p := by
    unfold landing attempt atReturn
    cases pick p <;> simp [rate,arrivalAt,Function.comp_def]
  have last (p : World) : atReturn pick (fun _ => cost) p ≤ cost p := by
    unfold atReturn
    cases pick p <;> simp [pos]
  refine le_trans ?_ (expect_le_expect (fun p _ => last p))
  simp_rw [first]
  refine selected_le keys pick cover rate (fun _ => cost) ?_
  rintro k ⟨p,hk⟩
  have possible := (mem_filter.mp hk).2
  obtain ⟨s,he,fresh,live,w,ag⟩ := stage_site a seed A (absorbedOps a seed) queried k possible
  have size : k.2.length ≤ N := by
    rw [← he]
    have site := (live w ag).1
    unfold FirstVisit at site
    rw [inspect,ite_eq_right (by simp)] at site
    exact CheckpointBlockChosen.found_length _ _ [] w s N (mixed_bound a seed _ N budget) site |>.trans
      (by simp)
  rw [he] at fresh ag
  have agree := pool_keys a seed A (absorbedOps a seed) queried k possible
  rw [expect_subset _ (fun q => RoK.Agrees q k.2) agree (fun q => if reached pick q k then rate k q else 0),
    expect_subset _ (fun q => RoK.Agrees q k.2) agree (fun q => if reached pick q k then cost q else 0)]
  exact key_transport a seed A n cost pos k w ag fresh
    ((Nat.add_le_add_right (size.trans room.le) 6).trans (by decide +kernel))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
