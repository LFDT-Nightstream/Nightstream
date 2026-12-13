import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowProbe
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCut

/-! # Finite private packets for a row selected before replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointPairFuel (limit)
open CheckpointFullOutput (blockCodec)
open HistoryFoldCollision FinalResponse
open Restoration (selection reading)
open Lazy (Saved joinSaved)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
local notation "readAt" => read a seed A slack m
variable (k : VisitKey) (i : Sample slack m)
open CheckpointFullOutput (Completion)
open Lazy (block_fits withAbort)
local notation "trial" => probe a seed A slack m k

def fuel (N m : ℕ) := N + limit N m
abbrev Coins (slack m N d : ℕ) := Bits slack m × Lazy.Tape 1024 d (fuel N m)

noncomputable def fee (N m d : ℕ) :=
  Lazy.gap (Params.v1Modulus^16) 1024 (N + fuel N m) ^ d

noncomputable def draw (c : Coins slack m N d) : Option (Option (Reply a seed) × ℕ) :=
  (Lazy.run blockCodec d ((trial) c.1) k.2 (fuel N m) c.2).map fun r => (r.1,r.2.length)

theorem fee_nonneg : 0 ≤ fee N m d := pow_nonneg (Lazy.gap_nonneg block_fits _) d

variable (hit : pick a seed A slack m i = some k)
include hit

theorem base_agrees : RoK.Agrees i.1 k.2 :=
  visit_agrees a seed A i.1 k (cover a seed A slack m i k hit)

attribute [local irreducible] pool visited view in
theorem in_pool (c : Coins slack m N d) (z : Option (Reply a seed) × ℕ)
    (out : draw a seed A slack m N d k c = some z) :
    ∃ j : pool V k, view a seed A slack m k j.val = z := by
  obtain ⟨r,ok,rfl⟩ := Option.map_eq_some_iff.mp out
  let base : Completion k.2 := ⟨i.1,base_agrees a seed A slack m k i hit⟩
  obtain ⟨_,p,rfl⟩ := Lazy.realized blockCodec d ((trial) c.1) base (fuel N m) c.2 r ok
  have mem := (draws a seed A slack m k i hit (p.val,c.1)).mpr p.property
  exact ⟨⟨(p.val,c.1),mem⟩,(observed a seed A slack m k (p.val,c.1)).symm⟩

theorem pool_average (pay : Sample slack m → ℝ) :
    (𝔼 j : pool V k, pay j.val) =
      𝔼 b : Bits slack m, 𝔼 p : Completion k.2, pay (p.val,b) := by
  let g := fun j : Bits slack m × Completion k.2 => pay (j.2.val,j.1)
  let e : ↥(pool V k) ≃ Bits slack m × Completion k.2 :=
    Lazy.swapSubtype _ (fun p : World => RoK.Agrees p k.2) (draws a seed A slack m k i hit)
  refine (Fintype.expect_equiv e (fun j => pay j.val) g (fun _ => rfl)).trans ?_
  rw [← univ_product_univ,expect_product]

local notation "obs" => view a seed A slack m k

theorem draw_bound (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (pay : Option (Reply a seed) × ℕ → ℝ) (pos : ∀ v, 0 ≤ pay v) :
    (𝔼 c, withAbort pay (draw a seed A slack m N d k c)) ≤
    𝔼 j : pool V k, (pay (obs j.val) + fee N m d * ((obs j.val).2:ℝ)) := by
  have size := prefix_bound a seed A slack m N k i budget hit
  let base : Completion k.2 := ⟨i.1,base_agrees a seed A slack m k i hit⟩
  rw [pool_average a seed A slack m k i hit (fun j => pay (obs j) + fee N m d * ((obs j).2:ℝ))]
  unfold Coins
  rw [← univ_product_univ,expect_product]
  apply expect_le_expect
  intro b _
  refine le_trans ?_ (le_trans (Lazy.test_bound blockCodec block_fits d ((trial) b) base
    (fuel N m) (N+fuel N m) (Nat.add_le_add_right size _)
    (fun p => probe_bound a seed A slack m N k (p.val,b) budget)
    (fun r => pay (r.1,r.2.length)) (fun r => pos _)) ?_)
  · apply expect_le_expect
    intro t _
    unfold draw
    dsimp only
    cases Lazy.run blockCodec d ((trial) b) k.2 (fuel N m) t <;> exact le_rfl
  · apply expect_le_expect
    intro p _
    rw [← observed a seed A slack m k (p.val,b)]
    exact le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
