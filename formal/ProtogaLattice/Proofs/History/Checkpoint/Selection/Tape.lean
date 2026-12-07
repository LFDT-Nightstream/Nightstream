import ProtogaLattice.Proofs.History.Checkpoint.Selection.OutputMass
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-! # Two independent setup seeds and one shared private attacker tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointChosenTape
open AdaptiveFoldGame Kind14History Finset Fintype
open scoped BigOperators Classical
variable {b : ℕ → ℕ} (A : Run b)
abbrev Tape (b : ℕ → ℕ) := Fin (b 256) → Bool

theorem input_length (z : Seed) : (seedBits (List.ofFn z)).length = 256 := by
  rw [seedBits_length,List.length_ofFn]

def bytes (r : Tape b) (z : Seed) : List Bool :=
  A (seedBits (List.ofFn z)) (fun i => r (Fin.cast (congrArg b (input_length z)) i))

noncomputable def mass (r : Tape b) : ℝ :=
  𝔼 z : Seed, if Kind14Work.falseFile (List.ofFn z) (bytes A r z) then 1 else 0

theorem row (z : Seed) :
    (𝔼 r : Tape b, if Kind14Work.falseFile (List.ofFn z) (bytes A r z) then (1:ℝ) else 0) =
    ((univ.filter (fun r => Kind14Work.falseFile (List.ofFn z) (A (seedBits (List.ofFn z)) r))).card : ℝ) /
      2 ^ b (seedBits (List.ofFn z)).length := by
  let e := Equiv.arrowCongr (finCongr (congrArg b (input_length z))) (Equiv.refl Bool)
  let f := fun r => if Kind14Work.falseFile (List.ofFn z) (A (seedBits (List.ofFn z)) r) then (1:ℝ) else 0
  have moved := e.sum_comp (fun r => f (e.symm r))
  rw [Fintype.expect_eq_sum_div_card]
  change (∑ r : Tape b, f (e.symm r)) / _ = _
  simp only [Equiv.symm_apply_apply] at moved
  rw [←moved]
  simp only [f,Finset.sum_boole,Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,input_length,Nat.cast_pow,Nat.cast_ofNat]

theorem average :
    (evidenceChance 32 A Kind14Work.falseFile : ℝ) = 𝔼 r : Tape b, mass A r := by
  unfold mass
  rw [Finset.expect_comm]
  simp_rw [row]
  rw [Fintype.expect_eq_sum_div_card]
  unfold evidenceChance
  push_cast
  rfl

theorem bound :
    (evidenceChance 32 A Kind14Work.falseFile : ℝ)^2 ≤
      𝔼 r : Tape b, ((CheckpointChosenOutputMass.targets (bytes A r)).card : ℝ) * (mass A r * (1 / 2^256) +
        𝔼 z : Seed, 𝔼 w : Seed, if CheckpointChosenOutputMass.wins (bytes A r) z w then (1:ℝ) else 0) := by
  let p := 𝔼 r : Tape b, mass A r
  have variance := expect_nonneg (s := (univ : Finset (Tape b))) (fun r _ => sq_nonneg (mass A r - p))
  simp_rw [sub_sq,expect_add_distrib,expect_sub_distrib,←expect_mul,←mul_expect] at variance
  rw [Fintype.expect_const] at variance
  have mean : (𝔼 r : Tape b, mass A r) = p := rfl
  rw [mean] at variance
  rw [average,mean]
  apply le_trans (show p^2 ≤ 𝔼 r : Tape b, (mass A r)^2 by nlinarith [variance])
  exact expect_le_expect (fun r _ => CheckpointChosenOutputMass.false_bound (bytes A r))

end ProtogaLattice.Exec.IVC.CheckpointChosenTape
