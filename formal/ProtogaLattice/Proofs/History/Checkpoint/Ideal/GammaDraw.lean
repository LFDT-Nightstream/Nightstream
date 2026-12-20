import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaEntry
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Proposals
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitCursor

/-! # Finite gamma proposals with relative bounds on the stopped search -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointGamma (E)
open CheckpointBlockSampling (mapTape)
open Lazy (Word Packet)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

local notation "Q" => Params.v1Modulus

def gammaCodec : Fin (Q^2) ≃ E :=
  (finCongr (pow_two Q)).trans (finProdFinEquiv.symm.trans
    ⟨fun z => ⟨z.1,z.2⟩,fun z => (z.re,z.im),fun _ => rfl,fun _ => rfl⟩)

variable (s : ℕ)

def drawGamma (w : Word (128+s)) : E :=
  gammaCodec (modSample (by decide +kernel) _ w)

theorem gamma_relative (test : E → ℝ) (lo : ∀ g, 0 ≤ test g) :
    (𝔼 w, test (drawGamma s w)) ≤ inflation s * 𝔼 g, test g ∧
    (𝔼 g, test g) ≤ inflation s * 𝔼 w, test (drawGamma s w) := by
  have wide : Q^2 * 2^s ≤ 2^(128+s) := by
    rw [pow_add]
    exact Nat.mul_le_mul_right _ (by decide +kernel)
  have h := mod_relative (by decide +kernel : 0 < Q^2) wide (fun z => test (gammaCodec z))
    (fun _ => lo _)
  rw [Fintype.expect_equiv gammaCodec (fun z => test (gammaCodec z)) test (fun _ => rfl)] at h
  exact h

noncomputable def drawFee (s n : ℕ) : ℝ :=
  (1/((n:ℝ)+1) + inflation s * (1/(Q:ℝ)^2)) * inflation s

variable (n : ℕ) (test : E → Bool) (g : E)
local notation "draw" => drawGamma s
local notation "reject" => Retry.rejects (test ∘ draw)

theorem draw_calls :
    Retry.calls reject n ≤ inflation s * Retry.calls (Retry.rejects test) n := by
  refine scaled_calls (r := Retry.rejects test) (s := reject)
    (expect_nonneg fun _ _ => by split <;> norm_num)
    (expect_nonneg fun _ _ => by split <;> norm_num) (unit_le_inflation _) ?_ n
  rw [accept_mean,accept_mean]
  exact (gamma_relative s (fun y => if test y then 1 else 0)
    (fun _ => by split <;> norm_num)).2

theorem draw_atom :
    Retry.badMass (test ∘ draw) ((fun y => decide (g = y)) ∘ draw) ≤
      inflation s * (1/(Q:ℝ)^2) := by
  have rel := (gamma_relative s (fun y => if g = y then 1 else 0)
    (fun _ => by split <;> norm_num)).1
  refine le_trans ?_ (rel.trans ?_)
  · refine expect_le_expect fun w _ => ?_
    simp only [Function.comp_apply,Retry.miss,decide_eq_true_eq]
    split_ifs <;> norm_num
  · rw [Fintype.expect_eq_sum_div_card,Fq2.card,Nat.cast_pow]
    simp

abbrev GammaWords (s n : ℕ) := Packet (128+s) n

def decodeTape (t : GammaWords s n) : Retry.Tape E n := mapTape draw n t

theorem draw_miss :
    (𝔼 t, indicator ((distinctReturn g (Retry.search test n (decodeTape s n t))).1 = none)) ≤
      drawFee s n * Retry.calls (Retry.rejects test) (n+1) := by
  have miss (out : Option E × ℕ) : indicator ((distinctReturn g out).1 = none) =
      Retry.miss (fun y => decide (g = y)) out.1 := by
    rcases out with ⟨_|y,m⟩
    · simp [distinctReturn,indicator,Retry.miss]
    · by_cases h : g = y <;> simp [distinctReturn,indicator,Retry.miss,h]
  simp_rw [miss,decodeTape,mapped_miss]
  rw [Retry.failure]
  have lo : 0 ≤ reject := expect_nonneg fun _ _ => by split <;> norm_num
  have hi : reject ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
  have tail := tail_calls lo hi n
  rw [drawFee,mul_assoc]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (draw_calls s (n+1) test)
    (by unfold inflation; positivity))
  rw [add_mul]
  exact add_le_add tail.1 (mul_le_mul (draw_atom s test g)
    tail.2 (Retry.calls_nonneg lo n) (by unfold inflation; positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
