import ProtogaLattice.Spec.Compression.Akita.Digits.Game
import ProtogaLattice.Spec.Compression.Akita.StageTwo.Relation

/-!
# Soundness of the two root digit checks with a bound witness opening

Akita d50f700 `stages/{stage1,stage2}.rs`. The compared witness is fixed before the
first point. The prover may choose the range image and both scalar claims after the
quartic rounds. The cubic endpoint uses the true witness and weight-table evaluations.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaDigitBinding

open CompressedArgument Compression Compression.Game Compression.Lib AkitaDigitRange
attribute [local instance] Circuit.fact_nonSquare_v1

structure Claims where
  rangeImage : E
  relationClaim : E
  openingClaim : E
  linear : ℕ → E
  binary : ℕ → E

instance : Nonempty Claims := ⟨⟨0,0,0,fun _ => 0,fun _ => 0⟩⟩

def Claims.tables (c : Claims) (digits : ℕ → E) : AkitaStageTwoRelation.Tables E :=
  ⟨digits,c.linear,c.binary⟩

noncomputable def continuation (digits : ℕ → E) (out : List E × E) : Game Bool :=
  .recv Claims fun c =>
    if out.2 = leaf c.rangeImage then
      AkitaStageTwoRelation.game (c.tables digits) out.1 c.rangeImage c.relationClaim c.openingClaim
    else .pure false

noncomputable def game (n : ℕ) (digits : ℕ → E) : Game Bool :=
  (AkitaDigitGame.game n digits).bind (continuation digits)

theorem round_length (honest : List E → Polynomial E) (taus p : List E) (claim : E) :
    (AkitaFactored.game 4 honest taus p claim).Ends (fun out => out.1.length = p.length + taus.length) := by
  induction taus generalizing p claim with
  | nil => simp [AkitaFactored.game,Ends]
  | cons tau rest ih =>
    intro msg r
    simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using ih (p ++ [r]) (AkitaFactored.advance claim tau msg r)

theorem uniform_sound (n : ℕ) (digits : ℕ → E) (invalid : ∃ j < 2^n, ¬ Balanced (digits j)) (s : Strategy Bool) :
    prob s (game n digits) (· = true) ≤ (1 + 8*n) / (Params.v1Modulus : ℝ)^2 := by
  have avoids : (game n digits).Avoids (· = false) := by
    rw [game,avoids_bind]
    apply (AkitaDigitGame.avoids n digits).mono
    intro out wrong
    unfold continuation
    intro c
    dsimp only
    split
    · rename_i checked
      apply AkitaStageTwoRelation.avoids
      intro correct
      apply wrong
      rw [checked,correct]
      rfl
    · rfl
  have lengths : (AkitaDigitGame.game n digits).Ends (fun out => out.1.length = n) := by
    intro tau
    simpa only [List.length_nil,Nat.zero_add,AkitaStageOne.equalityPoint_length,List.length_ofFn] using
      round_length (AkitaDigitRounds.honest (image ∘ digits) (AkitaStageOne.equalityPoint (List.ofFn tau)))
        (AkitaStageOne.equalityPoint (List.ofFn tau)) [] 0
  let rest := (1 + 3 * (n : ℝ)) / (Params.v1Modulus : ℝ)^2
  have cost : (game n digits).CostLe (5*n/(Params.v1Modulus : ℝ)^2 + rest) := by
    apply costLe_bind_of (AkitaDigitGame.cost n digits invalid) lengths
    intro out len
    unfold continuation
    intro c
    dsimp only
    split
    · simpa only [rest,E,Fq2.card,Nat.cast_pow,← len] using
        AkitaStageTwoRelation.cost (c.tables digits) out.1 c.rangeImage c.relationClaim c.openingClaim
    · change 0 ≤ rest
      dsimp [rest]
      positivity
  have loss := prob_not_le s _ _ _ avoids cost
  convert loss using 1
  · simp
  · dsimp [rest]
    ring

theorem registered_loss (row : ℕ × ℕ) (g : AkitaRingSwitch.Shape) (selected : AkitaRingSwitch.shape row = some g)
    (digits : ℕ → E) (invalid : ∃ j < 2^g.tau0Vars, ¬ Balanced (digits j)) (s : Strategy Bool) :
    prob s (game g.tau0Vars digits) (· = true) ≤ 233 / (Params.v1Modulus : ℝ)^2 := by
  apply (uniform_sound g.tau0Vars digits invalid s).trans
  apply div_le_div_of_nonneg_right _ (by positivity)
  have dims := congrArg Prod.fst (AkitaRingSwitch.registered_dimensions row g selected)
  change g.tau0Vars = (if row = (30,30) then 29 else 28) at dims
  rw [dims]
  split <;> norm_num

end ProtogaLattice.Exec.IVC.Lane.AkitaDigitBinding
