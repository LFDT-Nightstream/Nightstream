import ProtogaLattice.Proofs.Compression.Akita.Range.Layers

/-! # Uniform-challenge soundness of the terminal integer norm check
Akita d50f700, `stages/{stage1,physical_l2_norm,stage2}.rs`. The success event counts accepted
canonical reports within the cap that disagree with every balanced reconstruction. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaIntegerGame
open Compression Compression.Lib Compression.Game CompressedArgument AkitaPhysicalNorm AkitaPhysicalStageTwo
  AkitaPhysicalTerminal AkitaTerminalPhysicalRange AkitaTerminalRangeTree AkitaRangeLayers
attribute [local instance] Circuit.fact_nonSquare_v1

def Correct (witness : Nat → E) (reported : Nat) : Prop :=
  ∃ z : Fin terminalShape.count → Fin terminalShape.digits → Int,
    (∀ i d, -32 ≤ z i d ∧ z i d < 32 ∧ digitsAt terminalShape 64 witness i d = (z i d : E)) ∧
    terminalShape.squaredNorm z = reported

abbrev Messages := List E → E → E → E × E

def leaf (o : Output) : Leaf := ⟨o.point,o.claim,o.gamma,#[],[]⟩

theorem leaf_projection (t : AkitaStageTwoRelation.Tables E) (l : Leaf) (reported : E) (other : Messages) :
    twoStage t terminalShape 64 (leaf ⟨l.point,l.gamma,l.input⟩) 8 reported other =
      twoStage t terminalShape 64 l 8 reported other := rfl

def Good (witness : Nat → E) : Option Nat → Prop
  | none => True
  | some reported => Correct witness reported

noncomputable def finalGame (t : AkitaStageTwoRelation.Tables E) (cap : Nat) : Option Output → Game (Option Nat)
  | none => .pure none
  | some o => .recv (Nat × Messages) fun (reported,other) =>
    if reported ≤ cap ∧ reported < Params.v1Modulus then
      (twoStage t terminalShape 64 (leaf o) 8 (reported : E) other).bind fun accepted =>
        .pure (if accepted then some reported else none)
    else .pure none

noncomputable def game (t : AkitaStageTwoRelation.Tables E) (cap : Nat) :=
  (rangeGame t.witness 17).bind (finalGame t cap)

def Invalid (witness : Nat → E) : Prop := ∃ i < 2^17, roots 32 (witness i) ≠ 0

theorem norm_correct (t : AkitaStageTwoRelation.Tables E) (size : ¬ Invalid t.witness) (reported : Nat)
    (canonical : reported < Params.v1Modulus) (eqn : (reported : E) = (physicalTables t terminalShape 64).norm 17) :
    Correct t.witness reported := by
  let digits := digitsAt terminalShape 64 t.witness
  have valid : ∀ i d, roots 32 (digits i d) = 0 := by
    intro i d
    by_contra bad
    exact size ⟨_,address_lt (shape := terminalShape) (stride := 64) (by decide) (by decide) (by decide : terminalShape.count * terminalShape.digits ≤ 2^17) i d,bad⟩
  have field : (reported : E) = terminalShape.fieldNorm digits := eqn.trans
    (AkitaPhysicalSumcheck.padded_norm terminalShape digits _ 17 (by decide))
  let : CharP E Params.v1Modulus :=
    charP_of_injective_algebraMap (algebraMap (ZMod Params.v1Modulus) E).injective _
  exact integer_norm (s := terminalShape) (by decide) digits valid reported canonical field

attribute [local irreducible] rangeGame twoStage Invalid Correct

theorem ends_avoids {α : Type} (g : Game α) (P : α → Prop) (h : g.Ends P) : g.Avoids P := by
  induction g with
  | pure => exact h
  | draw _ _ _ ih => exact fun c _ => ih c (h c)
  | recv _ _ ih => exact fun m => ih m (h m)

theorem checked_reports (t : AkitaStageTwoRelation.Tables E) (cap : Nat) : (game t cap).Avoids (Good t.witness) := by
  classical
  rw [game,avoids_bind]
  by_cases invalid : Invalid t.witness
  · apply (range_avoids t.witness 17 (by simpa only [Invalid] using invalid)).mono
    rintro (_ | o) result
    · trivial
    · obtain ⟨_,incorrect⟩ := result
      rintro ⟨reported,other⟩
      dsimp only
      split
      · rw [avoids_bind]
        have falseInput : (leaf o).input ≠ (physicalTables t terminalShape 64).rangeClaim (leaf o).point 8 (leaf o).gamma := by
          change o.claim ≠ mle o.point (fun i => leafValueAt 8 o.gamma (AkitaDigitRange.image (t.witness i)))
          rwa [← leaf_initial]
        apply (two_stage_avoids t terminalShape 64 (leaf o) 8 (reported : E) other (Or.inl falseInput)).mono
        rintro _ rfl
        trivial
      · trivial
  · apply (ends_avoids _ _ (range_width t.witness 17)).mono
    rintro (_ | o) width
    · trivial
    · rintro ⟨reported,other⟩
      dsimp only
      split
      · rename_i counted
        rw [avoids_bind]
        by_cases correct : Correct t.witness reported
        · apply ends_avoids
          apply Ends.of_forall
          intro accepted
          cases accepted
          · trivial
          · exact correct
        · have wrong : (reported : E) ≠ (physicalTables t terminalShape 64).norm (leaf o).point.length := by
            rw [show (leaf o).point.length=17 from width]
            exact fun h => correct (norm_correct t invalid reported counted.2 h)
          apply (two_stage_avoids t terminalShape 64 (leaf o) 8 (reported : E) other (Or.inr wrong)).mono
          rintro _ rfl
          trivial
      · trivial

theorem budget (t : AkitaStageTwoRelation.Tables E) (cap : Nat) :
    (game t cap).CostLe (265 / (Fintype.card E : ℝ)) := by
  let q := (Fintype.card E : ℝ)
  have total : (265 : ℝ)/q = (7*17+8)/q + (2+8*17)/q := by ring
  rw [game,total]
  apply costLe_bind_of (by simpa only [Nat.cast_ofNat] using range_cost t.witness 17) (range_width t.witness 17)
  rintro (_ | o) size
  · change 0 ≤ ((2:ℝ)+8*17)/q
    dsimp [q]; positivity
  · rintro ⟨reported,other⟩
    dsimp only
    split
    · have len : (leaf o).point.length = 17 := size
      have fits : terminalShape.count ≤ 2^(leaf o).point.length := by rw [len]; decide
      have inside := address_lt (shape := terminalShape) (stride := 64) (by decide) (by decide)
        (by rw [len]; decide : terminalShape.count*terminalShape.digits ≤ 2^(leaf o).point.length)
      have cost := two_stage_cost t terminalShape 64 (leaf o) 8 (reported : E) other fits inside
      have result := costLe_bind (δ := 0) cost (f := fun accepted : Bool => Game.pure (if accepted then some reported else none))
        (fun _ => le_rfl)
      simpa only [len,Nat.cast_ofNat,add_zero] using result
    · change 0 ≤ ((2:ℝ)+8*17)/q
      dsimp [q]; positivity

attribute [local irreducible] game

theorem uniform_loss (t : AkitaStageTwoRelation.Tables E) (cap : Nat) (strategy : Strategy (Option Nat)) :
    prob strategy (game t cap) (fun out => ¬ Good t.witness out) ≤ 265 / (Params.v1Modulus : ℝ)^2 := by
  simpa only [E,Fq2.card,Nat.cast_pow] using prob_not_le strategy _ _ _ (checked_reports t cap) (budget t cap)

end ProtogaLattice.Exec.IVC.Lane.AkitaIntegerGame
