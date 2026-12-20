import W24ReportEvent
import W24ErrorTight

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.SmallLoss

open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Q" => Memory.fieldModulus

noncomputable section

private theorem sample {A : Type} [Fintype A] [Nonempty A] (good : A → Prop)
    [DecidablePred good] [Nonempty {a // good a}] (mass : 1 / 32 ≤ Raw.rate good) :
    Raw.Law (Raw.pick good 4096) (1 / 2 ^ 132) := by
  apply Raw.pick_law
  have le : Raw.rate good ≤ 1 := by
    rw [Raw.rate, div_le_iff₀ (by positivity), one_mul]
    exact_mod_cast Fintype.card_subtype_le good
  refine (pow_le_pow_left₀ (sub_nonneg.mpr le) (show 1 - Raw.rate good ≤ 31 / 32 by linarith) 4096).trans ?_
  refine (pow_le_pow_of_le_one (by norm_num : (0 : ℝ) ≤ 31 / 32) (by norm_num)
    (by decide : 24 * 132 ≤ 4096)).trans ?_
  rw [pow_mul, one_div, ← inv_pow]
  exact pow_le_pow_left₀ (by positivity) (by norm_num) _

private theorem filtered (g : FoldGroup) [NeZero g.degree]
    (count : 2 ^ g.candidateBits ≤ 32 * Nat.card (Kept g)) :
    Raw.Law (Raw.filter g) (1 / 2 ^ 132) := by
  have pos : 0 < Nat.card (Kept g) := by
    have : 0 < 2 ^ g.candidateBits := by positivity
    omega
  have : Nonempty (Kept g) := (Nat.card_pos_iff.mp pos).1
  have : IsEmpty {_u : Unit // IsEmpty (Kept g)} := ⟨fun h => h.property.false (Classical.arbitrary _)⟩
  let good := fun a => (slotDecode g a).isSome = true
  have : Nonempty {a // good a} := inferInstanceAs (Nonempty (Kept g))
  refine (sample good ?_).map (show Kept g ≃ Fill g from (Equiv.sumEmpty _ _).symm)
  rw [Raw.rate, Fintype.card_fin, div_le_div_iff₀ (by norm_num) (by positivity), one_mul, mul_comm]
  rw [Nat.card_eq_fintype_card] at count
  exact_mod_cast count

private theorem limb : Raw.Law Raw.limb (1 / 2 ^ 132) := by
  let residues : {a : Raw.Limb // a.val < Q} ≃ Fin Q :=
    ⟨fun a => ⟨a.val.val, a.property⟩, fun a => ⟨⟨a.val, a.isLt.trans (by decide)⟩, a.isLt⟩,
      fun _ => rfl, fun _ => rfl⟩
  have : Nonempty {a : Raw.Limb // a.val < Q} := ⟨residues.symm 0⟩
  refine Raw.Law.map (Raw.pick_law _ _ _ ?_) residues
  rw [Raw.rate, Fintype.card_congr residues, Fintype.card_fin, Fintype.card_fin]
  change (1 - (18446744073709551557 : ℕ) / ((2 ^ 64 : ℕ) : ℝ)) ^ 4 ≤ 1 / (2 : ℝ) ^ 132
  norm_num

theorem slot_law : Raw.Law Raw.slot (4 / 2 ^ 132) := by
  have a := filtered filtered64
    ((show 2 ^ filtered64.candidateBits ≤ 32 * 2 ^ 126 by decide).trans
      (Nat.mul_le_mul_left _ Moments.filtered64))
  have b := filtered filtered128
    ((show 2 ^ filtered128.candidateBits ≤ 32 * 2 ^ 125 by decide).trans
      (Nat.mul_le_mul_left _ Moments.filtered128))
  have ext : Raw.Law Raw.extension (1 / 2 ^ 132 + 1 / 2 ^ 132) := by
    unfold Raw.extension
    exact (limb.pair limb).map _
  convert ext.pair ((Raw.exactWord (A := Fin (2 ^ 131))).pair (a.pair b)) using 1
  · rfl
  norm_num

theorem tape_law : Raw.Law (Raw.sequence Raw.slot (2 ^ 110)) (1 / 2 ^ 20) := by
  convert slot_law.sequence (2 ^ 110) using 1
  norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.SmallLoss.slot_law
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.SmallLoss.tape_law

end
end ProtogaLattice.Akita.Fresh24.W24.SmallLoss
