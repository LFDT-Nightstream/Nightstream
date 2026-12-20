import W24ReportReject

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.Raw
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Q" => Memory.fieldModulus

noncomputable section

abbrev Limb := Fin (2 ^ 64)
abbrev Candidates (g : FoldGroup) := Fin 4096 → Fin (2 ^ g.candidateBits)
abbrev Word := ((Fin 4 → Limb) × (Fin 4 → Limb)) ×
  Fin (2 ^ 131) × Candidates filtered64 × Candidates filtered128

private def residue : {a : Limb // a.val < Q} ≃ Fin Q where
  toFun a := ⟨a.val.val, a.property⟩
  invFun a := ⟨⟨a.val, a.isLt.trans (by decide)⟩, a.isLt⟩
  left_inv _ := rfl
  right_inv _ := rfl

private def coordinates : Fin Q × Fin Q ≃ E where
  toFun p := ⟨p.1, p.2⟩
  invFun x := (x.re, x.im)
  left_inv _ := rfl
  right_inv _ := rfl

def limb (w : Fin 4 → Limb) := (pick (fun a : Limb => a.val < Q) 4 w).map residue

def extension (w : (Fin 4 → Limb) × (Fin 4 → Limb)) := (pair limb limb w).map coordinates

def filter (g : FoldGroup) [NeZero g.degree] (w : Candidates g) : Option (Fill g) :=
  (pick (fun a => (slotDecode g a).isSome = true) 4096 w).map Sum.inl

def slot : Word → Option (CodeSlot E) :=
  pair extension (pair some (pair (filter filtered64) (filter filtered128)))

theorem limb_law : Law limb (1 / 2 ^ 128) := by
  have : Nonempty {a : Limb // a.val < Q} := ⟨residue.symm 0⟩
  refine Law.map (pick_law _ _ _ ?_) residue
  rw [rate, Fintype.card_congr residue, Fintype.card_fin, Fintype.card_fin]
  change (1 - (18446744073709551557 : ℕ) / ((2 ^ 64 : ℕ) : ℝ)) ^ 4 ≤ 1 / (2 : ℝ) ^ 128
  norm_num

theorem filter_law_of_count (g : FoldGroup) [NeZero g.degree]
    (count : 2 ^ g.candidateBits ≤ 32 * Nat.card (Kept g)) :
    Law (filter g) (1 / 2 ^ 128) := by
  have pos : 0 < Nat.card (Kept g) := by
    have : 0 < 2 ^ g.candidateBits := by positivity
    omega
  have : Nonempty (Kept g) := Nat.card_pos_iff.mp pos |>.1
  have : IsEmpty {_u : Unit // IsEmpty (Kept g)} := ⟨fun h => h.property.false (Classical.arbitrary _)⟩
  let asFill : Kept g ≃ Fill g := (Equiv.sumEmpty _ _).symm
  let good := fun a => (slotDecode g a).isSome = true
  have : Nonempty {a // good a} := inferInstanceAs (Nonempty (Kept g))
  have enough : 1 / 32 ≤ rate good := by
    rw [rate, Fintype.card_fin, div_le_div_iff₀ (by norm_num) (by positivity), one_mul, mul_comm]
    rw [Nat.card_eq_fintype_card] at count
    exact_mod_cast count
  exact (filter_law good enough).map asFill

theorem slot_law (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64))
    (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    Law slot (4 / 2 ^ 128) := by
  have h64 := filter_law_of_count filtered64
    ((show 2 ^ filtered64.candidateBits ≤ 32 * 2 ^ 126 by decide).trans (Nat.mul_le_mul_left _ f64))
  have h128 := filter_law_of_count filtered128
    ((show 2 ^ filtered128.candidateBits ≤ 32 * 2 ^ 125 by decide).trans (Nat.mul_le_mul_left _ f128))
  have ext := (limb_law.pair limb_law).map coordinates
  have h := ext.pair ((exactWord (A := Fin (2 ^ 131))).pair (h64.pair h128))
  convert h using 1 <;> first | rfl | norm_num

theorem tape_law (f64 : 2 ^ 126 ≤ Nat.card (Kept filtered64))
    (f128 : 2 ^ 125 ≤ Nat.card (Kept filtered128)) :
    Law (sequence slot (2 ^ 110)) (1 / 2 ^ 16) := by
  have h := (slot_law f64 f128).sequence (2 ^ 110)
  convert h using 1
  norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.slot_law
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.tape_law

end
end ProtogaLattice.Akita.Fresh24.W24.Raw
