import W22SubmittedRecovery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.Submitted

open Exec Ledger
open W22
open W22.BodyCodec (reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Setup)
local notation "R" => registry d
local notation "bytes" => W22.BodyCodec.width

variable {Tape B A : Type} (p : Experiments d Tape B A) (φ : Mask d B)
  (output : Output d A) (accept : Bad A) (pad : Padding (registry d) bytes)

def missingReceipt : Event R bytes (∀ a, Coins d Tape B a) :=
  fun a s t b =>
    Embedded.event d (score d p φ accept) a s t b ∧
    ¬DirectReceipt R schedule reader (family d p φ output) pad a s t b

variable [Fintype Tape] [Fintype B]

def uncleanAccepted : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 hash : Short.Hash, 𝔼 fs : Short.Point ((R).direct a) → B,
    if ¬Short.Clean (p a s z) fs hash ∧ accept a s ((p a s z).eval fs hash) then (1 : ℝ) else 0

def jointFailure : ℝ :=
  uncleanAccepted d p accept + chance R (missingReceipt d p φ output accept pad)

theorem receipt_split :
    chance R (Embedded.event d (score d p φ accept)) =
      chance R (recovered d p φ output accept pad) + chance R (missingReceipt d p φ output accept pad) := by
  unfold chance
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ =>
    Finset.expect_congr rfl fun t _ => Finset.expect_congr rfl fun b _ => ?_
  by_cases receipt : DirectReceipt R schedule reader (family d p φ output) pad a s t b <;>
    simp [recovered, missingReceipt, receipt, original_evaluation d p φ output a s t b]

theorem failure_nonneg : 0 ≤ jointFailure d p φ output accept pad := by
  apply add_nonneg
  · unfold uncleanAccepted
    repeat' refine Finset.expect_nonneg fun _ _ => ?_
    split <;> norm_num
  · unfold chance
    repeat' refine Finset.expect_nonneg fun _ _ => ?_
    split <;> norm_num

variable [Nonempty Tape] [Nonempty B]

theorem clean_split (fibres : Fibres d φ) :
    mean d p accept = uncleanAccepted d p accept + chance R (Embedded.event d (score d p φ accept)) := by
  rw [Embedded.chance_eq]
  unfold mean uncleanAccepted Embedded.mean
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product, ← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun z _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product, ← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun hash _ => ?_
  have law := Short.clean_law (r := (R).direct a) (fun point => φ a point.base)
    (fun point => fibres a point.base) (p a s z) hash (fun _ => accept a s)
  rw [Finset.expect_comm] at law
  refine Eq.trans ?_ (congrArg (HAdd.hAdd _) (law.trans ?_))
  case refine_2 =>
    refine Finset.expect_congr rfl fun aux _ => Finset.expect_congr rfl fun table _ => ?_
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun fs _ => ?_
  by_cases clean : Short.Clean (p a s z) fs hash <;> simp [clean]

theorem mean_eq (fibres : Fibres d φ) :
    mean d p accept = chance R (recovered d p φ output accept pad) + jointFailure d p φ output accept pad := by
  rw [clean_split d p φ accept fibres, receipt_split d p φ output accept pad, jointFailure, add_left_comm]

theorem failure_eq (fibres : Fibres d φ) :
    jointFailure d p φ output accept pad =
      mean d p accept - chance R (recovered d p φ output accept pad) := by
  rw [mean_eq d p φ output accept pad fibres, add_sub_cancel_left]

theorem recovered_le (fibres : Fibres d φ) :
    chance R (recovered d p φ output accept pad) ≤ mean d p accept :=
  sub_nonneg.mp ((failure_eq d p φ output accept pad fibres) ▸ failure_nonneg d p φ output accept pad)

end
end ProtogaLattice.Akita.Automatic.Authorized.Submitted

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.clean_split
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.receipt_split
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.mean_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.failure_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.failure_nonneg
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.recovered_le
