import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepSize
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepIdealSound

/-!
# The size of the ideal refresh update of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Exact
column and row counts of `idealMidFC` and of its input columns as closed forms. With
`rStepFC_sized` they give the ideal refresh circuit's size; the ideal light circuit is the
deployed light circuit.

* `idealMidWidth`, `idealMidHeight`, `idealMidFC_sized`: **the ideal refresh update's size**:
  the chain digest of the public inputs, three more digests, one selection and eight checks.
* `openRaw_width`: **the ideal refresh update's input columns**.
* `refreshMidWidth_eq`, `refreshMidHeight_eq`: the deployed refresh update is the ideal one and
  the compiled verifier.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation
open FormalCircuit

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-- The ideal refresh update's columns: the chain digest of `w` public inputs of `κ` elements,
the digests of two accumulators with roots of `d` elements, the export digest and one
selection. -/
def idealMidWidth (w d m κ ν : ℕ) : ℕ :=
  w * digestSize (1 + 4 + κ) + 2 * digestSize (d + (ν + 1 + m + κ + 1) * 4) + digestSize 18 + 1

/-- The ideal refresh update's rows: its columns', and 8 for its two checks. -/
def idealMidHeight (w d m κ ν : ℕ) : ℕ :=
  w * digestSize (1 + 4 + κ) + 2 * digestSize (d + (ν + 1 + m + κ + 1) * 4) + digestSize 18 + 9

/-- **The ideal refresh update's size.** -/
theorem idealMidFC_sized {w d m κ ν : ℕ} (T : RConsts) (F : OpenForms w d m κ ν) (p e : Lin Q)
    (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    (idealMidFC T F p e sel pa).Sized (idealMidWidth w d m κ ν) (idealMidHeight w d m κ ν) :=
  refreshCoreFC_sized T F.xs F.old F.new (pureFC_sized ()) p e sel pa

/-- **The ideal refresh update's input columns**: the public inputs and two accumulator
instances. -/
theorem openRaw_width (w d m κ ν : ℕ) :
    (openRaw w d m κ ν).width = w * κ + 2 * (d + (ν + 1 + m + κ + 1) * 4) := by
  simp only [openRaw, instRaw, claimRaw, kRaw, Slot.pair, Slot.vec, linSlot]
  ring

section Deployed

variable {r : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {m' κ' k' ν lam l₂ sp tq ρ : ℕ}
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m' κ' k' ν lam l₂ sp tq ρ)

/-- The deployed refresh update's columns are the ideal one's and the compiled verifier's. -/
theorem refreshMidWidth_eq :
    refreshMidWidth Z =
      idealMidWidth Z.fresh.width Z.acc.digest m' κ' ν + accVerifierColumns Z :=
  rfl

/-- The deployed refresh update's rows are the ideal one's and the compiled verifier's. -/
theorem refreshMidHeight_eq :
    refreshMidHeight Z =
      idealMidHeight Z.fresh.width Z.acc.digest m' κ' ν + accVerifierRows Z :=
  rfl

end Deployed

end ProtogaLattice.Exec.Circuit.TwoSlotStep
