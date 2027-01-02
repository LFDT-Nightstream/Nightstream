import ProtogaLattice.Implementation.FPrime.TwoSlot.RStep

/-!
# The refresh kind's update of the ideal step circuit of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Paper: ePrint 2023/1646, Section 6.3, Construction 6.8.

The ideal scheme of variant R has the state, the hashes and the fold verifier of the deployed
one. Its refresh circuit exports the same statement and runs no compiled verifier: its update of
the side state is `refreshCoreFC` with no row after its two checks. Its own inputs are what the
statement's three digests open, and no proof: the public inputs of the instances that the
certificate accumulates, the old accumulator's instance and the new one's. The final verifier of
the ideal scheme is given the certificates and checks them outside every circuit.

Definitions only; `Proofs.FPrime.TwoSlot.RStepIdealSound` proves their meaning.

* `openRaw`, `OpenForms`, `openOf`: what a statement opens, on columns and on forms.
* `idealMidFC`: **the ideal refresh kind's update**: the chain digest of the public inputs, the
  digests of the old and the new accumulator, the export digest, and the two checks of
  `VariantR.RefreshChecks`.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-- **What a refresh statement opens, on columns**: `w` public inputs of `κ` elements, then the
old accumulator's instance and the new one's, each a root of `d` elements and a claim. -/
def openRaw (w d m κ ν : ℕ) :=
  ((linSlot.vec κ).vec w).pair ((instRaw d m κ ν).pair (instRaw d m κ ν))

/-- What a refresh statement opens, on forms: the public inputs, the old accumulator's instance
and the new one's. -/
structure OpenForms (w d m κ ν : ℕ) where
  xs : Fin w → Fin κ → Lin Q
  old : AccInstForms d m κ ν
  new : AccInstForms d m κ ν

/-- The forms of what a statement opens from its columns, the first at column `c`. -/
def openOf (w d m κ ν : ℕ) (c : ℕ) : OpenForms w d m κ ν :=
  let b := (openRaw w d m κ ν).forms c
  ⟨b.1, instOf b.2.1, instOf b.2.2⟩

/-- **The ideal refresh kind's update of the selected side state**, on what the statement opens:
`refreshCoreFC` with no row after its two checks. It runs no compiled verifier. Its results are
the deployed update's: the side state with the empty pending digest, the new accumulator's digest
and the new export digest, and the statement. -/
def idealMidFC {w d m κ ν : ℕ} (T : RConsts) (F : OpenForms w d m κ ν) (p e : Lin Q)
    (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    FormalCircuit Q ((Fin 13 → Lin Q) × StmtForms) :=
  refreshCoreFC T F.xs F.old F.new (FormalCircuit.pureFC ()) p e sel pa

end ProtogaLattice.Exec.Circuit.TwoSlotStep
