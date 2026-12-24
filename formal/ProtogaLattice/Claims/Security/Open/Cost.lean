import ProtogaLattice.Implementation.Folding.Lane.Verifier.SuccinctFoldCost
import ProtogaLattice.Proofs.Folding.Lane.Prover.Cost
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR

/-!
# Cost propositions for the single-function v1 lane and for the extractors of variants L and R

HyperNova Definitions 7 and 8. Budgets and finite-control sizes are supplied before the machines.
Concrete deployment bounds require specifying and meeting these budgets.

`two_slot_certificate_extractor` is the cost of the extractor of the two-slot IVC's certificate
log (`LaneTwoSlotIVC.certExtractionOf`). Lean compiles the extractor's definition, so the
function is fixed by its parameters with no classical choice inside it.
`TwoAccumulator.certificate_knowledge_sound` bounds no running time. The proposition is unproved
for every encoding.

`two_slot_ideal_extractor` is the same for the extractor of the ideal scheme of variant R
(`VariantR.idealExtractionOf`). `two_slot_certificate_extractor` does not state it: the two
extractors are different functions on different claims. `VariantR.ideal_knowledgeSound_trace`
bounds no running time. The proposition is unproved for every encoding.
-/

namespace ProtogaLattice.Claims.OpenCost

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneCost

export ProtogaLattice.Exec.IVC.LaneCost (key_preparation bounded_key_preparation fold_prover succinct_fold)

/-- One machine of control at most `control` computes the extraction of variant L from a trace
and a claim with its certificate log, within `time` transitions in the length of its input. The
encodings of the input and of the extraction are parameters and nothing is asked of them. The
proposition has content only for an output encoding that determines the extraction and an input
encoding no longer than a polynomial in the trace and the log. The function to compute is fixed
by the parameters `Zs`, `lay`, `C₀` and `ec` and the field `K`: `certExtractionOf` makes no
classical choice of its own. The corrector `ec` may be any function, and nothing here asks that
a machine computes it. -/
def two_slot_certificate_extractor {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) [Fact (NonSquare q r)] [NeZero N] {K : Type}
    [Field K] [Algebra (ZMod q) K] [DecidableEq K] {rt cp ν lam l₂ sp tq ρ : ℕ}
    (Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ) (lay : ∀ kind, X.Layout kind)
    (C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (input : List (RoK.PermQuery (RoK.Block (ZMod q) rt cp) × RoK.Block (ZMod q) rt cp) ×
      Protocols.IVC.Claim X.types
        (Protocols.TwoSlot.Slots X.shape.AccWitness × X.CertLog Zs) → List UInt8)
    (output : Protocols.IVC.Extraction X.types → List UInt8) (control : ℕ)
    (time : Polynomial ℕ) : Prop :=
  computesWithin control input (fun a => output (X.certExtractionOf lay C₀ ec a.1 a.2))
    fun a => time.eval (input a).length

/-- One machine of control at most `control` computes the extraction of the ideal scheme of
variant R from a trace and a claim with its exported certificates, within `time` transitions in
the length of its input. The encodings of the input and of the extraction are parameters and
nothing is asked of them. The proposition has content only for an output encoding that
determines the extraction and an input encoding no longer than a polynomial in the trace and the
certificates. The function to compute is fixed by the parameters `R`, `lay`, `C₀` and `ec`. The
layouts and the corrector `ec` may be any functions, and nothing here asks that a machine
computes them. -/
def two_slot_ideal_extractor {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} [Fact (NonSquare q r)] [NeZero N] {K : Type}
    [Field K] [Algebra (ZMod q) K] [DecidableEq K] {rt cp ν lam l₂ sp tq ρ : ℕ}
    (R : X.VariantR K cp ν lam l₂ sp tq ρ) (lay : ∀ kind, R.Layout kind)
    (C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (input : List (RoK.PermQuery (RoK.Block (ZMod q) rt cp) × RoK.Block (ZMod q) rt cp) ×
      Protocols.IVC.Claim R.types
        (Protocols.TwoSlot.Slots X.shape.AccWitness × R.IdealFinal) → List UInt8)
    (output : Protocols.IVC.IdealExtraction R.types R.shape → List UInt8) (control : ℕ)
    (time : Polynomial ℕ) : Prop :=
  computesWithin control input (fun a => output (R.idealExtractionOf lay C₀ ec a.1 a.2))
    fun a => time.eval (input a).length

end ProtogaLattice.Claims.OpenCost
