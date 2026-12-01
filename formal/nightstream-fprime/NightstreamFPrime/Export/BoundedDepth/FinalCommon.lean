import NightstreamFPrime.Export.BoundedDepth.FinalAkita
import NightstreamFPrime.Spec.Compression.Akita.Extract.ComposeComplete
import NightstreamFPrime.Spec.Compression.Akita.CommonComplete
import NightstreamFPrime.Spec.Compression.Akita.Extract.RootComplete

/-! Shared parts of the final verifier over an Akita opening (SPEC.md, Algorithm 10; Akita, ePrint
2026/1983, revision of 2026-11-23, Theorem 10.17). `FinalKey30.lean` uses them for `key30.aks`.

- `instAlgebraZqK` and `instDegree2K`: `K` is an algebra over `Z_q` with the basis of the
  extension of degree 2. The scope `FinalCommonAlgebra` has the first instance.
- `laidZeros` has the zeros of the opening point of `V` for the layout of the claims. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalCommon

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint.StrongReduction
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.RunCompleteness
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims Premises)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita

attribute [local instance low] Classical.propDecidable

noncomputable local instance : Algebra Zq K := inferInstanceAs (Algebra F K)

noncomputable local instance : Degree2 K :=
  ⟨AlgEquiv.ofRingEquiv (f := carrierEquiv.ringEquiv) fun _ => rfl⟩

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

/-- The zeros of the opening point of `V` for the layout of the claims: `inverse_vars −
table_witness_vars` (Rust `inverse_point`, `crates/ns-compress/src/lib.rs`), from
the Lean model `Compression.Rust.layoutNew` of Rust `Layout::new`. No Lean result compares this
number with the Rust code. -/
def laidZeros (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (shape : Claims logicalWidth publicFits) : ℕ :=
  match setup.placed shape with
  | .ok l => l.inverseVars - l.spanVars
  | .error _ => 0

scoped[FinalCommonAlgebra] attribute [instance] instAlgebraZqK

end NightstreamFPrime.Export.BoundedDepth.FinalCommon
