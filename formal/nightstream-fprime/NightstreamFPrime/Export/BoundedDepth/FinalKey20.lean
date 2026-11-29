import NightstreamFPrime.Export.BoundedDepth.FinalAkita
import NightstreamFPrime.Spec.Compression.Akita.Extract.ComposeComplete
import NightstreamFPrime.Spec.Compression.Akita.Key20Complete
import NightstreamFPrime.Spec.Compression.Akita.Extract.RootComplete
import NightstreamFPrime.Spec.Compression.Akita.Key20Tower

/-! The final verifier over the Akita opening of the schedule file
`crates/ns-compress/artifacts/key20.aks` (SPEC.md, Algorithm 10; Akita, ePrint 2026/1983, revision
of 2026-11-23, Theorem 10.17, Proposition 10.44 and Theorem 10.46).

`Use` has the conditions of the use of this verifier with the key of `key20.aks`: the claims pass
the layout of step 5, the key polynomial has 512 blocks, and the opening point of `V` has the zeros
`laidZeros` of the layout. `sound` is for a setup with `Use`. `Use.points` gives these lengths for
the points of the Akita opening on each transcript with the conditions `Compose.Ran`.

`complete` states that the verifier `towerAccepts` of `sound` accepts the honest prover: the
event of `sound` is not empty when the hypotheses of `complete` hold. The honest prover of Π_CCS
on the fresh instance and the fit conditions of the Akita opening are hypotheses of
`complete`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey20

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
open Key20 (root level₁ level₂ level₃ level₄ level₅ norm₃ norm₄ norm₅ normTerminal rootVars
  rootBatch quotientDigits)

attribute [local instance low] Classical.propDecidable

noncomputable local instance : Algebra Zq K := inferInstanceAs (Algebra F K)

noncomputable local instance : Degree2 K :=
  ⟨AlgEquiv.ofRingEquiv (f := carrierEquiv.ringEquiv) fun _ => rfl⟩

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode} (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (packageWidths : Fin 2 → ℕ) (step : AppState → AppWitness → AppState)
  (control : AppState → AppWitness → Fin 2) (shape : Claims logicalWidth publicFits)
  {Wire Coord : Type} {total : ℕ} (read : Reader Wire)
  (head : Wire → First logicalWidth publicFits)
  (bound : Prefix Wire (Option Coord → CodeSlot K) total → (g : Fin 3) → (root.shape g).Payload)
  [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]
  {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq K} {key : (g : Fin 3) → Key (root.shape g)}
  {openKey : root.OpenKey} {claim : Wire → root.Claim K} {block : root.Block → Coord}
  {decode : (g : Fin 3) → CodeSlot K → Option (Rq (root.carrierDegree g))} {mass : Fin 3 → ℕ}
  {β₁ : Module.Basis (Fin level₁.opening.planes) Zq K} {key₁ : Key level₁.shape}
  {openKey₁ : OpeningKey level₁.opening} {claim₁ : Wire → Claim level₁.opening K}
  {block₁ : Fin level₁.shape.blocks → Coord}
  {decode₁ : CodeSlot K → Option (Rq level₁.opening.carrierDegree)} {weight₁ : ℕ}
  {key₂ : Key level₂.shape} {openKey₂ : OpeningKey level₂.opening}
  {claim₂ : Wire → TraceClaim level₂.opening K} {block₂ : Fin level₂.shape.blocks → Coord}
  {decode₂ : CodeSlot K → Option (Rq level₂.shape.innerDegree)} {weight₂ : ℕ}
  {key₃ : Key level₃.shape} {openKey₃ : OpeningKey level₃.opening}
  {claim₃ : Wire → TraceClaim level₃.opening K} {block₃ : Fin level₃.shape.blocks → Coord}
  {decode₃ : CodeSlot K → Option (Rq level₃.shape.innerDegree)} {weight₃ : ℕ}
  {key₄ : Key level₄.shape} {openKey₄ : OpeningKey level₄.opening}
  {claim₄ : Wire → TraceClaim level₄.opening K} {block₄ : Fin level₄.shape.blocks → Coord}
  {decode₄ : CodeSlot K → Option (Rq level₄.shape.innerDegree)} {weight₄ : ℕ}
  {key₅ : Key level₅.shape} {openKey₅ : OpeningKey level₅.opening}
  {claim₅ : Wire → TraceClaim level₅.opening K} {block₅ : Fin level₅.shape.blocks → Coord}
  {decode₅ : CodeSlot K → Option (Rq level₅.shape.innerDegree)} {weight₅ : ℕ}
  {L : Terminal Key20.terminal K Wire Coord (CodeSlot K) total
    (.euclidean normTerminal.operator normTerminal.limit)}
  {commit : Wire → (g : Fin 3) → (root.shape g).Payload} {value : Wire → Fin 3 → K}
  {place : Wire → Fin 3 → List K} {commit₁ : Wire → level₁.shape.Payload}
  {commit₂ : Wire → level₂.shape.Payload} {commit₃ : Wire → level₃.shape.Payload}
  {commit₄ : Wire → level₄.shape.Payload} {commit₅ : Wire → level₅.shape.Payload}
  {stateOf : Wire → Fin Key20.terminal.blocks → Fin Key20.terminal.innerRank →
    Rq Key20.terminal.innerDegree}

/-- The zeros of the opening point of `V` for the layout of the claims: `inverse_vars −
table_witness_vars` (Rust `inverse_point`, `crates/ns-compress/src/lib.rs`), from
the Lean model `Compression.Rust.layoutNew` of Rust `Layout::new`. No Lean result compares this
number with the Rust code. -/
def laidZeros (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (shape : Claims logicalWidth publicFits) : ℕ :=
  match setup.placed shape with
  | .ok l => l.inverseVars - l.spanVars
  | .error _ => 0

scoped[FinalKey20Algebra] attribute [instance] instAlgebraZqK

end NightstreamFPrime.Export.BoundedDepth.FinalKey20
