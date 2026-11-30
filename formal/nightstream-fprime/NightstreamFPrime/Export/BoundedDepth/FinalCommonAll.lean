import NightstreamFPrime.Export.BoundedDepth.FinalCommon
import NightstreamFPrime.Export.BoundedDepth.FinalRows

/-! The transcript of a prover of the final verifier over an Akita opening, and the setup for the
layout of a claim shape (SPEC.md, Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23,
Theorem 10.17). `FinalKey30All.lean` uses them for `key30.aks`.

- `path_first` and `path_accept`: each stage input of a transcript has the first message of the
  proof, and the stage inputs do not depend on the predicate of the verifier.
- `played` is the complete transcript of a prover for a table of the oracle (`played_eq`,
  `played_first`).
- `spread_accept`: the count `Protocol.Spread` of a transcript does not depend on the predicate of
  the verifier.
- `laidSetup` is the setup with the zeros `laidZeros` of the opening point of `V` for the layout
  of a shape. -/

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
open Common (level₂ level₃ level₄ level₅ norm₅ normTerminal)
open Key20 (root level₁ norm₃ norm₄ rootVars rootBatch quotientDigits)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

section Transcript

variable {Wire Reply : Type} [Nonempty Reply] {total : ℕ}

/-- Each stage input of a transcript has the first message of the proof. -/
theorem path_first (accept : Prefix Wire Reply total → Prop) (proof : ℕ → Wire)
    (table : Address Wire total → Reply) :
    ∀ level, ((transcript total accept).path proof table level).first = proof 0
  | 0 => rfl
  | level + 1 => by
      have before := path_first accept proof table level
      show (if room : ((transcript total accept).path proof table level).rest.length < total
        then _ else (transcript total accept).path proof table level).first = _
      split_ifs
      · exact before
      · exact before

/-- The stage inputs of a transcript are the same for each predicate of the verifier. -/
theorem path_accept (accept other : Prefix Wire Reply total → Prop) (proof : ℕ → Wire)
    (table : Address Wire total → Reply) :
    ∀ level, (transcript total accept).path proof table level =
      (transcript total other).path proof table level
  | 0 => rfl
  | level + 1 => by
      rw [Protocol.path, Protocol.path, path_accept accept other proof table level]
      rfl

/-- The complete transcript of a prover for a table of the oracle. -/
noncomputable def played (prover : OracleComp (Address Wire total) Reply (ℕ → Wire))
    (table : Address Wire total → Reply) : Prefix Wire Reply total :=
  (transcript total fun _ => True).final prover table

theorem played_eq (accept : Prefix Wire Reply total → Prop)
    (prover : OracleComp (Address Wire total) Reply (ℕ → Wire))
    (table : Address Wire total → Reply) :
    (transcript total accept).final prover table = played prover table :=
  path_accept accept _ (prover.run table) table total

theorem played_first (prover : OracleComp (Address Wire total) Reply (ℕ → Wire))
    (table : Address Wire total → Reply) :
    (played prover table).first = prover.run table 0 :=
  path_first _ (prover.run table) table total

/-- The count `Protocol.Spread` of the different queried keys of each stage of a transcript is
the same for each predicate of the verifier. -/
theorem spread_accept {accept other : Prefix Wire Reply total → Prop}
    {prover : OracleComp (Address Wire total) Reply (ℕ → Wire)} {queries : ℕ}
    (spread : (transcript total accept).Spread prover queries) :
    (transcript total other).Spread prover queries :=
  spread

end Transcript

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

/-- The setup with the zeros of the opening point of `V` for the layout of `shape`
(`laidZeros`). The verifier computes these zeros from the layout of the claims of a proof. -/
def laidSetup (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (shape : Claims logicalWidth publicFits) : FinalVerifier.Setup mode logicalWidth publicFits :=
  { setup with zeros := laidZeros setup shape }

end NightstreamFPrime.Export.BoundedDepth.FinalCommon
