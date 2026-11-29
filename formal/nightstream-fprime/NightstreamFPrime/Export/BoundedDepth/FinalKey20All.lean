import NightstreamFPrime.Export.BoundedDepth.FinalKey20
import NightstreamFPrime.Export.BoundedDepth.FinalRows

/-! The final verifier over the Akita opening of the schedule file
`crates/ns-compress/artifacts/key20.aks` for each claim shape and for the proof of zero steps
(SPEC.md, Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17).

The layout of the argument, the zeros of the opening point of `V` and the key polynomial
are functions of the shape. Here a finite family of shapes has one `Opening` for each shape, and
the bound is the sum of the bounds of the shapes. The factor is the number of the shapes: at most
the pairs of `pc` and depths that pass the layout of step 5.

- `Opening.proof` is the proof with witnesses that the table `W` of an output of the extractor
  gives, and `Opening.knowledge` bounds the event "the verifier accepts and `Verifies` rejects
  this proof".
- `finalAccepts` is the final verifier: the check of the proof of zero steps, or
  `Opening.accepts` for the shape that the first message names. `finalProof` is the proof of the
  extractor for it, and `knowledge_all` is the bound for all shapes. The proof of zero steps has
  no draw, and `Verifies` accepts its proof (`FinalVerifier.verifies_of_bottom`).
- `sound_all` is the bound for "the final verifier accepts and no proof with witnesses satisfies
  `Verifies`", and `verifier_sound` is `sound_all` for a setup whose rows are the rows of the
  packages (`FinalRows.premises_of_rows`). -/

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

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalKey20.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalKey20.instDegree2K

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

end NightstreamFPrime.Export.BoundedDepth.FinalKey20
