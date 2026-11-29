import NightstreamFPrime.Export.BoundedDepth.FinalKey20All
import NightstreamFPrime.Export.BoundedDepth.FinalRows
import NightstreamFPrime.Export.BoundedDepth.IvcSecurity
import NightstreamFPrime.Spec.Compression.Game.Law

/-! The final verifier over the Akita openings of `key20.aks` against a false history (SPEC.md,
Algorithm 10; `SECURITY_MODEL.md`, adversaries 4 and 6): `FinalHistory.soundness` and
`FinalHistory.knowledge` in the game with Akita openings.

A false history is a table of the oracle for which the final verifier `finalAccepts` accepts
`(i, z0, zi)` and no `i` valid steps of the application lead from `z0` to `zi` (`FalseHistory`).

A prover of the final verifier with the extractor of Akita Theorem 10.17 is an IVC adversary
(`adversary`). Its tape is the table of the oracle and the tape of the extractor, with the
uniform law. Its output is the accepted statement with the proof `finalProof` of the extractor. A
false history is a tape for which `Verifies` rejects this proof, or a false acceptance of this
adversary. So its probability is at most `shapesBound` (`rejected_le`, from `knowledge_all`) plus
the bound of HyperNova Lemma 18 for this adversary, `IvcSecurity.walkBound` (`history_sound`).
The same bound holds for the witnesses that the reverse extractor returns
(`history_knowledge`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey20

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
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

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalKey20.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalKey20.instDegree2K

/-- The measure of an event under the uniform law is the mean of its indicator
(`Spec.Compression.Game.prob_eq_law` for one draw). -/
theorem uniform_event {Sample : Type} [Fintype Sample] [Nonempty Sample]
    (event : Sample → Prop) [DecidablePred event] :
    ((Compression.Game.uniform Sample).toOuterMeasure {sample | event sample}).toReal =
      𝔼 sample, if event sample then (1 : ℝ) else 0 := by
  rw [← PMF.bind_pure (Compression.Game.uniform Sample)]
  refine (Compression.Game.prob_eq_law (fun M _ _ => Classical.arbitrary M)
    (.draw Sample ∅ .pure) event).symm.trans (Finset.expect_congr rfl fun sample _ => ?_)
  simp only [Compression.Game.prob]
  congr

end NightstreamFPrime.Export.BoundedDepth.FinalKey20
