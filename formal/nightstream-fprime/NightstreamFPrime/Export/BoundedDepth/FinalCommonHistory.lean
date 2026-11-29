import NightstreamFPrime.Export.BoundedDepth.FinalCommonAll
import NightstreamFPrime.Export.BoundedDepth.FinalRows
import NightstreamFPrime.Export.BoundedDepth.IvcSecurity
import NightstreamFPrime.Spec.Compression.Game.Law

/-! `uniform_event`: the measure of an event under the uniform law is the mean of its indicator
(`Spec.Compression.Game.prob_eq_law`). The final verifier over the Akita openings uses it against
a false history (SPEC.md, Algorithm 10; `SECURITY_MODEL.md`, adversaries 4 and 6). -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalCommon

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

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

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

end NightstreamFPrime.Export.BoundedDepth.FinalCommon
