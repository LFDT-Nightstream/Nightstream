import NightstreamFPrime.Spec.Compression.Akita.Key20Opening
import NightstreamFPrime.Spec.Compression.Akita.Extract.Page
import NightstreamFPrime.Spec.Compression.Akita.Extract.ZeroFit
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkRoot
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkTerminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeErase
import NightstreamFPrime.Spec.Compression.Akita.Replay.Schedules
import NightstreamFPrime.Spec.Compression.Akita.Replay.FinalKey20

/-!- `basis20` is the basis `(1, u)` of `E` over `Z_q`, the basis `extBasis` of the replay
  (`basis20_apply`).
- The coordinates of the fold
  challenges are free. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

section Note

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The point of the public group `g`. -/
def rootPoint20 (g : Fin 3) : List Ext := ((pub.groups[g.val]?.map (·.point)).getD #[]).toList

/-- The claim of the level `level + 1` (the level `L'`) of `Tier.TraceLinked` on the state `s`:
`TraceClaim.ofPoint` for the payload of the words `next_witness` of the level `level`, the opening
payload, the segments `(ρ_pack, ρ_pos, ρ_blk)` of the tensor point `ρ`, the factor `θ = A_η(ρ)`
and the final claim `ṽ`. -/
noncomputable def traceClaimIn (s : Replayer) (level : ℕ) (L' : Key20.Level) {m : ℕ}
    (quarter : 4 * m = L'.shape.innerDegree) : Extract.TraceClaim L'.opening E :=
  let r2 := (recordedIn s ⟨level, "fused.point", none⟩).toList
  let ρ := (recordedIn s ⟨level + 1, "tensor.sumcheck.point", none⟩).toList
  let η := firstIn s ⟨level + 1, "tensor.eta", none⟩
  Extract.TraceClaim.ofPoint quarter
    (payloadOf L'.shape.chain _ _ ((s.fields.get? ⟨level, "next_witness", none⟩).getD #[]))
    (payloadOf L'.opening.chain _ _
      ((s.fields.get? ⟨level + 1, "opening_payload", none⟩).getD #[]))
    ((blockPoint L'.shape ρ).map (Ext.into (E := E)))
    ((positionPoint L'.shape ρ).map (Ext.into (E := E)))
    ((packPoint L'.shape ρ).map (Ext.into (E := E)))
    (mle (ρ.map Ext.into) (tensorWeight (r2.tail.map Ext.into) η.into))
    (firstIn s ⟨level + 1, "tensor.final_claims", none⟩).into

/-- The response `z` of the payload of the terminal on the state `s`, and 0 when the payload does
not decode. -/
def responseIn (s : Replayer) : Array ℤ :=
  (Golomb.decode pub.layout.terminal.params (terminalMessagesIn s 6).payload).getD #[]

end Note

section Tower

variable (E) in
/-- The basis `(1, u)` of `E` over `Z_q`. -/
noncomputable def basis20 : Module.Basis (Fin 2) Zq E :=
  (QuadraticAlgebra.basis (2 : Zq) 0).map (Degree2.coords (E := E)).symm.toLinearEquiv

/-- The basis `basis20` is the basis `extBasis` of the replay. -/
theorem basis20_apply (t : Fin 2) : basis20 E t = (extBasis.getD t Ext.zero).into := by
  show (Degree2.coords (E := E)).symm (QuadraticAlgebra.basis (2 : Zq) 0 t) =
    (Degree2.coords (E := E)).symm (extBasis.getD t Ext.zero).toE
  congr 1
  fin_cases t
  · exact (QuadraticAlgebra.basis_apply_zero _ _).trans Ext.toE_one.symm
  · refine QuadraticAlgebra.basis_apply_one.trans ?_
    ext <;> simp [extBasis, Ext.toE, Fq.toZq_zero, Fq.toZq_one]

end Tower

end NightstreamFPrime.Spec.Compression.Akita.Replay
