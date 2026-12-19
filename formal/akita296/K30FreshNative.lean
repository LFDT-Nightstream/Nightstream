import K30FreshReadback
import K30FreshChange
import K30ChangeLive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open Automatic.Authorized (Shape)
attribute [local instance] Circuit.fact_nonSquare_v1

namespace ChangeLane

variable (b : Change.Live.Setup) (s : Seed) (c : Fin 4)

theorem advice_size :
    4 * 41 + spanLanes 41 (app b.programs s c).spans =
      if c = 3 then 9535738 else 5319686 := by
  have layout : (app b.programs s c).spans = (Change.Native.shape c).spans := by
    fin_cases c <;> rfl
  rw [layout]
  simp only [Shape.spans, spanLanes, List.count_append, List.count_replicate]
  by_cases h : c = 3 <;> simp only [Change.Native.shape, h, ite_true, ite_false] <;> decide

theorem fits_spans
    (wasm : b.wasm.app.block.FitsSpans b.wasm.app.spans)
    (interleaving : b.interleaving.app.block.FitsSpans b.interleaving.app.spans) :
    (app b.programs s c).block.FitsSpans (app b.programs s c).spans := by
  fin_cases c
  · exact wasm
  · exact wasm
  · exact wasm
  · exact interleaving

end ChangeLane

namespace Arithmetic.Domain

variable {Root Proof K : Type} {m : ℕ} [Field K]
  (D : Domain Root Proof K m) (C : Test Root Proof) (space : D.Space)

theorem readback_of_fits (a : Application) (seed : List UInt8)
    (digest : Digest (D.acc 0) C a seed)
    (fits : a.block.FitsSpans a.spans)
    (room : 4 * 41 + spanLanes 41 a.spans ≤ 10000000) :
    ∃ read : Decoder (D.acc 0) C a seed, ∀ x, D.step C a seed digest x →
      read (D.write C a seed space x.1).val = x := by
  by_cases inhabited : ∃ x, D.step C a seed digest x
  · exact D.readback_of_injective C a seed digest inhabited _
      (D.write_injective C a seed space digest fits room)
  let S := D.staticScheme C a seed digest
  let π : (a.lane seed).types.Proof := ⟨0, 0, 0, 0, 0, 0, 0⟩
  let r : Receipt Root Proof :=
    ⟨C.commit 0 (Fresh.encode 0), fun _ => honestReply C 0 0 0⟩
  let input : Input (D.TypesAt C a seed) :=
    ⟨S.key, 0, fun _ => 0, fun _ => 0, S.default, (0, 0), fun _ => 0,
      (π, r, D.curve.certify 0 0)⟩
  let out : Output (D.TypesAt C a seed) :=
    ⟨input.zi, S.default, S.hash ⟨S.key, 0, input.z0, input.zi, S.default⟩⟩
  exact ⟨fun _ => (input, out), fun x hx => (inhabited ⟨x, hx⟩).elim⟩

open ChangeLane in
theorem live_readback (b : Change.Live.Setup) (s : Seed) (c : Fin 4)
    (digest : Digest (D.acc 0) C (app b.programs s c) (List.ofFn s))
    (wasm : b.wasm.app.block.FitsSpans b.wasm.app.spans)
    (interleaving : b.interleaving.app.block.FitsSpans b.interleaving.app.spans) :
    let a := app b.programs s c
    let seed := List.ofFn s
    ∃ read : Decoder (D.acc 0) C a seed, ∀ x, D.step C a seed digest x →
      read (D.write C a seed space x.1).val = x := by
  apply D.readback_of_fits C space _ _ digest (fits_spans b s c wasm interleaving)
  rw [advice_size]
  split <;> decide

end Arithmetic.Domain
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.advice_size
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.fits_spans
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.readback_of_fits
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.live_readback
