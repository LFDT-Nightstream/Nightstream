import tests.Whiteout.Receipt
import tests.Whiteout.Verification

/-! # Agreement between public verifier responses and the modeled packet check -/

namespace Whiteout.Execution

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

variable {n : ℕ} {r : Joint.Registered n} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Native} {bs frame : Bytes} {b : Packet.Body} {t : Trace} {v : Chunk 241}

structure Correspondence {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Native) (bs frame : Bytes) (b : Packet.Body) (t : Trace) (v : Chunk 241) : Prop where
  packet : Packet.read (registration r shape) bs = some b
  transcript : b.trace (registration r shape) = some t
  application : Adapter.read (frame.take 9771) = some (b.instanceFor (registration r shape)
      (coefficients r shape (registration r shape) t))
  completion : CompressedPrefix.readFixed (element.vector 241) (frame.drop 9771) =
    some (v,b.outer.opening.2.val)
  authentic : native (registration r shape) (honestClaim r shape b t) = some v

theorem correspondence (h : Correspondence r shape native bs frame b t v) (out : ByteArray) :
    Completion.run (1 :: frame) = some out ↔
      Accepted r shape native bs (honestClaim r shape b t) v ∧
      Adapter.encode (registration r shape) t (honestClaim r shape b t).rows = out := by
  rw [Completion.verifier_bytes]
  let reg := registration r shape
  let x := b.instanceFor reg (coefficients r shape reg t)
  have pinned := Opening.parse_pins ((Packet.read_iff ..).mp h.packet).2.2
  have app : Adapter.read (frame.take 9771) = some x := h.application
  have decoded := pinned.2.2.2.1
  constructor
  · rintro ⟨y,values,wire,p,u,rows,hy,hv,hp,_,same,check,ready,enc⟩
    obtain rfl := Option.some.inj (hy.symm.trans app)
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (hv.symm.trans h.completion))
    obtain rfl := Option.some.inj (hp.symm.trans decoded)
    have inst := (Adapter.prepare_iff ..).mp ready
    have tr : x.trace = some t := h.transcript
    have tx : u = t := Option.some.inj (inst.1.symm.trans tr)
    subst u
    rw [inst.2.2.2] at ready enc
    exact ⟨⟨(Packet.prepare_iff ..).mpr ⟨h.packet, ready⟩, h.authentic, same, check⟩, enc⟩
  · rintro ⟨ok, enc⟩
    exact ⟨x,v,_,b.payload,t,x.rows t,app,h.completion,decoded,
      ⟨rfl,pinned.2.1,pinned.2.2.1⟩,ok.reductions,ok.terminal,
      ((Packet.prepare_iff ..).mp ok.prepared).2,enc⟩

theorem bridge_accepts (h : Correspondence r shape native bs frame b t v) {out : ByteArray}
    (ok : Completion.run (1 :: frame) = some out) :
    verify r shape native bs = true :=
  (verify_iff ..).mpr ⟨_,_,((correspondence h out).mp ok).1⟩

end
end Whiteout.Execution
