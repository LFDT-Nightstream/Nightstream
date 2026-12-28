import tests.Whiteout.PrivateCompletion

/-! # Recovering the oracle address from the serialized packet -/

namespace Whiteout.StepFrame
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  for m in [`PrivateCompletion,`PrivateFrame,`BindingPrefix,`Opening] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem encode_injective {α : Type} (c : Codec α) : Function.Injective c.encode := by
  intro x y h
  exact Option.some.inj (((c.exact_iff _ x).mpr rfl).symm.trans ((c.exact_iff _ y).mpr h))

private theorem pads_decode (x : Opening.Pad) :
    pad.decode (padBytes x).data.toList = some x := by
  change pad.decode (pad.encode x).toByteArray.data.toList = some x
  rw [toList_bytes,pad.canonical]

private theorem aux_decode (a : Fin 3 → Aux E) :
    Envelope.auxAt (recoverAux a) = a := by
  funext i j
  delta Envelope.auxAt recoverAux
  apply congrArg₂ a <;> apply Fin.ext <;> dsimp <;> omega

private theorem outer_decode (reg : Adapter.Registration) (v : Values E) (w o : Blob) :
    Envelope.masked (outer reg v w o) rfl = v := by
  apply Values.ext
  · funext i
    delta Envelope.masked outer combine
    dsimp only
    rw [dite_eq_left i.isLt]
  · funext i
    delta Envelope.masked outer combine
    dsimp only
    rw [dite_eq_right (by omega)]
    apply congrArg v.interleaving
    apply Fin.ext
    dsimp
    omega
  all_goals rfl

private theorem address_of_packet {reg : Adapter.Registration} {bs : Bytes} {c : Packet.Claim}
    (q : Request) (completion : Opening.Completion) (sent : packet reg q completion = some bs)
    (read : Packet.read reg bs = some c.body) :
    FiatShamir.address c = Request.address q ∧ c.body.payload.sigma.lift = Request.lift q := by
  rcases q with ⟨⟨w,pads,wire,path,aux,nonce,fm,attempt⟩,lift,_,_,_⟩
  let p : Opening.Payload :=
    ⟨recoverAux (decodeAux wire),pads,wire 358,path,aux,⟨nonce,fm,attempt,lift⟩,completion⟩
  delta packet encode at sent
  simp only [toList_bytes,bytesBlob_val,pads_decode,Option.bind_eq_bind,Option.bind_some] at sent
  obtain ⟨o,ho,hbs⟩ := Option.bind_eq_some_iff.mp sent
  obtain ⟨encoded,_,inner,_⟩ := Packet.pinned read
  have frame : c.body.outer = outer reg (decode wire) w o :=
    encode_injective Envelope.framing
      (List.append_cancel_left (encoded.symm.trans (Option.some.inj hbs).symm))
  have payload : c.body.payload = p := by
    apply encode_injective Opening.codec
    rw [← inner,frame]
    change o.2.val = Opening.codec.encode p
    delta bytesBlob at ho
    split at ho
    · cases Option.some.inj ho
      rfl
    · contradiction
  have slots : c.body.wire = wire := by
    have parsed := ((Packet.read_iff ..).mp read).2.2
    rw [frame,payload] at parsed
    obtain ⟨project,_,products,_⟩ := Opening.parse_pins parsed
    obtain ⟨_,_,_,_,values,_⟩ := (Envelope.project_iff ..).mp project
    change Envelope.auxAt (recoverAux (decodeAux wire)) = _ at products
    rw [← pack_decode c.body.wire,values,← products,outer_decode,aux_decode,pack_decode]
  delta FiatShamir.address
  rw [frame,payload,slots]
  exact ⟨rfl,rfl⟩

end Whiteout.StepFrame
