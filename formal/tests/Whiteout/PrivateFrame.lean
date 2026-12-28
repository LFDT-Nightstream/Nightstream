import tests.Whiteout.Packet
import tests.Whiteout.JointPrivacy

/-! # Reconstructing the complete packet from the public view -/

namespace Whiteout.PrivateFrame
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Opening `Whiteout.Opening
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def bytesBlob (bs : Bytes) : Option Blob :=
  if h : bs.length < ProtogaLattice.Params.v1Modulus then some ⟨⟨bs.length, h⟩, ⟨bs, rfl⟩⟩
  else none

private theorem bytesBlob_val (b : Blob) : bytesBlob b.2.val = some b := by
  rcases b with ⟨⟨n,hn⟩,bs,len⟩
  change bs.length = n at len
  subst n
  exact dite_eq_left hn

private theorem toList_bytes (bs : Bytes) : bs.toByteArray.data.toList = bs := by
  simp

private theorem pad_val (p : Opening.Payload) :
    pad.decode p.padCommitment.data.toList = some p.pads := by
  rw [Opening.Payload.padCommitment, toList_bytes, pad.canonical]

private def recoverAux (z : Fin 3 → Aux E) : Chunk 12 :=
  fun i => z ⟨i.val / 4, by omega⟩ ⟨i.val % 4, by omega⟩

private theorem recoverAux_val (z : Chunk 12) : recoverAux (Envelope.auxAt z) = z := by
  funext i
  apply congrArg z
  apply Fin.ext
  dsimp
  omega

private def combine (v : Values E) : Fin 41 → Chunk 7 :=
  fun i => if h : i.val < 21 then v.wasm ⟨i.val,h⟩
    else v.interleaving ⟨i.val - 21,by omega⟩

private theorem combine_val (f : Envelope.Outer) (len : f.main.1.val = 22) :
    combine (Envelope.masked f len) = f.fresh := by
  funext i
  unfold combine
  split
  · rfl
  · apply congrArg f.fresh
    apply Fin.ext
    dsimp
    omega

private theorem main_val (u : Rounds 2) (len : u.1.val = 22) :
    (⟨22, fun i => u.2 (Fin.cast len.symm i)⟩ : Rounds 2) = u := by
  rcases u with ⟨n,v⟩
  have he : n = 22 := Fin.ext len
  subst n
  rfl

private def outer (r : Adapter.Registration) (v : Values E) (c o : Blob) : Envelope.Outer where
  input := Packet.inputs r
  fresh := combine v
  named := v.named
  witnessCommitment := ⟨c,rfl⟩
  main := ⟨22,v.quadratic⟩
  witnessValue := v.evaluation
  opening := o

private theorem outer_val (r : Adapter.Registration) (f : Envelope.Outer)
    (hi : f.input = Packet.inputs r) (len : f.main.1.val = 22) :
    outer r (Envelope.masked f len) f.witnessCommitment.val f.opening = f := by
  unfold outer
  rw [← hi, combine_val]
  exact congrArg (fun m => { f with main := m }) (main_val f.main len)

private def encode (r : Adapter.Registration) (h : Execution.Header) (wire : Slots E)
    (maskedPrefix : Blob) (maskedAuxiliary : Chunk 3) (sigma : Opening.Sigma)
    (completion : Opening.Completion) : Option Bytes := do
  let c ← bytesBlob h.1.data.toList
  let pads ← pad.decode h.2.data.toList
  let inner ← bytesBlob (Opening.codec.encode ⟨recoverAux (decodeAux wire), pads,
    wire 358, maskedPrefix, maskedAuxiliary, sigma, completion⟩)
  return DirectFile.header ++ Envelope.framing.encode (outer r (decode wire) c inner)

private theorem reconstruct {r : Adapter.Registration} {bs : Bytes} {b : Packet.Body}
    (ok : Packet.read r bs = some b) :
    encode r (b.commitment, b.payload.padCommitment) b.wire b.payload.maskedPrefix
      b.payload.maskedAuxiliary b.payload.sigma b.payload.completion = some bs := by
  obtain ⟨enc,hi,inner,_,ev,_,aux⟩ := Packet.pinned ok
  have parsed := ((Packet.read_iff ..).mp ok).2.2
  obtain ⟨len,_,_,_,hv,_⟩ := (Envelope.project_iff ..).mp (Opening.parse_pins parsed).1
  delta Packet.Body.commitment
  simp only [encode, toList_bytes, bytesBlob_val, pad_val,
    Option.bind_eq_bind, Option.bind_some, ← aux, recoverAux_val, ← ev, hv]
  rw [← inner, bytesBlob_val, Option.bind_some, outer_val r _ hi len, enc]
  rfl

end Whiteout.PrivateFrame
