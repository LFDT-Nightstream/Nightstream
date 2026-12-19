import W24MediumReplay
import W24CreateNativeChecks

set_option autoImplicit false
set_option maxRecDepth 4096
set_option synthInstance.maxSize 512
set_option maxHeartbeats 550000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def Accepts : Prop :=
  ∃ o : Opening l, readOpening l raw = some o ∧
    o.body.Checked (r.statement o.packet.entry) o.challenges ∧
    o.replay r.schedule = .verdict .accept

theorem accepts_iff (y : W24Link.Coupling.Y) :
    Accepts r raw ↔ ∃ o : Opening l,
      Parsed l raw ⟨⟨o.packet.entry.claims, o.packet.bytes⟩, o.packet.entry.midpoints⟩ ∧
      proofInputs o.packet.bytes = some o.packet.entry.inputs ∧
      check l.tx (endpoints l ⟨o.packet.entry.claims, o.packet.bytes⟩) = true ∧
      Pieces.V2.Linked.compact (r.statement o.packet.entry) o.packet.bytes = some o.body ∧
      o.body.Checked (r.statement o.packet.entry) o.challenges ∧
      verifyProof { ((o.typed r).job o.challenges).publicFor Keccak.sha3_256 y with
        sponge := Duplex.empty } ((o.typed r).job o.challenges).proof = .verdict .accept := by
  apply exists_congr
  intro o
  rw [readOpening_iff r, checked_iff, Opening.replay_eq r o y, and_assoc, and_assoc, and_assoc]

theorem Opening.checked_iff (o : Opening l) :
    let st := r.statement o.packet.entry
    let d := o.challenges
    o.body.Checked st d ↔
      (∀ g, o.body.last d g =
        Exec.IVC.DirectFresh.terminal (st.batches g) (o.body.result st d g) o.body.named) ∧
      (o.body.scalarBatch d).2 = o.body.value * o.body.weight st d := Iff.rfl

noncomputable section

open Pieces.V2.Linked.Verifier (Oracle first second ReadsBytes)

variable (fs : Oracle (Entry l))

def Opening.Agrees (o : Opening l) : Prop :=
  let x := o.typed r
  let d := Pieces.V2.Linked.Law.decode ((first x).run fs)
  let y := (second x d).run fs
  d = o.challenges ∧ Wire.Native.Responses.Agree ((x.job d).publicFor Keccak.sha3_256 y) (x.job d).proof

attribute [local irreducible] Pieces.V2.Medium.register

theorem same_statement (e : Entry l) :
    (bindSession r).statement e = r.statement e := by
  unfold Registration.statement Registration.assemble bindSession
  rfl

private theorem registry_eq (e : Entry l) :
    (bindSession r).protocol.registry e = r.statement e :=
  same_statement r e

attribute [local irreducible] Pieces.V2.Linked.compact Bytes.array Short.Job.publicFor
attribute [local irreducible] Pieces.V2.Linked.Argument.Checked verifyProof Opening.challenges

private theorem read_some {α : Type} (x : α) (P : α → Prop) :
    (∃ y, some x = some y ∧ P y) ↔ P x := by
  simp

theorem Opening.reads_iff (o : Opening l)
    (parsed : Pieces.V2.Linked.compact ((bindSession r).protocol.registry o.packet.entry)
      o.packet.bytes = some o.body)
    (same : o.Agrees r fs) :
    ReadsBytes (bindSession r).protocol o.packet fs (fun x => Short.tag (Keccak.sha3_256 x)) ↔
      o.body.Checked (r.statement o.packet.entry) o.challenges ∧
      o.replay r.schedule = .verdict .accept := by
  have packed : (fun x => Bytes.array (Short.tag (Keccak.sha3_256 x))) = Keccak.sha3_256 :=
    funext fun x => Short.array_tag _ (Short.sha_size x)
  unfold ReadsBytes
  simp only [parsed, packed, registry_eq r o.packet.entry]
  refine (read_some o.body _).trans ?_
  let x := o.typed r
  let d := Pieces.V2.Linked.Law.decode ((first x).run fs)
  let y := (second x d).run fs
  change o.body.Checked (r.statement o.packet.entry) d ∧
    verifyProof ((x.job d).publicFor Keccak.sha3_256 y) (x.job d).proof = .verdict .accept ↔ _
  have hd : d = o.challenges := same.1
  have eq := Wire.Native.Responses.verify_eq ((x.job d).publicFor Keccak.sha3_256 y) (x.job d).proof same.2
  rw [← eq, Opening.replay_eq r o y, ← hd]
  rfl

theorem accepts_iff_reads (same : ∀ o : Opening l, readOpening l raw = some o → o.Agrees r fs) :
    Accepts r raw ↔ ∃ p, checked l raw = some p ∧
      ReadsBytes (bindSession r).protocol p fs (fun x => Short.tag (Keccak.sha3_256 x)) := by
  constructor
  · rintro ⟨o, read, ok⟩
    obtain ⟨found, parsed⟩ := (readOpening_iff (bindSession r) raw o).mp read
    exact ⟨_, found, (o.reads_iff r fs parsed (same o read)).mpr ok⟩
  · rintro ⟨p, found, reads⟩
    obtain ⟨body, parsed, _⟩ := id reads
    let o : Opening l := ⟨p, body⟩
    have read := (readOpening_iff (bindSession r) raw o).mpr ⟨found, parsed⟩
    exact ⟨o, read, (o.reads_iff r fs parsed (same o read)).mp reads⟩

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.accepts_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Opening.checked_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Opening.reads_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.accepts_iff_reads
