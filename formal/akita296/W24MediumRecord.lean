import W24MediumNativeChecks
import W24DuplexJob
import W24MediumHeaderNative

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 850000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
open Pieces.V2.Linked.Verifier (Oracle suffix ReadsBytes)
open W24Link
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] Header.oracle

noncomputable section

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def fixedOracle : Oracle (Entry l) :=
  fun p => (Header.oracle r p, Wire.Native.Responses.response p)

private theorem suffix_agrees {Id : Type} {cfg : Pieces.V2.Linked.Verifier.Protocol Id}
    (x : Pieces.V2.Linked.Verifier.Packet cfg) (d : Pieces.V2.Linked.Draws)
    (fs : Oracle Id) (oracle : ∀ p, (fs p).2 = Wire.Native.Responses.response p) :
    Wire.Native.Responses.Agree ((x.job d).publicFor Keccak.sha3_256
      ((Pieces.V2.Linked.Verifier.second x d).run fs)) (x.job d).proof := by
  apply Wire.Native.Responses.agrees (x.job d) Keccak.sha3_256
  intro i
  obtain ⟨u, _, value⟩ := Adaptive.Run.gather_reads (suffix x d)
    (fun j _ (v : Paired.Block) => v.2 j) (fun _ => Classical.arbitrary _) fs i
  exact ⟨u, value.trans (congrFun (oracle _) i)⟩

theorem fixedOracle_agrees (o : Opening l) (read : readOpening l raw = some o) :
    o.Agrees r (fixedOracle r) := by
  have base := Header.fields r read (fixedOracle r) (fun _ => rfl)
  simp only [Opening.Agrees, base, Pieces.V2.Linked.Law.decode_expected, true_and]
  exact suffix_agrees (o.typed r) o.challenges (fixedOracle r) (fun _ => rfl)

theorem accepts_iff_fixed :
    Accepts r raw ↔ ∃ p, checked l raw = some p ∧
      ReadsBytes (bindSession r).protocol p (fixedOracle r)
        (fun x => Short.tag (Keccak.sha3_256 x)) :=
  accepts_iff_reads r raw _ (fixedOracle_agrees r raw)

def FalseCreate : Prop :=
  Accepts r raw ∧ ∃ p : Raw.Packet (Entry l), checked l raw = some p ∧
    ¬ ExecutesCreate l.tx (endpoints l ⟨p.entry.claims, p.bytes⟩) (LinkedRuns (r.statement p.entry))

theorem falseCreate_iff :
    FalseCreate r raw ↔ Medium.Forgery (bindSession r) raw (fixedOracle r)
      (fun x => Short.tag (Keccak.sha3_256 x)) := by
  rw [FalseCreate, accepts_iff_fixed]
  constructor
  · rintro ⟨⟨p, hp, valid⟩, q, hq, bad⟩
    have eq := Option.some.inj (hq.symm.trans hp)
    subst q
    obtain ⟨parsed, inputs, tx⟩ := (Medium.checked_iff l raw p).mp hp
    refine ⟨p, parsed, inputs, tx, valid, ?_⟩
    rw [same_statement]
    exact bad
  · rintro ⟨p, parsed, inputs, tx, valid, bad⟩
    have hp := (Medium.checked_iff l raw p).mpr ⟨parsed, inputs, tx⟩
    rw [same_statement] at bad
    exact ⟨⟨p, hp, valid⟩, p, hp, bad⟩

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.fixedOracle_agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.accepts_iff_fixed
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.falseCreate_iff
