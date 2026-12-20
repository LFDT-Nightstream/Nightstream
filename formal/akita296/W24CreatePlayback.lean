import W24DuplexJob
import W24CreateHeaderNative

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 850000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
open W24Link
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section
variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def fixedOracle : Short.Oracle (Entry l) :=
  fun p => (headerOracle r p, Responses.response p)

private theorem suffix_agrees {Id : Type} {cfg : Protocol Id} (x : Raw.Input cfg)
    (d : DirectBytes.Draws) (fs : Short.Oracle Id) (oracle : ∀ p, (fs p).2 = Responses.response p) :
    Responses.Agree ((x.publicFor d ((Short.second x d).run fs)).withDigest Keccak.sha3_256) x.proof := by
  let y := (Short.second x d).run fs
  rw [← Short.job_publicFor]
  apply Responses.agrees (Short.job x d) cfg.digest y
  intro i
  obtain ⟨u, _, value⟩ := Adaptive.Run.gather_reads (Short.suffix x d)
    (fun j _ (v : Padded.Block) => v.2 j) (fun _ => Classical.arbitrary _) fs i
  refine ⟨u, ?_⟩
  rw [Short.job_suffix]
  exact value.trans (congrFun (oracle _) i)

theorem fixedOracle_agrees (o : Opening l) (read : readOpening l raw = some o) :
    o.Agrees r (fixedOracle r) := by
  have base := first_headerOracle r (fixedOracle r) (fun _ => rfl) read
  simp only [Opening.Agrees, base, PrefixLaw.decode_expected, true_and]
  exact suffix_agrees (o.typed r) o.challenges (fixedOracle r) (fun _ => rfl)

theorem accepts_iff_fixed :
    Accepts r raw ↔ ∃ p, checked l raw = some p ∧
      Short.ReadsBytes (bindSession r).protocol p (fixedOracle r)
        (fun x => Short.tag (Keccak.sha3_256 x)) :=
  accepts_iff_reads r raw _ (fixedOracle_agrees r raw)

def FalseCreate : Prop :=
  Accepts r raw ∧ ∃ p : Raw.Packet (Entry l), checked l raw = some p ∧
    ¬ ExecutesCreate l.tx (endpoints l ⟨p.entry.claims, p.bytes⟩) (SmallRuns (r.statement p.entry).registered)

theorem falseCreate_iff :
    FalseCreate r raw ↔ Wire.Forgery (bindSession r) raw (fixedOracle r)
      (fun x => Short.tag (Keccak.sha3_256 x)) := by
  rw [FalseCreate, accepts_iff_fixed]
  constructor
  · rintro ⟨⟨p, hp, valid⟩, q, hq, bad⟩
    have eq := Option.some.inj (hq.symm.trans hp)
    subst q
    obtain ⟨parsed, inputs, tx⟩ := (Wire.checked_iff l raw p).mp hp
    refine ⟨p, parsed, inputs, tx, valid, ?_⟩
    rw [same_statement]
    exact bad
  · rintro ⟨p, parsed, inputs, tx, valid, bad⟩
    have hp := (Wire.checked_iff l raw p).mpr ⟨parsed, inputs, tx⟩
    rw [same_statement] at bad
    exact ⟨⟨p, hp, valid⟩, p, hp, bad⟩

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.fixedOracle_agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.accepts_iff_fixed
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.falseCreate_iff
