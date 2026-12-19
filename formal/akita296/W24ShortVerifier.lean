import W24ShortRun
import W24ShortHash
import W24RecordedLaw
import W24DigestIndependence

/-! Akita Lemma 10.47 at W24. The prover submits only the registry identifier
and the original CompactV2 kind-17 bytes. The verifier sees two terminal
digest values and queries their actual inputs after the opening replies. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open W24Link.Work.Law (Stage stage)
open Raw.Input (messages fullSetup)
open ProtogaLattice.Exec

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] compact masked

noncomputable section

abbrev Channel (Id A : Type) := Adaptive.Run (Point Id) (fun _ => Padded.Block) A
abbrev Oracle (Id : Type) := Point Id → Padded.Block

variable {Id : Type} {cfg : Protocol Id}

structure Reading (cfg : Protocol Id) where
  packet : Raw.Input cfg
  fields : PrefixLaw.Y
  opening : Coupling.Y

namespace Reading

variable (r : Reading cfg)

def draws := PrefixLaw.decode r.fields

def pub := (r.packet.publicFor r.draws r.opening).sealed

def blocks := inputs r.pub (before r.pub r.packet.proof (messages r.pub r.packet.proof))
  (fullSetup r.pub)

end Reading

structure Result (cfg : Protocol Id) where
  reading : Reading cfg
  e : DigestValue
  t : DigestValue

namespace Result
variable (v : Result cfg)

def replies (x : ByteArray) : ByteArray := Bytes.array (if x.size = 544 then v.e else v.t)

def mode : Protocol Id := {cfg with digest := v.replies}

def packet : Raw.Input v.mode :=
  ⟨v.reading.packet.entry, v.reading.packet.raw, v.reading.packet.body⟩

def submission := v.packet.restored v.reading.draws v.reading.opening

def Accepted : Prop :=
  compact (cfg.registry v.packet.entry) v.packet.raw = some v.packet.body ∧
  v.packet.body.Checked (cfg.registry v.packet.entry).rows v.reading.draws ∧
  verifyProof (v.packet.publicFor v.reading.draws v.reading.opening) v.packet.proof = .verdict .accept

def Wrong : Prop := v.Accepted ∧ ¬ Compact.InvocationHistory (cfg.registry v.packet.entry).registered

def queried (hash : Hash) : Prop :=
  v.e = hash (.inl v.reading.blocks.1) ∧ v.t = hash (.inr v.reading.blocks.2)

end Result

def header (x : Raw.Input cfg) (i : Fin 75) (u : PrefixLaw.Y) : Point Id :=
  masked (x.firstKey i u) 0 0

def first (x : Raw.Input cfg) : Channel Id PrefixLaw.Y :=
  Adaptive.Run.gather (header x) (fun i _ (v : Padded.Block) => v.1 i) (fun _ _ => (0, 0))

def suffix (x : Raw.Input cfg) (d : DirectBytes.Draws) (i : Stage) (u : Coupling.Y) : Point Id :=
  let pub := (x.publicFor d u).sealed
  let ms := messages pub x.proof
  let e := (terminalMessagesIn (atStage pub x.proof ms 492) 6).eDigest
  let t := (terminalMessagesIn (atStage pub x.proof ms 399) 6).tDigest
  masked (x.nextKey d [] i u) (tag e) (tag t)

def second (x : Raw.Input cfg) (d : DirectBytes.Draws) : Channel Id Coupling.Y :=
  Adaptive.Run.gather (suffix x d) (fun i _ (v : Padded.Block) => v.2 i)
    (fun _ => Classical.arbitrary _)

def inspect (x : Raw.Input cfg) : Channel Id (Reading cfg) :=
  (first x).bind fun u => (second x (PrefixLaw.decode u)).bind fun y => .done ⟨x, u, y⟩

def ask (r : Reading cfg) : Experiment Id (Option (Result cfg)) :=
  .digest (.inl r.blocks.1) fun e => .digest (.inr r.blocks.2) fun t => .done (some ⟨r, e, t⟩)

def parse (cfg : Protocol Id) (p : Raw.Packet Id) : Option (Raw.Input cfg) :=
  (compact (cfg.registry p.entry) p.bytes).map fun a => ⟨p.entry, p.bytes, a⟩

def verify (cfg : Protocol Id) (p : Raw.Packet Id) : Experiment Id (Option (Result cfg)) :=
  match parse cfg p with
  | none => .done none
  | some x => (inspect x).challenges.follow ask

def check (cfg : Protocol Id) (p : Experiment Id (Raw.Packet Id)) :=
  p.follow (verify cfg)

theorem inspected (x : Raw.Input cfg) (fs : Oracle Id) :
    (inspect x).run fs =
      ⟨x, (first x).run fs, (second x (PrefixLaw.decode ((first x).run fs))).run fs⟩ := by
  simp only [inspect, Adaptive.Run.run_bind, Adaptive.Run.run]

theorem inspect_bound (x : Raw.Input cfg) : (inspect x).Bound 568 :=
  Adaptive.Run.Bound.bind (n := 75) (m := 493) (Adaptive.Run.gather_bound ..) fun _ =>
    Adaptive.Run.Bound.bind (n := 493) (m := 0) (Adaptive.Run.gather_bound ..)
      fun _ => .done _ _

theorem verify_bound (cfg : Protocol Id) (p : Raw.Packet Id) : (verify cfg p).Bound 568 2 := by
  unfold verify
  split
  · exact .done _ _ _
  · rename_i x _
    exact Digest.Run.Bound.follow (r := 0) (s := 2) (inspect_bound x).challenges
      fun _ => .digest _ _ _ _ fun _ => .digest _ _ _ _ fun _ => .done _ _ _

theorem check_bound (cfg : Protocol Id) {p : Experiment Id (Raw.Packet Id)}
    (lim : p.Bound submittedQueries submittedQueries) : (check cfg p).Bound 66103 65537 :=
  lim.follow (verify_bound cfg)

theorem original (cfg : Protocol Id) (p : Experiment Id (Raw.Packet Id)) (fs : Oracle Id) (hash : Hash)
    {v : Result cfg} (found : (check cfg p).eval fs hash = some v) :
    v.reading.packet.entry = (p.eval fs hash).entry ∧
    v.reading.packet.raw = (p.eval fs hash).bytes ∧
    v.reading = (inspect v.reading.packet).run fs ∧ v.queried hash := by
  rw [check, Digest.Run.eval_follow, verify, parse] at found
  cases parsed : compact (cfg.registry (p.eval fs hash).entry) (p.eval fs hash).bytes with
  | none => simp only [parsed, Option.map_none, Digest.Run.eval] at found; contradiction
  | some a =>
    simp only [parsed, Option.map_some, Digest.Run.eval_follow, Adaptive.Run.eval_challenges,
      ask, Digest.Run.eval, Option.some.injEq] at found
    subst v
    simp only [inspected, Result.queried, Reading.blocks, and_self]

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.inspected
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.inspect_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.verify_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.check_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.original
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
