import W24OpeningJob
import W24LinkedLawPresent
import W24PairedFeed

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1450000
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open Replay.Simulate
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Factored.Small (Submission)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean bad_le)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] compact masked resolve Bytes.array

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

abbrev Channel (Id A : Type) := Adaptive.Run (Point Id) (fun _ => Paired.Block) A
abbrev Oracle (Id : Type) := Point Id → Paired.Block
abbrev Experiment (Id A : Type) := Digest.Run (Point Id) Paired.Block Input DigestValue A

structure Protocol (Id : Type) where
  registry : Id → Registered
  schedule : Id → Factored.Small.Ideal.Schedule
  session : Id → List UInt8 → Draws → Fin 4 → Zq

variable {Id : Type}

structure Packet (cfg : Protocol Id) where
  entry : Id
  raw : ByteArray
  body : Argument raw (widths (cfg.registry entry))

variable {cfg : Protocol Id}

def Packet.job (x : Packet cfg) (d : Draws) : Job Id :=
  ⟨x.entry, x.raw, x.body.witness.payload, x.body.akita.payload, d.main, x.body.value,
    (x.body.transcript (cfg.registry x.entry) d).path, cfg.schedule x.entry,
    cfg.session x.entry x.body.beforeOpening d⟩

structure Reading (cfg : Protocol Id) where
  packet : Packet cfg
  fields : Law.Y
  opening : Coupling.Y

namespace Reading
variable (r : Reading cfg)

def draws := Law.decode r.fields
def job := r.packet.job r.draws
def blocks := r.job.blocks Keccak.sha3_256 r.opening

end Reading

structure Result (cfg : Protocol Id) where
  reading : Reading cfg
  e : DigestValue
  t : DigestValue

namespace Result
variable (v : Result cfg)

def replies := Job.replies v.e v.t
def submission := v.reading.job.restored v.replies v.reading.opening

def Accepted : Prop :=
  let x := v.reading.packet
  compact (cfg.registry x.entry) x.raw = some x.body ∧
  x.body.Checked (cfg.registry x.entry) v.reading.draws ∧
  verifyProof (v.reading.job.publicFor v.replies v.reading.opening)
    v.reading.job.proof = .verdict .accept

def Wrong : Prop := v.Accepted ∧ ¬ Starstream.TrueStatement (cfg.registry v.reading.packet.entry)

def queried (hash : Hash) : Prop :=
  v.e = hash (.inl v.reading.blocks.1) ∧ v.t = hash (.inr v.reading.blocks.2)

end Result

def header (x : Packet cfg) (i : Fin 75) (u : Law.Y) : Point Id :=
  masked (request (x.job (Law.decode u)).initialPages i.val) 0 0

def first (x : Packet cfg) : Channel Id Law.Y :=
  Adaptive.Run.gather (header x) (fun i _ (v : Paired.Block) => Law.read i v.1) (fun _ _ => (0, 0))

def suffix (x : Packet cfg) (d : Draws) := (x.job d).suffix Keccak.sha3_256

def second (x : Packet cfg) (d : Draws) : Channel Id Coupling.Y :=
  Adaptive.Run.gather (suffix x d) (fun i _ (v : Paired.Block) => v.2 i)
    (fun _ => Classical.arbitrary _)

def inspect (x : Packet cfg) : Channel Id (Reading cfg) :=
  (first x).bind fun u => (second x (Law.decode u)).bind fun y => .done ⟨x, u, y⟩

def ask (r : Reading cfg) : Experiment Id (Option (Result cfg)) :=
  .digest (.inl r.blocks.1) fun e => .digest (.inr r.blocks.2) fun t => .done (some ⟨r, e, t⟩)

def parse (cfg : Protocol Id) (p : Raw.Packet Id) : Option (Packet cfg) :=
  (compact (cfg.registry p.entry) p.bytes).map fun a => ⟨p.entry, p.bytes, a⟩

def verify (cfg : Protocol Id) (p : Raw.Packet Id) : Experiment Id (Option (Result cfg)) :=
  match parse cfg p with
  | none => .done none
  | some x => (inspect x).challenges.follow ask

def check (cfg : Protocol Id) (p : Experiment Id (Raw.Packet Id)) :=
  p.follow (verify cfg)

theorem inspected (x : Packet cfg) (fs : Oracle Id) :
    (inspect x).run fs =
      ⟨x, (first x).run fs, (second x (Law.decode ((first x).run fs))).run fs⟩ := by
  simp only [inspect, Adaptive.Run.run_bind, Adaptive.Run.run]

theorem inspect_bound (x : Packet cfg) : (inspect x).Bound 568 :=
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

theorem original_packet (cfg : Protocol Id) (p : Experiment Id (Raw.Packet Id)) (fs : Oracle Id) (hash : Hash)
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


#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.inspected
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.inspect_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.verify_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.check_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.original_packet
end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
