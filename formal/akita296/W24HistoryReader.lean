import W24LinkedVerifier
import W24OpeningSuffix
import W24OpeningDisplay
import W24OpeningLookup

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

open Replayer
open DirectBytes (Draws)

structure Config (Id A : Type) where
  registry : Id → A
  schedule : Id → Factored.Small.Ideal.Schedule
  session : Id → List UInt8 → Draws → Fin 4 → Zq

variable {Id A : Type} [Registration A] {cfg : Config Id A}

def Config.rows (cfg : Config Id A) (entry : Id) := Registration.rows (cfg.registry entry)

structure Packet (cfg : Config Id A) where
  entry : Id
  raw : ByteArray
  body : Factored.Argument raw (widths (cfg.rows entry)) tails

def Packet.job (x : Packet cfg) (d : Draws) : Job Id :=
  ⟨x.entry, x.raw, x.body.witness.payload, x.body.akita.payload, d.main, x.body.value,
    (x.body.transcript (cfg.rows x.entry) d).path, cfg.schedule x.entry,
    cfg.session x.entry (x.body.beforeOpening .compact) d⟩

structure Reading (cfg : Config Id A) where
  packet : Packet cfg
  fields : PrefixLaw.Y
  opening : Coupling.Y

def Reading.draws (r : Reading cfg) := PrefixLaw.decode r.fields
def Reading.job (r : Reading cfg) := r.packet.job r.draws
def Reading.blocks (r : Reading cfg) := r.job.blocks Keccak.sha3_256 r.opening

structure Result (cfg : Config Id A) where
  reading : Reading cfg
  e : DigestValue
  t : DigestValue

namespace Result

variable (v : Result cfg)

def replies := Job.replies v.e v.t
def submission := v.reading.job.restored v.replies v.reading.opening
def address (k : ℕ) := masked (request v.submission k) v.e v.t

def Accepted : Prop :=
  let x := v.reading.packet
  Factored.Small.read .compact (cfg.rows x.entry) x.raw = some x.body ∧
  x.body.Checked (cfg.rows x.entry) v.reading.draws ∧
  verifyProof (v.reading.job.publicFor v.replies v.reading.opening)
    v.reading.job.proof = .verdict .accept

def queried (hash : Hash) : Prop :=
  v.e = hash (.inl v.reading.blocks.1) ∧ v.t = hash (.inr v.reading.blocks.2)

end Result

def header (x : Packet cfg) (i : Fin 75) (u : PrefixLaw.Y) : Point Id :=
  masked (request (x.job (PrefixLaw.decode u)).initialPages i.val) 0 0

abbrev Channel (Id O : Type) := Adaptive.Run (Point Id) (fun _ => Paired.Block) O

def first (x : Packet cfg) : Channel Id PrefixLaw.Y :=
  Adaptive.Run.gather (header x) (fun i _ (v : Paired.Block) => PrefixLaw.read i v.1) (fun _ _ => (0, 0))

def suffix (x : Packet cfg) (d : Draws) := (x.job d).suffix Keccak.sha3_256

def second (x : Packet cfg) (d : Draws) : Channel Id Coupling.Y :=
  Adaptive.Run.gather (suffix x d) (fun i _ (v : Paired.Block) => v.2 i)
    (fun _ => Classical.arbitrary _)

def inspect (x : Packet cfg) : Channel Id (Reading cfg) :=
  (first x).bind fun u => (second x (PrefixLaw.decode u)).bind fun y => .done ⟨x, u, y⟩

def ask (r : Reading cfg) : Experiment Id (Option (Result cfg)) :=
  .digest (.inl r.blocks.1) fun e => .digest (.inr r.blocks.2) fun t => .done (some ⟨r, e, t⟩)

def parse (cfg : Config Id A) (p : Raw.Packet Id) : Option (Packet cfg) :=
  (Factored.Small.read .compact (cfg.rows p.entry) p.bytes).map fun a => ⟨p.entry, p.bytes, a⟩

def verify (cfg : Config Id A) (p : Raw.Packet Id) : Experiment Id (Option (Result cfg)) :=
  match parse cfg p with
  | none => .done none
  | some x => (inspect x).challenges.follow ask

theorem inspected (x : Packet cfg) (fs : Oracle Id) :
    (inspect x).run fs =
      ⟨x, (first x).run fs, (second x (PrefixLaw.decode ((first x).run fs))).run fs⟩ := by
  simp only [inspect, Adaptive.Run.run_bind, Adaptive.Run.run]

theorem inspect_bound (x : Packet cfg) : (inspect x).Bound 568 :=
  Adaptive.Run.Bound.bind (n := 75) (m := 493) (Adaptive.Run.gather_bound ..) fun _ =>
    Adaptive.Run.Bound.bind (n := 493) (m := 0) (Adaptive.Run.gather_bound ..)
      fun _ => .done _ _

theorem verify_bound (cfg : Config Id A) (p : Raw.Packet Id) : (verify cfg p).Bound 568 2 := by
  unfold verify
  split
  · exact .done _ _ _
  · rename_i x _
    exact Digest.Run.Bound.follow (r := 0) (s := 2) (inspect_bound x).challenges
      fun _ => .digest _ _ _ _ fun _ => .digest _ _ _ _ fun _ => .done _ _ _

#audit_axioms ProtogaLattice.Akita.Fresh24.History.inspected
#audit_axioms ProtogaLattice.Akita.Fresh24.History.inspect_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.History.verify_bound
end
end ProtogaLattice.Akita.Fresh24.History
