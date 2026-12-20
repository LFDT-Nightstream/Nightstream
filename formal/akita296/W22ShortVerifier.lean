import W22OracleBlockLookup
import W24ShortRun

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita
open Fresh24
open Native
open Native.Timeline (Stage)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

abbrev Channel (r : Early.Registered) (A : Type) := Adaptive.Run (Point r) (fun _ => Block) A
abbrev Oracle (r : Early.Registered) := Point r → Block

structure Config (r : Early.Registered) (X : Type) where
  parse : ByteArray → Option X
  header : X → Fin 71 → PrefixLaw.Y → Point r
  suffix : X → PrefixLaw.Y → Stage → Coupling.Y → Point r
  blocks : X → PrefixLaw.Y → Coupling.Y → Atom × Stripe

structure Reading (X : Type) where
  packet : X
  fields : PrefixLaw.Y
  opening : Coupling.Y

structure Result (X : Type) where
  reading : Reading X
  e : DigestValue
  t : DigestValue

variable {r : Early.Registered} {X : Type}

def Reading.blocks (reading : Reading X) (cfg : Config r X) :=
  cfg.blocks reading.packet reading.fields reading.opening

def Result.queried (v : Result X) (cfg : Config r X) (hash : Hash) : Prop :=
  v.e = hash (.inl (v.reading.blocks cfg).1) ∧ v.t = hash (.inr (v.reading.blocks cfg).2)

variable (cfg : Config r X)

def first (x : X) : Channel r PrefixLaw.Y :=
  Adaptive.Run.gather (cfg.header x) (fun i _ (v : Block) => v.1 i) (fun _ _ => 0)

def second (x : X) (u : PrefixLaw.Y) : Channel r Coupling.Y :=
  Adaptive.Run.gather (cfg.suffix x u) (fun i _ (v : Block) => v.2 i) (fun _ => Classical.arbitrary _)

def inspect (x : X) : Channel r (Reading X) :=
  (first cfg x).bind fun u => (second cfg x u).bind fun y => .done ⟨x, u, y⟩

def ask (reading : Reading X) : Experiment r Block (Option (Result X)) :=
  .digest (.inl (reading.blocks cfg).1) fun e =>
    .digest (.inr (reading.blocks cfg).2) fun t => .done (some ⟨reading, e, t⟩)

def verify (bytes : ByteArray) : Experiment r Block (Option (Result X)) :=
  match cfg.parse bytes with
  | none => .done none
  | some x => (inspect cfg x).challenges.follow (ask cfg)

def check (producer : Experiment r Block ByteArray) : Experiment r Block (Option (Result X)) :=
  producer.follow (verify cfg)

theorem inspected (x : X) (fs : Oracle r) :
    (inspect cfg x).run fs = ⟨x, (first cfg x).run fs, (second cfg x ((first cfg x).run fs)).run fs⟩ := by
  simp only [inspect, Adaptive.Run.run_bind, Adaptive.Run.run]

theorem inspect_bound (x : X) : (inspect cfg x).Bound 507 :=
  Adaptive.Run.Bound.bind (n := 71) (m := 436) (Adaptive.Run.gather_bound ..) fun _ =>
    Adaptive.Run.Bound.bind (n := 436) (m := 0) (Adaptive.Run.gather_bound ..) fun _ => .done _ _

theorem verify_bound (bytes : ByteArray) : (verify cfg bytes).Bound 507 2 := by
  unfold verify
  split
  · exact .done _ _ _
  · rename_i x _
    exact Digest.Run.Bound.follow (r := 0) (s := 2) (inspect_bound cfg x).challenges
      fun _ => .digest _ _ _ _ fun _ => .digest _ _ _ _ fun _ => .done _ _ _

theorem check_bound {p : Experiment r Block ByteArray} (lim : p.Bound (2 ^ 20) (2 ^ 20)) :
    (check cfg p).Bound (2 ^ 20 + 507) (2 ^ 20 + 2) :=
  lim.follow (verify_bound cfg)

theorem original (p : Experiment r Block ByteArray) (fs : Oracle r) (hash : Hash)
    {v : Result X} (found : (check cfg p).eval fs hash = some v) :
    cfg.parse (p.eval fs hash) = some v.reading.packet ∧
    v.reading = (inspect cfg v.reading.packet).run fs ∧ v.queried cfg hash := by
  rw [check, Digest.Run.eval_follow, verify] at found
  cases parsed : cfg.parse (p.eval fs hash) with
  | none => simp only [parsed, Digest.Run.eval] at found; contradiction
  | some x =>
    simp only [parsed, Digest.Run.eval_follow, Adaptive.Run.eval_challenges,
      ask, Digest.Run.eval, Option.some.injEq] at found
    subst v
    simp only [inspected, Result.queried, and_self]

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.inspected
#audit_axioms ProtogaLattice.Akita.W22.Short.inspect_bound
#audit_axioms ProtogaLattice.Akita.W22.Short.verify_bound
#audit_axioms ProtogaLattice.Akita.W22.Short.check_bound
#audit_axioms ProtogaLattice.Akita.W22.Short.original
