import tests.Whiteout.Adapter
import tests.Whiteout.Opening
import tests.Whiteout.LinearOpening

/-! # Parsing a joint proof and preparing the registered query -/

namespace Whiteout.Packet
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Adapter

attribute [local instance] Circuit.fact_nonSquare_v1

def inputs (r : Registration) : Fin 3 → CompressedPrefix.State :=
  fun i j => r.runs i ⟨7 + j.val, by omega⟩

structure Body where
  outer : Envelope.Outer
  wire : Slots E
  payload : Opening.Payload

def read (r : Registration) (bs : Bytes) : Option Body := do
  let f ← Envelope.readOuter bs
  guard (f.input = inputs r)
  let (s,p) ← Opening.parse f
  return ⟨f,s,p⟩

theorem read_iff (r : Registration) (bs : Bytes) (b : Body) :
    read r bs = some b ↔ Envelope.readOuter bs = some b.outer ∧
      b.outer.input = inputs r ∧ Opening.parse b.outer = some (b.wire,b.payload) := by
  cases b with
  | mk f s p =>
    constructor
    · intro h
      obtain ⟨g, hg, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, heq, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨_,_⟩, hp, h⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj h
      simp only [guard, Option.ite_none_right_eq_some, pure, failure] at heq
      exact ⟨hg, heq.1, hp⟩
    · rintro ⟨hg, heq, hp⟩
      change Envelope.readOuter bs = some f at hg
      change f.input = inputs r at heq
      change Opening.parse f = some (s,p) at hp
      simp [read, hg, heq, hp]

theorem pinned {r : Registration} {bs : Bytes} {b : Body} (ok : read r bs = some b) :
    bs = DirectFile.header ++ Envelope.framing.encode b.outer ∧ b.outer.input = inputs r ∧
    b.outer.opening.2.val = Opening.codec.encode b.payload ∧ Opening.Valid b.payload ∧
    b.payload.evaluation = b.wire 358 ∧ b.outer.witnessValue = b.wire 358 ∧
    Envelope.auxAt b.payload.aux = decodeAux b.wire := by
  obtain ⟨hf, hi, hp⟩ := (read_iff ..).mp ok
  obtain ⟨project, ev, aux, inner, _⟩ := Opening.parse_pins hp
  obtain ⟨_, encoded, valid⟩ := (Opening.decode_iff ..).mp inner
  obtain ⟨_, _, _, _, heq, _⟩ := (Envelope.project_iff ..).mp project
  exact ⟨((Envelope.outer_iff ..).mp hf).1, hi, encoded, valid, ev,
    (congrArg Values.evaluation heq).symm, aux⟩

def Body.commitment (b : Body) := b.outer.witnessCommitment.val.2.val.toByteArray

def Body.trace (b : Body) (r : Registration) :=
  Transcript.fromSlots 2 r.key (List.ofFn fun i => List.ofFn (r.runs i))
    b.commitment b.payload.padCommitment b.wire

def Body.instanceFor (b : Body) (r : Registration) (p : Public) : Instance :=
  ⟨r, p, b.commitment, b.payload.padCommitment, b.wire⟩

structure Claim where
  body : Body
  trace : Trace
  rows : Residual.Relation E

abbrev Coefficients := Registration → Trace → Public

def prepare (r : Registration) (get : Coefficients) (bs : Bytes) : Option Claim := do
  let b ← read r bs
  let t ← b.trace r
  let (_, rows) ← (b.instanceFor r (get r t)).prepare
  return ⟨b,t,rows⟩

theorem prepare_iff (r : Registration) (get : Coefficients) (bs : Bytes) (c : Claim) :
    prepare r get bs = some c ↔ read r bs = some c.body ∧
      (c.body.instanceFor r (get r c.trace)).prepare = some (c.trace,c.rows) := by
  cases c with
  | mk b t rows =>
    constructor
    · intro h
      obtain ⟨b', hb, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨t', ht, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨u,rows'⟩, hu, h⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj h
      have tr : b.trace r = some u := ((Adapter.prepare_iff ..).mp hu).1
      cases Option.some.inj (ht.symm.trans tr)
      exact ⟨hb,hu⟩
    · rintro ⟨hb, hu⟩
      change read r bs = some b at hb
      change (b.instanceFor r (get r t)).prepare = some (t,rows) at hu
      have ht : b.trace r = some t := ((Adapter.prepare_iff ..).mp hu).1
      simp only [prepare, hb, ht, hu, Option.bind_eq_bind, Option.bind_some, pure]

def Claim.query (c : Claim) : LinearOpening.Query E :=
  ⟨c.rows, c.trace.rho, c.body.wire 358⟩

def verify (r : Registration) (get : Coefficients)
    (backend : Registration → Claim → Bool) (bs : Bytes) :=
  (prepare r get bs).any (backend r)

theorem verify_iff (r : Registration) (get : Coefficients)
    (backend : Registration → Claim → Bool) (bs : Bytes) :
    verify r get backend bs = true ↔ ∃ c, prepare r get bs = some c ∧ backend r c = true := by
  unfold verify
  cases prepare r get bs <;> simp

end Whiteout.Packet
