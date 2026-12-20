import W24CreateRoute

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 360000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open NightstreamFPrime.Spec.Compression.Akita.Digest (Run)
open Factored.Small.Ideal
open Short (Point DigestValue Oracle encoding)
open Starstream.Work.Bytes (play probability)
open W24 (SetupVector)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

theorem total_return {K R M D A B : Type} (f : A → B)
    {p : Run K R M D A} {n : ℕ} (h : p.Total n) :
    (p.follow (fun x => .done (f x))).Total n := by
  induction h with
  | done => exact .done _ _
  | challenge _ _ _ _ ih => exact .challenge _ _ _ ih
  | digest _ _ _ _ ih => exact .digest _ _ _ ih

theorem follow_return {K R M D A B C : Type} (p : Run K R M D A) (f : A → B)
    (g : B → Run K R M D C) :
    (p.follow (fun x => .done (f x))).follow g = p.follow (fun x => g (f x)) := by
  induction p with
  | done => rfl
  | challenge k _ ih => exact congrArg (Run.challenge k) (funext ih)
  | digest m _ ih => exact congrArg (Run.digest m) (funext ih)

/-- The adversary returns one untrusted Starstream submission. It need not name a
registry slot, provide a well-formed proof or announce its final claims in advance. -/
abbrev Producer (l : Ledger) (Seed : Type) :=
  Starstream.Work.Producer Seed (Point (Entry l)) Padded.Block ByteArray DigestValue ByteArray submittedQueries

variable {l : Ledger} {Seed : Type} (r : Registration l) (a : Producer l Seed) (s : SetupVector)

def adapt : Short.ByteProducer (Entry l) Seed where
  run setup seed := (a.run setup seed).follow (fun bs => .done (packet r bs))
  ledger := a.ledger
  worst := a.worst
  bound setup seed := total_return (packet r) (a.bound setup seed)

theorem original (seed : Seed) (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    ((adapt r a).run s seed).eval fs hash = packet r ((a.run s seed).eval fs hash) ∧
    ((adapt r a).run s seed).trace fs hash = (a.run s seed).trace fs hash ∧
    (adapt r a).ledger s seed = a.ledger s seed := by
  simp only [adapt, Run.eval_follow, Run.trace_follow, Run.eval, Run.trace, List.append_nil, and_self]

theorem play_eq (seed : Seed) :
    play encoding (adapt r a) (Short.verify r.protocol) s seed =
      play encoding a (verify r) s seed := by
  simp only [play, adapt, follow_return, verify_packet]

theorem event_iff (seed : Seed) (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    Small.BadCreate (fun _ => l.tx) r.protocol ((play encoding a (verify r) s seed).eval fs hash) ↔
      Forgery r ((a.run s seed).eval fs hash) fs hash := by
  rw [← play_eq]
  refine (Small.event_iff (fun _ => l.tx) r.protocol (adapt r a) s seed fs hash).trans ?_
  rw [(original r a s seed fs hash).1, packet_iff]

theorem queries (seed : Seed) (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    ((play encoding a (verify r) s seed).trace fs hash).length =
      ((a.run s seed).trace fs hash).length + if (checked l ((a.run s seed).eval fs hash)).isSome
        then 570 else 0 := by
  rw [← play_eq, Short.byte_count_exact, (original r a s seed fs hash).1,
    (original r a s seed fs hash).2.1]
  generalize (a.run s seed).eval fs hash = raw
  unfold packet
  cases hx : checked l raw with
  | none => rfl
  | some x =>
    have inputs := ((checked_iff l raw x).mp hx).2.1
    obtain ⟨body, parsed⟩ := (proofInputs_iff (r.statement x.entry)).mp inputs
    change Factored.Small.compact (r.protocol.registry x.entry) x.bytes = some body at parsed
    have hit : (Short.parse r.protocol x).isSome = true := by
      rw [Short.parse, Option.isSome_map]
      exact Option.isSome_iff_exists.mpr ⟨_, parsed⟩
    dsimp only [Option.getD]
    rw [ite_eq_left hit]
    rfl

variable [Fintype Seed]

def falseAcceptance : ℝ :=
  probability encoding a (verify r) (Small.BadCreate (fun _ => l.tx) r.protocol) s

theorem probability_eq :
    falseAcceptance r a s =
      Small.falseAcceptance (fun _ => l.tx) r.protocol (adapt r a) s := by
  unfold falseAcceptance Small.falseAcceptance probability
  simp only [play_eq]

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.original
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.play_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.probability_eq
