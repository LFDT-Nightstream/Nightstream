import K30ChangeSubmittedProbability

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1100000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Fresh24.Factored.Small.Ideal
open Wire
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup)

structure Pool (Tape Coin : Type) where
  Code : Fin 4 → Type
  idle : ∀ c, Code c
  run : ∀ c, Code c → ∀ a, Supply → Randomness b Tape a → Log b.programs (Body b) a →
    Coin → K30.Walk.Solver (Fold.LaneTypes b.programs c a)

variable {b} {Tape Coin : Type}

def Pool.typed (P : Pool b Tape Coin) :
    Fold.Extractors b.programs (Body b) (Bank b Tape) Coin where
  Code := P.Code
  idle := P.idle
  run c u a s r := P.run c u a s (r a)

variable (b) (p : Adversary b Tape) (P : Pool b Tape Coin) (x : Fold.Plan P.typed)
  (test : Test) (d : Fold.Draw Coin)

local notation "delivered" =>
  Fold.Delivered b.programs b.registration (reader b) (family b p) P.typed x d
local notation "R" => b.programs

def recovered : Trial b Tape :=
  fun a s r t => matchedTrial b p test a s r t ∧ delivered a s r t

def missing : Trial b Tape :=
  fun a s r t => matchedTrial b p test a s r t ∧ ¬ delivered a s r t

def falseOutput : Test := fun a _ v => ¬ ∃ ws, b.registration.Receipt a v.packet.last ws

noncomputable def histories (a : Seed) (s : Supply) (r : Bank b Tape)
    (t : Coins ((R).deploy a) (Body b)) : Histories (R) :=
  Fold.histories (R) (reader b) (family b p) P.typed x d a s r t

variable {a : Seed} {s : Supply} {r : Bank b Tape} {t : Coins (b.programs.deploy a) (Body b)}

theorem receipt (ok : recovered b p P x test d a s r t) :
    let q := p a s (r a).1
    let fs := simulate b a s q (r a).2.1 t.1 (r a).2.2
    let raw := q.eval fs (r a).2.1
    let ws := histories b p P x d a s r t
    ∃ v : Compact.Reading Parsed,
      v.packet.original = raw ∧ raw.evidence.Checked b v.packet.last ∧
      raw.proof.data.toList = v.packet.x.bytes ∧
      v.answers = (Compact.inspect (config b a s) v.packet).run fs ∧
      Verifies b a s v ∧ test a s v ∧
      Fold.calls (R) (reader b) (family b p) P.typed x d a s r t = 8 ∧
      b.registration.Receipt a v.packet.last ws ∧
      (∀ c, (ws c).length = 3) ∧ ∀ j, let runs := fun i => b.registration.read ws i j
        ∃ widths : Register.Widths runs,
          Register.Matches (![Register.a, Register.b, Register.c] j) runs widths := by
  obtain ⟨v, parseOk, replay, valid, filtered, eq⟩ := verified b p test a s ok.1
  obtain ⟨evidence, file, _⟩ := parsed parseOk
  have spec := ok.2.2.2
  rw [eq] at spec
  exact ⟨v, original_eq parseOk, evidence, file, replay, valid, filtered, ok.2.2.1, spec,
    fun c => (spec.traces c).size, Live.transactions spec⟩

theorem transactions (ok : recovered b p P x test d a s r t) (j : Fin 3) :
    let ws := histories b p P x d a s r t
    let spend := ![Register.a, Register.b, Register.c] j
    let calls := fun i => b.registration.read ws i j
    ∃ widths : Register.Widths calls, Register.Matches spend calls widths :=
  Live.transactions ok.2.2.2 j

def Recovers : Prop :=
  ∀ test d a s r t, recovered b p P x test d a s r t →
    let q := p a s (r a).1
    let fs := simulate b a s q (r a).2.1 t.1 (r a).2.2
    let raw := q.eval fs (r a).2.1
    let ws := histories b p P x d a s r t
    ∃ v : Compact.Reading Parsed,
      v.packet.original = raw ∧ raw.evidence.Checked b v.packet.last ∧
      raw.proof.data.toList = v.packet.x.bytes ∧
      v.answers = (Compact.inspect (config b a s) v.packet).run fs ∧
      Verifies b a s v ∧ test a s v ∧
      Fold.calls (R) (reader b) (family b p) P.typed x d a s r t = 8 ∧
      b.registration.Receipt a v.packet.last ws ∧
      (∀ c, (ws c).length = 3) ∧ ∀ j, let runs := fun i => b.registration.read ws i j
        ∃ widths : Register.Widths runs,
          Register.Matches (![Register.a, Register.b, Register.c] j) runs widths

theorem recovers : Recovers b p P x :=
  fun test d _ _ _ _ => receipt b p P x test d

theorem no_false_recovery (ok : recovered b p P x (falseOutput b) d a s r t) : False := by
  obtain ⟨_, _, _, _, _, _, bad, _, h, _, _⟩ := receipt b p P x (falseOutput b) d ok
  exact bad ⟨_, h⟩

theorem failure (miss : missing b p P x test d a s r t) :
    Fold.failure (R) b.registration (reader b) (family b p) P.typed x d a s r t :=
  ⟨typed b p test a s r t miss.1, miss.2⟩

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Pool.typed
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.receipt
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.transactions
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.recovers
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.no_false_recovery
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.failure
