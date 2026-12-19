import K30Opening
import K30Report
import W24Witness

set_option autoImplicit false
set_option maxRecDepth 4096

namespace ProtogaLattice.Akita.K30.Opening

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Fresh24.W24 (Located)
open Fresh24.W24.Opening (afterPrefix opens_original)
open Fresh24.Starstream (finalWire)

noncomputable section
attribute [local instance low] Classical.propDecidable

variable {N total : ℕ} {Wire Coord Slot E : Type} [Field E] [Algebra Zq E]
  [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]

abbrev Prover (Wire Coord Slot : Type) (total : ℕ) :=
  OracleComp (Address Wire total) (Option Coord → Slot) (ℕ → Wire)

abbrev Coins (Wire Coord Slot : Type) (total budget : ℕ) :=
  (Address Wire total → Option Coord → Slot) × Tape (Address Wire total) (Option Coord) Slot budget total

structure Engine (a : Schedule) (s : Fin N → Zq) (start : ℕ)
    (commit : Wire → (g : Fin 3) → (a.root.shape g).Payload)
    (value : Wire → Fin 3 → E) (place : Wire → Fin 3 → List E)
    (accept : Prefix Wire (Option Coord → Slot) total → Prop) (loss : ℝ) (loops tree : ℕ) where
  Cert : Type
  Cand : Type
  KeyT : Type
  body : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total)
    (Option Coord) Slot (ℕ → Wire) Cert (a.Break s) Cand KeyT (Option a.root.Weak)
  error : ℝ
  suffix : Tier.Suffix accept start (OpensAt (B := a.root) start commit value place
    (fun g => Key.ofSetup s (a.root.shape g)) (fun _ => 31)) body error loops tree
  binding : body.breaks = a.Held s
  inside : start ≤ total
  bound : error ≤ loss

namespace Engine

variable {a : Schedule} {s : Fin N → Zq} {start budget loops tree : ℕ} {loss : ℝ}
  {commit : Wire → (g : Fin 3) → (a.root.shape g).Payload}
  {value : Wire → Fin 3 → E} {place : Wire → Fin 3 → List E}
  {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  (x : Engine a s start commit value place accept loss loops tree)
  (p : Prover Wire Coord Slot total)

def tape (b : ℕ) : Tape (Address Wire total) (Option Coord) Slot b total ≃
    Tape (Address Wire total) (Option Coord) Slot b x.body.protocol.stages :=
  Equiv.cast (congrArg (Tape (Address Wire total) (Option Coord) Slot b)
    (congrArg Protocol.stages x.suffix.protocol).symm)

def output (coins : Coins Wire Coord Slot total budget) : Option (x.Cert ⊕ a.Break s) :=
  NightstreamFPrime.Spec.Checkpoint.extract (afterPrefix x.body start) p budget coins.1
    (x.tape budget coins.2)

def runs (coins : Coins Wire Coord Slot total budget) : ℕ :=
  extractRuns (afterPrefix x.body start) p budget coins.1 (x.tape budget coins.2)

def recover (coins : Coins Wire Coord Slot total budget) : Option a.root.Weak :=
  (x.output p coins).bind fun z => z.getLeft?.bind x.body.witness

def solve (coins : Coins Wire Coord Slot total budget) : Option (Located s a.views) :=
  (x.output p coins).bind fun z => z.getRight?.bind (a.report s)

def Recovered (coins : Coins Wire Coord Slot total budget) : Prop :=
  ∃ w, x.recover p coins = some w ∧ Valid a.root (fun g => Key.ofSetup s (a.root.shape g))
    commit value place (p.run coins.1 start) w

def Failed (coins : Coins Wire Coord Slot total budget) : Prop :=
  accept ((transcript total accept).final p coins.1) ∧ ¬ x.Recovered p coins

theorem result (coins : Coins Wire Coord Slot total budget) (out : x.Cert ⊕ a.Break s)
    (got : x.output p coins = some out) :
    accept ((transcript total accept).final p coins.1) ∧
      Sum.elim (fun _ => x.Recovered p coins) (fun _ => (x.solve p coins).isSome = true) out := by
  obtain ⟨passed, certified⟩ := opens_original x.suffix x.inside p budget coins.1
    (x.tape budget coins.2) out got
  rw [x.suffix.protocol] at passed certified
  refine ⟨passed, ?_⟩
  rcases out with y | z
  · let protocol := transcript total accept
    have cut := protocol.cut_input p coins.1 (level := start) (deep := total) x.inside le_rfl
    have same : protocol.input p coins.1 start = (protocol.final p coins.1).take start :=
      (transcript_cut cut).2
    have wire : (protocol.input p coins.1 start).wire start = p.run coins.1 start := by
      rw [same, Prefix.wire_take le_rfl]
      exact finalWire accept (p.run coins.1) coins.1 start x.inside
    simp only [Sum.elim_inl] at certified
    obtain ⟨w, named, -⟩ := certified.1
    rw [named] at certified
    refine ⟨w, ?_, ?_⟩
    · simp only [recover, got, Option.bind_some, Sum.getLeft?, named]
    · rw [← wire]
      exact Valid.of_opens certified
  · have held := (congrFun x.binding z).mp certified
    simpa only [Sum.elim_inr, solve, got, Option.bind_some, Sum.getRight?] using
      (a.report_iff s z).mpr held

end Engine
end
end ProtogaLattice.Akita.K30.Opening

#audit_axioms ProtogaLattice.Akita.K30.Opening.Engine.result
