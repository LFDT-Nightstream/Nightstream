import K30Bundle
import RecursiveFoldBatch

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Bundle

open Exec.IVC.Lane (FreshOK claimCount)
open Exec.IVC.Lane.RecursiveFold (Registration)
open Fresh24.Transaction (Create)
open Fresh24.Round.Target (RelationAt challenge)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open scoped BigOperators

attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

variable {e k : ℕ}

structure Application (r : Registration e k) (Wire Coord Slot : Type) (total b : ℕ) where
  accept : r.Index → (ℕ → Wire) → (Address Wire total → Option Coord → Slot) → Prop
  names : ∀ i : r.Index, (ℕ → Wire) → r.Headers i
  witnesses : ∀ i : r.Index, Prover Wire Coord Slot total → Coins Wire Coord Slot total b → r.Openings i
  msis : r.Index → Prover Wire Coord Slot total → Coins Wire Coord Slot total b → Prop
  submission : (r.Index → ℕ → Wire) → r.Submission
  tx : (r.Index → ℕ → Wire) → Create

namespace Application

variable {r : Registration e k} {Wire Coord Slot : Type} {total b q : ℕ}
  (a : Application r Wire Coord Slot total b)

def Miss (i : r.Index) (v : Prover Wire Coord Slot total) (coin : Coins Wire Coord Slot total b) : Prop :=
  a.accept i (v.run coin.1) coin.1 ∧
    ¬ ∀ j, FreshOK (ℓ₀ := 6) (r.batch i j) (a.names i (v.run coin.1) j).fresh (a.witnesses i v coin j)

variable (p : Joint r.Index Wire Coord Slot total) (t : Sample r.Index Wire Coord Slot total b)

def output := p.run (table t)

def accepted : Prop :=
  let out := output p t
  let s := a.submission out
  r.Public s ∧ claimCount (fun c => (s.terminal c).steps) ≤ 32 ∧
    ∀ i, a.accept i (out i) (t i).1 ∧ a.names i (out i) = r.submitted s i

def recover : r.Witnesses :=
  r.assembleAll fun i => a.witnesses i (project p i t) (t i)

def failed : Prop := ∃ i, a.Miss i (project p i t) (t i)

def Collision : Prop := ∃ pair,
  r.solve (a.submission (output p t)) (a.recover p t) = some pair ∧ pair.Wins

def Round (bits : ℕ) : Prop := ∃ x ∈ r.requests (a.recover p t), RelationAt bits x (challenge x)

theorem opened (ok : a.accepted p t) (clean : ¬ a.failed p t) :
    r.Fresh (a.submission (output p t)) (a.recover p t) := by
  apply r.fresh_of_all
  intro i
  obtain ⟨acc, names⟩ := ok.2.2 i
  rw [← names]
  by_contra bad
  apply clean
  refine ⟨i, ?_⟩
  rw [Miss, run_project]
  exact ⟨acc, bad⟩

theorem execution {bits : ℕ} (gate : r.Gates bits) (ok : a.accepted p t) :
    r.Executed (a.recover p t) ∨ a.failed p t ∨ a.Collision p t ∨ a.Round p t bits := by
  by_cases bad : a.failed p t
  · exact .inr (.inl bad)
  rcases r.execution_or_hit _ _ ok.1 (a.opened p t ok bad) with done | hit
  · exact .inl done
  · exact .inr (.inr (r.reduce _ _ gate hit))

section Create

variable {r : Registration e 3} (a : Application r Wire Coord Slot total b)
  (p : Joint r.Index Wire Coord Slot total) (t : Sample r.Index Wire Coord Slot total b)

def Accepted : Prop :=
  a.accepted p t ∧ Fresh24.Transaction.check (a.tx (output p t)) r.endpoints = true

def Recovered : Prop :=
  r.Recovered (a.submission (output p t)) (a.recover p t) (a.tx (output p t))

theorem create {bits : ℕ} (gate : r.Gates bits) (ok : a.Accepted p t) :
    a.Recovered p t ∨ a.failed p t ∨ a.Collision p t ∨ a.Round p t bits := by
  by_cases bad : a.failed p t
  · exact .inr (.inl bad)
  exact (Registration.create _ _ _ gate ⟨ok.1.1, ok.2⟩ (a.opened p t ok.1 bad)).imp_right Or.inr

end Create
end Application
end ProtogaLattice.Akita.K30.Bundle

#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.opened
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.execution
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.create
