import K30Issued
import K30Program
import K30History
import K30Families

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 270000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Transaction
open NightstreamFPrime.Spec.Compression.Akita
open Fin.CommRing
open Families (project)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
noncomputable section

namespace Program

abbrev Signals (a : Program) := ∀ c, (a.run c).Checked (a.prior c + 1)
noncomputable def atClaims (a : Program) (signals : a.Signals) : Program := { a with checked := signals }

theorem still_standard (a : Program) (signals : a.Signals) (ok : a.Standard) :
    (a.atClaims signals).Standard := ok

abbrev Channels (a : Program) (c : Fin 3) := (a.lane c).Index

end Program

structure Mixed (a : Program) (Wire : Type) where
  route : ∀ c, Route (a.admitted c) Wire
  read : Wire → Option a.Signals

namespace Mixed

variable {a : Program} {Wire : Type} (f : Mixed a Wire) (s : Supply)

abbrev Prover (a : Program) (Wire : Type) := Families.Joint a.Channels Wire Coord Slot maxStages
abbrev Coins (a : Program) (Wire : Type) := Families.Sample a.Channels Wire Coord Slot maxStages retries
abbrev Output (a : Program) (Wire : Type) := ∀ c : Fin 3, a.Channels c → ℕ → Wire

variable (p : Prover a Wire) (t : Coins a Wire)

noncomputable def original : Output a Wire := p.run (Families.table t)

noncomputable def input (out : Output a Wire) : Wire := out 0 none 0

noncomputable def program (out : Output a Wire) := a.atClaims ((f.read (input out)).getD a.checked)

noncomputable def transaction (out : Output a Wire) := (f.route 0).transaction (input out)

noncomputable def headers (out : Output a Wire) : a.Headers := fun c => join ((f.route c).headers (out c))

noncomputable def submitted (out : Output a Wire) : (f.program out).Headers :=
  fun c => ⟨(f.headers out c).terminal, (f.headers out c).slots⟩

noncomputable def Pre (out : Output a Wire) : Prop :=
  (f.read (input out)).isSome ∧
  (∀ c, ((f.program out).lane c).Public (f.submitted out c)) ∧
  check (f.transaction out) (f.program out).endpoints = true

noncomputable def Verify : Prop :=
  let out := original p t
  f.Pre out ∧ ∀ c i, ((f.route c).packet i).Accepted s (out c i) (t c i).1

noncomputable def witnesses : a.Witnesses :=
  fun c => ((f.route c).app s).recover (project p c t) (t c)

noncomputable def Openings : Prop :=
  ∀ c i, ((f.route c).formats i).Issued ((a.admitted c).plan i) s
    (Bundle.project (project p c t) i (t c)) (t c i) (original p t c i 0)

noncomputable def Recovered : Prop :=
  let out := original p t
  f.Openings s p t ∧ (f.program out).Recovered (f.submitted out) (f.witnesses s p t) (f.transaction out)

noncomputable def FalseAcceptance : Prop :=
  let out := original p t
  f.Verify s p t ∧ ¬ (f.program out).TrueClaim (f.transaction out)

noncomputable def Missed : Prop := f.Verify s p t ∧ ¬ f.Recovered s p t

theorem false_misses (bad : f.FalseAcceptance s p t) : f.Missed s p t :=
  ⟨bad.1, fun ok => bad.2 ((f.program _).true_of_recovered ok.2)⟩

noncomputable def Skipped : Prop := ∃ c, (f.route c).Skipped s (project p c t) (t c)

noncomputable def MSIS : Prop := ∃ c, (f.route c).MSIS s (project p c t) (t c)

theorem openings (ok : f.Verify s p t) (clean : ¬ f.Skipped s p t) (safe : ¬ f.MSIS s p t) :
    f.Openings s p t := by
  intro c i
  let v := project p c t
  let localProver := Bundle.project v i (t c)
  have original_run : localProver.run (t c i).1 = original p t c i := by
    unfold localProver v
    rw [Bundle.run_project, Families.run_project]
    rfl
  rw [← original_run]
  apply ((f.route c).formats i).issued
  · rw [original_run]
    exact ok.2 c i
  · exact fun missed => clean ⟨c, i, missed⟩
  · exact fun hit => safe ⟨c, (f.route c).found s v (t c) i hit⟩

theorem fresh (ok : f.Verify s p t) (clean : ¬ f.Skipped s p t) (safe : ¬ f.MSIS s p t)
    (c : Fin 3) : (a.lane c).Fresh (f.headers (original p t) c) (f.witnesses s p t c) := by
  apply (a.lane c).fresh_of_all
  intro i
  rw [headers, ← order]
  by_contra bad
  have miss : ((f.route c).app s).failed (project p c t) (t c) := by
    refine ⟨i, ?_⟩
    rw [Bundle.Application.Miss, Bundle.run_project, Families.run_project]
    exact ⟨ok.2 c i, bad⟩
  rcases (f.route c).recover_or_report s _ _ miss with skip | kernel
  · exact clean ⟨c, skip⟩
  · exact safe ⟨c, kernel⟩

noncomputable def collision (c : Fin 3) : Option Collision :=
  ((f.program (original p t)).lane c).solve (f.submitted (original p t) c) (f.witnesses s p t c)

noncomputable def requests (c : Fin 3) :=
  ((f.program (original p t)).lane c).requests (f.witnesses s p t c)

noncomputable def Hash : Prop := ∃ c pair, f.collision s p t c = some pair ∧ pair.Wins

noncomputable def Memory : Prop := ∃ c x, x ∈ f.requests s p t c ∧
  Round.Target.RelationAt 145 x (Round.Target.challenge x)

theorem classify (standard : a.Standard) (bad : f.Missed s p t) :
    f.Skipped s p t ∨ f.MSIS s p t ∨ f.Hash s p t ∨ f.Memory s p t := by
  by_cases skip : f.Skipped s p t
  · exact .inl skip
  by_cases kernel : f.MSIS s p t
  · exact .inr (.inl kernel)
  right
  right
  by_contra! none
  let actual := f.program (original p t)
  have profile : actual.Standard := standard
  apply bad.2
  refine ⟨f.openings s p t bad.1 skip kernel, actual.create ?_ bad.1.1.2.2⟩
  intro c
  have pub := bad.1.1.2.1 c
  have opened := f.fresh s p t bad.1 skip kernel c
  refine ⟨pub, opened, ?_⟩
  rcases (actual.lane c).execution_or_hit _ _ pub opened with executed | hit
  · exact executed
  rcases (actual.lane c).reduce _ _ (actual.gates profile c) hit with pair | round
  · exact (none.1 ⟨c, pair⟩).elim
  · exact (none.2 ⟨c, round⟩).elim

end Mixed
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Program.still_standard
#audit_axioms ProtogaLattice.Akita.K30.Mixed.false_misses
#audit_axioms ProtogaLattice.Akita.K30.Mixed.openings
#audit_axioms ProtogaLattice.Akita.K30.Mixed.fresh
#audit_axioms ProtogaLattice.Akita.K30.Mixed.classify
