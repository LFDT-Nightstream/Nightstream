import W22PrefixRegistration
import W22Checkpoint
import K30JointWalk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 750000

namespace ProtogaLattice.Akita.W22.Application

open NightstreamFPrime.Spec.Compression.Akita (Table)
open Exec Exec.IVC Exec.IVC.Lane.JointHistory Exec.IVC.AdaptiveFoldGame
open Exec.IVC.HeterogeneousFresh Exec.IVC.DirectFresh
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1

variable (r : Early.Registered) (W : Table)

def FixedROM : Prop :=
  ∀ c (i : Fin (r.batch.jobs c).geometry.romSize),
    (r.batch.jobs c).values (Fin.castAdd (r.batch.jobs c).geometry.ramSize i) =
      ((r.batch.jobs c).memory.memory i.val).value

noncomputable def run (c : Fin r.k) : RunSpec r.e :=
  let j := r.batch.jobs c
  ⟨j.geometry, j.program, j.initial, j.memory, j.initialBound, r.fits.bounds c, r.fits.packing c,
    r.batch.spans c, r.batch.h8, j.presentation, r.fits.layout c⟩

noncomputable def output (c : Fin r.k) : (run r c).Output :=
  let j := r.batch.jobs c
  ⟨j.final, fun i => ⟨j.values (Fin.natAdd j.geometry.romSize i), j.finalBound _⟩⟩

theorem statement (fixed : FixedROM r) (c : Fin r.k) :
    (run r c).statement 1 (output r c) = (r.batch.jobs c).statement := by
  rw [← r.one c]
  exact (K30.Joint.RegisteredProgram.ofBatch r.batch r.fits c (fixed c)).statement

noncomputable def evidence (c : Fin r.k) :=
  r.profile.evidence r.read r.header W c

noncomputable def history (c : Fin r.k) : List (run r c).Witness :=
  match evidence r W c with
  | .inl w => [w]
  | .inr _ => []

noncomputable def trace (c : Fin r.k) := (run r c).trace (history r W c)

def Recovered : Prop :=
  ∀ c, (history r W c).length = 1 ∧ (r.batch.jobs c).statement.Executes (trace r W c)

noncomputable def report (c : Fin r.k) : Option (K30.Joint.Walk.Collision (run r c)) :=
  match evidence r W c with
  | .inl w => ((run r c).report (output r c) [w]).map K30.Joint.Walk.Collision.boundary
  | .inr (x, y) => some (.lane (spongePair (r.circuits.lane c) x y))

theorem valid (clear : Early.ClearedRows (Early.describe r) W) (c : Fin r.k) :
    evidenceValid (r.circuits.lane c).scheme (r.batch.jobs c).statement.start
      (r.batch.jobs c).statement.finish (evidence r W c) := by
  rw [← (r.aligned c).1, ← (r.aligned c).2]
  exact r.circuits.evidence_of_cleared r.profile r.read r.header r.batches r.split.group r.weights
    (DirectFresh.Joint.frame r.batch r.fits).circuitSound r.rows W clear c

theorem counters (clear : Early.ClearedRows (Early.describe r) W) (c : Fin r.k) :
    match evidence r W c with
    | .inl _ => True
    | .inr (x, y) => x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus := by
  let witness := r.profile.directW W c (r.header c).state
  let X := r.circuits.lane c
  let u : X.types.Fresh := (X.key *ᵥ witness, (r.header c).state)
  have rows := r.rows.assignment _ _ _ _ _ _ W clear c
  have fresh : ((run r c).app.relation r.batch.seed).fresh u witness :=
    r.profile.freshOfAssignment W c _ rows.1 rows.2
  have cap := freshCounter (run r c).app r.batch.seed fresh
  unfold evidence DirectProfile.evidence oneStepEvidence
  dsimp only
  split_ifs
  · exact trivial
  · exact ⟨cap, (by decide : 1 < Params.v1Modulus)⟩

theorem classify_lane (fixed : FixedROM r) (clear : Early.ClearedRows (Early.describe r) W) (c : Fin r.k) :
    (history r W c).length = 1 ∧ (r.batch.jobs c).statement.Executes (trace r W c) ∨
      ∃ hit, report r W c = some hit ∧ hit.Wins := by
  have checked := valid r W clear c
  have safe := counters r W clear c
  unfold report trace history
  cases eq : evidence r W c with
  | inl w =>
    rw [eq, ← statement r fixed c] at checked
    rcases (run r c).sound r.batch.seed 1 (output r c) [w] rfl
        ⟨checked.1, trivial⟩ checked.2 with ran | ⟨hit, found, wins⟩
    · exact .inl ⟨rfl, (statement r fixed c) ▸ ran⟩
    · exact .inr ⟨.boundary hit, congrArg (Option.map K30.Joint.Walk.Collision.boundary) found, wins⟩
  | inr pair =>
    obtain ⟨x, y⟩ := pair
    rw [eq] at checked safe
    exact .inr ⟨.lane (spongePair (r.circuits.lane c) x y), rfl,
      spongePair_width r.batch.seed (run r c).app x y,
      spongePair_wins (r.circuits.lane c) rfl rfl rfl rfl x y safe.1 safe.2 checked.1 checked.2⟩

end ProtogaLattice.Akita.W22.Application

#audit_axioms ProtogaLattice.Akita.W22.Application.FixedROM
#audit_axioms ProtogaLattice.Akita.W22.Application.run
#audit_axioms ProtogaLattice.Akita.W22.Application.output
#audit_axioms ProtogaLattice.Akita.W22.Application.statement
#audit_axioms ProtogaLattice.Akita.W22.Application.evidence
#audit_axioms ProtogaLattice.Akita.W22.Application.history
#audit_axioms ProtogaLattice.Akita.W22.Application.trace
#audit_axioms ProtogaLattice.Akita.W22.Application.Recovered
#audit_axioms ProtogaLattice.Akita.W22.Application.report
#audit_axioms ProtogaLattice.Akita.W22.Application.valid
#audit_axioms ProtogaLattice.Akita.W22.Application.counters
#audit_axioms ProtogaLattice.Akita.W22.Application.classify_lane
