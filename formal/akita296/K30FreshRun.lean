import K30FreshRoute
import K30FreshScope

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical
open scoped BigOperators

abbrev Path (T : Types) := Route.Terminal T × Walk.Solver T

section
attribute [local irreducible] Application.lane

structure Run (Root Proof : Type) (B : Accumulator Root Proof) where
  test : Test Root Proof
  app : Application
  seed : List UInt8
  digest : Digest B test app seed
  read : Decoder B test app seed
  producer : Program Root Proof (Option (Path (augmented B test app seed)))

end

namespace Run

variable {Root Proof : Type} {B : Accumulator Root Proof} (r : Run Root Proof B)

abbrev T := augmented B r.test r.app r.seed

def S (h : Oracle Root Proof) := scheme B r.test r.app r.seed r.digest h

def R (h : Oracle Root Proof) := relation B r.test r.app r.seed r.digest r.read h

theorem circuit (h : Oracle Root Proof) : (r.S h).CircuitSound (r.R h) :=
  Deferred.circuitSound (gate B r.test r.app r.seed h) (r.app.scheme r.seed) r.digest
    (r.app.relation r.seed) (B.accepts h) r.read

theorem advance (h h' : Oracle Root Proof) (p : Pending r.T) (o : Walk.Answer r.T) :
    p.advance (r.S h) (r.R h) o = p.advance (r.S h') (r.R h') o := by
  cases p <;> cases o <;> rfl

theorem start (h h' : Oracle Root Proof) (t : Route.Terminal r.T) :
    Route.start (r.S h) (r.R h) t = Route.start (r.S h') (r.R h') t := rfl

variable (n k : ℕ)

def choose (out : Option (Path r.T)) : Option (FoldClaim r.T) :=
  out.bind fun z =>
    Route.predicted (r.S 0) (r.R 0) z.2 k n (Route.start (r.S 0) (r.R 0) z.1)

def experiment : Experiment Root Proof B :=
  ⟨r.test, r.app, r.seed, r.digest, r.read, finish r.producer (fun _ => r.choose n k)⟩

theorem queries (h : Oracle Root Proof) :
    (r.experiment n k).producer.queries h = r.producer.queries h :=
  finish_queries _ _ h

theorem query_bound {q : ℕ} (bounded : r.producer.QueryBound q) :
    (r.experiment n k).producer.QueryBound q :=
  finish_bound _ _ bounded

def reached (h : Oracle Root Proof) (f : FoldClaim r.T) : Prop :=
  ∃ z, r.producer.run h = some z ∧ z.1.steps ≤ n + 1 ∧ Route.valid (r.S h) (r.R h) z.1 ∧
    Route.checked (r.S h) (r.R h) z.2 k n (Route.start (r.S h) (r.R h) z.1) = some f

theorem reached_accepted (h : Oracle Root Proof) (f : FoldClaim r.T) (hit : r.reached n k h f) :
    f.folds = k ∧ (r.experiment n k).reached h f := by
  obtain ⟨z, output, cap, valid, found⟩ := hit
  have good := Route.initial _ _ _ (r.circuit h) valid cap
  obtain ⟨prediction, index, ok⟩ := Route.selected (r.S h) (r.R h) z.1 z.2 k (r.S 0) (r.R 0)
    (r.advance h 0) (r.circuit h) n _ f good found
  rw [r.start h 0] at prediction
  refine ⟨index, ?_, ok⟩
  change (finish r.producer (fun _ => r.choose n k)).run h = some f
  rw [finish_run, output]
  exact prediction

def recover (log : List (Point Root Proof)) (f : FoldClaim r.T) : Unmix.Vector :=
  opener r.test (key r.app r.seed) log (target r.app r.seed f.fresh) f.proof.2.1

def short (f : FoldClaim r.T) (v : Unmix.Vector) : Prop :=
  Raw.ShortFresh r.app r.seed (Raw.input r.app r.seed (original B r.test r.app r.seed f)).pre v

def failure (h : Oracle Root Proof) : Prop :=
  ∃ f, r.reached n k h f ∧ ¬ r.short f (r.recover (r.producer.queries h) f)

theorem failure_imp (h : Oracle Root Proof) (bad : r.failure n k h) :
    (r.experiment n k).failure h := by
  obtain ⟨f, hit, fail⟩ := bad
  refine ⟨f, (r.reached_accepted n k h f hit).2, ?_⟩
  rw [r.queries n k h]
  exact fail

theorem outside (h : Oracle Root Proof) (f : FoldClaim r.T)
    (hit : r.reached n k h f) (ok : ¬ r.failure n k h) :
    let old := original B r.test r.app r.seed f
    let i := Raw.input r.app r.seed old
    let v := r.recover (r.producer.queries h) f
    f.folds = k ∧ old.Accepted (r.app.scheme r.seed) (r.app.relation r.seed) ∧
      Raw.ShortFresh r.app r.seed i.pre v ∧
      Raw.Good r.app r.seed i.pre (Raw.fromFresh r.app r.seed i v) := by
  have valid := r.reached_accepted n k h f hit
  have accepted := (accepted_split _ _ _ _ _ _ _ _ valid.2.2).1
  have short : r.short f (r.recover (r.producer.queries h) f) :=
    Classical.byContradiction fun bad => ok ⟨f, hit, bad⟩
  exact ⟨valid.1, accepted, short, Raw.good_fromFresh _ _ _ _
    (Raw.ready_of_accepted _ _ _ accepted) short⟩

end Run

variable {Root Proof Ω : Type} {B : Accumulator Root Proof}
  [Finite Root] [Finite Proof] [Fintype Ω] (family : Ω → Run Root Proof B) (n k : ℕ)

def risk : ℝ := 𝔼 ω, chance ((family ω).failure n k)

def selectFamily (ω : Ω) := (family ω).experiment n k

theorem risk_le : risk family n k ≤ joint (selectFamily family n k) Experiment.failure :=
  Finset.expect_le_expect fun ω _ => chance_mono ((family ω).failure_imp n k)

theorem reached_opening_bound [Nonempty Ω] {q : ℕ}
    (bounded : ∀ ω, (family ω).producer.QueryBound q) (budget : q + 16 ≤ 2 ^ 40)
    (updates : joint (selectFamily family n k) Experiment.badUpdate ≤ 1 / 2 ^ 22)
    (unique : joint (selectFamily family n k) Experiment.duplicate ≤ 1 / 2 ^ 22)
    (linear : joint (selectFamily family n k) Experiment.conflict ≤ 1 / 2 ^ 22) :
    risk family n k < 1 / 2 ^ 20 :=
  (risk_le family n k).trans_lt (opening_bound (selectFamily family n k)
    (fun ω => (family ω).query_bound n k (bounded ω)) budget updates unique linear).2

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.S
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.R
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.circuit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.advance
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.start
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.choose
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.experiment
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.queries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.query_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.reached
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.reached_accepted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.recover
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.short
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.failure
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.failure_imp
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.outside
#audit_axioms ProtogaLattice.Akita.K30.Fresh.risk
#audit_axioms ProtogaLattice.Akita.K30.Fresh.selectFamily
#audit_axioms ProtogaLattice.Akita.K30.Fresh.risk_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reached_opening_bound
