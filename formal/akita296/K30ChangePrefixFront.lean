import K30ChangePrefixRounds

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Exec.Compress Exec.Compress.Lane
open Compression.Verifier CompressSetup
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable (d : Deployment) {ends : Ends} (f : File ends)

def path := f.path (statements ends) d.room d.seed d.block d.spans d.plan.setup rfl rfl

def runs := f.runs (statements ends) d.room d.seed d.block d.spans

def decider := deciderRuns d (signals d (state d () f))

def out := (path d f).freshOutput d.room d.seed d.block d.spans d.plan.setup (runs d f) f.arg

def statement := (path d f).statement d.room d.seed d.block d.spans d.plan.setup (runs d f) f.arg

def Checks := Passing d.room d.seed d.block d.spans d.plan.setup (runs d f) f.arg (path d f) rfl

structure FrontReads (a : Input) : Prop where
  alpha : ∀ c : Fin 4, a.draw (Fin 25 → E) (0 + 27*c.val) = ((path d f).fresh c).alpha
  gamma : ∀ c : Fin 4, a.draw E (0 + 27*c.val+1) = ((path d f).fresh c).gamma
  message : ∀ c : Fin 4, ∀ i : Fin 25, a.recv (Chunk 9) (0 + 27*c.val+2+i.val) 0 = f.arg.fresh c i
  rho : ∀ c : Fin 4, ∀ i : Fin 25, a.draw E (0 + 27*c.val+2+i.val) = ((path d f).fresh c).rho i
  names : a.recv (Statement (d.plan.setup.argParams d.steps)) 108 0 = statement d f
  tau : a.draw (Fin 4 → Base) 108 = (path d f).aggregate.tau

theorem lane {a : Input} (ok : Checks d f) (reads : FrontReads d f a) (W : Table) (c : Fin 4) :
    Drives a (0+27*c.val) 0 (d.plan.setup.freshRun (decider d f) W c)
      (0+27*c.val+27) 0 (some (out d f c)) := by
  have degree : freshDegree (ℓ₀ := 6) (d.lane c) = 8 := freshDegree_v1 d.room d.seed d.block d.spans c
  unfold CompressSetup.freshRun
  erw [degree, freshGame]
  refine .takes (reads.alpha c) (.takes (reads.gamma c) ?_)
  refine Drives.bind (rounds _ _ _ [] _ _ (ok.freshRounds c) (reads.message c) (reads.rho c)) ?_
  exact .done

theorem named (ok : Checks d f) :
    CompressSetup.Checks (decider d f) (out d f) (statement d f) := by
  intro i
  have h := ok.named i
  change ClaimOK (runs d f) (out d f) (claimAt d.steps i) (statement d f i) at h
  change ClaimOK (decider d f) (out d f) (claimAt d.steps i) (statement d f i)
  generalize claimAt d.steps i = p at h ⊢
  cases p with
  | mk c b => cases b <;> exact h

theorem front {a : Input} (ok : Checks d f) (reads : FrontReads d f a) (W : Table) :
    Drives a 0 0 (PrefixGame.lead d.plan.setup d.steps (fun _ _ => True) (decider d f) W)
      109 0 (some (statement d f, (path d f).aggregate.tau)) := by
  have stepsEq : stepsOf (decider d f) = d.steps := rfl
  have pre : ∀ c, (decider d f c).Pre (fun _ => True) := fun c =>
    ⟨(d.legal c).1, (d.legal c).2, trivial, fun h => False.elim ((by decide : (3:ℕ) ≠ 1) h)⟩
  unfold PrefixGame.lead
  rw [dite_eq_left stepsEq, ite_eq_left pre]
  change Drives a 0 0 (PrefixGame.fresh _ _ _) 109 0 _
  unfold PrefixGame.fresh
  refine Drives.bind (batch _ (out d f) (lane d f ok reads W)) ?_
  refine .gets reads.names (.takes reads.tau ?_)
  rw [ite_eq_left (named d f ok)]
  exact .done

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.lane
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.named
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.front
