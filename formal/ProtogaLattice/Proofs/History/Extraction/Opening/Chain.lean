import ProtogaLattice.Proofs.History.Extraction.Chain.Experiment
import ProtogaLattice.Proofs.History.Extraction.Opening.Schedule
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Projection

/-! # Building a history chain from one adaptive fold-opening assumption -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryOpeningChain

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage InitialHistoryRecord InitialHistoryChain
open CompactRecursiveChain AdaptiveChildStage HistoryChainExperiment HistoryChainLoss HistoryChainSoundness

attribute [local instance] Circuit.fact_nonSquare_v1

structure OpeningMachine (s : TapeState) (p : MachineProfile) where
  k : ℕ
  run : Run (fun _ => k)
  answer : s.Tape → Coins k → Opening (2^19)
  admitted : p.Admits (fun _ => k) run
  canonical : ∀ t c, run (s.enc.encode t) c = openingEncoding.encode (answer t c)

inductive Prefix (root : TapeState) : ℕ → TapeState → Prop
  | start : Prefix root 0 root
  | step {j s p} : Prefix root j s → (m : OpeningMachine s p) → Prefix root (j+1) (s.child m.k m.answer)

def UniformSeed (s : TapeState) : Prop :=
  ∀ P : SeededRecursiveUpdate.Seed → Prop, mass (fun t => P (s.record t).1.seed) = mass P

theorem uniform_root {a : ℕ → ℕ} (claim : Root a → Input) (setup : ∀ u, (claim u).1.seed = u.1) :
    UniformSeed (initialState (rootEncoding a) claim) := by
  intro P
  change mass (fun t : Root a => P (claim t).1.seed) = mass P
  have eqn : (fun t : Root a => P (claim t).1.seed) = fun t => P t.1 :=
    funext fun t => congrArg P (setup t)
  rw [eqn]
  exact mass_parent P

theorem uniform_prefix {root : TapeState} {j : ℕ} {s : TapeState} (prior : Prefix root j s)
    (rootLaw : UniformSeed root) : UniformSeed s := by
  induction prior with
  | start => exact rootLaw
  | @step j s p prior m ih =>
    intro P
    exact (mass_parent (β := Coins m.k) (fun t => P (s.record t).1.seed)).trans (ih P)

def missedFold (r : Record) (o : Opening (2^19)) : Prop :=
  ∃ f, (StageProjection.split r.2).2 = some f ∧
    f.Accepted r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed)) ∧
    ¬ f.Extracted (r.1.app.relation (List.ofFn r.1.seed)) o

theorem miss_of_invariant {r : Record} {i : ℕ} (inv : Invariant i r) (o : Opening (2^19))
    (failed : ¬ Opens r o) : missedFold r o := by
  classical
  by_contra no
  apply failed
  intro j z0 zi ws f eqn
  by_contra missed
  have good := inv.2
  rw [eqn] at good
  apply no
  refine ⟨f,?_,good.2.2.2.2.1,missed⟩
  obtain ⟨setup,c,pending⟩ := r
  change pending = _ at eqn
  change (StageProjection.split (c,pending)).2 = some f
  rw [eqn]
  rfl

abbrev Schedule := ℕ → MachineProfile → MachineProfile

/-- For each reached prefix of this uniform setup experiment, the supplied producer emits
the pending fold at profile `p`. The opening machine sees the current tape and fresh coins.
Its error is measured on accepted folds in this prefix's actual product distribution. -/
def OneStage {a : ℕ → ℕ} (claim : Root a → Input) (depth : ℕ) (budget : Schedule) (ε : ℕ → ℚ) : Prop :=
  ∀ {j s}, j < depth → Prefix (initialState (rootEncoding a) claim) j s → UniformSeed s →
    ∀ p : MachineProfile, Nonempty (TapeMachine p s.enc raw (AdaptiveFoldProjection.packet ∘ s.record)) →
      ∃ m : OpeningMachine s (budget j p),
        mass (fun u : s.Tape × Coins m.k => missedFold (s.record u.1) (m.answer u.1 u.2)) ≤ ε j

noncomputable def profileAfter (budget : Schedule) (sc : ℕ) (st : Polynomial ℕ)
    (remaining stage : ℕ) (parent : MachineProfile) (w : Polynomial ℕ) : MachineProfile :=
  match remaining with
  | 0 => parent
  | n+1 => profileAfter budget sc st n (stage+1)
      (boundedProfile parent (budget stage (AdaptiveFoldProjection.profile parent)) w sc st)
      ((stepWidthPoly sc st).comp w)

/-- Starting with canonical setup and claim bytes, choose each admitted opening machine only
after its parent fold producer exists. The resulting chain and its entire profile are bounded
at the supplied machine budgets and stage-specific error allowances. -/
theorem build : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (claim : Root a → Input) (_ : ∀ u, (claim u).1.seed = u.1)
      (depth : ℕ) (budget : Schedule) (ε : ℕ → ℚ) (_ : OneStage claim depth budget ε)
      (p : MachineProfile) (w : Polynomial ℕ)
      (_ : ∀ t, (source (claim t)).length ≤ w.eval ((rootEncoding a).encode t).length)
      (_ : TapeMachine p (rootEncoding a) raw (source ∘ claim)),
      let root := AdaptiveUpdateStage.boundedProfile p w rc rt
      let width := (Polynomial.X + 1 + rt * Polynomial.C rc).comp w
      let eligible := fun u => accepted depth (claim u)
      ∃ ch : ExperimentChain claim depth, HistoryOpeningSchedule.Within ch eligible 0 ε ∧
        ch.finalProfile root width sc st = profileAfter budget sc st depth 0 root width ∧
        Nonempty (TapeMachine (profileAfter budget sc st depth 0 root width)
          ch.finalState.enc raw (bits ∘ ch.finalState.record)) := by
  obtain ⟨m,rt,alphabet,start⟩ := InitialHistoryRecord.computes
  obtain ⟨sc,st,step⟩ := compact_chain
  refine ⟨controlSize m.tm,sc,rt,st,?_⟩
  intro a claim setup depth budget ε single p w sized rawClaim root width eligible
  have grow {remaining j : ℕ} {s : TapeState} (count : j + remaining = depth)
      (prior : Prefix (initialState (rootEncoding a) claim) j s)
      (parent : MachineProfile) (extent : Polynomial ℕ)
      (fits : ∀ t, (bits (s.record t)).length ≤ extent.eval (s.enc.encode t).length)
      (records : TapeMachine parent s.enc raw (bits ∘ s.record))
      (alive : s.Tape → Prop) (good : ∀ t, alive t → Invariant remaining (s.record t)) :
      ∃ ch : Chain s remaining, HistoryOpeningSchedule.Within ch alive j ε ∧
        ch.finalProfile parent extent sc st = profileAfter budget sc st remaining j parent extent ∧
        Nonempty (TapeMachine (profileAfter budget sc st remaining j parent extent)
          ch.finalState.enc raw (bits ∘ ch.finalState.record)) := by
    induction remaining generalizing s j parent extent with
    | zero => exact ⟨.nil s,trivial,rfl,⟨records⟩⟩
    | succ i ih =>
      have fold := AdaptiveFoldProjection.producer s.enc s.record records
      obtain ⟨opening,bound⟩ := single (by omega) prior (uniform_prefix prior (uniform_root claim setup)) _ fold
      let child := s.child opening.k opening.answer
      let nextProfile := boundedProfile parent (budget j (AdaptiveFoldProjection.profile parent)) extent sc st
      let nextWidth := (stepWidthPoly sc st).comp extent
      let edge : Chain s 1 := .cons opening.k _ opening.run opening.answer opening.admitted opening.canonical (.nil child)
      obtain ⟨⟨machine⟩,small,_⟩ := step parent extent edge fits records
      let survive (u : child.Tape) := alive u.1 ∧ Opens (s.record u.1) (opening.answer u.1 u.2)
      have pay : mass (fun u : s.Tape × Coins opening.k =>
          alive u.1 ∧ ¬ Opens (s.record u.1) (opening.answer u.1 u.2)) ≤ ε j :=
        (mass_mono (fun u h => miss_of_invariant (good u.1 h.1) _ h.2)).trans bound
      obtain ⟨tail,loss,profile,finished⟩ := ih (s := child) (j := j+1) (by omega)
        (.step prior opening) nextProfile nextWidth small machine survive
        (fun u h => HistoryChainSoundness.next (good u.1 h.1) h.2)
      exact ⟨.cons opening.k _ opening.run opening.answer opening.admitted opening.canonical tail,
        ⟨pay,loss⟩,profile,finished⟩
  obtain ⟨initialMachine⟩ := AdaptiveUpdateStage.compose_bounded alphabet start w sized rawClaim
  apply grow (j := 0) (s := initialState (rootEncoding a) claim) (Nat.zero_add depth) .start root width
  · intro t
    rw [Polynomial.eval_comp]
    exact (PhysicalPolynomial.length_le (start (claim t))).trans
      (BytePipeline.monotone_eval (PhysicalPolynomial.size m rt) (sized t))
  · exact initialMachine
  · intro t h
    exact HistoryChainSoundness.initial _ h.1 h.2

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryOpeningChain
