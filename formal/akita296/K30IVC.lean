import K30TerminalBounds
import K30Walk

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 180000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.IVC

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Transaction
open Exec.IVC.HeterogeneousCreate (Run)
open Round.Target (RelationAt challenge)
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

abbrev Solver (d : Deployment) := ∀ c : Fin 3, Walk.Solver ((d.program.lane c).lane 0).types

variable (d : Deployment) {Msg : Type} (parse : Terminal.Parsing Msg) (s : Supply)
  (p : Terminal.Prover d Msg) (t : Terminal.Coins d Msg) (solver : Solver d)

def outcome (c : Fin 3) :=
  Walk.run (d.program.lane c) ((Terminal.header d p t c).statement (d.prior c + 1))
    (Terminal.W d parse s p t c) (Terminal.w d parse s p t c) (solver c)

def read : d.program.Signals := by
  classical
  exact match Terminal.claims d (Terminal.original d p t 0 0) with
    | none => d.program.checked
    | some cs => if ok : Terminal.Valid d cs then Terminal.signals d cs ok else d.program.checked

def program := d.program.atClaims (read d p t)

theorem read_eq (cs : Claims) (found : Terminal.claims d (Terminal.original d p t 0 0) = some cs)
    (ok : Terminal.Valid d cs) : read d p t = Terminal.signals d cs ok := by
  rw [read, found]
  exact dite_eq_left ok

def Hash (c : Fin 3) : Prop :=
  ∃ pair, Walk.collision ((program d p t).lane c) (outcome d parse s p t solver c) = some pair ∧
    pair.Wins

def Memory (c : Fin 3) : Prop :=
  ∃ x ∈ Walk.requests ((program d p t).lane c) (outcome d parse s p t solver c),
    RelationAt 145 x (challenge x)

def Broken (c : Fin 3) : Prop :=
  ∃ b, outcome d parse s p t solver c = .inr (.broken b) ∧
    (((d.program.lane c).app 0).relation d.seed).breaks b

def Stopped (c : Fin 3) : Prop :=
  let r := d.program.lane c
  let rel := (r.app 0).relation d.seed
  ∃ f, outcome d parse s p t solver c = .inl f ∧ f.folds < d.prior c ∧ d.prior c ≤ 63 ∧
    f.Accepted (r.lane 0).scheme rel ∧ ∀ ans, solver c f = some ans → ¬ f.Extracted rel ans

def Statement (word : Terminal.Word d Msg) : Prop :=
  ∃ cs, Terminal.claims d word = some cs ∧ ∃ ok : Terminal.Valid d cs,
    ExecutesCreate d.tx (Terminal.endpoints d cs) fun boundary =>
      ∀ c, let r := (d.program.atClaims (Terminal.signals d cs ok)).lane c
           ∃ ws : List (r.lane 0).types.Witness, ws.length = (cs c).steps.toNat ∧
             Pieces.Execution (r.data 0) ws ∧ RunEndpoints (r.data 0) ws boundary c

def Receipt : Prop :=
  Terminal.Openings d parse s p t ∧
    ∃ cs, Terminal.claims d (Terminal.original d p t 0 0) = some cs ∧ ∃ ok : Terminal.Valid d cs,
      ExecutesCreate d.tx (Terminal.endpoints d cs) fun boundary =>
        ∀ c, let r := (d.program.atClaims (Terminal.signals d cs ok)).lane c
             let ws := Walk.history r (outcome d parse s p t solver c)
             ws.length = (cs c).steps.toNat ∧ Pieces.Execution (r.data 0) ws ∧
               RunEndpoints (r.data 0) ws boundary c

def Failure := Terminal.Accepted d parse s p t ∧ ¬ Receipt d parse s p t solver

def Forgery := Terminal.Accepted d parse s p t ∧ ¬ Statement d (Terminal.original d p t 0 0)

theorem forgery_failure (bad : Forgery d parse s p t) : Failure d parse s p t solver := by
  refine ⟨bad.1, ?_⟩
  rintro ⟨_, cs, found, ok, runs, boundary⟩
  exact bad.2 ⟨cs, found, ok, fun c => ⟨_, runs c⟩, boundary⟩

theorem classify_lane (c : Fin 3) (pre : Terminal.Pre d (Terminal.original d p t))
    (relations : Terminal.Relations d parse s p t c) :
    Walk.Recovered ((program d p t).lane c) (outcome d parse s p t solver c) ∨
      Hash d parse s p t solver c ∨ Memory d parse s p t solver c ∨
      Broken d parse s p t solver c ∨ Stopped d parse s p t solver c := by
  obtain ⟨cs, found, ok, linked, _⟩ := pre
  have checked : ((program d p t).lane c).checked 0 = Terminal.signals d cs ok c :=
    congrFun (read_eq d p t cs found ok) c
  exact Walk.classify ((program d p t).lane c)
    ((Terminal.header d p t c).statement (d.prior c + 1))
    (Terminal.W d parse s p t c) (Terminal.w d parse s p t c) (solver c)
    (d.program.gates d.standard c) rfl
    (by rw [checked]; exact (linked c).1) (by rw [checked]; exact (linked c).2)
    relations.1 relations.2.1 relations.2.2

theorem classify (bad : Failure d parse s p t solver) :
    Terminal.Skipped d parse s p t ∨ Terminal.MSIS d parse s p t ∨
      (∃ c, Hash d parse s p t solver c) ∨ (∃ c, Memory d parse s p t solver c) ∨
      (∃ c, Broken d parse s p t solver c) ∨ (∃ c, Stopped d parse s p t solver c) := by
  refine or_iff_not_imp_left.mpr fun clean => or_iff_not_imp_left.mpr fun safe => ?_
  have success := Terminal.extract d parse s p t bad.1 clean safe
  refine or_iff_not_imp_left.mpr fun hash => or_iff_not_imp_left.mpr fun memory =>
    or_iff_not_imp_left.mpr fun broken => ?_
  by_contra stopped
  obtain ⟨cs, found, ok, _, boundary⟩ := bad.1.1
  refine bad.2 ⟨success.1, cs, found, ok, fun c => ?_, (check_iff ..).mp boundary⟩
  rcases classify_lane d parse s p t solver c bad.1.1 (success.2 c) with
    recovered | h | m | b | f
  · unfold program at recovered
    rw [read_eq d p t cs found ok] at recovered
    exact ⟨recovered.1.trans (ok c).1.symm, recovered.2, Walk.endpoints _ _ recovered _ c
      (Run.readState (ok c).2.1).symm (Run.readState (ok c).2.2.1).symm⟩
  · exact (hash ⟨c, h⟩).elim
  · exact (memory ⟨c, m⟩).elim
  · exact (broken ⟨c, b⟩).elim
  · exact (stopped ⟨c, f⟩).elim

end
end ProtogaLattice.Akita.K30.IVC

#audit_axioms ProtogaLattice.Akita.K30.IVC.read_eq
#audit_axioms ProtogaLattice.Akita.K30.IVC.forgery_failure
#audit_axioms ProtogaLattice.Akita.K30.IVC.classify_lane
#audit_axioms ProtogaLattice.Akita.K30.IVC.classify
