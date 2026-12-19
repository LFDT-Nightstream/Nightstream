import ProtogaLattice.Proofs.Compression.Transfer.ReplayWork
import ProtogaLattice.Proofs.Compression.Transfer.OpeningTransfer
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl

/-! # Coupling a report with a finite machine on the public seed -/

namespace ProtogaLattice.Exec.IVC.Lane.ReplayWork

open Finset Protocols.IVC AdaptiveFoldGame Compression.Game
open scoped Classical BigOperators

structure Program where
  bits : ℕ
  run : Run (fun _ => bits)
  time : Polynomial ℕ
  cert : ExpectedTime time (fun _ => bits) run

noncomputable def Program.control (p : Program) : ℕ :=
  TabulatedControl.size p.cert.machine.tm + Nat.clog 2 (p.bits+1)

abbrev seedInput := seedBits ScheduledFile.pinnedSeed

abbrev Program.Tape (p : Program) := Fin p.bits → Bool

def Program.advice (p : Program) (r : p.Tape) := p.run seedInput r

/-- The preparation program gets the pinned seed. The second program gets the
public input followed by the first program's output. Each random tape has
a fixed length, independent of the advice and the other tape. -/
structure Solver where
  prepare : Program
  online : Program
  published : List Bool

namespace Solver

variable (m : Solver)

abbrev Coins := m.prepare.Tape × m.online.Tape

def input (r : m.prepare.Tape) := m.published ++ m.prepare.advice r

def output (r : m.Coins) :=
  m.online.run (m.input r.1) r.2

noncomputable def control : ℕ := m.prepare.control + m.online.control

noncomputable def preprocessing (r : m.prepare.Tape) : ℕ :=
  m.prepare.control + m.prepare.bits + m.prepare.cert.steps seedInput r

noncomputable def cost (r : m.Coins) :=
  m.preprocessing r.1 + m.published.length + m.online.control + m.online.bits +
    m.online.cert.steps (m.input r.1) r.2

noncomputable def mean : ℝ := 𝔼 r : m.Coins, (m.cost r : ℝ)

def Admitted (published : List Bool) (limit : ℕ) : Prop :=
  m.published = published ∧ m.control ≤ limit

def Hard (published : List Bool) (limit : ℕ) (win : List Bool → Prop) (rate : ℝ) : Prop :=
  ∀ solver : Solver, solver.Admitted published limit →
    chance (fun r => win (solver.output r)) ≤ solver.mean * rate

theorem preprocessing_le (r : m.Coins) : m.preprocessing r.1 ≤ m.cost r := by
  unfold cost
  omega

theorem control_le : (m.control : ℝ) + m.published.length ≤ m.mean := by
  rw [← Nat.cast_add,mean,← Fintype.expect_const (ι := m.Coins) (↑(m.control+m.published.length) : ℝ)]
  refine expect_le_expect fun r _ => Nat.cast_le.mpr ?_
  unfold cost preprocessing control
  omega

end Solver

structure Paired (Ω : Type) where
  solver : Solver
  pair : Equiv.Perm (Ω × solver.Coins)

structure Emission (Ω : Type) (levels : ℕ) extends Paired Ω where
  account : Account (Ω × solver.Coins) levels
  covers : ∀ t, solver.cost (pair t).2 ≤ account.total t

namespace Paired

variable {Ω : Type} (em : Paired Ω)

def output (t : Ω × em.solver.Coins) := em.solver.output (em.pair t).2

variable [Fintype Ω] [Nonempty Ω]

theorem bound {published : List Bool} {limit : ℕ} {win : List Bool → Prop} {rate : ℝ}
    (hard : Solver.Hard published limit win rate) (allowed : em.solver.Admitted published limit)
    (event : Ω → Prop)
    (emit : ∀ t, event t.1 → win (em.output t)) :
    chance event ≤ em.solver.mean * rate := by
  have coupled := chance_joint_le em.pair event
    (fun r => win (em.solver.output r)) (fun _ => False) (fun t hit => Or.inl (emit t hit))
  have noMiss : chance (fun _ : Ω × em.solver.Coins => False) = 0 := by simp [chance]
  rw [noMiss,add_zero] at coupled
  exact coupled.trans (hard _ allowed)

end Paired

namespace Emission

variable {Ω : Type} {levels : ℕ} (em : Emission Ω levels)

variable [Fintype Ω] [Nonempty Ω]

omit [Nonempty Ω] in
def Priced (published : List Bool) (limit base attempts t : ℕ) : Prop :=
  em.solver.Admitted published limit ∧ em.account.Priced base attempts t

theorem cost_bound : em.solver.mean ≤ em.account.mean := by
  have eq : (𝔼 t, (em.solver.cost (em.pair t).2 : ℝ)) = em.solver.mean := by
    refine Eq.trans (Fintype.expect_equiv em.pair _
      (fun t => (em.solver.cost t.2 : ℝ)) (fun _ => rfl)) ?_
    rw [← univ_product_univ,expect_product]
    exact Fintype.expect_const (ι:=Ω) em.solver.mean
  rw [← eq,Account.mean]
  exact expect_le_expect fun t _ => Nat.cast_le.mpr (em.covers t)

theorem bound {published : List Bool} {limit : ℕ} {win : List Bool → Prop} {rate : ℝ}
    (hard : Solver.Hard published limit win rate) (allowed : em.solver.Admitted published limit)
    (nonneg : 0 ≤ rate) (event : Ω → Prop)
    (emit : ∀ t, event t.1 → win (em.toPaired.output t)) :
    chance event ≤ em.account.mean * rate := by
  exact (em.toPaired.bound hard allowed event emit).trans
    (mul_le_mul_of_nonneg_right em.cost_bound nonneg)

end Emission

end ProtogaLattice.Exec.IVC.Lane.ReplayWork
