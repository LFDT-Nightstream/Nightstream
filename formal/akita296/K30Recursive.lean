import K30Cut
import K30IVCReports

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 750000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Recursive

open Exec Stage
open Terminal (Event Family Parsing chance)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {Msg Tape : Type} (parse : Parsing Msg)
  (p : Family d Msg Tape) (plan : Plan d Msg Tape)

abbrev Position := Σ c, Fin (d.prior c)

def count := ∑ c, d.prior c

theorem positions : Fintype.card (Position d) = count d := by
  simp only [Position, count, Fintype.card_sigma, Fintype.card_fin]

theorem limit : count d ≤ 189 := by
  have h : count d ≤ ∑ _ : Fin 3, 63 :=
    Finset.sum_le_sum fun c _ => by have := d.depth c; omega
  exact h.trans (by decide)

def forgery : Event d Msg Tape := fun s z t => IVC.Forgery d parse s (p s z) t

def failure : Event d Msg Tape := fun s z t =>
  IVC.Failure d parse s (p s z) t (solver d p plan s z t)

def terminal : Event d Msg Tape := fun s z t => Terminal.Miss d parse s (p s z) t

def kernel : Event d Msg Tape := fun s z t =>
  (IVC.kernel d parse s (p s z) t (solver d p plan s z t)).isSome

def collision : Event d Msg Tape := fun s z t =>
  (IVC.collision d parse s (p s z) t (solver d p plan s z t)).isSome

def memory : Event d Msg Tape := fun s z t =>
  IVC.target d parse s (p s z) t (solver d p plan s z t)

def root : Event d Msg Tape := fun s z t => ∃ c, Stage.root d parse p plan c s z t

def gap (i : Position d) : Event d Msg Tape :=
  queryGap d parse p plan i.1 i.2 (plan i.1 i.2)

def gaps : Event d Msg Tape := fun s z t => ∃ i, gap d parse p plan i s z t

theorem classify (s : Supply) (z : Tape) (t : Terminal.Coins d Msg)
    (bad : failure d parse p plan s z t) :
    terminal d parse p s z t ∨ collision d parse p plan s z t ∨
      memory d parse p plan s z t ∨ kernel d parse p plan s z t ∨
      root d parse p plan s z t ∨ gaps d parse p plan s z t := by
  let walk := solver d p plan s z t
  by_cases ok : Terminal.Success d parse s (p s z) t
  · right
    rcases IVC.classify d parse s (p s z) t walk bad ok with h | m | b | ⟨c, stopped⟩
    · exact .inl ((IVC.collision_iff d parse s (p s z) t walk).mpr h)
    · exact .inr (.inl ((IVC.target_iff d parse s (p s z) t walk).mpr m))
    · exact .inr (.inr (.inl ((IVC.kernel_iff d parse s (p s z) t walk).mpr b)))
    · refine .inr (.inr (.inr ?_))
      rcases Stage.stopped d parse p plan s z t c (ok.2 c) stopped with hit | ⟨k, miss⟩
      · exact .inl ⟨c, hit⟩
      · exact .inr ⟨⟨c, k⟩, miss⟩
  · exact .inl ⟨bad.1, ok⟩

variable [Finite Msg] [Fintype Tape]

theorem false_le : chance d (forgery d parse p) ≤ chance d (failure d parse p plan) :=
  Terminal.mono d fun s z t =>
    IVC.forgery_failure d parse s (p s z) t (solver d p plan s z t)

theorem gap_le {ε : ℝ} (raw : ∀ c k,
    chance d (queryGap d parse p plan c k (plan c k)) ≤ ε) :
    chance d (gaps d parse p plan) ≤ (count d : ℝ) * ε := by
  rw [← positions d]
  exact Terminal.any_le d (gap d parse p plan) fun i => raw i.1 i.2

theorem loss [Nonempty Tape] (bounded : ∀ s z, (p s z).QueryBound queries) :
    chance d (failure d parse p plan) ≤
      3 / 2^20 + (∑ i, Terminal.advantage d parse p i) +
        (chance d (collision d parse p plan) + (chance d (memory d parse p plan) +
        (chance d (kernel d parse p plan) + (chance d (root d parse p plan) +
        chance d (gaps d parse p plan))))) := by
  refine (Terminal.mono d (classify d parse p plan)).trans ?_
  refine (Terminal.union d _ _).trans (add_le_add (Terminal.knowledge d parse p bounded) ?_)
  refine (Terminal.union d _ _).trans (add_le_add le_rfl ?_)
  refine (Terminal.union d _ _).trans (add_le_add le_rfl ?_)
  exact (Terminal.union d _ _).trans (add_le_add le_rfl (Terminal.union d _ _))

end
end ProtogaLattice.Akita.K30.Recursive

#audit_axioms ProtogaLattice.Akita.K30.Recursive.positions
#audit_axioms ProtogaLattice.Akita.K30.Recursive.limit
#audit_axioms ProtogaLattice.Akita.K30.Recursive.classify
#audit_axioms ProtogaLattice.Akita.K30.Recursive.false_le
#audit_axioms ProtogaLattice.Akita.K30.Recursive.gap_le
#audit_axioms ProtogaLattice.Akita.K30.Recursive.loss
