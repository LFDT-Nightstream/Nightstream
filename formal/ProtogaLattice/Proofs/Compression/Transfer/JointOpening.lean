import ProtogaLattice.Proofs.Compression.Transfer.OpeningTransfer
import ProtogaLattice.Proofs.Compression.Transfer.BatchHistory

/-! # Pairing a real submission with a state-restoration play -/

namespace ProtogaLattice.Exec.IVC.Lane

open Compression Compression.Game Protocols.IVC Finset
open scoped Classical BigOperators

structure JointOpening (Ω : Type) {α : Type} (game : Game α) (queries : ℕ) where
  strategy : Strategy (Option α)
  pair : Equiv.Perm (Ω × Draws strategy (restore game queries []))

namespace JointOpening

variable {Ω α β : Type} {game : Game α} {queries : ℕ} (p : JointOpening Ω game queries)

abbrev Tape := Ω × Draws p.strategy (restore game queries [])

noncomputable def replay (t : p.Tape) : Option α :=
  play p.strategy (restore game queries []) (p.pair t).2

variable (submitted : Ω → Option β) (view : Option α → Option β)

def unmatched (t : p.Tape) : Prop :=
  (submitted t.1).isSome ∧ view (p.replay t) ≠ submitted t.1

variable [Fintype Ω] [Nonempty Ω]

omit [Nonempty Ω] in
theorem original (event : Option β → Prop) :
    chance (fun t : p.Tape => event (submitted t.1)) = chance (fun ω => event (submitted ω)) := by
  unfold chance
  rw [← univ_product_univ,expect_product]
  refine expect_congr rfl fun ω _ => ?_
  exact Fintype.expect_const (ι:=Draws p.strategy (restore game queries []))
    (if event (submitted ω) then (1:ℝ) else 0)

theorem ideal (event : Option α → Prop) :
    chance (fun t => event (p.replay t)) = prob p.strategy (restore game queries []) event := by
  rw [BatchHistory.prob_draws]
  unfold chance
  apply Eq.trans (Fintype.expect_equiv p.pair _
    (fun t => if event (play p.strategy (restore game queries []) t.2) then (1:ℝ) else 0)
    fun _ => rfl)
  rw [← univ_product_univ,expect_product]
  exact Fintype.expect_const (ι:=Ω)
    (chance (fun d => event (play p.strategy (restore game queries []) d)))

theorem transfer (event : Option β → Prop) (reject : ¬ event none) :
    chance (fun ω => event (submitted ω)) ≤
      prob p.strategy (restore game queries []) (fun res => event (view res)) +
      chance (p.unmatched submitted view) := by
  rw [BatchHistory.prob_draws]
  refine chance_joint_le p.pair _ _ _ fun t won => ?_
  by_cases same : view (p.replay t) = submitted t.1
  · exact Or.inl (show event (view (p.replay t)) from same.symm ▸ won)
  · refine Or.inr ⟨?_,same⟩
    cases h : submitted t.1 with
    | none => exact (reject (h ▸ won)).elim
    | some => rfl

end JointOpening

end ProtogaLattice.Exec.IVC.Lane
