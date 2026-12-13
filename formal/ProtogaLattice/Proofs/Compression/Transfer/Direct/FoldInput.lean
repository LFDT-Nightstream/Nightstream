import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Full
import ProtogaLattice.Proofs.Compression.Transfer.WorkCurve

/-! # Comparing one pending fold with a query-limited message prover -/

namespace ProtogaLattice.Exec.IVC.Lane.FoldInput

open AdaptiveFoldGame InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal
  Protocols.IVC Compression.Game RoK ChallengeWords Finset
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (app : Application) (seed : List UInt8)

def statement (c : FoldClaim (app.lane seed).types) : Statement seed :=
  ⟨app,c.folds,c.running,c.fresh⟩

theorem extracted (c : FoldClaim (app.lane seed).types) (o : Opening (2^19))
    (yes : recovered seed (statement app seed c) (openingEncoding.encode o)) :
    c.Extracted (app.relation seed) o := by
  obtain ⟨b,read,valid⟩ := yes
  have same : openingEncoding.decode (openingEncoding.encode o) = some o :=
    (openingEncoding.canonical _ _).mpr rfl
  rw [same] at read
  cases Option.some.inj read
  rcases o with ⟨_,_⟩ | _ <;> exact valid

structure Tree (seed : List UInt8) (q : ℕ) where
  Index : Type
  [finite : Fintype Index]
  prover : StrategyTree Index
  stmt : Index → Statement seed
  queries : prover.QueryBound q

attribute [instance] Tree.finite

namespace Tree

variable {seed : List UInt8} {q : ℕ} (M : Tree seed q)

abbrev Map := Adaptive.Grid M.Index ↥(support M.prover)
abbrev Coins (m n : ℕ) := Adaptive.Tapes ↥(support M.prover) m n

noncomputable def table (J : M.Map) := extendTable (Function.uncurry J)

def Matches (J : M.Map) (c : FoldClaim (app.lane seed).types) : Prop :=
  Accepts M.prover M.stmt (M.table J) ∧ M.stmt (M.prover.run (M.table J)).1 = statement app seed c

noncomputable def output (m n : ℕ) (J : M.Map) (t : M.Coins m n) :=
  recover M.prover M.stmt m n (M.table J) t

theorem good (m n : ℕ) (J : M.Map) (t : M.Coins m n) (c : FoldClaim (app.lane seed).types)
    (ok : M.Matches app J c) (o : Opening (2^19)) (read : (M.output m n J t).1 = some o) :
    c.Extracted (app.relation seed) o := by
  apply extracted app seed
  rw [← ok.2]
  exact (Ideal.original M.prover M.stmt m n (M.table J) t o read).2

theorem flatten {I K : Type} [Fintype I] [Fintype K] (m n : ℕ)
    (P : Adaptive.Grid I K → Adaptive.Tapes K m n → Prop)
    (ind : Adaptive.Grid I K → Adaptive.Tapes K m n → ℝ)
    (eq : ∀ x y, ind x y = if P x y then 1 else 0)
    {b : ℝ} (le : Ideal.mean m n ind ≤ b) (inst : Fintype (Adaptive.Grid I K × Adaptive.Tapes K m n)) :
    @chance _ inst (fun t => P t.1 t.2) ≤ b := by
  revert inst
  let real := (inferInstance : Fintype (Adaptive.Grid I K × Adaptive.Tapes K m n))
  intro inst
  rw [Subsingleton.elim inst real]
  clear inst
  rw [chance,← univ_product_univ,expect_product]
  unfold Ideal.mean at le
  refine le_trans (le_of_eq (expect_congr rfl fun x _ => expect_congr rfl fun y _ => ?_)) le
  rw [eq]

theorem failure (m n : ℕ) :
    chance (fun t : M.Map × M.Coins m n =>
      Accepts M.prover M.stmt (M.table t.1) ∧ (M.output m n t.1 t.2).1 = none) ≤
      Adaptive.lossBound q m n := by
  have h := Ideal.full_loss M.prover M.stmt m n q M.queries
  refine flatten m n (fun J t => Accepts M.prover M.stmt (M.table J) ∧
    (M.output m n J t).1 = none) _ ?_ h _
  intro J t
  dsimp only [output, table]
  split <;> rename_i h
  · exact (ite_eq_left h).symm
  · exact (ite_eq_right h).symm

end Tree
end ProtogaLattice.Exec.IVC.Lane.FoldInput
