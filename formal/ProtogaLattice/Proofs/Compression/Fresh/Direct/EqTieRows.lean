import ProtogaLattice.Proofs.Compression.Fresh.Direct.TowerCubeRows
import ProtogaLattice.Proofs.Accumulation.Hash.PartialFold
import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheckTab

/-!
# Tie rows: a committed table of `eq(τ, ·)` for a committed point `τ`

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 9. To keep a
point `τ` of a hash accumulator out of the clear, the prover commits `τ` and a binary tree
whose leaves are the table `eq(τ, ·)`. The root is 1. A node `j` of level `k` has the children
`2 j` and `2 j + 1` of level `k + 1`, and two rows tie them to it and to one coordinate of
`τ`:

`child₁ = parent · τ_c` and `child₀ + child₁ = parent`.

The first row has degree 2 and the second degree 1. Where every row vanishes, the leaves are
`eq(τ, ·)` in the binary order, with no error: the rows determine the tree.

* `eqTieRow`, `eqTieSum`: **the two rows**, of degree 2 and 1.
* `EqTied`: the tree's rows vanish.
* `eqTied_leaves`: **soundness**: the leaves of a tied tree are `eq(τ, ·)`.
* `eqTree`, `eqTree_tied`: **completeness**: the tree of the partial products is tied.
* `eqVal_split`: `eq` on `m + m'` coordinates is the product of `eq` on the first `m` and on
  the last `m'`, so two half tables stand for the whole one.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open MvPolynomial Finset ProtogaLattice.RoK ProtogaLattice.Protocols
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec

variable {E : Type} [Field E] {σ : Type}

/-- **The row of a set child**: `child₁ − parent · τ_c`. -/
noncomputable def eqTieRow (parent point child1 : σ) : MvPolynomial σ E :=
  X child1 - X parent * X point

/-- **The row of the two children's sum**: `child₀ + child₁ − parent`. -/
noncomputable def eqTieSum (parent child0 child1 : σ) : MvPolynomial σ E :=
  X child0 + X child1 - X parent

theorem eval_eqTieRow (parent point child1 : σ) (v : σ → E) :
    eval v (eqTieRow parent point child1) = v child1 - v parent * v point := by
  unfold eqTieRow
  simp only [map_sub, map_mul, eval_X]

theorem eval_eqTieSum (parent child0 child1 : σ) (v : σ → E) :
    eval v (eqTieSum parent child0 child1) = v child0 + v child1 - v parent := by
  unfold eqTieSum
  simp only [map_sub, map_add, eval_X]

theorem eqTieRow_degree (parent point child1 : σ) :
    (eqTieRow (E := E) parent point child1).totalDegree ≤ 2 := by
  unfold eqTieRow
  refine (totalDegree_sub _ _).trans (max_le ?_ ((totalDegree_mul _ _).trans ?_))
  · rw [totalDegree_X]
    norm_num
  · rw [totalDegree_X, totalDegree_X]

theorem eqTieSum_degree (parent child0 child1 : σ) :
    (eqTieSum (E := E) parent child0 child1).totalDegree ≤ 1 := by
  unfold eqTieSum
  refine (totalDegree_sub _ _).trans (max_le ((totalDegree_add _ _).trans (max_le ?_ ?_)) ?_) <;>
    rw [totalDegree_X]

/-- **A tree's tie rows vanish**: the root is 1, and at each node `j` of each level `k` below
`n` both rows vanish on the node, its two children and the coordinate `n − 1 − k` of `τ`. -/
def EqTied (n : ℕ) (τ : ℕ → E) (t : ℕ → ℕ → E) : Prop :=
  t 0 0 = 1 ∧ ∀ k < n, ∀ j < 2 ^ k,
    t (k + 1) (2 * j + 1) - t k j * τ (n - 1 - k) = 0 ∧
      t (k + 1) (2 * j) + t (k + 1) (2 * j + 1) - t k j = 0

/-- **The leaves of a tied tree are `eq(τ, ·)`** in the binary order. -/
theorem eqTied_leaves (n : ℕ) : ∀ (τ : ℕ → E) (t : ℕ → ℕ → E), EqTied n τ t →
    ∀ x : Fin n → Bool, t n (binEquiv n x) = eqVal (cube x) fun s : Fin n => τ s := by
  induction n with
  | zero =>
    intro τ t tied x
    have zero : (binEquiv 0 x).val = 0 := by
      have := (binEquiv 0 x).isLt
      omega
    rw [zero, tied.1]
    simp [eqVal]
  | succ n ih =>
    intro τ t tied x
    have below := ih (fun s => τ (s + 1)) t ⟨tied.1, fun k small j node => by
      have row := tied.2 k (by omega) j node
      rwa [show n + 1 - 1 - k = n - 1 - k + 1 by omega] at row⟩ (Fin.tail x)
    have row := tied.2 n (by omega) (binEquiv n (Fin.tail x)) (binEquiv n (Fin.tail x)).isLt
    rw [show n + 1 - 1 - n = 0 by omega] at row
    have point : (fun s : Fin (n + 1) => τ s) =
        Fin.cons (τ 0) fun s : Fin n => τ (s + 1) := by
      funext s
      refine Fin.cases ?_ (fun s => ?_) s <;> simp
    have corner : (cube x : Fin (n + 1) → E) =
        Fin.cons (if x 0 then 1 else 0) (cube (Fin.tail x)) := by
      funext s
      refine Fin.cases ?_ (fun s => ?_) s
      · simp [cube]
      · simp only [Fin.cons_succ]
        rfl
    have index := binEquiv_cons n (x 0) (Fin.tail x)
    rw [Fin.cons_self_tail] at index
    rw [point, corner, eqVal_cons, ← below, index]
    cases x 0
    · simp only [Bool.false_eq_true, ite_false, add_zero]
      linear_combination row.2 - row.1
    · simp only [ite_true]
      linear_combination row.1

/-- **The tree of the partial products**: a node of level `k + 1` is its parent times the
coordinate `n − 1 − k` of `τ` when its low bit is set, and times one less it otherwise. -/
def eqTree (n : ℕ) (τ : ℕ → E) : ℕ → ℕ → E
  | 0, _ => 1
  | k + 1, j => eqTree n τ k (j / 2) * if j % 2 = 1 then τ (n - 1 - k) else 1 - τ (n - 1 - k)

/-- **The tree of the partial products is tied.** -/
theorem eqTree_tied (n : ℕ) (τ : ℕ → E) : EqTied n τ (eqTree n τ) := by
  refine ⟨rfl, fun k _ j _ => ?_⟩
  have odd : (2 * j + 1) / 2 = j := by omega
  have even : 2 * j / 2 = j := by omega
  have set : (2 * j + 1) % 2 = 1 := by omega
  have unset : ¬2 * j % 2 = 1 := by omega
  simp only [eqTree, odd, even, set, unset, ite_true, ite_false]
  constructor <;> ring

/-- **`eq` on `m + m'` coordinates is the product of `eq` on the first `m` and on the last
`m'`.** -/
theorem eqVal_split {m m' : ℕ} (a b : Fin (m + m') → E) :
    eqVal a b = eqVal (fun s : Fin m => a (Fin.castAdd m' s)) (fun s => b (Fin.castAdd m' s)) *
      eqVal (fun s : Fin m' => a (Fin.natAdd m s)) fun s => b (Fin.natAdd m s) := by
  simp only [eqVal, Fin.prod_univ_add]

end ProtogaLattice.Exec.IVC.DirectFresh
