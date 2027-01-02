import ProtogaLattice.Proofs.Compression.Game.RestorationDrawBudget
import Mathlib.Order.ConditionallyCompleteLattice.Indexed
import Mathlib.Topology.Order.Real
import Mathlib.Data.Fintype.Sigma
import Mathlib.Data.Fintype.Option
import Mathlib.Data.Fintype.Lattice

/-!
# The value of a game, and of its state-restoration experiment

A simulation that plays the state-restoration experiment of a game (`restore`,
`Spec.Compression.Game.Restoration`) with draws of its own is no strategy of that experiment: the
extra draws are coins the experiment does not have. This module compares such a simulation with
the experiment's best strategy through the value of a game, the supremum over the prover's
moves of the winning probability. Holmgren, "On Round-By-Round Soundness and State Restoration
Attacks" (ePrint 2019/1261), Definitions 2.7 and 2.8, defines the experiment.

* `value g E`: the expectation over each draw and the supremum over each message of the
  indicator of `E`. `prob_le_value`: no strategy wins more often.
* `FiniteRecv g`: every message type of `g` is finite. `greedy E`: the strategy that picks a move
  of the largest value where one exists. `prob_greedy`: on a game with `FiniteRecv` it wins with
  probability `value g E`, so an average of values over extra draws is at most what one strategy
  attains.
* `Arrives log g g'`: `g'` is reached from `g` through moves and through draws that `log` holds.
  `Arrives.exists_walk`: a result that the log counts from `g'` is one it counts from `g`.
  `Arrives.exists_node`: `g'` is the node of a path of `g`.
* `restoreValue g E n log`: the value of the experiment with `n` queries left, for a counted
  path whose result is in `E`. It depends on the entries of the log and not on their order
  (`restoreValue_congr`); a query left unused costs nothing (`restoreValue_le_succ`); one query
  at a draw averages the value over its coin (`expect_restoreValue_le`); and it is one when the
  log already counts a path into `E` (`one_le_restoreValue`).
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators

variable {α : Type}

/-- The best winning probability of a prover: the expectation over each draw and the supremum over
each move. -/
noncomputable def value : Game α → (α → Prop) → ℝ
  | pure a, E => by classical exact if E a then 1 else 0
  | draw _ _ next, E => 𝔼 c, value (next c) E
  | recv _ next, E => ⨆ m, value (next m) E

theorem value_nonneg_le_one (g : Game α) (E : α → Prop) : 0 ≤ value g E ∧ value g E ≤ 1 := by
  induction g with
  | pure a => simp only [value]; split <;> norm_num
  | draw C bad next ih =>
    exact ⟨Finset.expect_nonneg fun c _ => (ih c).1,
      Finset.expect_le Finset.univ_nonempty fun c _ => (ih c).2⟩
  | recv M next ih =>
    have bdd : BddAbove (Set.range fun m => value (next m) E) :=
      ⟨1, by rintro _ ⟨m, rfl⟩; exact (ih m).2⟩
    exact ⟨le_ciSup_of_le bdd (Classical.arbitrary M) (ih _).1, ciSup_le fun m => (ih m).2⟩

theorem value_nonneg (g : Game α) (E : α → Prop) : 0 ≤ value g E :=
  (value_nonneg_le_one g E).1

theorem value_le_one (g : Game α) (E : α → Prop) : value g E ≤ 1 :=
  (value_nonneg_le_one g E).2

theorem bddAbove_value {M : Type} (next : M → Game α) (E : α → Prop) :
    BddAbove (Set.range fun m => value (next m) E) :=
  ⟨1, by rintro _ ⟨m, rfl⟩; exact value_le_one _ _⟩

/-- No strategy wins more often than the value. -/
theorem prob_le_value (s : Strategy α) (g : Game α) (E : α → Prop) : prob s g E ≤ value g E := by
  induction g with
  | pure a => exact le_rfl
  | draw C bad next ih => exact Finset.expect_le_expect fun c _ => ih c
  | recv M next ih => exact (ih _).trans (le_ciSup (bddAbove_value next E) _)

/-- Every message type of the game is finite. -/
def FiniteRecv : Game α → Prop
  | pure _ => True
  | draw _ _ next => ∀ c, FiniteRecv (next c)
  | recv M next => Finite M ∧ ∀ m, FiniteRecv (next m)

open Classical in
/-- The strategy that picks a move of the largest value, where one exists. -/
noncomputable def greedy (E : α → Prop) : Strategy α :=
  fun M _ next =>
    if h : ∃ m, ∀ m', value (next m') E ≤ value (next m) E then h.choose
    else Classical.arbitrary M

/-- **A best strategy.** On a game whose message types are finite, `greedy E` wins with probability
`value g E`. -/
theorem prob_greedy (E : α → Prop) {g : Game α} (finite : FiniteRecv g) :
    prob (greedy E) g E = value g E := by
  induction g with
  | pure a => rfl
  | draw C bad next ih => exact Finset.expect_congr rfl fun c _ => ih c (finite c)
  | recv M next ih =>
    have : Finite M := finite.1
    have top : ∃ m, ∀ m', value (next m') E ≤ value (next m) E :=
      Finite.exists_max fun m => value (next m) E
    have pick : greedy E M next = top.choose := dite_eq_left top
    show prob (greedy E) (next (greedy E M next)) E = ⨆ m, value (next m) E
    rw [pick, ih _ (finite.2 _)]
    exact le_antisymm (le_ciSup (bddAbove_value next E) _) (ciSup_le top.choose_spec)

/-! ## Arriving at a node through logged draws -/

/-- The node `g'` is reached from `g` through moves and through draws that the log holds. -/
inductive Arrives (log : Log α) (g : Game α) : Game α → Prop
  | root : Arrives log g g
  | recv {M : Type} [Nonempty M] {next : M → Game α} (m : M) :
      Arrives log g (.recv M next) → Arrives log g (next m)
  | draw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α} (c : C) :
      Arrives log g (.draw C bad next) → (Game.draw C bad next, next c) ∈ log →
        Arrives log g (next c)

theorem Arrives.mono {log log' : Log α} {g g' : Game α} (sub : ∀ e ∈ log, e ∈ log')
    (h : Arrives log g g') : Arrives log' g g' := by
  induction h with
  | root => exact .root
  | recv m _ ih => exact .recv m ih
  | draw c _ logged ih => exact .draw c ih (sub _ logged)

/-- A result the log counts from a node that is reached through logged draws is a result it counts
from the root. -/
theorem Arrives.exists_walk {log : Log α} {g g' : Game α} (h : Arrives log g g') :
    ∀ (p' : Pos g') (a : α), walk log g' p' = some a → ∃ p : Pos g, walk log g p = some a := by
  induction h with
  | root => exact fun p' a walked => ⟨p', walked⟩
  | @recv M _ next m _ ih => exact fun p' a walked => ih (some ⟨m, p'⟩) a walked
  | @draw C _ _ bad next c _ logged ih =>
    intro p' a walked
    refine ih (some ⟨c, p'⟩) a ?_
    simp only [walk]
    rw [ite_eq_left logged]
    exact walked

theorem exists_pos_node_self (g : Game α) : ∃ p : Pos g, Pos.node g p = g := by
  cases g with
  | pure a => exact ⟨(), rfl⟩
  | draw C bad next => exact ⟨(none : Option (Σ c : C, Pos (next c))), rfl⟩
  | recv M next => exact ⟨(none : Option (Σ m : M, Pos (next m))), rfl⟩

theorem exists_pos_node_node (g : Game α) :
    ∀ (p : Pos g) (q : Pos (Pos.node g p)), ∃ p' : Pos g,
      Pos.node g p' = Pos.node (Pos.node g p) q := by
  induction g with
  | pure a => exact fun p q => ⟨(), rfl⟩
  | draw C bad next ih =>
    intro p q
    match p with
    | none => exact ⟨q, rfl⟩
    | some ⟨c, p⟩ =>
      obtain ⟨p', hp'⟩ := ih c p q
      exact ⟨some ⟨c, p'⟩, hp'⟩
  | recv M next ih =>
    intro p q
    match p with
    | none => exact ⟨q, rfl⟩
    | some ⟨m, p⟩ =>
      obtain ⟨p', hp'⟩ := ih m p q
      exact ⟨some ⟨m, p'⟩, hp'⟩

theorem exists_pos_node_of_eq {g g' : Game α} {p : Pos g} (node : Pos.node g p = g')
    (q : Pos g') : ∃ p' : Pos g, Pos.node g p' = Pos.node g' q := by
  subst node
  exact exists_pos_node_node g p q

/-- A node reached from the root is the node of a path. -/
theorem Arrives.exists_node {log : Log α} {g g' : Game α} (h : Arrives log g g') :
    ∃ p : Pos g, Pos.node g p = g' := by
  induction h with
  | root => exact exists_pos_node_self g
  | @recv M _ next m _ ih =>
    obtain ⟨p, hp⟩ := ih
    obtain ⟨q, hq⟩ := exists_pos_node_self (next m)
    obtain ⟨p', hp'⟩ := exists_pos_node_of_eq hp (some ⟨m, q⟩ : Option (Σ m : M, Pos (next m)))
    exact ⟨p', hp'.trans hq⟩
  | @draw C _ _ bad next c _ _ ih =>
    obtain ⟨p, hp⟩ := ih
    obtain ⟨q, hq⟩ := exists_pos_node_self (next c)
    obtain ⟨p', hp'⟩ := exists_pos_node_of_eq hp (some ⟨c, q⟩ : Option (Σ c : C, Pos (next c)))
    exact ⟨p', hp'.trans hq⟩

/-! ## The value of the state-restoration experiment -/

/-- The log counts more paths when it holds more draws. -/
theorem walk_mono {log log' : Log α} (sub : ∀ e ∈ log, e ∈ log') (g : Game α) :
    ∀ (p : Pos g) (a : α), walk log g p = some a → walk log' g p = some a := by
  induction g with
  | pure b => exact fun _ _ walked => walked
  | draw C bad next ih =>
    intro p a walked
    match p with
    | none => simp [walk] at walked
    | some ⟨c, p⟩ =>
      simp only [walk] at walked ⊢
      split_ifs at walked with logged
      rw [ite_eq_left (sub _ logged)]
      exact ih c p a walked
  | recv M next ih =>
    intro p a walked
    match p with
    | none => simp [walk] at walked
    | some ⟨m, p⟩ => exact ih m p a walked

theorem walk_congr {log log' : Log α} (same : ∀ e, e ∈ log ↔ e ∈ log') (g : Game α) (p : Pos g) :
    walk log g p = walk log' g p := by
  cases h : walk log g p with
  | some a => exact (walk_mono (fun e he => (same e).mp he) g p a h).symm
  | none =>
    cases h' : walk log' g p with
    | none => rfl
    | some a => rw [walk_mono (fun e he => (same e).mpr he) g p a h'] at h; cases h

/-- The value of the experiment of `g` with `n` queries left and the log `log`, for a counted
path whose result is in `E`. -/
noncomputable def restoreValue (g : Game α) (E : α → Prop) (n : ℕ) (log : Log α) : ℝ :=
  value (restore g n log) fun res => ∃ a, res = some a ∧ E a

theorem restoreValue_nonneg (g : Game α) (E : α → Prop) (n : ℕ) (log : Log α) :
    0 ≤ restoreValue g E n log :=
  value_nonneg _ _

theorem restoreValue_succ (g : Game α) (E : α → Prop) (n : ℕ) (log : Log α) :
    restoreValue g E (n + 1) log =
      ⨆ p : Pos g, value (answer (fun log' => restore g n log') log (Pos.node g p))
        fun res => ∃ a, res = some a ∧ E a :=
  rfl

/-- The value depends on the entries of the log and not on their order. -/
theorem restoreValue_congr (g : Game α) (E : α → Prop) (n : ℕ) :
    ∀ {log log' : Log α}, (∀ e, e ∈ log ↔ e ∈ log') →
      restoreValue g E n log = restoreValue g E n log' := by
  induction n with
  | zero =>
    intro log log' same
    have : restore g 0 log = restore g 0 log' := by
      simp only [restore]
      exact congrArg _ (funext fun p => congrArg Game.pure (walk_congr same g p))
    rw [restoreValue, this, restoreValue]
  | succ n ih =>
    intro log log' same
    rw [restoreValue_succ, restoreValue_succ]
    refine congrArg _ (funext fun p => ?_)
    generalize Pos.node g p = node
    cases node with
    | pure b => exact ih same
    | recv M next => exact ih same
    | draw C bad next =>
      refine Finset.expect_congr rfl fun c _ => ih fun e => ?_
      simp only [List.mem_cons, same e]

/-- One query at a draw of the game averages the value over its coin. -/
theorem expect_restoreValue_le (g : Game α) (E : α → Prop) (n : ℕ) (log : Log α) {C : Type}
    [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α} {p : Pos g}
    (node : Pos.node g p = .draw C bad next) :
    𝔼 c, restoreValue g E n ((Game.draw C bad next, next c) :: log) ≤
      restoreValue g E (n + 1) log := by
  rw [restoreValue_succ]
  refine le_of_eq_of_le ?_ (le_ciSup (bddAbove_value _ _) p)
  rw [node]
  rfl

theorem exists_pos_node_pure (g : Game α) : ∃ (p : Pos g) (a : α), Pos.node g p = .pure a := by
  induction g with
  | pure a => exact ⟨(), a, rfl⟩
  | draw C bad next ih =>
    obtain ⟨p, a, hp⟩ := ih (Classical.arbitrary C)
    exact ⟨some ⟨_, p⟩, a, hp⟩
  | recv M next ih =>
    obtain ⟨p, a, hp⟩ := ih (Classical.arbitrary M)
    exact ⟨some ⟨_, p⟩, a, hp⟩

/-- A query left unused costs nothing. -/
theorem restoreValue_le_succ (g : Game α) (E : α → Prop) (n : ℕ) (log : Log α) :
    restoreValue g E n log ≤ restoreValue g E (n + 1) log := by
  obtain ⟨p, a, hp⟩ := exists_pos_node_pure g
  rw [restoreValue_succ]
  refine le_of_eq_of_le ?_ (le_ciSup (bddAbove_value _ _) p)
  rw [hp]
  rfl

/-- The value is one when the log already counts a path whose result is in `E`. -/
theorem one_le_restoreValue (g : Game α) (E : α → Prop) (n : ℕ) {log : Log α} {p : Pos g} {a : α}
    (walked : walk log g p = some a) (inE : E a) : 1 ≤ restoreValue g E n log := by
  induction n with
  | zero =>
    refine le_of_eq_of_le ?_ (le_ciSup (bddAbove_value _ _) p)
    simp only [value]
    rw [ite_eq_left ⟨a, walked, inE⟩]
  | succ n ih => exact ih.trans (restoreValue_le_succ g E n log)

theorem Pos.finite {g : Game α} (finite : FiniteRecv g) : Finite (Pos g) := by
  induction g with
  | pure a => exact inferInstanceAs (Finite Unit)
  | draw C bad next ih =>
    have := fun c => ih c (finite c)
    exact inferInstanceAs (Finite (Option (Σ c : C, Pos (next c))))
  | recv M next ih =>
    have := finite.1
    have := fun m => ih m (finite.2 m)
    exact inferInstanceAs (Finite (Option (Σ m : M, Pos (next m))))

theorem finiteRecv_restore (g : Game α) (finite : Finite (Pos g)) :
    ∀ (n : ℕ) (log : Log α), FiniteRecv (restore g n log) := by
  intro n
  induction n with
  | zero => exact fun log => ⟨finite, fun _ => trivial⟩
  | succ n ih =>
    intro log
    refine ⟨finite, fun p => ?_⟩
    show FiniteRecv (answer (fun log' => restore g n log') log (Pos.node g p))
    generalize Pos.node g p = node
    cases node with
    | pure b => exact ih log
    | recv M next => exact ih log
    | draw C bad next => exact fun c => ih _

/-- **The best strategy of the experiment.** On a game whose message types are finite, one
strategy wins the experiment with `n` queries with probability `restoreValue g E n log`. -/
theorem prob_greedy_restore {g : Game α} (finite : FiniteRecv g) (E : α → Prop) (n : ℕ)
    (log : Log α) :
    prob (greedy fun res => ∃ a, res = some a ∧ E a) (restore g n log)
        (fun res => ∃ a, res = some a ∧ E a) =
      restoreValue g E n log :=
  prob_greedy _ (finiteRecv_restore g (Pos.finite finite) n log)

end ProtogaLattice.Compression.Game
