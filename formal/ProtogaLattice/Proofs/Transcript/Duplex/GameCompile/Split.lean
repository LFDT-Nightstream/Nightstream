import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Node
import Mathlib.Algebra.BigOperators.Expect
import Mathlib.Algebra.Order.BigOperators.Expect

/-!
# A challenge read over several permutation answers

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

Chiesa and Orrù (ePrint 2025/536, Section 5.5) let the simulator ask the state-restoration game
for a challenge at the first permutation query of a squeeze and hand out its rates one query at a
time. A challenge longer than the rate is here a draw that is pending: the elements read so far,
and the number still to read. The value of a state with pending draws is the average, over the
elements still to read, of the value with their draws logged, so reading one more rate of a
pending draw keeps the average.

* `expect_comp_of_regular`: a regular decoding of a uniform vector is a uniform challenge.
  `expect_ofFn_append`, `expect_ofFn_take`, `expect_block`: a uniform vector is two uniform
  vectors, its prefix is uniform, and the rate of a uniform state is uniform.
* `PendingDraw`: a draw, the elements read for it, the number left, and the state whose permutation
  answer holds the next ones. `pendValue g E n ps log`: the average of `restoreValue` over the
  completions of the pending draws `ps`.
* `advance`: one permutation answer for a pending draw: it logs the draw if the answer completes
  it and keeps it pending with one more rate otherwise. `expect_pendValue_advance`: the average
  over the answer is the average over the pending draw's completion.
* `pendValue_erase`: a pending draw may be completed first. `expect_edge_le`: a draw of a node
  that the log reaches, read whole from uniform elements, costs one query of the experiment.
-/

namespace ProtogaLattice.Compression.Game

open Finset
open scoped BigOperators
open ProtogaLattice.RoK

variable {α : Type} {F : Type}

section Expect

/-- A regular map of a uniform element is uniform. -/
theorem expect_comp_of_regular {X C : Type} [Fintype X] [Fintype C] [Nonempty X] {dec : X → C}
    (regular : Regular dec) (f : C → ℝ) : 𝔼 x, f (dec x) = 𝔼 c, f c := by
  classical
  have fiber : ∀ c, #{x | dec x = c} = #{x | dec x = dec (Classical.arbitrary X)} := by
    intro c
    have := regular c (dec (Classical.arbitrary X))
    rwa [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Fintype.card_subtype,
      Fintype.card_subtype] at this
  have positive : 0 < #{x | dec x = dec (Classical.arbitrary X)} :=
    card_pos.mpr ⟨Classical.arbitrary X, by simp⟩
  generalize #{x | dec x = dec (Classical.arbitrary X)} = k at fiber positive
  have sum : ∑ x, f (dec x) = k * ∑ c, f c := by
    rw [← Finset.sum_fiberwise univ dec, Finset.mul_sum]
    refine sum_congr rfl fun c _ => ?_
    have const : ∀ x ∈ univ.filter (dec · = c), f (dec x) = f c := fun x hx => by
      rw [(mem_filter.mp hx).2]
    rw [sum_congr rfl const, sum_const, nsmul_eq_mul, fiber c]
  have card : (Fintype.card X : ℝ) = k * Fintype.card C := by
    have split : Fintype.card X = ∑ c : C, #{x | dec x = c} := by
      rw [← card_univ]
      exact card_eq_sum_card_fiberwise fun x _ => mem_univ _
    rw [split, sum_congr rfl fun c _ => fiber c, sum_const, card_univ, smul_eq_mul]
    push_cast
    ring
  have : Nonempty C := ⟨dec (Classical.arbitrary X)⟩
  have kne : (k : ℝ) ≠ 0 := by exact_mod_cast positive.ne'
  have cne : (Fintype.card C : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [expect_eq_sum_div_card, expect_eq_sum_div_card, card_univ, card_univ, sum, card]
  field_simp

variable [Fintype F]

/-- A uniform vector of `a + b` elements is a uniform vector of `a` and one of `b`. -/
theorem expect_ofFn_append (a b : ℕ) (f : List F → ℝ) :
    𝔼 w : Fin (a + b) → F, f (List.ofFn w) =
      𝔼 u : Fin a → F, 𝔼 v : Fin b → F, f (List.ofFn u ++ List.ofFn v) := by
  rw [← Finset.expect_product' univ univ fun (u : Fin a → F) (v : Fin b → F) =>
    f (List.ofFn u ++ List.ofFn v)]
  symm
  exact Fintype.expect_equiv (Fin.appendEquiv a b) _ _ fun p => by
    simp [Fin.appendEquiv, List.ofFn_fin_append]

theorem expect_ofFn_cast {n m : ℕ} (same : n = m) (f : List F → ℝ) :
    𝔼 w : Fin n → F, f (List.ofFn w) = 𝔼 w : Fin m → F, f (List.ofFn w) := by
  subst same
  rfl

/-- The first `m` elements of a uniform vector are a uniform vector. -/
theorem expect_ofFn_take [Nonempty F] {m n : ℕ} (le : m ≤ n) (f : List F → ℝ) :
    𝔼 v : Fin n → F, f ((List.ofFn v).take m) = 𝔼 w : Fin m → F, f (List.ofFn w) := by
  refine (expect_ofFn_cast (show n = m + (n - m) by omega) fun l => f (l.take m)).trans ?_
  refine (expect_ofFn_append m (n - m) fun l => f (l.take m)).trans ?_
  refine expect_congr rfl fun u _ => ?_
  have left : ∀ v : Fin (n - m) → F, f ((List.ofFn u ++ List.ofFn v).take m) = f (List.ofFn u) :=
    fun v => by rw [List.take_left' (List.length_ofFn (f := u))]
  rw [expect_congr rfl fun v _ => left v, Fintype.expect_const]

/-- The rate of a uniform state is a uniform vector. -/
theorem expect_block [Nonempty F] {r c : ℕ} (f : (Fin r → F) → ℝ) :
    𝔼 u : Block F r c, f u.1 = 𝔼 v : Fin r → F, f v := by
  rw [← univ_product_univ, Finset.expect_product' univ univ fun (v : Fin r → F) _ => f v]
  exact expect_congr rfl fun v _ => Fintype.expect_const _

end Expect

theorem vecOf_ofFn [Zero F] {len : ℕ} (w : Fin len → F) : vecOf len (List.ofFn w) = w := by
  funext i
  simp [vecOf]

/-- A draw that the simulation has read in part: its node, the elements read, the number of
elements left, and the state whose permutation answer holds the next ones. -/
structure PendingDraw (α F : Type) (r c : ℕ) where
  /-- The draw and its codec. -/
  node : Node α F
  /-- The elements read so far. -/
  got : List F
  /-- The number of elements still to read. -/
  rem : ℕ
  /-- The state whose permutation answer holds the next elements. -/
  key : Block F r c

section Value

variable [Zero F] [Fintype F] {r c : ℕ}

/-- The draw of a pending node whose remaining elements are `w`, as an entry of the log. -/
def PendingDraw.edge (p : PendingDraw α F r c) (w : List F) : Game α × Game α :=
  (p.node.1, childOf p.node.1 p.node.2 (p.got ++ w))

/-- The value of the experiment with the pending draws `ps`: the average, over uniform elements
for the rest of each, of the value with their draws logged. -/
noncomputable def pendValue (g : Game α) (E : α → Prop) (n : ℕ) :
    List (PendingDraw α F r c) → Log α → ℝ
  | [], log => restoreValue g E n log
  | p :: ps, log => 𝔼 w : Fin p.rem → F, pendValue g E n ps (p.edge (List.ofFn w) :: log)

variable (g : Game α) (E : α → Prop) (n : ℕ)

theorem pendValue_nonneg :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α), 0 ≤ pendValue g E n ps log
  | [], log => restoreValue_nonneg g E n log
  | _ :: ps, _ => expect_nonneg fun _ _ => pendValue_nonneg ps _

theorem pendValue_congr :
    ∀ (ps : List (PendingDraw α F r c)) {log log' : Log α}, (∀ e, e ∈ log ↔ e ∈ log') →
      pendValue g E n ps log = pendValue g E n ps log'
  | [], _, _, same => restoreValue_congr g E n same
  | _ :: ps, _, _, same =>
    expect_congr rfl fun _ _ => pendValue_congr ps fun e => by simp only [List.mem_cons, same e]

theorem pendValue_le_succ :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α),
      pendValue g E n ps log ≤ pendValue g E (n + 1) ps log
  | [], log => restoreValue_le_succ g E n log
  | _ :: ps, _ => expect_le_expect fun _ _ => pendValue_le_succ ps _

/-- The value is one when the log already counts a path whose result is in `E`. -/
theorem one_le_pendValue {a : α} (inE : E a) :
    ∀ (ps : List (PendingDraw α F r c)) {log : Log α} {p : Pos g}, walk log g p = some a →
      1 ≤ pendValue g E n ps log
  | [], _, _, walked => one_le_restoreValue g E n walked inE
  | _ :: ps, _, _, walked =>
    le_expect univ_nonempty fun _ _ => one_le_pendValue inE ps
      (walk_mono (fun _ he => List.mem_cons_of_mem _ he) g _ a walked)

/-- An average of logged entries that costs one query without pending draws costs one query with
them. -/
theorem expect_pendValue_cons_le {ι : Type} [Fintype ι] [Nonempty ι] (e : ι → Game α × Game α)
    (base : ∀ log, 𝔼 i, restoreValue g E n (e i :: log) ≤ restoreValue g E (n + 1) log) :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α),
      𝔼 i, pendValue g E n ps (e i :: log) ≤ pendValue g E (n + 1) ps log
  | [], log => base log
  | p :: ps, log => by
    simp only [pendValue]
    rw [expect_comm]
    refine expect_le_expect fun w _ => ?_
    refine le_of_eq_of_le (expect_congr rfl fun i _ => ?_)
      (expect_pendValue_cons_le e base ps (p.edge (List.ofFn w) :: log))
    exact pendValue_congr g E n ps fun x => by
      simp only [List.mem_cons]
      tauto

open Classical in
/-- A pending draw may be completed first. -/
theorem pendValue_erase (p : PendingDraw α F r c) :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α), p ∈ ps →
      pendValue g E n ps log =
        𝔼 w : Fin p.rem → F, pendValue g E n (ps.erase p) (p.edge (List.ofFn w) :: log)
  | [], _, mem => absurd mem List.not_mem_nil
  | q :: ps, log, mem => by
    by_cases same : q = p
    · subst same
      rw [List.erase_cons_head]
      rfl
    · have tail : p ∈ ps := (List.mem_cons.mp mem).resolve_left fun h => same h.symm
      rw [List.erase_cons_tail (by simpa using same)]
      simp only [pendValue]
      rw [expect_comm]
      refine expect_congr rfl fun v _ => ?_
      rw [pendValue_erase p ps _ tail]
      refine expect_congr rfl fun w _ => ?_
      exact pendValue_congr g E n _ fun x => by
        simp only [List.mem_cons]
        tauto

/-- One permutation answer for a pending draw: if its rate holds the rest of the draw, the draw
is logged; otherwise the draw stays pending with the rate read, at the answer. -/
def advance (p : PendingDraw α F r c) (u : Block F r c) (ps : List (PendingDraw α F r c))
    (log : Log α) : Log α × List (PendingDraw α F r c) :=
  if p.rem ≤ r then (p.edge ((List.ofFn u.1).take p.rem) :: log, ps)
  else (log, ⟨p.node, p.got ++ List.ofFn u.1, p.rem - r, u⟩ :: ps)

/-- **One more rate keeps the average.** The value after a uniform answer for a pending draw,
averaged over the answer, is the value averaged over the rest of the draw. -/
theorem expect_pendValue_advance (p : PendingDraw α F r c) (ps : List (PendingDraw α F r c))
    (log : Log α) :
    𝔼 u : Block F r c, pendValue g E n (advance p u ps log).2 (advance p u ps log).1 =
      𝔼 w : Fin p.rem → F, pendValue g E n ps (p.edge (List.ofFn w) :: log) := by
  by_cases le : p.rem ≤ r
  · simp only [advance, le, ↓reduceIte]
    rw [expect_block fun v => pendValue g E n ps (p.edge ((List.ofFn v).take p.rem) :: log)]
    exact expect_ofFn_take le fun l => pendValue g E n ps (p.edge l :: log)
  · simp only [advance, le, ↓reduceIte, pendValue, PendingDraw.edge, List.append_assoc]
    rw [expect_block fun v => 𝔼 w : Fin (p.rem - r) → F,
      pendValue g E n ps
        ((p.node.1, childOf p.node.1 p.node.2 (p.got ++ (List.ofFn v ++ List.ofFn w))) :: log),
      ← expect_ofFn_append r (p.rem - r) fun l =>
        pendValue g E n ps ((p.node.1, childOf p.node.1 p.node.2 (p.got ++ l)) :: log)]
    exact expect_ofFn_cast (show r + (p.rem - r) = p.rem by omega) fun l =>
      pendValue g E n ps ((p.node.1, childOf p.node.1 p.node.2 (p.got ++ l)) :: log)

/-- **A whole draw costs one query.** At a draw that the log reaches, the value with the draw
logged, averaged over uniform elements for it, is at most the value with one more query. -/
theorem expect_edge_le {K : Node α F} {len : ℕ} (isDraw : drawLen K.1 K.2 = some len)
    {log : Log α} (arrives : Arrives log g K.1) (ps : List (PendingDraw α F r c)) :
    𝔼 w : Fin len → F, pendValue g E n ps ((K.1, childOf K.1 K.2 (List.ofFn w)) :: log) ≤
      pendValue g E (n + 1) ps log := by
  obtain ⟨node, cod⟩ := K
  cases node with
  | pure a => cases isDraw
  | recv M next => cases isDraw
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod
    obtain rfl : len' = len := Option.some.inj isDraw
    obtain ⟨pos, node⟩ := arrives.exists_node
    simp only [childOf, vecOf_ofFn]
    rw [expect_comp_of_regular dec.2 fun c =>
      pendValue g E n ps ((Game.draw C bad next, next c) :: log)]
    exact expect_pendValue_cons_le g E n (fun c => (Game.draw C bad next, next c))
      (fun log' => expect_restoreValue_le g E n log' node) ps log

end Value

end ProtogaLattice.Compression.Game
