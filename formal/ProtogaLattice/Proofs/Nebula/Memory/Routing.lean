import Mathlib.Algebra.Field.Basic
import Mathlib.Data.List.Induction
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.Multiset.ZeroCons

/-!
# Waksman routing for exact memory

The switch equations impose the straight or crossed choice over a field. To find
compatible switch choices for two lists, remove the first input pair. If its wires
meet distinct output pairs, their partners form a pair in the reduced problem.
For odd widths, a dummy wire pairs with the final wire during this argument.
-/

namespace ProtogaLattice.Protocols.Memory.Unified

variable {K : Type} [Field K]

inductive Routed : List K → List K → Prop
  | nil : Routed [] []
  | wire (x : K) {xs ys} : Routed xs ys → Routed (x :: xs) (x :: ys)
  | gate (a b x y : K) (tail : List K) :
      (x - a) * (x - b) = 0 → x + y = a + b → Routed (a :: b :: tail) (x :: y :: tail)
  | seq {xs ys zs} : Routed xs ys → Routed ys zs → Routed xs zs

theorem route_iff {xs ys : List K} : Routed xs ys ↔ xs.Perm ys := by
  constructor
  · intro r
    induction r with
    | nil => exact .nil
    | wire x _ ih => exact ih.cons x
    | gate a b x y tail root total =>
      rcases mul_eq_zero.mp root with h | h
      · have := sub_eq_zero.mp h
        subst x
        rw [add_left_cancel total]
      · have := sub_eq_zero.mp h
        subst x
        rw [add_comm a b] at total
        rw [add_left_cancel total]
        exact .swap _ _ _
    | seq _ _ i j => exact i.trans j
  · intro perm
    induction perm with
    | nil => exact .nil
    | cons x _ ih => exact .wire x ih
    | swap a b t => exact .gate _ _ _ _ _ (by simp) (add_comm _ _)
    | trans _ _ i j => exact .seq i j

/-- A switch layer splits adjacent pairs between two children. The last wire of
an odd layer goes to the top child. With `bypassLast = true`, the last pair of
an even layer goes straight through. -/
inductive Layer : Bool → List K → List K → List K → Prop
  | empty {bypassLast : Bool} : Layer bypassLast [] [] []
  | odd {bypassLast : Bool} (a : K) : Layer bypassLast [a] [a] []
  | bypass (a b : K) : Layer true [a, b] [a] [b]
  | pair {bypassLast : Bool} (a b x y : K) {tail top bottom : List K} :
      (bypassLast = true → tail ≠ []) →
      (x - a) * (x - b) = 0 → x + y = a + b → Layer bypassLast tail top bottom →
      Layer bypassLast (a :: b :: tail) (x :: top) (y :: bottom)

theorem layer_perm {bypassLast : Bool} {a u v : List K}
    (l : Layer bypassLast a u v) : a.Perm (u ++ v) := by
  induction l with
  | empty => exact .nil
  | odd | bypass => exact List.Perm.refl _
  | @pair _ a b x y tail top bottom _ root sum _ ih =>
    have sw := route_iff.mp (Routed.gate a b x y tail root sum)
    exact sw.trans (((ih.cons y).trans (List.perm_middle.symm)).cons x)

inductive Network : List K → List K → Prop
  | direct (xs : List K) : xs.length ≤ 1 → Network xs xs
  | split {xs ys a b c d : List K} :
      2 ≤ xs.length → Layer false xs a b → Network a c → Network b d →
      Layer true ys c d → Network xs ys

theorem network_sound {xs ys : List K} (h : Network xs ys) : Routed xs ys := by
  apply route_iff.mpr
  induction h with
  | direct => exact .refl _
  | split _ input _ _ output left right =>
    exact (layer_perm input).trans ((left.append right).trans (layer_perm output).symm)

theorem gate_reverse {a b x y : K} (h : (x - a) * (x - b) = 0) (s : x + y = a + b) :
    (a - x) * (a - y) = 0 ∧ a + b = x + y := by
  refine ⟨?_, s.symm⟩
  rcases mul_eq_zero.mp h with e | e
  · rw [sub_eq_zero.mp e, sub_self, zero_mul]
  · rw [sub_eq_zero.mp e, add_comm a b] at s
    rw [add_left_cancel s, sub_self, mul_zero]


private inductive Choice {α : Type} : List (α × α) → List α → List α → Prop
  | nil : Choice [] [] []
  | cons (crossed : Bool) {a b : α} {ps : List (α × α)} {u v : List α} :
      Choice ps u v →
      Choice ((a, b) :: ps) ((if crossed then b else a) :: u) ((if crossed then a else b) :: v)

private def contents {α : Type} : List (α × α) → Multiset α
  | [] => 0
  | (a, b) :: ps => a ::ₘ b ::ₘ contents ps

private inductive PairReorder {α : Type} : List (α × α) → List (α × α) → Prop
  | refl (ps) : PairReorder ps ps
  | cons (p) {ps qs} : PairReorder ps qs → PairReorder (p :: ps) (p :: qs)
  | swap (p q) (ps) : PairReorder (p :: q :: ps) (q :: p :: ps)
  | flip (a b : α) (ps) : PairReorder ((a, b) :: ps) ((b, a) :: ps)
  | trans {ps qs rs} : PairReorder ps qs → PairReorder qs rs → PairReorder ps rs

private theorem PairReorder.symm {α : Type} {ps qs : List (α × α)} (h : PairReorder ps qs) :
    PairReorder qs ps := by
  induction h with
  | refl ps => exact .refl ps
  | cons p _ ih => exact .cons p ih
  | swap p q ps => exact .swap q p ps
  | flip a b ps => exact .flip b a ps
  | trans _ _ left right => exact .trans right left

private theorem PairReorder.contents_eq {α : Type} {ps qs : List (α × α)}
    (h : PairReorder ps qs) : contents ps = contents qs := by
  induction h with
  | refl => rfl
  | cons p _ ih =>
    rcases p with ⟨a, b⟩
    simp [contents, ih]
  | swap p q ps =>
    rcases p with ⟨a, b⟩
    rcases q with ⟨c, d⟩
    simp only [contents]
    calc
      _ = a ::ₘ c ::ₘ b ::ₘ d ::ₘ contents ps := by rw [Multiset.cons_swap b c]
      _ = c ::ₘ a ::ₘ b ::ₘ d ::ₘ contents ps := Multiset.cons_swap _ _ _
      _ = c ::ₘ a ::ₘ d ::ₘ b ::ₘ contents ps := by rw [Multiset.cons_swap b d]
      _ = c ::ₘ d ::ₘ a ::ₘ b ::ₘ contents ps := by rw [Multiset.cons_swap a d]
  | flip => exact Multiset.cons_swap _ _ _
  | trans _ _ left right => exact left.trans right

private theorem PairReorder.transfer {α : Type} {ps qs : List (α × α)}
    (h : PairReorder ps qs) {u v : List α} (choice : Choice ps u v) :
    ∃ x y, Choice qs x y ∧ (u : Multiset α) = x ∧ (v : Multiset α) = y := by
  induction h generalizing u v with
  | refl => exact ⟨u, v, choice, rfl, rfl⟩
  | cons p _ ih =>
    rcases p with ⟨a, b⟩
    cases choice with
    | cons crossed tail =>
      obtain ⟨x, y, tail', left, right⟩ := ih tail
      exact ⟨_, _, .cons crossed tail', congrArg (Multiset.cons _) left,
        congrArg (Multiset.cons _) right⟩
  | swap p q ps =>
    rcases p with ⟨a, b⟩
    rcases q with ⟨c, d⟩
    cases choice with
    | cons first tail =>
      cases tail with
      | cons second rest =>
        exact ⟨_, _, .cons second (.cons first rest), Multiset.coe_eq_coe.mpr (.swap _ _ _),
          Multiset.coe_eq_coe.mpr (.swap _ _ _)⟩
  | flip a b ps =>
    cases choice with
    | cons crossed tail =>
      cases crossed
      · exact ⟨_, _, .cons true tail, rfl, rfl⟩
      · exact ⟨_, _, .cons false tail, rfl, rfl⟩
  | trans _ _ left right =>
    obtain ⟨x, y, choice', h₁, h₂⟩ := left choice
    obtain ⟨z, w, choice'', h₃, h₄⟩ := right choice'
    exact ⟨z, w, choice'', h₁.trans h₃, h₂.trans h₄⟩

private theorem extract_pair {α : Type} {a : α} {ps : List (α × α)}
    (h : a ∈ contents ps) : ∃ b qs, PairReorder ps ((a, b) :: qs) := by
  induction ps with
  | nil => simp [contents] at h
  | cons p ps ih =>
    rcases p with ⟨b, c⟩
    simp only [contents, Multiset.mem_cons] at h
    rcases h with rfl | rfl | tail
    · exact ⟨c, ps, .refl _⟩
    · exact ⟨b, ps, .flip _ _ _⟩
    · obtain ⟨d, qs, moved⟩ := ih tail
      exact ⟨d, (b, c) :: qs, (PairReorder.cons (b, c) moved).trans (.swap _ _ _)⟩

private theorem common_choice {α : Type} {ps qs : List (α × α)}
    (h : contents ps = contents qs) :
    ∃ u v x y, Choice ps u v ∧ Choice qs x y ∧
      (u : Multiset α) = x ∧ (v : Multiset α) = y := by
  induction ps generalizing qs with
  | nil =>
    cases qs with
    | nil => exact ⟨[], [], [], [], .nil, .nil, rfl, rfl⟩
    | cons p qs =>
      rcases p with ⟨a, b⟩
      simp [contents] at h
  | cons p ps ih =>
    rcases p with ⟨a, b⟩
    have containsA : a ∈ contents qs := by
      rw [← h]
      simp [contents]
    obtain ⟨c, qs', moved⟩ := extract_pair containsA
    have htail : b ::ₘ contents ps = c ::ₘ contents qs' := by
      have equal := h.trans moved.contents_eq
      exact (Multiset.cons_inj_right a).mp equal
    by_cases same : b = c
    · subst c
      obtain ⟨u, v, x, y, input, output, left, right⟩ :=
        ih ((Multiset.cons_inj_right b).mp htail)
      obtain ⟨x', y', output', hx, hy⟩ :=
        moved.symm.transfer (Choice.cons (a := a) (b := b) false output)
      exact ⟨a :: u, b :: v, x', y', .cons false input, output',
        (congrArg (Multiset.cons a) left).trans hx, (congrArg (Multiset.cons b) right).trans hy⟩
    · have containsB : b ∈ contents qs' := by
        have : b ∈ c ::ₘ contents qs' := htail ▸ Multiset.mem_cons_self _ _
        exact (Multiset.mem_cons.mp this).resolve_left same
      obtain ⟨d, qs'', moved'⟩ := extract_pair containsB
      have reduced : contents ps = contents ((c, d) :: qs'') := by
        apply (Multiset.cons_inj_right b).mp
        calc
          b ::ₘ contents ps = c ::ₘ contents qs' := htail
          _ = c ::ₘ b ::ₘ d ::ₘ contents qs'' := congrArg (Multiset.cons c) moved'.contents_eq
          _ = b ::ₘ contents ((c, d) :: qs'') := Multiset.cons_swap _ _ _
      obtain ⟨u, v, x, y, input, output, left, right⟩ := ih reduced
      have reorder := moved.trans (PairReorder.cons (a, c) moved')
      cases output with
      | cons crossed tail =>
        cases crossed
        · obtain ⟨x', y', output', hx, hy⟩ := reorder.symm.transfer
            (Choice.cons true (Choice.cons false tail))
          have topSwap := (congrArg (Multiset.cons b) left).trans
            (Multiset.coe_eq_coe.mpr (.swap _ _ _))
          exact ⟨b :: u, a :: v, x', y', .cons true input, output',
            topSwap.trans hx, (congrArg (Multiset.cons a) right).trans hy⟩
        · obtain ⟨x', y', output', hx, hy⟩ := reorder.symm.transfer
            (Choice.cons false (Choice.cons true tail))
          have bottomSwap := (congrArg (Multiset.cons b) right).trans
            (Multiset.coe_eq_coe.mpr (.swap _ _ _))
          exact ⟨a :: u, b :: v, x', y', .cons false input, output',
            (congrArg (Multiset.cons a) left).trans hx, bottomSwap.trans hy⟩


private def pairedWires {α : Type} : List α → List (Option α × Option α)
  | [] => []
  | [a] => [(some a, none)]
  | a :: b :: xs => (some a, some b) :: pairedWires xs

private theorem pairedWires_contents {α : Type} (xs : List α) :
    contents (pairedWires xs) =
      ↑(xs.map some ++ (if xs.length % 2 = 0 then [] else [none]) : List (Option α)) := by
  induction xs using List.twoStepInduction with
  | nil => rfl
  | singleton a => rfl
  | cons_cons a b xs ih =>
    have parity : (xs.length + 1 + 1) % 2 = xs.length % 2 := by omega
    simp only [pairedWires, contents, List.length_cons, parity, List.map_cons, List.cons_append, ih,
      Multiset.cons_coe]

private theorem Layer.addPair {bypassLast : Bool} {a b : K} {xs u v : List K} (crossed : Bool)
    (shape : bypassLast = true → xs ≠ []) (tail : Layer bypassLast xs u v) :
    Layer bypassLast (a :: b :: xs) ((if crossed then b else a) :: u)
      ((if crossed then a else b) :: v) := by
  cases crossed
  · exact .pair _ _ _ _ shape (by simp) rfl tail
  · exact .pair _ _ _ _ shape (by simp) (add_comm _ _) tail

private theorem input_layer {xs : List K} {u v : List (Option K)}
    (choice : Choice (pairedWires xs) u v) (top : none ∉ u) :
    Layer false xs (u.filterMap id) (v.filterMap id) := by
  induction xs using List.twoStepInduction generalizing u v with
  | nil =>
    cases choice
    exact .empty
  | singleton a =>
    cases choice with
    | cons crossed tail =>
      cases tail
      cases crossed
      · exact .odd a
      · simp at top
  | cons_cons a b xs ih =>
    cases choice with
    | cons crossed tail =>
      have next := ih tail (fun h => top (List.mem_cons_of_mem _ h))
      have step (crossed : Bool) := next.addPair (a := a) (b := b) crossed (by simp)
      cases crossed
      · exact step false
      · exact step true

private theorem output_layer {xs : List K} {u v : List (Option K)}
    (choice : Choice (pairedWires xs) u v) :
    (none ∉ u ∧ Layer true xs (u.filterMap id) (v.filterMap id)) ∨
    (none ∉ v ∧ Layer true xs (v.filterMap id) (u.filterMap id)) := by
  induction xs using List.twoStepInduction generalizing u v with
  | nil =>
    cases choice
    exact Or.inl ⟨by simp, .empty⟩
  | singleton a =>
    cases choice with
    | cons crossed tail =>
      cases tail
      cases crossed
      · exact Or.inl ⟨by simp, .odd a⟩
      · exact Or.inr ⟨by simp, .odd a⟩
  | cons_cons a b xs ih =>
    cases choice with
    | cons crossed tail =>
      by_cases shape : xs = []
      · subst xs
        cases tail
        cases crossed
        · exact Or.inl ⟨by simp, .bypass a b⟩
        · exact Or.inr ⟨by simp, .bypass a b⟩
      · rcases ih tail with ⟨hu, output⟩ | ⟨hv, output⟩
        · cases crossed
          · exact Or.inl ⟨by simpa using hu, output.addPair false (fun _ => shape)⟩
          · exact Or.inl ⟨by simpa using hu, output.addPair true (fun _ => shape)⟩
        · cases crossed
          · exact Or.inr ⟨by simpa using hv, output.addPair true (fun _ => shape)⟩
          · exact Or.inr ⟨by simpa using hv, output.addPair false (fun _ => shape)⟩

private theorem Choice.swap {α : Type} {ps : List (α × α)} {u v : List α}
    (choice : Choice ps u v) : Choice ps v u := by
  induction choice with
  | nil => exact .nil
  | cons crossed _ ih =>
    cases crossed
    · exact .cons true ih
    · exact .cons false ih

private theorem split_perm {xs ys : List K} (h : xs.Perm ys) :
    ∃ a b c d, Layer false xs a b ∧ a.Perm c ∧ b.Perm d ∧ Layer true ys c d := by
  have wires : contents (pairedWires xs) = contents (pairedWires ys) := by
    rw [pairedWires_contents, pairedWires_contents, h.length_eq]
    exact Multiset.coe_eq_coe.mpr ((h.map some).append_right _)
  obtain ⟨u, v, x, y, input, output, h₁, h₂⟩ := common_choice wires
  have left : u.Perm x := Multiset.coe_eq_coe.mp h₁
  have right : v.Perm y := Multiset.coe_eq_coe.mp h₂
  rcases output_layer output with ⟨top, output'⟩ | ⟨top, output'⟩
  · exact ⟨_, _, _, _, input_layer input (fun m => top (left.mem_iff.mp m)),
      left.filterMap id, right.filterMap id, output'⟩
  · exact ⟨_, _, _, _, input_layer input.swap (fun m => top (right.mem_iff.mp m)),
      right.filterMap id, left.filterMap id, output'⟩

/-- Every permutation of the inputs has a routing through the fixed Waksman topology. -/
theorem network_complete {xs ys : List K} (h : xs.Perm ys) : Network xs ys := by
  by_cases small : xs.length ≤ 1
  · cases xs with
    | nil =>
      rw [List.nil_perm.mp h]
      exact .direct [] (by simp)
    | cons x xs =>
      cases xs with
      | nil =>
        rw [h.symm.eq_singleton]
        exact .direct [x] (by simp)
      | cons y xs => simp at small
  · have large : 2 ≤ xs.length := by omega
    obtain ⟨a, b, c, d, input, left, right, output⟩ := split_perm h
    obtain ⟨apos, bpos⟩ : 0 < a.length ∧ 0 < b.length := by
      cases input with
      | empty => simp at large
      | odd => simp at large
      | pair => simp
    have len : xs.length = a.length + b.length := by
      simpa using (layer_perm input).length_eq
    exact .split large input (network_complete left) (network_complete right) output
termination_by xs.length
decreasing_by all_goals omega

end ProtogaLattice.Protocols.Memory.Unified
