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
  `expect_ofFn_append`, `expect_block`: a uniform vector is two uniform vectors, and the rate of
  a uniform state is uniform.
* `PendingDraw`: a draw, the elements read for it, the number left, and the state whose permutation
  answer holds the next ones. `Value g`: what the proof uses of `restoreValue`, so that another
  value of the experiment can take its place. `pendValue V n ps log`: the average of `V` over the
  completions of the pending draws `ps`.
* `pendValue_erase`: a pending draw may be completed first. `expect_edge_le`: a draw of a node
  that the log reaches, read whole from uniform elements, costs one query of the experiment.
* `chain`: the draws that follow one another with no message between are read from one answer's
  rate while it lasts. From a node and the elements left, each draw that they hold whole is
  logged, and a draw that they hold in part is pending. `Along`: the nodes that whole draws lead
  to. `expect_chain_le`: after `k` draws of a run of at most `D`, the chain on uniform elements
  costs at most `D − k` queries.
* `advance`: one permutation answer for a pending draw: it keeps the draw pending with one more
  rate, or logs it and runs the chain on the rest of the rate.
  `expect_pendValue_advance_le`: the average over the answer is at most the average over the
  pending draw's completion with `D − 1` more queries.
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

/-- The rate of a uniform state is a uniform vector. -/
theorem expect_block [Nonempty F] {r c : ℕ} (f : (Fin r → F) → ℝ) :
    𝔼 u : Block F r c, f u.1 = 𝔼 v : Fin r → F, f v := by
  rw [← univ_product_univ, Finset.expect_product' univ univ fun (v : Fin r → F) _ => f v]
  exact expect_congr rfl fun v _ => Fintype.expect_const _

end Expect

theorem vecOf_ofFn [Zero F] {len : ℕ} (w : Fin len → F) : vecOf len (List.ofFn w) = w := by
  funext i
  simp [vecOf]

/-- **A value of the state-restoration experiment of `g`**: a number for each count of
restorations left and each log of answered draws, which is not negative, reads the entries of the
log and not their order, does not fall with one more restoration, and at a draw of the game is on
average over its coin at most the value with one more restoration. `restoreValue` is one
(`Value.ofEvent`), and so is the value of the provers that also query a permutation
(`Proofs.Transcript.Duplex.GameCompile.JointSound`). -/
structure Value (g : Game α) where
  /-- The value with `n` restorations left and the draws of the log answered. -/
  val : ℕ → Log α → ℝ
  nonneg : ∀ n log, 0 ≤ val n log
  congr : ∀ n {log log' : Log α}, (∀ e, e ∈ log ↔ e ∈ log') → val n log = val n log'
  le_succ : ∀ n log, val n log ≤ val (n + 1) log
  expect_le : ∀ n log {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α}
    {p : Pos g}, Pos.node g p = .draw C bad next →
      𝔼 c, val n ((Game.draw C bad next, next c) :: log) ≤ val (n + 1) log

/-- The value of the experiment for a counted path whose result is in `E`. -/
noncomputable def Value.ofEvent (g : Game α) (E : α → Prop) : Value g where
  val := restoreValue g E
  nonneg := restoreValue_nonneg g E
  congr n _ _ same := restoreValue_congr g E n same
  le_succ := restoreValue_le_succ g E
  expect_le n log _ _ _ _ _ _ node := expect_restoreValue_le g E n log node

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
noncomputable def pendValue {g : Game α} (V : Value g) (n : ℕ) :
    List (PendingDraw α F r c) → Log α → ℝ
  | [], log => V.val n log
  | p :: ps, log => 𝔼 w : Fin p.rem → F, pendValue V n ps (p.edge (List.ofFn w) :: log)

variable {g : Game α} (V : Value g) (n : ℕ)

theorem pendValue_nonneg :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α), 0 ≤ pendValue V n ps log
  | [], log => V.nonneg n log
  | _ :: ps, _ => expect_nonneg fun _ _ => pendValue_nonneg ps _

theorem pendValue_congr :
    ∀ (ps : List (PendingDraw α F r c)) {log log' : Log α}, (∀ e, e ∈ log ↔ e ∈ log') →
      pendValue V n ps log = pendValue V n ps log'
  | [], _, _, same => V.congr n same
  | _ :: ps, _, _, same =>
    expect_congr rfl fun _ _ => pendValue_congr ps fun e => by simp only [List.mem_cons, same e]

theorem pendValue_le_succ :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α),
      pendValue V n ps log ≤ pendValue V (n + 1) ps log
  | [], log => V.le_succ n log
  | _ :: ps, _ => expect_le_expect fun _ _ => pendValue_le_succ ps _

theorem pendValue_le_add (d : ℕ) (ps : List (PendingDraw α F r c)) (log : Log α) :
    pendValue V n ps log ≤ pendValue V (n + d) ps log := by
  induction d with
  | zero => exact le_rfl
  | succ d ih => exact ih.trans (pendValue_le_succ V (n + d) ps log)

theorem pendValue_mono {n' : ℕ} (le : n ≤ n') (ps : List (PendingDraw α F r c)) (log : Log α) :
    pendValue V n ps log ≤ pendValue V n' ps log := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le le
  exact pendValue_le_add V n d ps log

/-- A value that is at most another at every log is at most it with pending draws. -/
theorem pendValue_le_of_le {V' : Value g} {n' : ℕ} (le : ∀ log, V.val n log ≤ V'.val n' log) :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α),
      pendValue V n ps log ≤ pendValue V' n' ps log
  | [], log => le log
  | _ :: ps, _ => expect_le_expect fun _ _ => pendValue_le_of_le le ps _

/-- Values whose average is at most another at every log are on average at most it with pending
draws. -/
theorem expect_pendValue_le_of_expect {ι : Type} [Fintype ι] (W : ι → Value g) {V' : Value g}
    {n' : ℕ} (base : ∀ log, 𝔼 i, (W i).val n log ≤ V'.val n' log) :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α),
      𝔼 i, pendValue (W i) n ps log ≤ pendValue V' n' ps log
  | [], log => base log
  | p :: ps, log => by
    simp only [pendValue]
    rw [expect_comm]
    exact expect_le_expect fun w _ => expect_pendValue_le_of_expect W base ps _

/-- The value reads the node, the elements and the number left of each pending draw, and not its
state. -/
theorem pendValue_rekey :
    ∀ {ps qs : List (PendingDraw α F r c)},
      List.Forall₂ (fun p q => p.node = q.node ∧ p.got = q.got ∧ p.rem = q.rem) ps qs →
        ∀ log : Log α, pendValue V n ps log = pendValue V n qs log
  | _, _, .nil, _ => rfl
  | _, _, @List.Forall₂.cons _ _ _ p q ps qs same rest, log => by
    obtain ⟨node, got, rem, key⟩ := p
    obtain ⟨node', got', rem', key'⟩ := q
    obtain ⟨rfl, rfl, rfl⟩ : node = node' ∧ got = got' ∧ rem = rem' := same
    exact expect_congr rfl fun w _ => pendValue_rekey rest _

/-- The value with pending draws is one when the value is one at every log with the entries of
this one. -/
theorem one_le_pendValue :
    ∀ (ps : List (PendingDraw α F r c)) {log : Log α},
      (∀ log' : Log α, (∀ e ∈ log, e ∈ log') → 1 ≤ V.val n log') → 1 ≤ pendValue V n ps log
  | [], _, won => won _ fun _ he => he
  | _ :: ps, _, won =>
    le_expect univ_nonempty fun _ _ => one_le_pendValue ps fun log' sub =>
      won log' fun e he => sub e (List.mem_cons_of_mem _ he)

/-- An average of logged entries that costs one query without pending draws costs one query with
them. -/
theorem expect_pendValue_cons_le {ι : Type} [Fintype ι] [Nonempty ι] (e : ι → Game α × Game α)
    (base : ∀ log, 𝔼 i, V.val n (e i :: log) ≤ V.val (n + 1) log) :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α),
      𝔼 i, pendValue V n ps (e i :: log) ≤ pendValue V (n + 1) ps log
  | [], log => base log
  | p :: ps, log => by
    simp only [pendValue]
    rw [expect_comm]
    refine expect_le_expect fun w _ => ?_
    refine le_of_eq_of_le (expect_congr rfl fun i _ => ?_)
      (expect_pendValue_cons_le e base ps (p.edge (List.ofFn w) :: log))
    exact pendValue_congr V n ps fun x => by
      simp only [List.mem_cons]
      tauto

open Classical in
/-- A pending draw may be completed first. -/
theorem pendValue_erase (p : PendingDraw α F r c) :
    ∀ (ps : List (PendingDraw α F r c)) (log : Log α), p ∈ ps →
      pendValue V n ps log =
        𝔼 w : Fin p.rem → F, pendValue V n (ps.erase p) (p.edge (List.ofFn w) :: log)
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
      exact pendValue_congr V n _ fun x => by
        simp only [List.mem_cons]
        tauto

/-- **A whole draw costs one query.** At a draw that the log reaches, the value with the draw
logged, averaged over uniform elements for it, is at most the value with one more query. -/
theorem expect_edge_le {K : Node α F} {len : ℕ} (isDraw : drawLen K.1 K.2 = some len)
    {log : Log α} (arrives : Arrives log g K.1) (ps : List (PendingDraw α F r c)) :
    𝔼 w : Fin len → F, pendValue V n ps ((K.1, childOf K.1 K.2 (List.ofFn w)) :: log) ≤
      pendValue V (n + 1) ps log := by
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
      pendValue V n ps ((Game.draw C bad next, next c) :: log)]
    exact expect_pendValue_cons_le V n (fun c => (Game.draw C bad next, next c))
      (fun log' => V.expect_le n log' node) ps log

end Value

section Chain

variable [Zero F] {r c : ℕ}

/-- **The draws that the rest of an answer's rate holds.** From a node and the elements `v` of the
rate not yet read: a draw that `v` holds whole is logged and the next node reads what is left; a
draw that `v` holds in part is pending at the answer `key`; a draw at which nothing is left
waits for its own answer. -/
def chain : (g' : Game α) → Codec F g' → List F → Block F r c →
    Log α × List (PendingDraw α F r c) → Log α × List (PendingDraw α F r c)
  | draw C bad next, ⟨len, dec, cods⟩, v, key, x =>
    if len ≤ v.length then
      chain (next (dec.1 (vecOf len (v.take len)))) (cods (dec.1 (vecOf len (v.take len))))
        (v.drop len) key
        ((draw C bad next, next (dec.1 (vecOf len (v.take len)))) :: x.1, x.2)
    else if v.length = 0 then x
    else (x.1, ⟨⟨draw C bad next, ⟨len, dec, cods⟩⟩, v, len - v.length, key⟩ :: x.2)
  | pure _, _, _, _, x => x
  | recv _ _, _, _, _, x => x

/-- From the node `K` with the elements `v` left, whole draws lead to the node `K'` with the
elements `v'` left. -/
inductive Along : Node α F → List F → Node α F → List F → Prop
  | here (K : Node α F) (v : List F) : Along K v K v
  | step {K K' : Node α F} {v v' : List F} {len : ℕ} : drawLen K.1 K.2 = some len →
      len ≤ v.length → Along (childNode K.1 K.2 (v.take len)) (v.drop len) K' v' →
      Along K v K' v'

theorem Along.snoc {K K' : Node α F} {v v' : List F} (along : Along K v K' v') {len : ℕ}
    (isDraw : drawLen K'.1 K'.2 = some len) (le : len ≤ v'.length) :
    Along K v (childNode K'.1 K'.2 (v'.take len)) (v'.drop len) := by
  induction along with
  | here K v => exact .step isDraw le (.here _ _)
  | step d l _ ih => exact .step d l (ih isDraw le)

theorem chain_step {K : Node α F} {len : ℕ} (isDraw : drawLen K.1 K.2 = some len) {v : List F}
    (le : len ≤ v.length) (key : Block F r c) (x : Log α × List (PendingDraw α F r c)) :
    chain K.1 K.2 v key x =
      chain (childNode K.1 K.2 (v.take len)).1 (childNode K.1 K.2 (v.take len)).2 (v.drop len) key
        ((K.1, childOf K.1 K.2 (v.take len)) :: x.1, x.2) := by
  obtain ⟨g', cod'⟩ := K
  cases g' with
  | pure a => cases isDraw
  | recv M next => cases isDraw
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod'
    obtain rfl : len' = len := Option.some.inj isDraw
    simp only [chain, le, ↓reduceIte, childNode, childOf]

theorem subset_chain :
    ∀ (g' : Game α) (cod' : Codec F g') (v : List F) (key : Block F r c)
      (x : Log α × List (PendingDraw α F r c)),
      (∀ e ∈ x.1, e ∈ (chain g' cod' v key x).1) ∧ ∀ q ∈ x.2, q ∈ (chain g' cod' v key x).2 := by
  intro g'
  induction g' with
  | pure a => exact fun _ _ _ _ => ⟨fun _ he => he, fun _ hq => hq⟩
  | recv M next => exact fun _ _ _ _ => ⟨fun _ he => he, fun _ hq => hq⟩
  | draw C bad next ih =>
    rintro ⟨len, dec, cods⟩ v key x
    simp only [chain]
    split
    · obtain ⟨logs, pends⟩ := ih _ (cods _) (v.drop len) key
        ((draw C bad next, next (dec.1 (vecOf len (v.take len)))) :: x.1, x.2)
      exact ⟨fun e he => logs e (List.mem_cons_of_mem _ he), pends⟩
    · split
      · exact ⟨fun _ he => he, fun _ hq => hq⟩
      · exact ⟨fun _ he => he, fun _ hq => List.mem_cons_of_mem _ hq⟩

/-- A draw that the elements hold whole, at a node that whole draws lead to, is logged. -/
theorem edge_mem_chain {K K' : Node α F} {v v' : List F} (along : Along K v K' v') {len : ℕ}
    (isDraw : drawLen K'.1 K'.2 = some len) (le : len ≤ v'.length) (key : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) :
    (K'.1, childOf K'.1 K'.2 (v'.take len)) ∈ (chain K.1 K.2 v key x).1 := by
  induction along generalizing x with
  | here K v =>
    rw [chain_step isDraw le]
    exact (subset_chain _ _ _ _ _).1 _ (List.mem_cons_self ..)
  | step d l _ ih =>
    rw [chain_step d l]
    exact ih isDraw le _

theorem chain_part {K : Node α F} {len : ℕ} (isDraw : drawLen K.1 K.2 = some len) {v : List F}
    (lt : v.length < len) (some : v ≠ []) (key : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) :
    chain K.1 K.2 v key x = (x.1, ⟨K, v, len - v.length, key⟩ :: x.2) := by
  obtain ⟨g', cod'⟩ := K
  cases g' with
  | pure a => cases isDraw
  | recv M next => cases isDraw
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod'
    obtain rfl : len' = len := Option.some.inj isDraw
    have positive : v.length ≠ 0 := fun zero => some (List.eq_nil_of_length_eq_zero zero)
    simp only [chain, Nat.not_le.mpr lt, positive, ↓reduceIte]

theorem chain_nil {K : Node α F} {len : ℕ} (isDraw : drawLen K.1 K.2 = some len)
    (positive : 0 < len) (key : Block F r c) (x : Log α × List (PendingDraw α F r c)) :
    chain K.1 K.2 [] key x = x := by
  obtain ⟨g', cod'⟩ := K
  cases g' with
  | pure a => cases isDraw
  | recv M next => cases isDraw
  | draw C bad next =>
    obtain ⟨len', dec, cods⟩ := cod'
    obtain rfl : len' = len := Option.some.inj isDraw
    simp [chain, Nat.not_le.mpr positive]

/-- A draw that the elements hold in part, at a node that whole draws lead to, is pending. -/
theorem pending_mem_chain {K K' : Node α F} {v v' : List F} (along : Along K v K' v') {len : ℕ}
    (isDraw : drawLen K'.1 K'.2 = some len) (lt : v'.length < len) (some : v' ≠ [])
    (key : Block F r c) (x : Log α × List (PendingDraw α F r c)) :
    (⟨K', v', len - v'.length, key⟩ : PendingDraw α F r c) ∈ (chain K.1 K.2 v key x).2 := by
  induction along generalizing x with
  | here K v =>
    rw [chain_part isDraw lt some]
    exact List.mem_cons_self ..
  | step d l _ ih =>
    rw [chain_step d l]
    exact ih isDraw lt some _

/-- The draws of a chain do not depend on the answer they are pending at, but for that state. -/
theorem chain_rekey :
    ∀ (g' : Game α) (cod' : Codec F g') (v : List F) (key key' : Block F r c)
      (x x' : Log α × List (PendingDraw α F r c)), x.1 = x'.1 →
      List.Forall₂ (fun p q => p.node = q.node ∧ p.got = q.got ∧ p.rem = q.rem) x.2 x'.2 →
      (chain g' cod' v key x).1 = (chain g' cod' v key' x').1 ∧
        List.Forall₂ (fun p q => p.node = q.node ∧ p.got = q.got ∧ p.rem = q.rem)
          (chain g' cod' v key x).2 (chain g' cod' v key' x').2 := by
  intro g'
  induction g' with
  | pure a => exact fun _ _ _ _ _ _ logs pends => ⟨logs, pends⟩
  | recv M next => exact fun _ _ _ _ _ _ logs pends => ⟨logs, pends⟩
  | draw C bad next ih =>
    rintro ⟨len, dec, cods⟩ v key key' x x' logs pends
    simp only [chain]
    split
    · exact ih _ (cods _) (v.drop len) key key' _ _ (by simp only [logs]) pends
    · split
      · exact ⟨logs, pends⟩
      · exact ⟨logs, .cons ⟨rfl, rfl, rfl⟩ pends⟩

variable [Fintype F] {g : Game α} (V : Value g) (n : ℕ)

/-- The value after the chain from a draw that `m` uniform elements hold whole, in terms of the
chain from the node after it on the elements left. -/
theorem expect_chain_whole {K : Node α F} {len m : ℕ} (isDraw : drawLen K.1 K.2 = some len)
    (le : len ≤ m) (key : Block F r c) (log : Log α) (ps : List (PendingDraw α F r c))
    (B : (Fin len → F) → ℝ)
    (after : ∀ w : Fin len → F,
      𝔼 v : Fin (m - len) → F,
          pendValue V n
            (chain (childNode K.1 K.2 (List.ofFn w)).1 (childNode K.1 K.2 (List.ofFn w)).2
              (List.ofFn v) key ((K.1, childOf K.1 K.2 (List.ofFn w)) :: log, ps)).2
            (chain (childNode K.1 K.2 (List.ofFn w)).1 (childNode K.1 K.2 (List.ofFn w)).2
              (List.ofFn v) key ((K.1, childOf K.1 K.2 (List.ofFn w)) :: log, ps)).1 ≤ B w) :
    𝔼 v : Fin m → F, pendValue V n (chain K.1 K.2 (List.ofFn v) key (log, ps)).2
        (chain K.1 K.2 (List.ofFn v) key (log, ps)).1 ≤ 𝔼 w, B w := by
  refine ((expect_ofFn_cast (show m = len + (m - len) by omega) fun l =>
    pendValue V n (chain K.1 K.2 l key (log, ps)).2 (chain K.1 K.2 l key (log, ps)).1).trans
    (expect_ofFn_append len (m - len) fun l =>
      pendValue V n (chain K.1 K.2 l key (log, ps)).2
        (chain K.1 K.2 l key (log, ps)).1)).trans_le ?_
  refine expect_le_expect fun w _ => le_of_eq_of_le (expect_congr rfl fun v _ => ?_) (after w)
  rw [chain_step isDraw (by simp), List.take_left' (List.length_ofFn (f := w)),
    List.drop_left' (List.length_ofFn (f := w))]

/-- The value after the chain from a draw that `m` uniform elements hold in part is the value
with the draw logged, averaged over the whole draw. -/
theorem expect_chain_part {K : Node α F} {len m : ℕ} (isDraw : drawLen K.1 K.2 = some len)
    (lt : m < len) (some : m ≠ 0) (key : Block F r c) (log : Log α)
    (ps : List (PendingDraw α F r c)) :
    𝔼 v : Fin m → F, pendValue V n (chain K.1 K.2 (List.ofFn v) key (log, ps)).2
        (chain K.1 K.2 (List.ofFn v) key (log, ps)).1 =
      𝔼 w : Fin len → F, pendValue V n ps ((K.1, childOf K.1 K.2 (List.ofFn w)) :: log) := by
  have part : ∀ v : Fin m → F,
      chain K.1 K.2 (List.ofFn v) key (log, ps) =
        (log, ⟨K, List.ofFn v, len - m, key⟩ :: ps) := by
    intro v
    have := chain_part isDraw (v := List.ofFn v) (by simpa using lt)
      (fun empty => some (by simpa using congrArg List.length empty)) key (log, ps)
    simpa using this
  simp only [part, pendValue, PendingDraw.edge]
  exact ((expect_ofFn_append m (len - m) fun l =>
    pendValue V n ps ((K.1, childOf K.1 K.2 l) :: log)).symm.trans
    (expect_ofFn_cast (show m + (len - m) = len by omega) fun l =>
      pendValue V n ps ((K.1, childOf K.1 K.2 l) :: log)))

/-- **A chain costs a query for each draw of its run.** From a node that the log reaches, after
`k` draws of a run of at most `D`, the value after the chain on `m` uniform elements is on
average at most the value with `D − k` more queries. -/
theorem expect_chain_le [Nonempty F] {D : ℕ} :
    ∀ (g' : Game α) (cod' : Codec F g') (k : ℕ), RunsLe D g' k → Codec.Positive g' cod' →
      ∀ (m : ℕ) (key : Block F r c) (log : Log α) (ps : List (PendingDraw α F r c)),
        Arrives log g g' →
        𝔼 v : Fin m → F, pendValue V n (chain g' cod' (List.ofFn v) key (log, ps)).2
            (chain g' cod' (List.ofFn v) key (log, ps)).1 ≤
          pendValue V (n + (D - k)) ps log := by
  intro g'
  induction g' with
  | pure a =>
    intro cod' k _ _ m key log ps _
    simp only [chain]
    rw [Fintype.expect_const]
    exact pendValue_le_add V n _ ps log
  | recv M next =>
    intro cod' k _ _ m key log ps _
    simp only [chain]
    rw [Fintype.expect_const]
    exact pendValue_le_add V n _ ps log
  | draw C bad next ih =>
    rintro ⟨len, dec, cods⟩ k runs pos m key log ps arrives
    have room : n + (D - (k + 1)) + 1 = n + (D - k) := by
      have := runs.1
      omega
    have whole : ∀ n' : ℕ,
        𝔼 w : Fin len → F, pendValue V n' ps
            ((draw C bad next, next (dec.1 (vecOf len (List.ofFn w)))) :: log) ≤
          pendValue V (n' + 1) ps log := fun n' =>
      expect_edge_le V n' (K := ⟨draw C bad next, ⟨len, dec, cods⟩⟩) rfl arrives ps
    by_cases le : len ≤ m
    · refine (expect_chain_whole V n (K := ⟨draw C bad next, ⟨len, dec, cods⟩⟩) rfl le key log
        ps (fun w => pendValue V (n + (D - (k + 1))) ps
          ((draw C bad next, next (dec.1 (vecOf len (List.ofFn w)))) :: log)) fun w => ?_).trans
        ((whole _).trans (le_of_eq (by rw [room])))
      exact ih _ (cods _) (k + 1) (runs.2 _) (pos.2 _) (m - len) key _ ps
        (.draw (dec.1 (vecOf len (List.ofFn w)))
          (arrives.mono fun _ he => List.mem_cons_of_mem _ he) (List.mem_cons_self ..))
    · by_cases none : m = 0
      · subst none
        have stay : ∀ v : Fin 0 → F,
            chain (draw C bad next) ⟨len, dec, cods⟩ (List.ofFn v) key (log, ps) = (log, ps) :=
          fun v => chain_nil (K := ⟨draw C bad next, ⟨len, dec, cods⟩⟩) rfl pos.1 key (log, ps)
        simp only [stay]
        rw [Fintype.expect_const]
        exact pendValue_le_add V n _ ps log
      · rw [expect_chain_part V n (K := ⟨draw C bad next, ⟨len, dec, cods⟩⟩) rfl
          (Nat.lt_of_not_le le) none key log ps]
        refine (whole n).trans ?_
        have := runs.1
        rw [show n + (D - k) = n + 1 + (D - k - 1) by omega]
        exact pendValue_le_add V (n + 1) _ ps log

/-- **One permutation answer for a pending draw.** If its rate holds the rest of the draw, the
draw is logged and the chain reads the draws that follow from what the rate has left; otherwise
the draw stays pending with the rate read, at the answer. -/
def advance (p : PendingDraw α F r c) (u : Block F r c) (ps : List (PendingDraw α F r c))
    (log : Log α) : Log α × List (PendingDraw α F r c) :=
  if p.rem ≤ r then
    chain (childNode p.node.1 p.node.2 (p.got ++ (List.ofFn u.1).take p.rem)).1
      (childNode p.node.1 p.node.2 (p.got ++ (List.ofFn u.1).take p.rem)).2
      ((List.ofFn u.1).drop p.rem) u (p.edge ((List.ofFn u.1).take p.rem) :: log, ps)
  else (log, ⟨p.node, p.got ++ List.ofFn u.1, p.rem - r, u⟩ :: ps)

/-- **One more answer costs the draws that follow in the run.** For a pending draw of a game with
runs of at most `D` draws, at a node that the log reaches, the value after a uniform answer is on
average at most the value with `D − 1` more queries, averaged over the rest of the draw. -/
theorem expect_pendValue_advance_le [Nonempty F] {D : ℕ} (p : PendingDraw α F r c) {len : ℕ}
    (isDraw : drawLen p.node.1 p.node.2 = some len) (runs : RunsLe D p.node.1 0)
    (positive : Codec.Positive p.node.1 p.node.2) (ps : List (PendingDraw α F r c))
    (log : Log α) (arrives : Arrives log g p.node.1) :
    𝔼 u : Block F r c, pendValue V n (advance p u ps log).2 (advance p u ps log).1 ≤
      𝔼 w : Fin p.rem → F, pendValue V (n + (D - 1)) ps (p.edge (List.ofFn w) :: log) := by
  by_cases le : p.rem ≤ r
  · let H₂ : List F → List F → ℝ := fun a b =>
      pendValue V n
        (chain (childNode p.node.1 p.node.2 (p.got ++ a)).1
          (childNode p.node.1 p.node.2 (p.got ++ a)).2 b p.key (p.edge a :: log, ps)).2
        (chain (childNode p.node.1 p.node.2 (p.got ++ a)).1
          (childNode p.node.1 p.node.2 (p.got ++ a)).2 b p.key (p.edge a :: log, ps)).1
    let H : List F → ℝ := fun l => H₂ (l.take p.rem) (l.drop p.rem)
    have keyFree : ∀ u : Block F r c,
        pendValue V n (advance p u ps log).2 (advance p u ps log).1 = H (List.ofFn u.1) := by
      intro u
      simp only [advance, le, ↓reduceIte, H, H₂]
      obtain ⟨logs, pends⟩ := chain_rekey
        (childNode p.node.1 p.node.2 (p.got ++ (List.ofFn u.1).take p.rem)).1
        (childNode p.node.1 p.node.2 (p.got ++ (List.ofFn u.1).take p.rem)).2
        ((List.ofFn u.1).drop p.rem) u p.key
        (p.edge ((List.ofFn u.1).take p.rem) :: log, ps)
        (p.edge ((List.ofFn u.1).take p.rem) :: log, ps) rfl
        (List.forall₂_same.mpr fun _ _ => ⟨rfl, rfl, rfl⟩)
      rw [logs]
      exact pendValue_rekey V n pends _
    refine le_of_eq_of_le ((expect_congr rfl fun u _ => keyFree u).trans
      (((expect_block fun v : Fin r → F => H (List.ofFn v)).trans
        (expect_ofFn_cast (show r = p.rem + (r - p.rem) by omega) H)).trans
        (expect_ofFn_append p.rem (r - p.rem) H))) ?_
    refine expect_le_expect fun w _ => ?_
    have split : ∀ v : Fin (r - p.rem) → F,
        H (List.ofFn w ++ List.ofFn v) = H₂ (List.ofFn w) (List.ofFn v) := by
      intro v
      show H₂ _ _ = H₂ _ _
      rw [List.take_left' (List.length_ofFn (f := w)),
        List.drop_left' (List.length_ofFn (f := w))]
    rw [expect_congr rfl fun v _ => split v]
    have child := runs.child isDraw (p.got ++ List.ofFn w)
    refine expect_chain_le V n _ _ 1 child.2 (positive.child _) (r - p.rem) p.key _ ps ?_
    rw [childNode_fst]
    exact arrives_childOf isDraw (arrives.mono fun _ he => List.mem_cons_of_mem _ he)
      (List.mem_cons_self ..)
  · have more : ∀ w : Fin p.rem → F, pendValue V n ps (p.edge (List.ofFn w) :: log) ≤
        pendValue V (n + (D - 1)) ps (p.edge (List.ofFn w) :: log) := fun w =>
      pendValue_le_add V n _ ps _
    refine le_of_eq_of_le ?_ (expect_le_expect fun w _ => more w)
    simp only [advance, le, ↓reduceIte, pendValue, PendingDraw.edge, List.append_assoc]
    rw [expect_block fun v => 𝔼 w : Fin (p.rem - r) → F,
      pendValue V n ps
        ((p.node.1, childOf p.node.1 p.node.2 (p.got ++ (List.ofFn v ++ List.ofFn w))) :: log),
      ← expect_ofFn_append r (p.rem - r) fun l =>
        pendValue V n ps ((p.node.1, childOf p.node.1 p.node.2 (p.got ++ l)) :: log)]
    exact expect_ofFn_cast (show r + (p.rem - r) = p.rem by omega) fun l =>
      pendValue V n ps ((p.node.1, childOf p.node.1 p.node.2 (p.got ++ l)) :: log)

end Chain

end ProtogaLattice.Compression.Game
