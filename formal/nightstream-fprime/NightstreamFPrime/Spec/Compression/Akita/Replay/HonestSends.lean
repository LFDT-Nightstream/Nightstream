import NightstreamFPrime.Spec.Compression.Akita.Replay.Path30
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestShows

/-! The messages of the path of a fold of the code against the messages of given wire messages
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 2, Figure 4 and
Section 10.3; `pathAt` of `Replay/CausalCells.lean`).

- `Sends ok K path k index`: each message of `path` satisfies `ok` at its stage and its index, up
  to the stage `K`: the messages before the first draw at the stage `k` from the index `index`,
  and the messages after each draw at the next stage from the index 0. `Sends.segments` and
  `sends_of_segments` relate it to `Extract.segments`; `Sends.mp` joins two of them.
- `Summed c m`: `p(0) + p(1)` of the round polynomials with the coefficients `c` and `m` are
  equal (`Σ_x c_x` is `p(1)`). `plainCells msg c`: the coefficients `c` agree with the message
  `msg = (p_0, p_2, …)` of a round of a plain sum-check of the code at each index other than 1.
  `plainCells_eq`: with `Summed`, they are the round polynomial `plainPoly` that the code builds.
- `EqOk`, `SumOk`, `HonestOk`: the message of a move is the message that the reader reads at its
  stage and index; `Summed` holds at the plain rounds `plain`; and the first under the second.
- `Kind`, `Slot`: one message of the path of a fold, with its stage, its index, the key and the
  count of its reading operation and the form of its message. `roundSlots`, `stageSlots`,
  `fusedSlots`, `closingSlots`, `lastSlots`, `afterSlots` and `pathSlots` follow `pathAt`.
  `Slot.Back`: the message of the slot on a state is the message of the reader in the wire message
  of its stage.
- `fit_eqCodePath`, `fit_plainPath`, `fit_stages`, `fit_closing`, `fit_last`, `fit_after` and
  `fit_pathAt`: when each slot has `Slot.Back`, each message of `pathAt` has `HonestOk`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Sends

variable (ok : ℕ → ℕ → Move → Prop) (K : ℕ)

/-- Each message of the path satisfies `ok` at its stage and its index, up to the stage `K`: the
messages before the first draw at the stage `k` from the index `index`, and after each draw below
the stage `K` the rest of the path from the next stage and the index 0. -/
def Sends : List Move → ℕ → ℕ → Prop
  | [], _, _ => True
  | Move.recv m :: path, k, index => ok k index (Move.recv m) ∧ Sends path k (index + 1)
  | Move.draw _ :: path, k, _ => k < K → Sends path (k + 1) 0

variable {ok K}

theorem sends_recv_iff {M : Type} (m : M) (path : List Move) (k index : ℕ) :
    Sends ok K (Move.recv m :: path) k index ↔
      ok k index (Move.recv m) ∧ Sends ok K path k (index + 1) :=
  Iff.rfl

theorem sends_draw_iff {C : Type} (c : C) (path : List Move) (k index : ℕ) :
    Sends ok K (Move.draw c :: path) k index ↔ (k < K → Sends ok K path (k + 1) 0) :=
  Iff.rfl

theorem Sends.leading : ∀ {path : List Move} {k index : ℕ}, Sends ok K path k index →
    ∀ (i : ℕ) (mv : Move), (Extract.leading path)[i]? = some mv → ok k (index + i) mv
  | [], _, _, _, i, mv, found => by
      rw [show Extract.leading ([] : List Move) = [] from rfl, List.getElem?_nil] at found
      cases found
  | Move.draw c :: path, _, _, _, i, mv, found => by
      rw [show Extract.leading (Move.draw c :: path) = [] from rfl, List.getElem?_nil] at found
      cases found
  | Move.recv m :: path, k, index, sends, 0, mv, found => by
      rw [show Extract.leading (Move.recv m :: path) = Move.recv m :: Extract.leading path from rfl,
        List.getElem?_cons_zero] at found
      cases found
      exact ((sends_recv_iff m path k index).mp sends).1
  | Move.recv m :: path, k, index, sends, i + 1, mv, found => by
      rw [show Extract.leading (Move.recv m :: path) = Move.recv m :: Extract.leading path from rfl,
        List.getElem?_cons_succ] at found
      rw [show index + (i + 1) = index + 1 + i by omega]
      exact Sends.leading ((sends_recv_iff m path k index).mp sends).2 i mv found

theorem Sends.after : ∀ {path : List Move} {k index : ℕ}, Sends ok K path k index →
    ∀ (j : ℕ), k + j + 1 ≤ K → ∀ (i : ℕ) (mv : Move),
      (Extract.segments path (j + 1))[i]? = some mv → ok (k + j + 1) i mv
  | [], _, _, _, j, _, i, mv, found => by
      rw [show Extract.segments ([] : List Move) (j + 1) = [] from rfl, List.getElem?_nil] at found
      cases found
  | Move.recv m :: path, k, index, sends, j, le, i, mv, found => by
      rw [Extract.segments_recv_succ] at found
      exact Sends.after ((sends_recv_iff m path k index).mp sends).2 j le i mv found
  | Move.draw c :: path, k, index, sends, 0, le, i, mv, found => by
      rw [Extract.segments_draw_succ, show Extract.segments path 0 = Extract.leading path by
        unfold Extract.segments; rw [Extract.afterDraws_zero]] at found
      have reached := Sends.leading ((sends_draw_iff c path k index).mp sends (by omega)) i mv found
      rwa [Nat.zero_add] at reached
  | Move.draw c :: path, k, index, sends, j + 1, le, i, mv, found => by
      rw [Extract.segments_draw_succ] at found
      have reached := Sends.after ((sends_draw_iff c path k index).mp sends (by omega)) j
        (by omega) i mv found
      rwa [show k + 1 + j + 1 = k + (j + 1) + 1 by omega] at reached

/-- `Sends` from the stage `k` and the index 0 gives `ok` at each message of each segment `j` with
`k + j ≤ K`, at the stage `k + j`. -/
theorem Sends.segments {path : List Move} {k : ℕ} (sends : Sends ok K path k 0) (j : ℕ)
    (le : k + j ≤ K) (i : ℕ) (mv : Move) (found : (Extract.segments path j)[i]? = some mv) :
    ok (k + j) i mv := by
  cases j with
  | zero =>
      rw [show Extract.segments path 0 = Extract.leading path by
        unfold Extract.segments; rw [Extract.afterDraws_zero]] at found
      have reached := sends.leading i mv found
      rwa [Nat.zero_add] at reached
  | succ j => exact sends.after j le i mv found

theorem sends_of : ∀ {path : List Move} {k index : ℕ},
    (∀ (i : ℕ) (mv : Move), (Extract.leading path)[i]? = some mv → ok k (index + i) mv) →
    (∀ (j : ℕ), k + j + 1 ≤ K → ∀ (i : ℕ) (mv : Move),
      (Extract.segments path (j + 1))[i]? = some mv → ok (k + j + 1) i mv) →
    Sends ok K path k index
  | [], _, _, _, _ => trivial
  | Move.recv m :: path, k, index, first, later => by
      refine (sends_recv_iff m path k index).mpr ⟨first 0 (Move.recv m) rfl, sends_of
        (fun i mv found => ?_) (fun j le i mv found => later j le i mv found)⟩
      have reached := first (i + 1) mv (by
        rw [show Extract.leading (Move.recv m :: path) = Move.recv m :: Extract.leading path
          from rfl, List.getElem?_cons_succ]
        exact found)
      rwa [show index + (i + 1) = index + 1 + i by omega] at reached
  | Move.draw c :: path, k, index, first, later => by
      refine (sends_draw_iff c path k index).mpr fun lt => sends_of (fun i mv found => ?_)
        (fun j le i mv found => ?_)
      · have reached := later 0 (by omega) i mv (by
          rw [Extract.segments_draw_succ, show Extract.segments path 0 = Extract.leading path by
            unfold Extract.segments; rw [Extract.afterDraws_zero]]
          exact found)
        simpa using reached
      · have reached := later (j + 1) (by omega) i mv (by
          rw [Extract.segments_draw_succ]
          exact found)
        rwa [show k + (j + 1) + 1 = k + 1 + j + 1 by omega] at reached

/-- `ok` at each message of each segment `j` with `k + j ≤ K` gives `Sends` from the stage
`k ≤ K` and the index 0. -/
theorem sends_of_segments {path : List Move} {k : ℕ} (inside : k ≤ K)
    (each : ∀ (j : ℕ), k + j ≤ K → ∀ (i : ℕ) (mv : Move),
      (Extract.segments path j)[i]? = some mv → ok (k + j) i mv) :
    Sends ok K path k 0 :=
  sends_of (fun i mv found => by
      have reached := each 0 (by omega) i mv (by
        rw [show Extract.segments path 0 = Extract.leading path by
          unfold Extract.segments; rw [Extract.afterDraws_zero]]
        exact found)
      simpa using reached)
    (fun j le i mv found => each (j + 1) (by omega) i mv found)

theorem Sends.mp {P Q : ℕ → ℕ → Move → Prop} : ∀ {path : List Move} {k index : ℕ},
    Sends (fun k i mv => P k i mv → Q k i mv) K path k index → Sends P K path k index →
      Sends Q K path k index
  | [], _, _, _, _ => trivial
  | Move.recv m :: path, k, index, imp, sends =>
      (sends_recv_iff m path k index).mpr
        ⟨((sends_recv_iff m path k index).mp imp).1 ((sends_recv_iff m path k index).mp sends).1,
          Sends.mp ((sends_recv_iff m path k index).mp imp).2
            ((sends_recv_iff m path k index).mp sends).2⟩
  | Move.draw c :: path, k, index, imp, sends =>
      (sends_draw_iff c path k index).mpr fun lt =>
        Sends.mp ((sends_draw_iff c path k index).mp imp lt)
          ((sends_draw_iff c path k index).mp sends lt)

end Sends

section Plain

variable {E : Type} [Field E]

/-- `p(0) + p(1)` of the round polynomials with the coefficients `c` and `m` are equal. -/
def Summed {n : ℕ} (c m : Fin (n + 1) → E) : Prop := c 0 + ∑ x, c x = m 0 + ∑ x, m x

/-- The coefficients `c` of a round agree with the message `msg = (p_0, p_2, p_3, …)` of a round of
a plain sum-check of the code at each index other than 1. -/
def plainCells {n : ℕ} (msg : List E) (c : Fin (n + 1) → E) : Prop :=
  ∀ x : Fin (n + 1), x.val ≠ 1 → c x = (msg.headD 0 :: 0 :: msg.tail).getD x 0

/-- Coefficients that agree with the message of a plain round of the code at each index other
than 1, with `p(0) + p(1)` of the round polynomial of the code, are this round polynomial. -/
theorem plainCells_eq {n : ℕ} {msg : List E} {c : Fin (n + 1) → E} (claim : E)
    (cells : plainCells msg c) (summed : Summed c (coefficients n (plainPoly claim msg))) :
    c = coefficients n (plainPoly claim msg) := by
  have agree : ∀ x : Fin (n + 1), x.val ≠ 1 → c x = coefficients n (plainPoly claim msg) x := by
    intro x hx
    rw [cells x hx]
    show _ = (plainPoly claim msg).coeff x
    rw [plainPoly, listPoly_coeff]
    obtain ⟨_ | _ | x, _⟩ := x
    · rfl
    · exact absurd rfl hx
    · rfl
  funext x
  by_cases hx : x.val = 1
  · have zero := agree 0 (by simp)
    unfold Summed at summed
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ x),
      ← Finset.add_sum_erase _ _ (Finset.mem_univ x)] at summed
    have rest : ∑ y ∈ Finset.univ.erase x, c y =
        ∑ y ∈ Finset.univ.erase x, coefficients n (plainPoly claim msg) y :=
      Finset.sum_congr rfl fun y member => agree y fun h =>
        Finset.ne_of_mem_erase member (Fin.ext (h.trans hx.symm))
    rw [rest, zero] at summed
    exact add_right_cancel (add_left_cancel summed)
  · exact agree x hx

end Plain

section Honest

variable {Wire : Type} (read : Extract.Reader Wire) (wire : ℕ → Wire)

/-- The message of the move is the message that the reader reads at the index `i` of the wire
message `k`. -/
def EqOk (k i : ℕ) (mv : Move) : Prop :=
  ∀ (M : Type) (m : M), mv = Move.recv m → ∀ nonempty : Nonempty M,
    @Extract.Reader.message _ read M nonempty (wire k) i = m

variable (E : Type) [Field E] (plain : ℕ → ℕ → ℕ → Prop)

/-- At a plain round of `n + 1` coefficients at the stage `k` and the index `i` (`plain k i n`),
the round polynomial that the reader reads there has `p(0) + p(1)` of the round polynomial of the
move. -/
def SumOk (k i : ℕ) (mv : Move) : Prop :=
  ∀ n, plain k i n → ∀ m : Fin (n + 1) → E, mv = Move.recv m →
    Summed (read.message (Fin (n + 1) → E) (wire k) i) m

/-- `EqOk` under `SumOk`. -/
def HonestOk (k i : ℕ) (mv : Move) : Prop := SumOk read wire E plain k i mv → EqOk read wire k i mv

variable {read wire E plain} {K : ℕ}

theorem eqOk_recv {M : Type} [Nonempty M] {m : M} {k i : ℕ} (sent : read.message M (wire k) i = m) :
    EqOk read wire k i (Move.recv m) := fun M' m' same nonempty => by
  injection same with types values
  subst types
  obtain rfl := eq_of_heq values
  exact sent

theorem fit_recv {M : Type} [Nonempty M] {m : M} {path : List Move} {k i : ℕ}
    (sent : read.message M (wire k) i = m)
    (rest : Sends (HonestOk read wire E plain) K path k (i + 1)) :
    Sends (HonestOk read wire E plain) K (Move.recv m :: path) k i :=
  (sends_recv_iff m path k i).mpr ⟨fun _ => eqOk_recv sent, rest⟩

theorem fit_draw {C : Type} {c : C} {path : List Move} {k i : ℕ}
    (rest : k < K → Sends (HonestOk read wire E plain) K path (k + 1) 0) :
    Sends (HonestOk read wire E plain) K (Move.draw c :: path) k i :=
  (sends_draw_iff c path k i).mpr rest

variable [Algebra Zq E] [Degree2 E]

/-- The rounds of `eqCodePath` from the stage `k`: the message of the round `t` is the message of
the reader at the index 0 of the wire message `k + t`. -/
theorem fit_eqCodePath (D : ℕ) :
    ∀ (rounds : List (List Ext × Ext)) (k : ℕ) (rest : List Move), k ≤ K →
      (∀ (t : ℕ) (x : List Ext × Ext), rounds[t]? = some x → k + t ≤ K →
        read.message (Fin D → E) (wire (k + t)) 0 = listFn D (x.1.map (Ext.into (E := E)))) →
      (k + rounds.length ≤ K → Sends (HonestOk read wire E plain) K rest (k + rounds.length) 0) →
      Sends (HonestOk read wire E plain) K (eqCodePath (Ext.into (E := E)) D rounds ++ rest) k 0
  | [], k, rest, le, _, after => after le
  | (msg, r) :: rounds, k, rest, le, facts, after => by
      rw [eqCodePath_cons, List.cons_append, List.cons_append]
      refine fit_recv (facts 0 (msg, r) List.getElem?_cons_zero (by omega))
        (fit_draw fun lt => ?_)
      refine fit_eqCodePath D rounds (k + 1) rest lt (fun t x at_ le' => ?_) (fun le' => ?_)
      · rw [show k + 1 + t = k + (t + 1) by omega]
        exact facts (t + 1) x (by rw [List.getElem?_cons_succ]; exact at_) (by omega)
      · have reached := after (by rw [List.length_cons]; omega)
        rwa [List.length_cons, show k + (rounds.length + 1) = k + 1 + rounds.length by omega]
          at reached

/-- The rounds of `plainPath` from the stage `k` and the index `i`: the coefficients of the round
`t` at its index (`i` for the round 0, else 0) in the wire message `k + t` agree with the message
of the code except at the index 1, and the round is a plain round of `plain`. -/
theorem fit_plainPath (d : ℕ) :
    ∀ (rounds : List (List Ext × Ext)) (claim : Ext) (k i : ℕ) (rest : List Move), rounds ≠ [] →
      k ≤ K →
      (∀ (t : ℕ) (x : List Ext × Ext), rounds[t]? = some x → k + t ≤ K →
        plain (k + t) (if t = 0 then i else 0) (d + 1) ∧
          plainCells (x.1.map (Ext.into (E := E)))
            (read.message (Fin (d + 1 + 1) → E) (wire (k + t)) (if t = 0 then i else 0))) →
      (k + rounds.length ≤ K → Sends (HonestOk read wire E plain) K rest (k + rounds.length) 0) →
      Sends (HonestOk read wire E plain) K (plainPath (Ext.into (E := E)) d claim rounds ++ rest) k i
  | [], _, _, _, _, nonempty, _, _, _ => absurd rfl nonempty
  | (msg, r) :: rounds, claim, k, i, rest, _, le, facts, after => by
      rw [plainPath_cons, List.cons_append, List.cons_append]
      obtain ⟨marked, cells⟩ := facts 0 (msg, r) List.getElem?_cons_zero (by omega)
      rw [ite_eq_left rfl] at marked cells
      refine (sends_recv_iff _ _ k i).mpr ⟨fun summed => eqOk_recv (plainCells_eq _ cells
        (summed (d + 1) marked _ rfl)), fit_draw fun lt => ?_⟩
      cases rounds with
      | nil => exact after lt
      | cons y more =>
          refine fit_plainPath d (y :: more) _ (k + 1) 0 rest (List.cons_ne_nil _ _) lt
            (fun t x at_ le' => ?_) (fun le' => ?_)
          · obtain ⟨marked', cells'⟩ := facts (t + 1) x
              (by rw [List.getElem?_cons_succ]; exact at_) (by omega)
            rw [ite_eq_right (Nat.add_one_ne_zero t)] at marked' cells'
            rw [ite_self, show k + 1 + t = k + (t + 1) by omega]
            exact ⟨marked', cells'⟩
          · have reached := after (by simp only [List.length_cons] at le' ⊢; omega)
            rwa [show k + ((msg, r) :: y :: more).length = k + 1 + (y :: more).length by
              simp only [List.length_cons]; omega] at reached

end Honest

section Slots

/-- The form of the message of a slot: a vector of the elements of the operation (a round of the
range proof, the claims of the children), a round of a plain sum-check without its coefficient 1,
one element, the pair of the two elements of the operation, the first or the second element of a
pair from two operations, or the number `E_resp`. -/
inductive Kind where
  | listed
  | plain
  | single
  | pair
  | left
  | right
  | integer
  deriving DecidableEq

/-- One message of the path of a fold: its stage, its index in the wire message of the stage, the
key and the count of its reading operation, and the form of its message. -/
structure Slot where
  stage : ℕ
  index : ℕ
  key : Key
  count : ℕ
  kind : Kind
  deriving DecidableEq

/-- The slots of the `n` rounds of the sum-check `key` from the stage `base`: the round `t` at the
stage `base + t`, the round 0 at the index `index` and the other rounds at the index 0. -/
def roundSlots (base index : ℕ) (key : Key) (n count : ℕ) (kind : Kind) : List Slot :=
  (List.range n).map fun t =>
    ⟨base + t, if t = 0 then index else 0, ⟨key.level, key.site ++ ".round", some t⟩, count, kind⟩

/-- The slots of the product stages from the stage `base` with `nodes` nodes, and then `rest`. -/
def stageSlots (level n : ℕ) (rest : ℕ → List Slot) : List (ℕ × ℕ) → ℕ → ℕ → List Slot
  | [], base, _ => rest base
  | x :: more, base, nodes =>
      roundSlots base 0 ⟨level, s!"range.{x.2}", none⟩ n x.1 .listed ++
        ⟨base + n, 0, ⟨level, s!"range.{x.2}.children", none⟩, nodes * x.1, .listed⟩ ::
          stageSlots level n rest more (base + n + 1) (nodes * x.1)

/-- The slots of the fused sum-check whose batch challenge is drawn at the stage `base`, and then
`after` from the stage of `v_W`. -/
def fusedSlots (level n : ℕ) (after : ℕ → List Slot) (base : ℕ) : List Slot :=
  roundSlots (base + 1) 0 ⟨level, "fused", none⟩ n (2 + 1) .plain ++
    ⟨base + 1 + n, 0, ⟨level, "witness_evaluation", none⟩, 1, .single⟩ :: after (base + 1 + n)

/-- The slots after the last stage of the range proof, from the stage `base`. -/
def closingSlots (level : ℕ) (bin : Bool) (n : ℕ) (after : ℕ → List Slot) (base : ℕ) :
    List Slot :=
  match bin with
  | true => fusedSlots level n after (base + 1)
  | false => fusedSlots level n after base

/-- The slots of the last stage of the range proof from the stage `base`, and then the slots
after it. -/
def lastSlots (level : ℕ) (sq bin : Bool) (n : ℕ) (F : Fold) (after : ℕ → List Slot)
    (base : ℕ) : List Slot :=
  match sq with
  | true =>
      ⟨base, 0, ⟨level, "norm.response_l2_sq", none⟩, 0, .integer⟩ ::
        (roundSlots (base + 1) 0 ⟨level, "norm.sumcheck", none⟩ n (leafDegree F.logBasis + 1)
            .plain ++
          ⟨base + 1 + n, 0, ⟨level, "norm.virtual_evaluations", none⟩, 1, .left⟩ ::
            ⟨base + 1 + n, 0, ⟨level, "range.image", none⟩, 1, .right⟩ ::
              closingSlots level bin n after (base + 1 + n + 1))
  | false =>
      roundSlots base 0 ⟨level, "range.leaf", none⟩ n (rangeLeaf (2 ^ F.logBasis)) .listed ++
        ⟨base + n, 0, ⟨level, "range.image", none⟩, 1, .single⟩ ::
          closingSlots level bin n after (base + n)

/-- The rounds of the part of the path of a level after its fused sum-check. -/
def After.rounds : After → ℕ
  | .none => 1
  | .stage3 n => n
  | .tensor ν => ν

/-- The slots of the part of the path of a level after its fused sum-check, from the stage of
`v_W`: Stage 3 (the claim `σ` at the index 1, its round 0 at the index 2), or the tensor
reduction of the claim of the level (the column partials at the index 1). -/
def afterSlots (level : ℕ) : After → ℕ → List Slot
  | .none, _ => []
  | .stage3 m, base =>
      ⟨base, 1, ⟨level, "stage3.setup_claim", none⟩, 1, .single⟩ ::
        (roundSlots base (1 + 1) ⟨level, "stage3", none⟩ m (1 + 1) .plain ++
          [⟨base + m, 0, ⟨level, "stage3.prefix_evaluation", none⟩, 1, .single⟩])
  | .tensor ν, base =>
      ⟨base, 1, ⟨level + 1, "tensor.partials", none⟩, 2, .pair⟩ ::
        (roundSlots (base + 1) 0 ⟨level + 1, "tensor.sumcheck", none⟩ ν (1 + 1) .plain ++
          [⟨base + 1 + ν, 0, ⟨level + 1, "tensor.final_claims", none⟩, 1, .single⟩])

/-- The slots of `pathAt` whose first draw is at the stage `first`. -/
def pathSlots (level : ℕ) (sq bin : Bool) (n : ℕ) (F : Fold) (stages : List (ℕ × ℕ))
    (after : ℕ → List Slot) (first : ℕ) : List Slot :=
  stageSlots level n (lastSlots level sq bin n F after) stages (first + 1 + 1 + 1) 1

theorem roundSlots_mem {base index : ℕ} {key : Key} {n count : ℕ} {kind : Kind} {t : ℕ}
    (lt : t < n) :
    (⟨base + t, if t = 0 then index else 0, ⟨key.level, key.site ++ ".round", some t⟩, count,
      kind⟩ : Slot) ∈ roundSlots base index key n count kind :=
  List.mem_map.mpr ⟨t, List.mem_range.mpr lt, rfl⟩

theorem roundsFrom_getElem? {s : Replayer} {key : Key} {n t : ℕ} {x : List Ext × Ext}
    (at_ : (roundsFrom s key n)[t]? = some x) :
    t < n ∧ x.1 = (recordedIn s ⟨key.level, key.site ++ ".round", some t⟩).toList := by
  unfold roundsFrom at at_
  rw [List.getElem?_map] at at_
  obtain ⟨t', found, rfl⟩ := Option.map_eq_some_iff.mp at_
  obtain ⟨inside, rfl⟩ := List.getElem?_eq_some_iff.mp found
  rw [List.length_range] at inside
  exact ⟨inside, by rw [List.getElem_range]⟩

theorem roundsFrom_ne_nil {s : Replayer} {key : Key} {n : ℕ} (positive : 0 < n) :
    roundsFrom s key n ≠ [] := fun empty => by
  have length := length_roundsFrom s key n
  rw [empty, List.length_nil] at length
  omega

variable {Wire : Type} (read : Extract.Reader Wire) (wire : ℕ → Wire) (E : Type) [Field E]
  [Algebra Zq E] [Degree2 E] (plain : ℕ → ℕ → ℕ → Prop)

/-- The message of the slot on the state `s` is the message that the reader reads at the stage
and the index of the slot, when the stage is at most `K`: the vector of the recorded elements, the
coefficients of a plain round (with `plain` at its place), the first element, the pair of the
first two elements, the first or the second element of the pair, or the integer. -/
def Slot.Back (s : Replayer) (K : ℕ) (x : Slot) : Prop :=
  ∀ k i, k = x.stage → i = x.index → k ≤ K →
    match x.kind with
    | .listed => read.message (Fin x.count → E) (wire k) i =
        listFn x.count ((recordedIn s x.key).toList.map (Ext.into (E := E)))
    | .plain => plain k i x.count ∧
        plainCells ((recordedIn s x.key).toList.map (Ext.into (E := E)))
          (read.message (Fin (x.count + 1) → E) (wire k) i)
    | .single => read.message E (wire k) i = ((firstIn s x.key).into : E)
    | .pair => read.message (E × E) (wire k) i =
        ((((recordedIn s x.key).getD 0 Ext.zero).into : E),
          (((recordedIn s x.key).getD 1 Ext.zero).into : E))
    | .left => (read.message (E × E) (wire k) i).1 = ((firstIn s x.key).into : E)
    | .right => (read.message (E × E) (wire k) i).2 = ((firstIn s x.key).into : E)
    | .integer => read.message ℕ (wire k) i = (s.integers.get? x.key).getD 0

variable {read wire E plain} {K : ℕ} (s : Replayer)

theorem fit_eqRounds (key : Key) (n D base : ℕ) (rest : List Move) (le : base ≤ K)
    (facts : ∀ x ∈ roundSlots base 0 key n D .listed, x.Back read wire E plain s K)
    (after : base + n ≤ K → Sends (HonestOk read wire E plain) K rest (base + n) 0) :
    Sends (HonestOk read wire E plain) K
      (eqCodePath (Ext.into (E := E)) D (roundsFrom s key n) ++ rest) base 0 :=
  fit_eqCodePath D _ base rest le (fun t x at_ le' => by
      obtain ⟨lt, same⟩ := roundsFrom_getElem? at_
      rw [same]
      exact facts _ (roundSlots_mem lt) (base + t) 0 rfl (ite_self 0).symm le')
    (fun le' => by
      rw [length_roundsFrom] at le' ⊢
      exact after le')

theorem fit_plainRounds (key : Key) (n d : ℕ) (positive : 0 < n) (claim : Ext) (base index : ℕ)
    (rest : List Move) (le : base ≤ K)
    (facts : ∀ x ∈ roundSlots base index key n (d + 1) .plain, x.Back read wire E plain s K)
    (after : base + n ≤ K → Sends (HonestOk read wire E plain) K rest (base + n) 0) :
    Sends (HonestOk read wire E plain) K
      (plainPath (Ext.into (E := E)) d claim (roundsFrom s key n) ++ rest) base index :=
  fit_plainPath d _ claim base index rest (roundsFrom_ne_nil positive) le (fun t x at_ le' => by
      obtain ⟨lt, same⟩ := roundsFrom_getElem? at_
      rw [same]
      exact facts _ (roundSlots_mem lt) (base + t) _ rfl rfl le')
    (fun le' => by
      rw [length_roundsFrom] at le' ⊢
      exact after le')

variable (pub : Public)

/-- The product stages of the range proof from the stage `base`, and then the path `last`. -/
theorem fit_stages (level n : ℕ) {last : Ext → List Move} {rest : ℕ → List Slot}
    (ends : ∀ base, base ≤ K → (∀ x ∈ rest base, x.Back read wire E plain s K) →
      ∀ claim, Sends (HonestOk read wire E plain) K (last claim) base 0) :
    ∀ (stages : List (ℕ × ℕ)) (base nodes : ℕ) (claim : Ext), base ≤ K →
      (∀ x ∈ stageSlots level n rest stages base nodes, x.Back read wire E plain s K) →
      Sends (HonestOk read wire E plain) K
        (treeFull (Ext.into (E := E)) last (stages.map (productFrom s level n)) nodes claim) base 0
  | [], base, _, claim, le, facts => ends base le facts claim
  | x :: more, base, nodes, claim, le, facts => by
      have facts : ∀ y ∈ roundSlots base 0 ⟨level, s!"range.{x.2}", none⟩ n x.1 .listed ++
          (⟨base + n, 0, ⟨level, s!"range.{x.2}.children", none⟩, nodes * x.1, .listed⟩ ::
            stageSlots level n rest more (base + n + 1) (nodes * x.1)),
          y.Back read wire E plain s K := facts
      obtain ⟨rounds, facts⟩ := List.forall_mem_append.mp facts
      obtain ⟨children, facts⟩ := List.forall_mem_cons.mp facts
      show Sends (HonestOk read wire E plain) K
        (eqCodePath (Ext.into (E := E)) x.1 (roundsFrom s ⟨level, s!"range.{x.2}", none⟩ n) ++
          Move.recv (listFn (nodes * x.1)
            ((recordedIn s ⟨level, s!"range.{x.2}.children", none⟩).toList.map
              (Ext.into (E := E)))) ::
            Move.draw ((firstIn s ⟨level, s!"range.{x.2}.batch", none⟩).into : E) ::
              treeFull (Ext.into (E := E)) last (more.map (productFrom s level n)) (nodes * x.1)
                (batched (nodes * x.1) (recordedIn s ⟨level, s!"range.{x.2}.children", none⟩).toList
                  (firstIn s ⟨level, s!"range.{x.2}.batch", none⟩))) base 0
      refine fit_eqRounds s _ n x.1 base _ le rounds fun le' => ?_
      refine fit_recv (children (base + n) 0 rfl rfl le') (fit_draw fun lt => ?_)
      exact fit_stages level n ends more (base + n + 1) (nodes * x.1) _ lt facts

/-- The fused sum-check whose batch challenge is drawn at the stage `base`, and then `after`. -/
theorem fit_fused (level : ℕ) (F : Fold) (n : ℕ) (positive : 0 < n) {after : List Move}
    {afterSlot : ℕ → List Slot}
    (ends : ∀ base, base ≤ K → (∀ x ∈ afterSlot base, x.Back read wire E plain s K) →
      Sends (HonestOk read wire E plain) K after base 1)
    (base index : ℕ) (facts : ∀ x ∈ fusedSlots level n afterSlot base,
      x.Back read wire E plain s K) :
    Sends (HonestOk read wire E plain) K
      (Move.draw ((firstIn s ⟨level, "stage2_batch", none⟩).into : E) ::
        (plainPath (Ext.into (E := E)) 2 (stage2In pub s level F).fused
            (roundsFrom s ⟨level, "fused", none⟩ n) ++
          Move.recv ((firstIn s ⟨level, "witness_evaluation", none⟩).into : E) :: after)) base index := by
  have facts : ∀ x ∈ roundSlots (base + 1) 0 ⟨level, "fused", none⟩ n (2 + 1) .plain ++
      ((⟨base + 1 + n, 0, ⟨level, "witness_evaluation", none⟩, 1, .single⟩ : Slot) ::
        afterSlot (base + 1 + n)), x.Back read wire E plain s K := facts
  obtain ⟨rounds, facts⟩ := List.forall_mem_append.mp facts
  obtain ⟨value, facts⟩ := List.forall_mem_cons.mp facts
  refine fit_draw fun lt => fit_plainRounds s _ n 2 positive _ (base + 1) 0 _ lt rounds
    fun le => ?_
  exact fit_recv (value (base + 1 + n) 0 rfl rfl le) (ends _ le facts)

/-- The path after the last stage of the range proof from the stage `base`. -/
theorem fit_closing (level : ℕ) (F : Fold) (bin : Bool) (n : ℕ) (positive : 0 < n)
    {after : List Move} {afterSlot : ℕ → List Slot}
    (ends : ∀ base, base ≤ K → (∀ x ∈ afterSlot base, x.Back read wire E plain s K) →
      Sends (HonestOk read wire E plain) K after base 1)
    (base index : ℕ) (facts : ∀ x ∈ closingSlots level bin n afterSlot base,
      x.Back read wire E plain s K) :
    Sends (HonestOk read wire E plain) K (closingAt E pub s level F bin n after) base index := by
  cases bin with
  | false => exact fit_fused s pub level F n positive ends base index facts
  | true => exact fit_draw fun _ => fit_fused s pub level F n positive ends (base + 1) 0 facts

/-- The last stage of the range proof from the stage `base`, and the path after it. -/
theorem fit_last (level : ℕ) (F : Fold) (sq bin : Bool) (n : ℕ) (positive : 0 < n)
    {after : List Move} {afterSlot : ℕ → List Slot}
    (ends : ∀ base, base ≤ K → (∀ x ∈ afterSlot base, x.Back read wire E plain s K) →
      Sends (HonestOk read wire E plain) K after base 1)
    (base : ℕ) (le : base ≤ K)
    (facts : ∀ x ∈ lastSlots level sq bin n F afterSlot base, x.Back read wire E plain s K)
    (claim : Ext) :
    Sends (HonestOk read wire E plain) K (lastAt E pub s level F sq bin n after claim) base 0 := by
  cases sq with
  | true =>
      have facts : ∀ x ∈ (⟨base, 0, ⟨level, "norm.response_l2_sq", none⟩, 0, .integer⟩ : Slot) ::
          (roundSlots (base + 1) 0 ⟨level, "norm.sumcheck", none⟩ n (leafDegree F.logBasis + 1)
              .plain ++
            ⟨base + 1 + n, 0, ⟨level, "norm.virtual_evaluations", none⟩, 1, .left⟩ ::
              ⟨base + 1 + n, 0, ⟨level, "range.image", none⟩, 1, .right⟩ ::
                closingSlots level bin n afterSlot (base + 1 + n + 1)),
          x.Back read wire E plain s K := facts
      obtain ⟨energy, facts⟩ := List.forall_mem_cons.mp facts
      obtain ⟨rounds, facts⟩ := List.forall_mem_append.mp facts
      obtain ⟨left, facts⟩ := List.forall_mem_cons.mp facts
      obtain ⟨right, facts⟩ := List.forall_mem_cons.mp facts
      simp only [lastAt, normFull]
      refine fit_recv (energy base 0 rfl rfl le) (fit_draw fun lt => ?_)
      refine fit_plainRounds s _ n _ positive _ (base + 1) 0 _ lt rounds fun le' => ?_
      refine fit_recv ?_ (fit_draw fun _ => fit_closing s pub level F bin n positive ends _ 0 facts)
      exact Prod.ext (left (base + 1 + n) 0 rfl rfl le') (right (base + 1 + n) 0 rfl rfl le')
  | false =>
      have facts : ∀ x ∈ roundSlots base 0 ⟨level, "range.leaf", none⟩ n
            (rangeLeaf (2 ^ F.logBasis)) .listed ++
          ((⟨base + n, 0, ⟨level, "range.image", none⟩, 1, .single⟩ : Slot) ::
            closingSlots level bin n afterSlot (base + n)),
          x.Back read wire E plain s K := facts
      obtain ⟨rounds, facts⟩ := List.forall_mem_append.mp facts
      obtain ⟨image, facts⟩ := List.forall_mem_cons.mp facts
      simp only [lastAt, leafPath]
      rw [List.append_assoc, List.singleton_append]
      refine fit_eqRounds s _ n _ base _ le rounds fun le' => ?_
      exact fit_recv (image (base + n) 0 rfl rfl le')
        (fit_closing s pub level F bin n positive ends (base + n) (0 + 1) facts)

/-- The part of the path of the level after its fused sum-check, from the index 1 of the stage
`base` of `v_W`. -/
theorem fit_after (level : ℕ) :
    ∀ (a : After), 0 < a.rounds → ∀ base, base ≤ K →
      (∀ x ∈ afterSlots level a base, x.Back read wire E plain s K) →
      Sends (HonestOk read wire E plain) K (a.path E s level) base 1
  | .none, _, _, _, _ => trivial
  | .stage3 m, positive, base, le, facts => by
      have facts : ∀ x ∈ (⟨base, 1, ⟨level, "stage3.setup_claim", none⟩, 1, .single⟩ : Slot) ::
          (roundSlots base (1 + 1) ⟨level, "stage3", none⟩ m (1 + 1) .plain ++
            [⟨base + m, 0, ⟨level, "stage3.prefix_evaluation", none⟩, 1, .single⟩]),
          x.Back read wire E plain s K := facts
      obtain ⟨setup, facts⟩ := List.forall_mem_cons.mp facts
      obtain ⟨rounds, facts⟩ := List.forall_mem_append.mp facts
      obtain ⟨final, -⟩ := List.forall_mem_cons.mp facts
      simp only [After.path, stage3At, stage3Path]
      exact fit_recv (setup base 1 rfl rfl le) (fit_plainRounds s _ m 1 positive _ base (1 + 1) _ le
        rounds fun le' => fit_recv (final (base + m) 0 rfl rfl le') trivial)
  | .tensor ν, positive, base, le, facts => by
      have facts : ∀ x ∈ (⟨base, 1, ⟨level + 1, "tensor.partials", none⟩, 2, .pair⟩ : Slot) ::
          (roundSlots (base + 1) 0 ⟨level + 1, "tensor.sumcheck", none⟩ ν (1 + 1) .plain ++
            [⟨base + 1 + ν, 0, ⟨level + 1, "tensor.final_claims", none⟩, 1, .single⟩]),
          x.Back read wire E plain s K := facts
      simp only [After.path, tensorAt, tensorFull]
      obtain ⟨pair, facts⟩ := List.forall_mem_cons.mp facts
      obtain ⟨rounds, facts⟩ := List.forall_mem_append.mp facts
      obtain ⟨final, -⟩ := List.forall_mem_cons.mp facts
      exact fit_recv (pair base 1 rfl rfl le) (fit_draw fun lt => fit_plainRounds s _ ν 1 positive _
        (base + 1) 0 _ lt rounds fun le' => fit_recv (final (base + 1 + ν) 0 rfl rfl le') trivial)

/-- When each slot of `pathSlots` has `Slot.Back` on the state `s`, each message of `pathAt` on
`s` from the stage `first` has `HonestOk`, up to the stage `K`. -/
theorem fit_pathAt (level : ℕ) (F : Fold) (sq bin : Bool) (n batch : ℕ) (stages : List (ℕ × ℕ))
    {after : List Move} {afterSlot : ℕ → List Slot} (positive : 0 < n)
    (ends : ∀ base, base ≤ K → (∀ x ∈ afterSlot base, x.Back read wire E plain s K) →
      Sends (HonestOk read wire E plain) K after base 1)
    (first : ℕ) (facts : ∀ x ∈ pathSlots level sq bin n F stages afterSlot first,
      x.Back read wire E plain s K) :
    Sends (HonestOk read wire E plain) K (pathAt E pub s level F sq bin n batch stages after)
      first 0 := by
  unfold pathAt
  exact fit_draw fun _ => fit_draw fun _ => fit_draw fun lt =>
    fit_stages s level n (fun base le rest claim =>
      fit_last s pub level F sq bin n positive ends base le rest claim) stages _ 1 Ext.zero lt facts

end Slots

end NightstreamFPrime.Spec.Compression.Akita.Replay
