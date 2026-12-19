-- SuperNeo #296, 68b0b0d, formal/nightstream-fprime/NightstreamFPrime/Spec/RandomOracle.lean.
import Mathlib.Algebra.Order.BigOperators.Expect
import Mathlib.Data.Fintype.Pi
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! `escape_le` and `pinned_le` restate Ironwood's `escapesDuringC_measure_le'` and `xEscAtPoint_measure_le` (zcash/ironwood 86e3c7026db8, Apache-2.0 or MIT). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.RandomOracle

open scoped BigOperators

universe uPoint uAnswer uOutput

inductive OracleComp (Point : Type uPoint) (Answer : Type uAnswer) (Output : Type uOutput) :
    Type (max uPoint uAnswer uOutput) where
  | done (output : Output)
  | query (point : Point) (next : Answer → OracleComp Point Answer Output)

structure RunRecord (Point : Type uPoint) (Output : Type uOutput) where
  output : Output
  queries : List Point

namespace OracleComp

variable {Point : Type uPoint} {Answer : Type uAnswer} {Output : Type uOutput}

def run (oracle : Point → Answer) : OracleComp Point Answer Output → Output
  | done output => output
  | query point next => (next (oracle point)).run oracle

def queries (oracle : Point → Answer) : OracleComp Point Answer Output → List Point
  | done _ => []
  | query point next => point :: (next (oracle point)).queries oracle

inductive QueryBound : OracleComp Point Answer Output → Nat → Prop
  | done (output : Output) (bound : Nat) : QueryBound (done output) bound
  | query (point : Point) (next : Answer → OracleComp Point Answer Output) (bound : Nat)
      (each : ∀ answer, QueryBound (next answer) bound) :
      QueryBound (query point next) (bound + 1)

def thenQuery (point : Output → Point) : OracleComp Point Answer Output →
    OracleComp Point Answer Output
  | done output => query (point output) fun _ => done output
  | query asked next => query asked fun answer => (next answer).thenQuery point

theorem mem_queries_thenQuery (point : Output → Point) (oracle : Point → Answer)
    (computation : OracleComp Point Answer Output) :
    point (computation.run oracle) ∈ (computation.thenQuery point).queries oracle := by
  induction computation with
  | done => exact List.mem_cons_self
  | query asked next inductionHypothesis =>
      exact List.mem_cons_of_mem _ (inductionHypothesis (oracle asked))

theorem QueryBound.thenQuery {point : Output → Point}
    {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) :
    (computation.thenQuery point).QueryBound (bound + 1) := by
  induction bounded with
  | done output bound => exact .query _ _ bound fun _ => .done output bound
  | query asked next bound _ inductionHypothesis =>
      exact .query asked _ (bound + 1) inductionHypothesis

def queryAll (output : Output) : List Point → OracleComp Point Answer Output
  | [] => done output
  | point :: rest => query point fun _ => queryAll output rest

def thenQueries (points : Output → List Point) : OracleComp Point Answer Output →
    OracleComp Point Answer Output
  | done output => queryAll output (points output)
  | query asked next => query asked fun answer => (next answer).thenQueries points

private theorem run_queryAll (oracle : Point → Answer) (output : Output) (points : List Point) :
    (queryAll output points).run oracle = output := by
  induction points with
  | nil => rfl
  | cons point rest inductionHypothesis => exact inductionHypothesis

private theorem queries_queryAll (oracle : Point → Answer) (output : Output) (points : List Point) :
    (queryAll output points : OracleComp Point Answer Output).queries oracle = points := by
  induction points with
  | nil => rfl
  | cons point rest inductionHypothesis => exact congrArg (point :: ·) inductionHypothesis

theorem queries_thenQueries (points : Output → List Point) (oracle : Point → Answer)
    (computation : OracleComp Point Answer Output) :
    (computation.thenQueries points).queries oracle =
      computation.queries oracle ++ points (computation.run oracle) := by
  induction computation with
  | done output => exact queries_queryAll oracle output (points output)
  | query asked next inductionHypothesis => exact congrArg (asked :: ·) (inductionHypothesis (oracle asked))

theorem mem_queries_thenQueries (points : Output → List Point) (oracle : Point → Answer)
    (computation : OracleComp Point Answer Output) {point : Point}
    (member : point ∈ points (computation.run oracle)) :
    point ∈ (computation.thenQueries points).queries oracle := by
  induction computation with
  | done output =>
      change point ∈ (queryAll output (points output) : OracleComp Point Answer Output).queries oracle
      rw [queries_queryAll]
      exact member
  | query asked next inductionHypothesis =>
      exact List.mem_cons_of_mem _ (inductionHypothesis (oracle asked) member)

theorem QueryBound.thenQueries {points : Output → List Point} {count : Nat}
    (counted : ∀ output, (points output).length ≤ count)
    {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) :
    (computation.thenQueries points).QueryBound (bound + count) := by
  induction bounded with
  | done output bound =>
      have listed : ∀ (rest : List Point) (extra : Nat), rest.length ≤ extra →
          (queryAll output rest : OracleComp Point Answer Output).QueryBound (bound + extra) := by
        intro rest
        induction rest with
        | nil => exact fun extra _ => .done output _
        | cons point rest inductionHypothesis =>
            intro extra short
            obtain ⟨smaller, rfl⟩ : ∃ smaller, extra = smaller + 1 :=
              ⟨extra - 1, by simp at short; omega⟩
            exact .query point _ (bound + smaller) fun _ =>
              inductionHypothesis smaller (by simpa using short)
      exact listed (points output) count (counted output)
  | query asked next bound _ inductionHypothesis =>
      rw [show bound + 1 + count = (bound + count) + 1 by omega]
      exact .query asked _ (bound + count) inductionHypothesis

theorem QueryBound.queries_length_le {computation : OracleComp Point Answer Output}
    {bound : Nat} (bounded : computation.QueryBound bound) (oracle : Point → Answer) :
    (computation.queries oracle).length ≤ bound := by
  induction bounded with
  | done => exact Nat.zero_le _
  | query asked next bound _ inductionHypothesis =>
      exact Nat.succ_le_succ (inductionHypothesis (oracle asked))

theorem mem_queries_update_iff [DecidableEq Point] (oracle : Point → Answer) (point : Point)
    (answer : Answer) (computation : OracleComp Point Answer Output) :
    point ∈ computation.queries (Function.update oracle point answer) ↔
      point ∈ computation.queries oracle := by
  induction computation with
  | done => simp [queries]
  | query asked next inductionHypothesis =>
      by_cases same : asked = point
      · subst same
        simp [queries]
      · simp only [queries, List.mem_cons, Function.update_of_ne same]
        rw [inductionHypothesis (oracle asked)]

theorem take_succ_queries_congr (oracle other : Point → Answer)
    (computation : OracleComp Point Answer Output) (index : Nat)
    (agree : ∀ point ∈ (computation.queries oracle).take index, oracle point = other point) :
    (computation.queries other).take (index + 1) = (computation.queries oracle).take (index + 1) := by
  induction computation generalizing index with
  | done => rfl
  | query asked next inductionHypothesis =>
      cases index with
      | zero => rfl
      | succ index =>
          have first : oracle asked = other asked := agree asked (by simp [queries])
          simp only [queries, List.take_succ_cons, first]
          congr 1
          apply inductionHypothesis
          intro point inside
          rw [← first] at inside
          apply agree point
          simp only [queries, List.take_succ_cons, List.mem_cons]
          exact Or.inr inside

def record (computation : OracleComp Point Answer Output) (oracle : Point → Answer) :
    RunRecord Point Output :=
  ⟨computation.run oracle, computation.queries oracle⟩

theorem run_congr (oracle other : Point → Answer) (computation : OracleComp Point Answer Output)
    (agree : ∀ point ∈ computation.queries oracle, oracle point = other point) :
    computation.run other = computation.run oracle := by
  induction computation with
  | done => rfl
  | query asked next inductionHypothesis =>
      have first : oracle asked = other asked := agree asked List.mem_cons_self
      change (next (other asked)).run other = (next (oracle asked)).run oracle
      rw [← first]
      exact inductionHypothesis (oracle asked) fun point inside => agree point (List.mem_cons_of_mem _ inside)

end OracleComp

section Probability

variable {Point : Type uPoint} {Answer : Type uAnswer} {Output : Type uOutput}
  [Fintype Point] [DecidableEq Point] [Fintype Answer] [Nonempty Answer]

attribute [local instance low] Classical.propDecidable

noncomputable def mass (answers : Set Answer) : ℝ :=
  𝔼 answer, if answer ∈ answers then 1 else 0

def Local (bad : Point → (Point → Answer) → Set Answer) : Prop :=
  ∀ point oracle answer, bad point (Function.update oracle point answer) = bad point oracle

theorem expect_update (point : Point) (value : (Point → Answer) → ℝ) :
    𝔼 oracle, value oracle = 𝔼 oracle, 𝔼 answer, value (Function.update oracle point answer) := by
  let swap : (Point → Answer) × Answer ≃ (Point → Answer) × Answer :=
    { toFun := fun pair => (Function.update pair.1 point pair.2, pair.1 point)
      invFun := fun pair => (Function.update pair.1 point pair.2, pair.1 point)
      left_inv := fun pair => by simp
      right_inv := fun pair => by simp }
  have sums : ∑ oracle, ∑ answer, value (Function.update oracle point answer) =
      Fintype.card Answer * ∑ oracle, value oracle := by
    rw [← Fintype.sum_prod_type', Fintype.sum_equiv swap
      (fun pair => value (Function.update pair.1 point pair.2)) (fun pair => value pair.1)
      (fun _ => rfl), Fintype.sum_prod_type, Finset.mul_sum]
    simp
  simp only [Finset.expect_eq_sum_div_card, Finset.card_univ, div_eq_mul_inv, ← Finset.sum_mul]
  rw [sums]
  have positive : (0 : ℝ) < Fintype.card Answer := by exact_mod_cast Fintype.card_pos
  field_simp

theorem expect_eval (point : Point) (value : Answer → ℝ) :
    𝔼 oracle : Point → Answer, value (oracle point) = 𝔼 answer, value answer := by
  rw [expect_update point]
  simp only [Function.update_self]
  exact Finset.expect_const Finset.univ_nonempty _

omit [Fintype Point] [DecidableEq Point] [Fintype Answer] [Nonempty Answer] in
/-- A uniform whole is a uniform whole with one part drawn again, for a part that `get` reads
and `set` writes. -/
theorem expect_lens {Whole Part : Type*} [Fintype Whole] [Fintype Part] [Nonempty Part]
    (get : Whole → Part) (set : Whole → Part → Whole)
    (get_set : ∀ whole part, get (set whole part) = part)
    (set_get : ∀ whole, set whole (get whole) = whole)
    (set_set : ∀ whole part part', set (set whole part) part' = set whole part')
    (value : Whole → ℝ) :
    𝔼 whole, value whole = 𝔼 whole, 𝔼 part, value (set whole part) := by
  let swap : Whole × Part ≃ Whole × Part :=
    { toFun := fun pair => (set pair.1 pair.2, get pair.1)
      invFun := fun pair => (set pair.1 pair.2, get pair.1)
      left_inv := fun pair => by simp [set_set, set_get, get_set]
      right_inv := fun pair => by simp [set_set, set_get, get_set] }
  have sums : ∑ whole, ∑ part, value (set whole part) =
      Fintype.card Part * ∑ whole, value whole := by
    rw [← Fintype.sum_prod_type', Fintype.sum_equiv swap
      (fun pair => value (set pair.1 pair.2)) (fun pair => value pair.1) (fun _ => rfl),
      Fintype.sum_prod_type, Finset.mul_sum]
    simp
  simp only [Finset.expect_eq_sum_div_card, Finset.card_univ, div_eq_mul_inv, ← Finset.sum_mul]
  rw [sums]
  have positive : (0 : ℝ) < Fintype.card Part := by exact_mod_cast Fintype.card_pos
  field_simp

def overlay (fixed : Finset Point) (values oracle : Point → Answer) : Point → Answer :=
  fun point => if point ∈ fixed then values point else oracle point

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
private theorem overlay_update {fixed : Finset Point} {point : Point} (outside : point ∉ fixed)
    (values oracle : Point → Answer) (answer : Answer) :
    overlay fixed values (Function.update oracle point answer) =
      overlay (insert point fixed) (Function.update values point answer) oracle := by
  funext other
  by_cases same : other = point
  · subst same
    simp [overlay, outside]
  · simp [overlay, same]

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
private theorem update_overlay {fixed : Finset Point} {point : Point} (outside : point ∉ fixed)
    (values oracle : Point → Answer) (answer : Answer) :
    overlay fixed values (Function.update oracle point answer) =
      Function.update (overlay fixed values oracle) point answer := by
  funext other
  by_cases same : other = point
  · subst same
    simp [overlay, outside]
  · simp [overlay, same]

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
private theorem overlay_empty (values oracle : Point → Answer) : overlay ∅ values oracle = oracle := by
  funext point
  simp [overlay]

private def Escapes (bad : Point → (Point → Answer) → Set Answer)
    (computation : OracleComp Point Answer Output) (fixed : Finset Point)
    (oracle : Point → Answer) : Prop :=
  ∃ point ∈ computation.queries oracle, point ∉ fixed ∧ oracle point ∈ bad point oracle

variable (bad : Point → (Point → Answer) → Set Answer) (local_ : Local bad) (ε : ℝ)
  (small : ∀ point oracle, mass (bad point oracle) ≤ ε) (nonnegative : 0 ≤ ε)

include local_ small nonnegative in
private theorem escape_le_over {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) (fixed : Finset Point) (values : Point → Answer) :
    𝔼 oracle, (if Escapes bad computation fixed (overlay fixed values oracle) then (1 : ℝ) else 0) ≤
      bound * ε := by
  induction bounded generalizing fixed values with
  | done output bound =>
      simp only [Escapes, OracleComp.queries, List.not_mem_nil, false_and, exists_false,
        ite_false, Finset.expect_const_zero]
      positivity
  | query point next bound _ inductionHypothesis =>
      by_cases inside : point ∈ fixed
      · have same (oracle : Point → Answer) :
            Escapes bad (.query point next) fixed (overlay fixed values oracle) ↔
              Escapes bad (next (values point)) fixed (overlay fixed values oracle) := by
          simp [Escapes, OracleComp.queries, overlay, inside]
        simp only [same]
        refine (inductionHypothesis (values point) fixed values).trans ?_
        push_cast
        linarith
      · let first (oracle : Point → Answer) : Prop :=
          overlay fixed values oracle point ∈ bad point (overlay fixed values oracle)
        let later (oracle : Point → Answer) : Prop :=
          Escapes bad (next (overlay fixed values oracle point)) (insert point fixed)
            (overlay fixed values oracle)
        have split (oracle : Point → Answer) :
            (if Escapes bad (.query point next) fixed (overlay fixed values oracle) then (1 : ℝ)
              else 0) ≤
              (if first oracle then 1 else 0) + (if later oracle then 1 else 0) := by
          have firstNonnegative : (0 : ℝ) ≤ if first oracle then 1 else 0 := by
            split <;> norm_num
          have laterNonnegative : (0 : ℝ) ≤ if later oracle then 1 else 0 := by
            split <;> norm_num
          by_cases escapes : Escapes bad (.query point next) fixed (overlay fixed values oracle)
          · rw [ite_eq_left escapes]
            obtain ⟨other, member, outside, isBad⟩ := escapes
            by_cases same : other = point
            · rw [same] at isBad
              have holds : first oracle := isBad
              rw [ite_eq_left holds]
              linarith
            · have tail : other ∈ (next (overlay fixed values oracle point)).queries
                  (overlay fixed values oracle) := by
                simpa [OracleComp.queries, same] using member
              have holds : later oracle :=
                ⟨other, tail, by simp [same, outside], isBad⟩
              rw [ite_eq_left holds]
              linarith
          · rw [ite_eq_right escapes]
            linarith
        have firstBound :
            𝔼 oracle, (if first oracle then (1 : ℝ) else 0) ≤ ε := by
          rw [expect_update point]
          simp only [first, update_overlay inside, Function.update_self, local_ point]
          refine (Finset.expect_le_expect fun oracle _ => small point
            (overlay fixed values oracle)).trans ?_
          exact (Finset.expect_const Finset.univ_nonempty ε).le
        have laterBound :
            𝔼 oracle, (if later oracle then (1 : ℝ) else 0) ≤ bound * ε := by
          rw [expect_update point]
          have reached (oracle : Point → Answer) (answer : Answer) :
              overlay (insert point fixed) (Function.update values point answer) oracle point =
                answer := by
            simp [overlay]
          simp only [later, overlay_update inside, reached]
          rw [Finset.expect_comm]
          refine (Finset.expect_le_expect fun answer _ => inductionHypothesis answer
            (insert point fixed) (Function.update values point answer)).trans ?_
          exact (Finset.expect_const Finset.univ_nonempty _).le
        calc
          _ ≤ 𝔼 oracle, ((if first oracle then (1 : ℝ) else 0) +
                (if later oracle then 1 else 0)) :=
            Finset.expect_le_expect fun oracle _ => split oracle
          _ = (𝔼 oracle, if first oracle then (1 : ℝ) else 0) +
                𝔼 oracle, if later oracle then (1 : ℝ) else 0 :=
            Finset.expect_add_distrib _ _ _
          _ ≤ ε + bound * ε := add_le_add firstBound laterBound
          _ = ((bound + 1 : Nat) : ℝ) * ε := by push_cast; ring

include local_ small nonnegative in
theorem escape_le {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) :
    𝔼 oracle, (if ∃ point ∈ computation.queries oracle, oracle point ∈ bad point oracle
      then (1 : ℝ) else 0) ≤ bound * ε := by
  have escape := escape_le_over bad local_ ε small nonnegative bounded ∅ (fun point => Classical.arbitrary _)
  simpa [Escapes, overlay_empty] using escape

include local_ small nonnegative in
theorem pinned_le {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) (point : Output → Point) :
    𝔼 oracle, (if oracle (point (computation.run oracle)) ∈
      bad (point (computation.run oracle)) oracle then (1 : ℝ) else 0) ≤ (bound + 1) * ε := by
  have escape := escape_le bad local_ ε small nonnegative (bounded.thenQuery (point := point))
  refine (Finset.expect_le_expect fun oracle _ => ?_).trans (by exact_mod_cast escape)
  by_cases isBad : oracle (point (computation.run oracle)) ∈
      bad (point (computation.run oracle)) oracle
  · have queried : ∃ asked ∈ (computation.thenQuery point).queries oracle,
        oracle asked ∈ bad asked oracle :=
      ⟨_, computation.mem_queries_thenQuery point oracle, isBad⟩
    simp only [ite_eq_left isBad, ite_eq_left queried]
    norm_num
  · simp only [ite_eq_right isBad]
    split <;> norm_num

/-- Two different queried points with one answer. -/
def Collision (queries : List Point) (oracle : Point → Answer) : Prop :=
  ∃ point ∈ queries, ∃ other ∈ queries, point ≠ other ∧ oracle point = oracle other

private def CollidesFrom (computation : OracleComp Point Answer Output) (fixed : Finset Point)
    (oracle : Point → Answer) : Prop :=
  ∃ point ∈ computation.queries oracle, point ∉ fixed ∧ ∃ other,
    (other ∈ fixed ∨ other ∈ computation.queries oracle) ∧ other ≠ point ∧
      oracle other = oracle point

private theorem collides_le_over {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) (fixed : Finset Point) (values : Point → Answer) :
    𝔼 oracle, (if CollidesFrom computation fixed (overlay fixed values oracle) then (1 : ℝ)
      else 0) ≤ ((bound * fixed.card + bound.choose 2 : Nat) : ℝ) / Fintype.card Answer := by
  have card : (0 : ℝ) < Fintype.card Answer := by exact_mod_cast Fintype.card_pos
  induction bounded generalizing fixed values with
  | done output bound =>
      have none (oracle : Point → Answer) :
          ¬ CollidesFrom (OracleComp.done output) fixed oracle := by
        rintro ⟨point, member, _⟩
        simp [OracleComp.queries] at member
      simp only [none, ite_false, Finset.expect_const_zero]
      positivity
  | query point next bound _ inductionHypothesis =>
      have grows : ((bound * fixed.card + bound.choose 2 : Nat) : ℝ) / Fintype.card Answer ≤
          (((bound + 1) * fixed.card + (bound + 1).choose 2 : Nat) : ℝ) / Fintype.card Answer := by
        refine div_le_div_of_nonneg_right ?_ card.le
        have more : bound * fixed.card ≤ (bound + 1) * fixed.card :=
          Nat.mul_le_mul_right _ (Nat.le_succ bound)
        have pairs : bound.choose 2 ≤ (bound + 1).choose 2 := Nat.choose_le_succ bound 2
        exact_mod_cast Nat.add_le_add more pairs
      by_cases inside : point ∈ fixed
      · have same (oracle : Point → Answer) :
            CollidesFrom (.query point next) fixed (overlay fixed values oracle) →
              CollidesFrom (next (values point)) fixed (overlay fixed values oracle) := by
          rintro ⟨asked, member, outside, other, otherMember, different, equal⟩
          have fixedPoint : overlay fixed values oracle point = values point := by
            simp [overlay, inside]
          simp only [OracleComp.queries, List.mem_cons, fixedPoint] at member otherMember
          have askedNe : asked ≠ point := fun equal => outside (equal ▸ inside)
          refine ⟨asked, member.resolve_left askedNe, outside, other, ?_, different, equal⟩
          rcases otherMember with inFixed | isPoint | later
          · exact Or.inl inFixed
          · exact Or.inl (isPoint ▸ inside)
          · exact Or.inr later
        refine (Finset.expect_le_expect fun oracle _ => ?_).trans
          ((inductionHypothesis (values point) fixed values).trans grows)
        by_cases collides : CollidesFrom (.query point next) fixed (overlay fixed values oracle)
        · rw [ite_eq_left collides, ite_eq_left (same oracle collides)]
        · rw [ite_eq_right collides]
          split <;> norm_num
      · let first (oracle : Point → Answer) : Prop := ∃ other ∈ fixed, values other = oracle point
        let later (oracle : Point → Answer) : Prop :=
          CollidesFrom (next (overlay fixed values oracle point)) (insert point fixed)
            (overlay fixed values oracle)
        have openPoint (oracle : Point → Answer) :
            overlay fixed values oracle point = oracle point := by
          simp [overlay, inside]
        have split (oracle : Point → Answer) :
            (if CollidesFrom (.query point next) fixed (overlay fixed values oracle) then (1 : ℝ)
              else 0) ≤ (if first oracle then 1 else 0) + (if later oracle then 1 else 0) := by
          have firstNonnegative : (0 : ℝ) ≤ if first oracle then 1 else 0 := by
            split <;> norm_num
          have laterNonnegative : (0 : ℝ) ≤ if later oracle then 1 else 0 := by
            split <;> norm_num
          have firstOne (holds : first oracle) : (1 : ℝ) ≤ (if first oracle then 1 else 0) +
              (if later oracle then 1 else 0) := by
            rw [ite_eq_left holds]
            linarith
          have laterOne (holds : later oracle) : (1 : ℝ) ≤ (if first oracle then 1 else 0) +
              (if later oracle then 1 else 0) := by
            rw [ite_eq_left holds]
            linarith
          by_cases collides : CollidesFrom (.query point next) fixed (overlay fixed values oracle)
          · rw [ite_eq_left collides]
            obtain ⟨asked, member, outside, other, otherMember, different, equal⟩ := collides
            have fixedValue {other : Point} (inFixed : other ∈ fixed) :
                overlay fixed values oracle other = values other := by
              simp [overlay, inFixed]
            have firstOf {other : Point} (inFixed : other ∈ fixed)
                (same : overlay fixed values oracle other = overlay fixed values oracle point) :
                first oracle :=
              ⟨other, inFixed, by rw [← fixedValue inFixed, same, openPoint]⟩
            simp only [OracleComp.queries, List.mem_cons] at member otherMember
            by_cases askedPoint : asked = point
            · subst askedPoint
              rcases otherMember with inFixed | isPoint | tail
              · exact firstOne (firstOf inFixed equal)
              · exact absurd isPoint different
              · by_cases otherFixed : other ∈ fixed
                · exact firstOne (firstOf otherFixed equal)
                · refine laterOne ⟨other, tail, ?_, asked, Or.inl (Finset.mem_insert_self _ _),
                    Ne.symm different, equal.symm⟩
                  simp only [Finset.mem_insert, not_or]
                  exact ⟨different, otherFixed⟩
            · refine laterOne ⟨asked, member.resolve_left askedPoint, ?_, other, ?_, different,
                equal⟩
              · simp only [Finset.mem_insert, not_or]
                exact ⟨askedPoint, outside⟩
              · rcases otherMember with inFixed | isPoint | tail
                · exact Or.inl (Finset.mem_insert_of_mem inFixed)
                · exact Or.inl (isPoint ▸ Finset.mem_insert_self _ _)
                · exact Or.inr tail
          · rw [ite_eq_right collides]
            linarith
        have single (other : Point) :
            𝔼 answer : Answer, (if values other = answer then (1 : ℝ) else 0) =
              1 / Fintype.card Answer := by
          rw [Finset.expect_eq_sum_div_card, Finset.sum_ite_eq]
          simp
        have firstBound :
            𝔼 oracle, (if first oracle then (1 : ℝ) else 0) ≤
              (fixed.card : ℝ) / Fintype.card Answer := by
          rw [expect_eval point (fun answer => if ∃ other ∈ fixed, values other = answer then
            (1 : ℝ) else 0)]
          calc
            _ ≤ 𝔼 answer : Answer, ∑ other ∈ fixed,
                  (if values other = answer then (1 : ℝ) else 0) := by
              refine Finset.expect_le_expect fun answer _ => ?_
              by_cases found : ∃ other ∈ fixed, values other = answer
              · rw [ite_eq_left found]
                obtain ⟨other, inFixed, equal⟩ := found
                have one := Finset.single_le_sum
                  (f := fun other => if values other = answer then (1 : ℝ) else 0)
                  (fun _ _ => by split <;> norm_num) inFixed
                simpa [equal] using one
              · rw [ite_eq_right found]
                exact Finset.sum_nonneg fun _ _ => by split <;> norm_num
            _ = (fixed.card : ℝ) / Fintype.card Answer := by
              rw [Finset.expect_sum_comm]
              simp only [single, Finset.sum_const, nsmul_eq_mul]
              ring
        have laterBound :
            𝔼 oracle, (if later oracle then (1 : ℝ) else 0) ≤
              ((bound * (fixed.card + 1) + bound.choose 2 : Nat) : ℝ) / Fintype.card Answer := by
          rw [expect_update point]
          have reached (oracle : Point → Answer) (answer : Answer) :
              overlay (insert point fixed) (Function.update values point answer) oracle point =
                answer := by
            simp [overlay]
          simp only [later, overlay_update inside, reached]
          rw [Finset.expect_comm]
          refine (Finset.expect_le_expect fun answer _ => (inductionHypothesis answer
            (insert point fixed) (Function.update values point answer)).trans
              (le_of_eq ?_)).trans (Finset.expect_const Finset.univ_nonempty _).le
          rw [Finset.card_insert_of_notMem inside]
        calc
          _ ≤ 𝔼 oracle, ((if first oracle then (1 : ℝ) else 0) +
                (if later oracle then 1 else 0)) :=
            Finset.expect_le_expect fun oracle _ => split oracle
          _ = (𝔼 oracle, if first oracle then (1 : ℝ) else 0) +
                𝔼 oracle, if later oracle then (1 : ℝ) else 0 :=
            Finset.expect_add_distrib _ _ _
          _ ≤ (fixed.card : ℝ) / Fintype.card Answer +
                ((bound * (fixed.card + 1) + bound.choose 2 : Nat) : ℝ) / Fintype.card Answer :=
            add_le_add firstBound laterBound
          _ = (((bound + 1) * fixed.card + (bound + 1).choose 2 : Nat) : ℝ) /
                Fintype.card Answer := by
            rw [Nat.choose_succ_succ, Nat.choose_one_right]
            push_cast
            ring

/-- An oracle computation with at most `Q` queries queries two different points with one answer
with probability at most `C(Q, 2)/|Answer|` (the birthday bound). -/
theorem collision_le {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) :
    𝔼 oracle, (if Collision (computation.queries oracle) oracle then (1 : ℝ) else 0) ≤
      (bound.choose 2 : ℝ) / Fintype.card Answer := by
  have over := collides_le_over bounded ∅ (fun _ => Classical.arbitrary _)
  simp only [overlay_empty, Finset.card_empty, Nat.mul_zero, Nat.zero_add] at over
  refine (Finset.expect_le_expect fun oracle _ => ?_).trans over
  by_cases collides : Collision (computation.queries oracle) oracle
  · obtain ⟨point, member, other, otherMember, different, equal⟩ := collides
    have from_ : CollidesFrom computation ∅ oracle :=
      ⟨point, member, Finset.notMem_empty _, other, Or.inr otherMember, Ne.symm different,
        equal.symm⟩
    rw [ite_eq_left ⟨point, member, other, otherMember, different, equal⟩, ite_eq_left from_]
  · rw [ite_eq_right collides]
    split <;> norm_num

/-- An adversary with at most `Q` queries outputs two different points with one answer with
probability at most `C(Q + 2, 2)/|Answer|`: the two points are queries of the adversary followed
by two queries. -/
theorem pair_collision_le (adversary : OracleComp Point Answer (Point × Point)) {bound : Nat}
    (bounded : adversary.QueryBound bound) :
    𝔼 oracle, (if (adversary.run oracle).1 ≠ (adversary.run oracle).2 ∧
        oracle (adversary.run oracle).1 = oracle (adversary.run oracle).2 then (1 : ℝ) else 0) ≤
      ((bound + 2).choose 2 : ℝ) / Fintype.card Answer := by
  have checked := collision_le (bounded.thenQueries
    (points := fun pair : Point × Point => [pair.1, pair.2]) (count := 2) fun _ => le_rfl)
  refine (Finset.expect_le_expect fun oracle _ => ?_).trans checked
  by_cases wins : (adversary.run oracle).1 ≠ (adversary.run oracle).2 ∧
      oracle (adversary.run oracle).1 = oracle (adversary.run oracle).2
  · have collides : Collision ((adversary.thenQueries fun pair : Point × Point =>
        [pair.1, pair.2]).queries oracle) oracle :=
      ⟨_, adversary.mem_queries_thenQueries _ oracle (by simp), _,
        adversary.mem_queries_thenQueries _ oracle (by simp), wins.1, wins.2⟩
    rw [ite_eq_left wins, ite_eq_left collides]
  · rw [ite_eq_right wins]
    split <;> norm_num

omit [Nonempty Answer] in
theorem mass_mono {small large : Set Answer} (inside : small ⊆ large) :
    mass small ≤ mass large :=
  Finset.expect_le_expect fun answer _ => by
    by_cases member : answer ∈ small
    · simp [member, inside member]
    · simp only [member, ite_false]
      split <;> norm_num

omit [Nonempty Answer] in
theorem mass_nonnegative (answers : Set Answer) : 0 ≤ mass answers :=
  Finset.expect_nonneg fun answer _ => by split <;> norm_num

theorem expect_pos {Item : Type*} [Fintype Item] {value : Item → ℝ}
    (nonnegative : ∀ item, 0 ≤ value item) {item : Item} (positive : 0 < value item) :
    0 < 𝔼 other, value other := by
  rw [Finset.expect_eq_sum_div_card]
  apply div_pos _ (by exact_mod_cast Finset.card_pos.mpr ⟨item, Finset.mem_univ item⟩)
  exact positive.trans_le (Finset.single_le_sum (fun other _ => nonnegative other)
    (Finset.mem_univ item))

omit [Nonempty Answer] in
private theorem expect_indicator (answers : Set Answer) (value : ℝ) :
    𝔼 answer, (if answer ∈ answers then value else 0) = value * mass answers := by
  unfold mass
  rw [Finset.mul_expect]
  exact Finset.expect_congr rfl fun answer _ => by split <;> simp

theorem expect_queried_le {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound) :
    𝔼 oracle, (∑ point, if point ∈ computation.queries oracle then (1 : ℝ) else 0) ≤ bound := by
  refine (Finset.expect_le_expect fun oracle _ => ?_).trans
    (Finset.expect_const Finset.univ_nonempty (bound : ℝ)).le
  have count : (∑ point, if point ∈ computation.queries oracle then (1 : ℝ) else 0) =
      ((computation.queries oracle).toFinset.card : ℝ) := by
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
    congr 2
    ext point
    simp
  rw [count]
  exact_mod_cast (List.toFinset_card_le _).trans (bounded.queries_length_le oracle)

section LineRetry

variable (success : Point → (Point → Answer) → Prop)

def lineSet (point : Point) (oracle : Point → Answer) : Set Answer :=
  {answer | success point (Function.update oracle point answer)}

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
theorem lineSet_update (point : Point) (oracle : Point → Answer) (answer : Answer) :
    lineSet success point (Function.update oracle point answer) = lineSet success point oracle := by
  ext candidate
  simp [lineSet]

noncomputable def repeatChance {Key : Type*} (key : Answer → Key) (point : Point)
    (oracle : Point → Answer) : ℝ :=
  mass (lineSet success point oracle ∩ {answer | key answer = key (oracle point)}) /
    mass (lineSet success point oracle)

noncomputable def retryCount (point : Point) (oracle : Point → Answer) : ℝ :=
  1 / mass (lineSet success point oracle)

omit [Fintype Point] [Nonempty Answer] in
theorem queried_of_mass {computation : OracleComp Point Answer Output}
    (queried : ∀ point oracle, success point oracle → point ∈ computation.queries oracle)
    (point : Point) (oracle : Point → Answer) (positive : mass (lineSet success point oracle) ≠ 0) :
    point ∈ computation.queries oracle := by
  by_contra absent
  apply positive
  unfold mass
  refine Finset.expect_eq_zero fun answer _ => ite_eq_right fun inside => absent ?_
  exact (OracleComp.mem_queries_update_iff oracle point answer computation).mp
    (queried point _ inside)

private theorem line_term_le {computation : OracleComp Point Answer Output}
    (queried : ∀ point oracle, success point oracle → point ∈ computation.queries oracle)
    (point : Point) (term : Set Answer → Answer → ℝ) (bound : ℝ)
    (local_ : ∀ set answer, answer ∈ set → term set answer ≤ bound / mass set)
    (nonnegative : 0 ≤ bound) :
    𝔼 oracle, (if success point oracle then
        term (lineSet success point oracle) (oracle point) else 0) ≤
      bound * 𝔼 oracle, (if point ∈ computation.queries oracle then (1 : ℝ) else 0) := by
  rw [expect_update point]
  rw [Finset.mul_expect]
  refine Finset.expect_le_expect fun oracle _ => ?_
  simp only [Function.update_self, lineSet_update]
  have rewrite (answer : Answer) :
      success point (Function.update oracle point answer) ↔
        answer ∈ lineSet success point oracle := Iff.rfl
  simp only [rewrite]
  calc
    _ ≤ 𝔼 answer, (if answer ∈ lineSet success point oracle then
          bound / mass (lineSet success point oracle) else 0) :=
      Finset.expect_le_expect fun answer _ => by
        by_cases inside : answer ∈ lineSet success point oracle
        · simp only [ite_eq_left inside]
          exact local_ _ answer inside
        · simp only [ite_eq_right inside, le_refl]
    _ = bound / mass (lineSet success point oracle) * mass (lineSet success point oracle) :=
      expect_indicator _ _
    _ ≤ bound * (if point ∈ computation.queries oracle then 1 else 0) := by
      by_cases positive : mass (lineSet success point oracle) = 0
      · rw [positive, mul_zero]
        split <;> nlinarith
      · rw [div_mul_cancel₀ _ positive, ite_eq_left (queried_of_mass success queried point oracle positive),
          mul_one]

theorem repeat_le {Key : Type*} (key : Answer → Key) (ε : ℝ)
    (small : ∀ value : Key, mass {answer | key answer = value} ≤ ε) (nonnegative : 0 ≤ ε)
    {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound)
    (queried : ∀ point oracle, success point oracle → point ∈ computation.queries oracle) :
    𝔼 oracle, (∑ point, if success point oracle then repeatChance success key point oracle else 0) ≤
      bound * ε := by
  rw [Finset.expect_sum_comm]
  calc
    _ ≤ ∑ point, ε * 𝔼 oracle, (if point ∈ computation.queries oracle then (1 : ℝ) else 0) :=
      Finset.sum_le_sum fun point _ => by
        refine le_trans (le_of_eq ?_) (line_term_le success queried point
          (fun set answer => mass (set ∩ {other | key other = key answer}) / mass set) ε
          (fun set answer _ => div_le_div_of_nonneg_right
            ((mass_mono Set.inter_subset_right).trans (small (key answer)))
            (mass_nonnegative set)) nonnegative)
        rfl
    _ = ε * 𝔼 oracle, (∑ point, if point ∈ computation.queries oracle then (1 : ℝ) else 0) := by
      rw [Finset.expect_sum_comm, Finset.mul_sum]
    _ ≤ ε * bound := mul_le_mul_of_nonneg_left (expect_queried_le bounded) nonnegative
    _ = bound * ε := mul_comm _ _

theorem retries_le {computation : OracleComp Point Answer Output} {bound : Nat}
    (bounded : computation.QueryBound bound)
    (queried : ∀ point oracle, success point oracle → point ∈ computation.queries oracle) :
    𝔼 oracle, (∑ point, if success point oracle then retryCount success point oracle else 0) ≤
      bound := by
  rw [Finset.expect_sum_comm]
  calc
    _ ≤ ∑ point, 1 * 𝔼 oracle, (if point ∈ computation.queries oracle then (1 : ℝ) else 0) :=
      Finset.sum_le_sum fun point _ =>
        line_term_le success queried point (fun set _ => 1 / mass set) 1
          (fun _ _ _ => le_rfl) zero_le_one
    _ ≤ bound := by
      simp only [one_mul]
      rw [← Finset.expect_sum_comm]
      exact expect_queried_le bounded

omit [Fintype Point] [DecidableEq Point] [Nonempty Answer] in
private theorem sum_weight (set : Set Answer) (positive : mass set ≠ 0) (extra : Set Answer) :
    ∑ answer, (if answer ∈ set then (1 : ℝ) else 0) / (Fintype.card Answer * mass set) *
        (if answer ∈ extra then 1 else 0) = mass (set ∩ extra) / mass set := by
  have nonempty : Nonempty Answer := by
    by_contra empty
    apply positive
    have none : (Finset.univ : Finset Answer) = ∅ :=
      Finset.univ_eq_empty_iff.mpr (not_nonempty_iff.mp empty)
    simp [mass, none]
  have card : (0 : ℝ) < Fintype.card Answer := by exact_mod_cast Fintype.card_pos
  have joint : mass (set ∩ extra) =
      (∑ answer, (if answer ∈ set then (1 : ℝ) else 0) * (if answer ∈ extra then 1 else 0)) /
        Fintype.card Answer := by
    rw [mass, Finset.expect_eq_sum_div_card, Finset.card_univ]
    congr 1
    exact Finset.sum_congr rfl fun answer _ => by
      by_cases left : answer ∈ set <;> by_cases right : answer ∈ extra <;> simp [left, right]
  have pull : ∑ answer, (if answer ∈ set then (1 : ℝ) else 0) / (Fintype.card Answer * mass set) *
        (if answer ∈ extra then 1 else 0) =
      (∑ answer, (if answer ∈ set then (1 : ℝ) else 0) * (if answer ∈ extra then 1 else 0)) *
        (Fintype.card Answer * mass set)⁻¹ := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [joint, pull]
  field_simp

noncomputable def retryWeight {Index : Type*} [Fintype Index] (sets : Index → Set Answer)
    (retries : Index → Answer) : ℝ :=
  ∏ index, (if retries index ∈ sets index then (1 : ℝ) else 0) /
    (Fintype.card Answer * mass (sets index))

omit [Fintype Point] [DecidableEq Point] [Nonempty Answer] in
theorem retryWeight_nonnegative {Index : Type*} [Fintype Index] (sets : Index → Set Answer)
    (retries : Index → Answer) : 0 ≤ retryWeight sets retries :=
  Finset.prod_nonneg fun _ _ => div_nonneg (by split <;> norm_num)
    (mul_nonneg (Nat.cast_nonneg _) (mass_nonnegative _))

omit [Fintype Point] [DecidableEq Point] [Nonempty Answer] in
theorem expected_bad_retries {Index : Type*} [Fintype Index] [DecidableEq Index]
    (sets : Index → Set Answer) (positive : ∀ index, mass (sets index) ≠ 0)
    (bad : Index → Set Answer) :
    ∑ retries : Index → Answer, retryWeight sets retries *
        (∑ index, if retries index ∈ bad index then (1 : ℝ) else 0) =
      ∑ index, mass (sets index ∩ bad index) / mass (sets index) := by
  calc
    _ = ∑ index, ∑ retries : Index → Answer, retryWeight sets retries *
          (if retries index ∈ bad index then (1 : ℝ) else 0) := by
      simp_rw [Finset.mul_sum]
      exact Finset.sum_comm
    _ = ∑ index, ∑ retries : Index → Answer, ∏ coordinate,
          (if retries coordinate ∈ sets coordinate then (1 : ℝ) else 0) /
              (Fintype.card Answer * mass (sets coordinate)) *
            (if coordinate = index then
              (if retries coordinate ∈ bad coordinate then 1 else 0) else 1) := by
      refine Finset.sum_congr rfl fun index _ => Finset.sum_congr rfl fun retries _ => ?_
      simp only [Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true,
        retryWeight]
    _ = ∑ index, ∏ coordinate, ∑ answer : Answer,
          (if answer ∈ sets coordinate then (1 : ℝ) else 0) /
              (Fintype.card Answer * mass (sets coordinate)) *
            (if coordinate = index then (if answer ∈ bad coordinate then 1 else 0) else 1) := by
      refine Finset.sum_congr rfl fun index _ => ?_
      rw [Fintype.prod_sum]
    _ = ∑ index, mass (sets index ∩ bad index) / mass (sets index) := by
      refine Finset.sum_congr rfl fun index _ => ?_
      rw [Finset.prod_eq_single index]
      · simpa using sum_weight (sets index) (positive index) (bad index)
      · intro coordinate _ different
        simpa [different, mul_one] using
          (sum_weight (sets coordinate) (positive coordinate) Set.univ).trans
            (by simp [div_self (positive coordinate)])
      · simp

omit [Fintype Point] [DecidableEq Point] [Nonempty Answer] in
theorem retryWeight_sum_eq_one {Index : Type*} [Fintype Index] [DecidableEq Index]
    (sets : Index → Set Answer) (positive : ∀ index, mass (sets index) ≠ 0) :
    ∑ retries : Index → Answer, retryWeight sets retries = 1 := by
  by_cases empty : IsEmpty Index
  · have single : ∀ retries : Index → Answer, retryWeight sets retries = 1 := fun _ => by
      simp [retryWeight]
    simp [single]
  · have nonempty : Nonempty Index := not_isEmpty_iff.mp empty
    have total := expected_bad_retries sets positive (fun _ => Set.univ)
    simp only [Set.mem_univ, ite_true, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
      Set.inter_univ, div_self (positive _)] at total
    have count : (0 : ℝ) < Fintype.card Index := by exact_mod_cast Fintype.card_pos
    rw [← Finset.sum_mul] at total
    field_simp at total
    linarith

omit [Fintype Point] [DecidableEq Point] [Nonempty Answer] in
theorem retryWeight_sum_le_one {Index : Type*} [Fintype Index] [DecidableEq Index]
    (sets : Index → Set Answer) : ∑ retries : Index → Answer, retryWeight sets retries ≤ 1 := by
  by_cases positive : ∀ index, mass (sets index) ≠ 0
  · exact (retryWeight_sum_eq_one sets positive).le
  · obtain ⟨index, zero⟩ := not_forall.mp positive
    have each : ∀ retries : Index → Answer, retryWeight sets retries = 0 := fun retries =>
      Finset.prod_eq_zero (Finset.mem_univ index) (by simp [not_not.mp zero])
    simp [each]

end LineRetry

def Stopping (stop : (Point → Answer) → Finset Point) : Prop :=
  ∀ oracle other, (∀ point ∈ stop oracle, oracle point = other point) → stop other = stop oracle

def queriedBefore (computation : OracleComp Point Answer Output) (index : Nat)
    (oracle : Point → Answer) : Finset Point :=
  ((computation.queries oracle).take index).toFinset

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
theorem queriedBefore_stopping (computation : OracleComp Point Answer Output) (index : Nat) :
    Stopping (queriedBefore computation index) := by
  intro oracle other agree
  have longer := OracleComp.take_succ_queries_congr oracle other computation index
    (fun point inside => agree point (List.mem_toFinset.mpr inside))
  have same : (computation.queries other).take index = (computation.queries oracle).take index := by
    have := congrArg (List.take index) longer
    simpa [List.take_take] using this
  simp only [queriedBefore, same]

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
theorem overlay_agree (fixed : Finset Point) (values oracle : Point → Answer) :
    ∀ point ∈ fixed, values point = overlay fixed values oracle point := by
  intro point inside
  simp [overlay, inside]

theorem expect_resample (stop : (Point → Answer) → Finset Point) (stopping : Stopping stop)
    (value : (Point → Answer) → ℝ) :
    𝔼 oracle, value oracle = 𝔼 oracle, 𝔼 fresh, value (overlay (stop oracle) oracle fresh) := by
  let swap : (Point → Answer) × (Point → Answer) → (Point → Answer) × (Point → Answer) :=
    fun pair => (overlay (stop pair.1) pair.1 pair.2, overlay (stop pair.1) pair.2 pair.1)
  have involutive : Function.Involutive swap := by
    rintro ⟨oracle, fresh⟩
    have same : stop (overlay (stop oracle) oracle fresh) = stop oracle :=
      stopping oracle _ (overlay_agree (stop oracle) oracle fresh)
    simp only [swap, same]
    refine Prod.ext (funext fun point => ?_) (funext fun point => ?_) <;>
      by_cases inside : point ∈ stop oracle <;> simp [overlay, inside]
  have sums : ∑ oracle, ∑ fresh, value (overlay (stop oracle) oracle fresh) =
      Fintype.card (Point → Answer) * ∑ oracle, value oracle := by
    rw [← Fintype.sum_prod_type', Fintype.sum_equiv involutive.toPerm
      (fun pair => value (swap pair).1) (fun pair => value pair.1) (fun _ => rfl),
      Fintype.sum_prod_type, Finset.mul_sum]
    simp
  simp only [Finset.expect_eq_sum_div_card, Finset.card_univ, div_eq_mul_inv, ← Finset.sum_mul]
  rw [sums]
  have positive : (0 : ℝ) < Fintype.card (Point → Answer) := by exact_mod_cast Fintype.card_pos
  field_simp

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
theorem overlay_self (fixed : Finset Point) (oracle : Point → Answer) :
    overlay fixed oracle oracle = oracle := by
  funext point
  by_cases inside : point ∈ fixed <;> simp [overlay, inside]

omit [Fintype Point] [Fintype Answer] [Nonempty Answer] in
theorem overlay_overlay (stop : (Point → Answer) → Finset Point) (stopping : Stopping stop)
    (oracle fresh other : Point → Answer) :
    stop (overlay (stop oracle) oracle fresh) = stop oracle ∧
      overlay (stop (overlay (stop oracle) oracle fresh)) (overlay (stop oracle) oracle fresh) other =
        overlay (stop oracle) oracle other := by
  have same : stop (overlay (stop oracle) oracle fresh) = stop oracle :=
    stopping oracle _ (overlay_agree (stop oracle) oracle fresh)
  refine ⟨same, ?_⟩
  rw [same]
  funext point
  by_cases inside : point ∈ stop oracle <;> simp [overlay, inside]

theorem expect_div_resampled (stop : (Point → Answer) → Finset Point) (stopping : Stopping stop)
    (value factor : (Point → Answer) → ℝ)
    (determined : ∀ oracle fresh, factor (overlay (stop oracle) oracle fresh) = factor oracle) :
    𝔼 oracle, factor oracle * value oracle / (𝔼 fresh, value (overlay (stop oracle) oracle fresh)) =
      𝔼 oracle, (if 𝔼 fresh, value (overlay (stop oracle) oracle fresh) = 0 then 0 else factor oracle) := by
  rw [expect_resample stop stopping]
  refine Finset.expect_congr rfl fun oracle _ => ?_
  have resampled (fresh : Point → Answer) :
      𝔼 other, value (overlay (stop (overlay (stop oracle) oracle fresh))
          (overlay (stop oracle) oracle fresh) other) =
        𝔼 other, value (overlay (stop oracle) oracle other) := by
    simp only [(overlay_overlay stop stopping oracle fresh _).2]
  simp only [determined, resampled]
  rw [← Finset.expect_div, ← Finset.mul_expect]
  split
  · rename_i zero
    rw [zero, div_zero]
  · rename_i positive
    field_simp

end Probability

end NightstreamFPrime.Spec.RandomOracle
