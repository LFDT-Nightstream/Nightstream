import tests.Whiteout.CoinOracle

/-! # Adaptive nonce-bearing histories with one shared oracle table -/

namespace Whiteout.CoinHistory
open ProtogaLattice.RoK Whiteout.Privacy
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinOracle `Whiteout.CoinOracle
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {K A V N : Type} (select : N → V → K)
    (step : N → V → A → OracleComp K A V) (see : V → (K → A) → ℝ)

private def extend (t : OracleComp K A V) (n : N) : OracleComp K A V :=
  t.bind fun v => OracleComp.query (select n v) (step n v)

private theorem extend_bound {extra q : ℕ} (aux : ∀ n v a, (step n v a).QueryBound extra)
    (t : OracleComp K A V) (limit : t.QueryBound q) (n : N) :
    (extend select step t n).QueryBound (q + (extra + 1)) :=
  limit.bind (OracleComp.Ensures.of_forall (P := fun _ => True) (fun _ => trivial) t)
    (fun v _ => .query (aux n v))

private theorem run_extend (t : OracleComp K A V) (n : N) (ω : K → A) :
    (extend select step t n).run ω =
      (step n (t.run ω) (ω (select n (t.run ω)))).run ω := by
  rw [extend,OracleComp.run_bind]
  rfl

variable [DecidableEq K] [Fintype A] [Nonempty A] [Fintype N] [Nonempty N]

private def genuine : ℕ → V → (K → A) → ℝ :=
  Nat.rec (motive := fun _ => V → (K → A) → ℝ) see fun _ next v ω =>
    average fun n => next ((step n v (ω (select n v))).run ω) ω

private def programmed : ℕ → V → (K → A) → ℝ :=
  Nat.rec (motive := fun _ => V → (K → A) → ℝ) see fun _ next v ω =>
    average fun n => average fun a =>
      let table := Function.update ω (select n v) a
      next ((step n v a).run table) table

private theorem test_average {X : Type} [Fintype X] [Nonempty X] {f : X → ℝ}
    (h : ∀ x, 0 ≤ f x ∧ f x ≤ 1) : 0 ≤ average f ∧ average f ≤ 1 := by
  constructor
  · exact div_nonneg (Finset.sum_nonneg fun x _ => (h x).1) (Nat.cast_nonneg _)
  · rw [← average_fixed (X := X) 1]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun x _ => (h x).2) (Nat.cast_nonneg _)

private theorem programmed_test (test : ∀ v ω, 0 ≤ see v ω ∧ see v ω ≤ 1)
    (m : ℕ) (v : V) (ω : K → A) :
    0 ≤ programmed select step see m v ω ∧ programmed select step see m v ω ≤ 1 := by
  induction m generalizing v ω with
  | zero => exact test v ω
  | succ m ih =>
    dsimp only [programmed]
    exact test_average fun _ => test_average fun _ => ih _ _

variable [Fintype K]

private theorem history (injective : ∀ v, Function.Injective (fun n => select n v))
    {extra : ℕ} (aux : ∀ n v a, (step n v a).QueryBound extra)
    (test : ∀ v ω, 0 ≤ see v ω ∧ see v ω ≤ 1)
    (m : ℕ) (t : OracleComp K A V) {q : ℕ} (limit : t.QueryBound q) :
    |average (fun ω => genuine select step see m (t.run ω) ω) -
      average (fun ω => programmed select step see m (t.run ω) ω)| ≤
      (m : ℝ) * (q + (extra + 1 : ℝ) * m) / Fintype.card N := by
  induction m generalizing t q with
  | zero =>
    change |average (fun ω => see (t.run ω) ω) - average (fun ω => see (t.run ω) ω)| ≤ _
    rw [sub_self, abs_zero, Nat.cast_zero, zero_mul, zero_div]
  | succ m ih =>
    let mid := fun n v a (ω : K → A) =>
      programmed select step see m ((step n v a).run ω) ω
    have first := nonce t select injective limit mid
      (fun _ _ _ _ => programmed_test select step see test _ _ _)
    have rest := average_error fun n =>
      ih (extend select step t n) (extend_bound select step aux t limit n)
    rw [average_fixed] at rest
    simp only [run_extend] at rest
    change
      |average (fun ω => average fun n =>
         genuine select step see m ((step n (t.run ω) (ω (select n (t.run ω)))).run ω) ω) -
       average (fun ω => average fun n => average fun a =>
         mid n (t.run ω) a (Function.update ω (select n (t.run ω)) a))| ≤ _
    rw [transpose (fun ω n =>
          genuine select step see m ((step n (t.run ω) (ω (select n (t.run ω)))).run ω) ω),
        transpose (fun ω n => average fun a =>
          mid n (t.run ω) a (Function.update ω (select n (t.run ω)) a))]
    refine ((abs_sub_le _ _ _).trans (add_le_add rest first)).trans ?_
    rw [← add_div]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    push_cast
    linarith [show 0 ≤ ((m : ℝ) + 1) * ((extra : ℝ) + 1) by positivity]

private theorem pure_history (select : N → V → K) (update : N → V → A → V)
    (see : V → (K → A) → ℝ)
    (injective : ∀ v, Function.Injective (fun n => select n v))
    (test : ∀ v ω, 0 ≤ see v ω ∧ see v ω ≤ 1)
    (m : ℕ) (t : OracleComp K A V) {q : ℕ} (limit : t.QueryBound q) :
    let next := fun n v a => (OracleComp.pure (update n v a) : OracleComp K A V)
    |average (fun ω => genuine select next see m (t.run ω) ω) -
      average (fun ω => programmed select next see m (t.run ω) ω)| ≤
      (m : ℝ) * (q + (m : ℝ)) / Fintype.card N := by
  simpa only [Nat.cast_zero, zero_add, one_mul] using
    history select (fun n v a => .pure (update n v a)) see injective
      (fun _ _ _ => .pure _ 0) test m t limit

end
end Whiteout.CoinHistory
