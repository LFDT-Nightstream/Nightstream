import ProtogaLattice.Foundations.Polynomials.Computation.UPoly

/-! # Stateful sum-check provers and correctness at every challenge prefix -/

namespace ProtogaLattice.Exec

theorem ofFn_snoc {K : Type} {i : ℕ} (pre : Fin i → K) (x : K) :
    List.ofFn (Fin.snoc pre x) = List.ofFn pre ++ [x] := by
  simp only [List.ofFn_succ', Fin.snoc_castSucc, Fin.snoc_last, List.concat_eq_append]

structure RoundSpec (K : Type) [Field K] (n : ℕ) where
  round : (i : Fin n) → (Fin i.val → K) → Polynomial K

variable {K : Type} [Field K] {n : ℕ}

structure RoundMachine (K : Type) (n : ℕ) where
  State : ℕ → Type
  init : State 0
  emit : (i : Fin n) → State i.val → UPoly K
  bind : (i : Fin n) → State i.val → K → State (i.val + 1)

structure Refinement (S : RoundSpec K n) extends RoundMachine K n where
  Inv : ∀ i, State i → (Fin i → K) → Prop
  initial : Inv 0 init Fin.elim0
  correct : ∀ (i : Fin n) st pre, Inv i.val st pre → (emit i st).toPoly = S.round i pre
  preserve : ∀ (i : Fin n) st pre, Inv i.val st pre → ∀ x,
    Inv (i.val + 1) (bind i st x) (Fin.snoc pre x)

namespace RoundMachine

variable (A : RoundMachine K n)

def stateAt : {i : ℕ} → i ≤ n → (Fin i → K) → A.State i
  | 0, _, _ => A.init
  | i+1, h, pre =>
    A.bind ⟨i,h⟩ (stateAt (Nat.le_of_lt h) (Fin.init pre)) (pre (Fin.last i))

def prover (i : Fin n) (pre : Fin i → K) : UPoly K :=
  A.emit i (A.stateAt i.isLt.le pre)

private def runPrefix (draws : Fin n → K) :
    (i : ℕ) → i ≤ n → A.State i × Vector (UPoly K) i
  | 0, _ => (A.init, #v[])
  | i+1, h =>
    let (st, messages) := runPrefix draws i (Nat.le_of_lt h)
    let j : Fin n := ⟨i, h⟩
    (A.bind j st (draws j), messages.push (A.emit j st))

/-- Bind `A.run draws` once to share the vector of messages across all round lookups. -/
@[macro_inline] def run (draws : Fin n → K) : Fin n → UPoly K :=
  let messages := (A.runPrefix draws n le_rfl).2
  messages.get

omit [Field K] in
theorem run_eq_prover (draws : Fin n → K) (i : Fin n) :
    A.run draws i = A.prover i (fun j => draws (Fin.castLT j (j.isLt.trans i.isLt))) := by
  have spec (m : ℕ) (h : m ≤ n) :
      (A.runPrefix draws m h).1 = A.stateAt h (fun j => draws (Fin.castLE h j)) ∧
      ∀ j : Fin n, ∀ hj : j.val < m, (A.runPrefix draws m h).2[j.val] =
        A.prover j (fun k => draws (Fin.castLE j.isLt.le k)) := by
    induction m with
    | zero => exact ⟨rfl, fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
    | succ m ih =>
      obtain ⟨state, earlier⟩ := ih (Nat.le_of_lt h)
      simp only [runPrefix, state]
      refine ⟨rfl, ?_⟩
      intro j hj
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with lt | eq
      · rw [Vector.getElem_push_lt lt]
        exact earlier j lt
      · subst m
        rw [Vector.getElem_push_eq]
        rfl
  exact (spec n le_rfl).2 i i.isLt

end RoundMachine

namespace Refinement

variable {S : RoundSpec K n} (A : Refinement S)

theorem stateAt_inv {i : ℕ} (h : i ≤ n) (pre : Fin i → K) :
    A.Inv i (A.stateAt h pre) pre := by
  induction i with
  | zero =>
    rw [Subsingleton.elim pre Fin.elim0]
    exact A.initial
  | succ i ih =>
    have step := A.preserve ⟨i,h⟩ _ _ (ih (Nat.le_of_lt h) (Fin.init pre)) (pre (Fin.last i))
    rw [Fin.snoc_init_self] at step
    exact step

theorem prefix_correct (i : Fin n) (pre : Fin i → K) :
    (A.prover i pre).toPoly = S.round i pre :=
  A.correct i _ _ (A.stateAt_inv i.isLt.le pre)

end Refinement
end ProtogaLattice.Exec
