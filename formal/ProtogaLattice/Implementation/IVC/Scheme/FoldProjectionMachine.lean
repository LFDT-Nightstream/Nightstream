import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput
import Mathlib.Tactic.Ring

/-!
# Removing a framed stage prefix after a DR-018 stage machine halts
-/

namespace ProtogaLattice.Protocols.IVC.FoldProjectionMachine

open Turing

def frame : List Bool → List Bool → List Bool
  | [], suffix => false :: suffix
  | b :: bs, suffix => true :: b :: frame bs suffix

def project : List Bool → List Bool
  | true :: _ :: tail => project tail
  | false :: tail => tail
  | _ => []

theorem project_frame (metadata suffix : List Bool) : project (frame metadata suffix) = suffix := by
  induction metadata with
  | nil => rfl
  | cons _ _ ih => exact ih

variable (M : TM2ComputableAux (Option Bool) Bool)

def liftStmt : M.tm.Stmt → TM2.Stmt M.tm.Γ (Option M.tm.Λ) (M.tm.σ × Bool)
  | .push k f q => .push k (fun v => f v.1) (liftStmt q)
  | .peek k f q => .peek k (fun v a => (f v.1 a, v.2)) (liftStmt q)
  | .pop k f q => .pop k (fun v a => (f v.1 a, v.2)) (liftStmt q)
  | .load f q => .load (fun v => (f v.1, v.2)) (liftStmt q)
  | .branch f q r => .branch (fun v => f v.1) (liftStmt q) (liftStmt r)
  | .goto f => .goto (fun v => some (f v.1))
  | .halt => .goto (fun _ => none)

def machine : TM2ComputableAux (Option Bool) Bool where
  tm := { M.tm with
    Λ := Option M.tm.Λ
    ΛFin := by letI := M.tm.ΛFin; infer_instance
    main := some M.tm.main
    σ := M.tm.σ × Bool
    σFin := by letI := M.tm.σFin; infer_instance
    initialState := (M.tm.initialState, false)
    m := fun l => match l with
      | some l => liftStmt M (M.tm.m l)
      | none => .pop M.tm.k₁ (fun v a => (v.1, a.any M.outputAlphabet))
          (.branch Prod.snd
            (.pop M.tm.k₁ (fun v _ => (v.1, false)) (.goto fun _ => none))
            .halt) }
  inputAlphabet := M.inputAlphabet
  outputAlphabet := M.outputAlphabet

def liftCfg (a : M.tm.Cfg) : (machine M).tm.Cfg := ⟨some a.l, (a.var, false), a.stk⟩

theorem lift_stepAux (q : M.tm.Stmt) (v : M.tm.σ) (s : ∀ k, List (M.tm.Γ k)) :
    TM2.stepAux (liftStmt M q) (v, false) s = liftCfg M (TM2.stepAux q v s) := by
  induction q generalizing v s with
  | push k f q ih | pop k f q ih | peek k f q ih | load f q ih => exact ih _ _
  | branch f q r iq ir =>
    cases h : f v <;> simp [liftStmt, TM2.stepAux, h, iq, ir] <;> rfl
  | goto | halt => rfl

theorem simulate (n : ℕ) (a b : M.tm.Cfg)
    (run : (flip bind M.tm.step)^[n] (some a) = some b) :
    (flip bind (machine M).tm.step)^[n] (some (liftCfg M a)) = some (liftCfg M b) := by
  induction n generalizing a b with
  | zero => cases run; rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply'] at run ⊢
    cases h : (flip bind M.tm.step)^[n] (some a) with
    | none => rw [h] at run; contradiction
    | some mid =>
      rw [h] at run
      rw [ih _ _ h]
      obtain ⟨l, v, s⟩ := mid
      cases l with
      | none => contradiction
      | some l =>
        change some (TM2.stepAux (M.tm.m l) v s) = some b at run
        cases run
        exact congrArg some (lift_stepAux M _ _ _)

def scanCfg (xs : List Bool) : (machine M).tm.Cfg :=
  liftCfg M (haltList M.tm (xs.map M.outputAlphabet.symm))

theorem scan_step (xs : List Bool) :
    (machine M).tm.step (scanCfg M xs) =
      match xs with
      | true :: _ :: tail => some (scanCfg M tail)
      | [true] => some (scanCfg M [])
      | false :: tail => some (haltList (machine M).tm (tail.map M.outputAlphabet.symm))
      | [] => some (haltList (machine M).tm []) := by
  have stk (ys : List (M.tm.Γ M.tm.k₁)) :
      (haltList M.tm ys).stk M.tm.k₁ = ys := by simp [haltList]
  have tail (ys : List (M.tm.Γ M.tm.k₁)) :
      Function.update (haltList M.tm ys).stk M.tm.k₁ ys.tail = (haltList M.tm ys.tail).stk := by
    funext k
    by_cases eq : k = M.tm.k₁
    · subst k; rw [Function.update_self, stk]
    · simp [haltList, eq]
  have step (ys : List (M.tm.Γ M.tm.k₁)) :
      (machine M).tm.step (liftCfg M (haltList M.tm ys)) =
        some (if ys.head?.any M.outputAlphabet then liftCfg M (haltList M.tm ys.tail.tail)
          else haltList (machine M).tm ys.tail) := by
    change some (TM2.stepAux _ (M.tm.initialState, false) (haltList M.tm ys).stk) = _
    simp only [machine, show (haltList M.tm ys).l = none from rfl, TM2.stepAux, stk, tail]
    cases h : ys.head?.any M.outputAlphabet <;> rfl
  unfold scanCfg
  rw [step]
  cases xs with
  | nil => rfl
  | cons b bs => cases b <;> cases bs <;> simp <;> rfl

theorem scan (xs : List Bool) :
    ∃ n ≤ xs.length + 1, (flip bind (machine M).tm.step)^[n] (some (scanCfg M xs)) =
      some (haltList (machine M).tm ((project xs).map M.outputAlphabet.symm)) := by
  match xs with
  | [] => exact ⟨1, by simp, scan_step M []⟩
  | false :: tail => exact ⟨1, by simp, scan_step M (false :: tail)⟩
  | [true] =>
    refine ⟨2, by decide, ?_⟩
    rw [show (2 : ℕ) = 1 + 1 from rfl, Function.iterate_succ_apply]
    change (flip bind (machine M).tm.step) ((machine M).tm.step (scanCfg M [true])) = _
    rw [scan_step]
    exact scan_step M []
  | true :: b :: tail =>
    obtain ⟨n, hn, run⟩ := scan tail
    refine ⟨n+1, by simp only [List.length_cons]; omega, ?_⟩
    rw [Function.iterate_succ_apply]
    change (flip bind (machine M).tm.step)^[n] ((machine M).tm.step (scanCfg M (true :: b :: tail))) = _
    rw [scan_step]
    exact run

theorem outputs {xs : List (M.tm.Γ M.tm.k₀)} {ys : List Bool} {t : ℕ}
    (h : TM2OutputsInTime M.tm xs (some (ys.map M.outputAlphabet.symm)) t) :
    Nonempty (TM2OutputsInTime (machine M).tm xs (some ((project ys).map M.outputAlphabet.symm))
      (t + ys.length + 1)) := by
  obtain ⟨n, hn, scanRun⟩ := scan M ys
  refine ⟨{ steps := n + h.steps
            steps_le_m := by have := h.steps_le_m; omega
            evals_in_steps := ?_ }⟩
  rw [Function.iterate_add_apply]
  have run := simulate M _ _ _ h.evals_in_steps
  change (flip bind (machine M).tm.step)^[n] ((flip bind (machine M).tm.step)^[h.steps]
    (some (liftCfg M (initList M.tm xs)))) = _
  rw [run]
  exact scanRun

theorem lift_size (q : M.tm.Stmt) : statementSize (machine M).tm (liftStmt M q) = statementSize M.tm q := by
  induction q <;> simp only [liftStmt, statementSize, *]

theorem control_le : controlSize (machine M).tm ≤ 2 * controlSize M.tm + 6 := by
  let _ := M.tm.ΛFin
  let _ := M.tm.kFin
  let _ := M.tm.σFin
  unfold controlSize
  change Nat.card (M.tm.σ × Bool) + Nat.card (Option M.tm.Λ) + Nat.card M.tm.K +
    (∑ k, Nat.card (M.tm.Γ k)) + (∑ l : Option M.tm.Λ, statementSize (machine M).tm ((machine M).tm.m l)) ≤ _
  rw [Nat.card_prod, Nat.card_eq_fintype_card (α := Option _), Fintype.card_option,
    ← Nat.card_eq_fintype_card, Fintype.sum_option]
  have lsize (l : M.tm.Λ) : statementSize (machine M).tm ((machine M).tm.m (some l)) =
      statementSize M.tm (M.tm.m l) := lift_size M _
  simp only [lsize, show statementSize (machine M).tm ((machine M).tm.m none) = 5 from rfl,
    show Nat.card Bool = 2 by simp [Nat.card_eq_fintype_card]]
  omega

noncomputable def profileWithTape (p : MachineProfile) (extra : Polynomial ℕ) : MachineProfile where
  control := 2 * p.control + 6
  tape := p.tape
  time := (1 + Polynomial.C p.control) * p.time + Polynomial.X + extra + 2

theorem admits_with_tape {p : MachineProfile} {bits : ℕ → ℕ} {extra : Polynomial ℕ}
    {run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool}
    (h : p.Admits bits run) (bound : ∀ n, bits n ≤ extra.eval n) :
    (profileWithTape p extra).Admits bits (fun x r => project (run x r)) := by
  obtain ⟨tape, ⟨cert, cost⟩⟩ := h
  let M := cert.machine
  refine ⟨tape, ⟨{ machine := machine M
                   finiteAlphabet := cert.finiteAlphabet
                   steps := fun x r => cert.steps x r + (run x r).length + 1
                   computes := ?_
                   expected := ?_ }, (control_le M).trans (by dsimp [profileWithTape, M]; omega)⟩⟩
  · intro x r
    obtain ⟨h⟩ := cert.computes x r
    exact outputs M h
  · intro x
    have each (r : Fin (bits x.length) → Bool) :
        cert.steps x r + (run x r).length + 1 ≤
          (1 + p.control) * cert.steps x r + (x.length + extra.eval x.length + 2) := by
      obtain ⟨out⟩ := cert.computes x r
      have size := outputs_length_le cert.machine.tm out
      simp only [machineInput, List.length_append, List.length_map, List.length_singleton,
        List.length_ofFn] at size
      have scale := Nat.mul_le_mul_left (cert.steps x r) cost
      rw [Nat.mul_comm _ p.control] at scale
      rw [add_mul, one_mul]
      have := bound x.length
      omega
    refine (Finset.sum_le_sum (fun r _ => each r)).trans ?_
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
      Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul, profileWithTape,
      Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
      Polynomial.eval_one, Polynomial.eval_ofNat]
    have h := Nat.mul_le_mul_left (1 + p.control) (cert.expected x)
    refine (Nat.add_le_add_right h _).trans (le_of_eq ?_)
    push_cast
    ring

noncomputable def profile (p : MachineProfile) : MachineProfile := profileWithTape p 0

theorem admits {p : MachineProfile} {run : (x : List Bool) → (Fin 0 → Bool) → List Bool}
    (h : p.Admits (fun _ => 0) run) :
    (profile p).Admits (fun _ => 0) (fun x r => project (run x r)) :=
  admits_with_tape h (fun _ => Nat.zero_le _)

end ProtogaLattice.Protocols.IVC.FoldProjectionMachine
