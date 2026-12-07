import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-! # Constructing the Paper 2 reply width by unary multiplication -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower

open Turing Protocols.IVC
open BytePipeline.BlockMap (Runs runs_join runs_step)

inductive Stack | base | saved | width | product | exponent deriving DecidableEq
instance : Fintype Stack := ⟨{.base,.saved,.width,.product,.exponent}, by intro k; cases k <;> decide⟩

private abbrev Code := TM2.Stmt (fun _ : Stack => Bool) (Fin 6) Bool
private def jump (l : Fin 6) : Code := .load (fun _ => false) (.goto fun _ => l)
private def push (k : Stack) (c : Code) : Code := .push k (fun _ => false) c
private def pop (k : Stack) (yes no : Code) : Code :=
  .pop k (fun _ x => x.isSome) (.branch id yes no)

private def fill (k : Stack) : ℕ → Code → Code
  | 0, c => c
  | n+1, c => push k (fill k n c)

private def code (e : ℕ) : Fin 6 → Code := ![
  fill .exponent e (fill .width 64 (jump 1)),
  pop .exponent (jump 2) (.load (fun _ => false) .halt),
  pop .width (jump 3) (jump 5),
  pop .base (push .saved (push .product (jump 3))) (jump 4),
  pop .saved (push .base (jump 4)) (jump 2),
  pop .product (push .width (jump 5)) (jump 1)]

abbrev machine (e : ℕ) : FinTM2 where
  K := Stack
  k₀ := .base
  k₁ := .width
  Γ := fun _ => Bool
  Γk₀Fin := inferInstance
  Λ := Fin 6
  main := 0
  σ := Bool
  initialState := false
  m := code e

private theorem fillSize (e : ℕ) (k : Stack) (n : ℕ) (c : Code) :
    statementSize (machine e) (fill k n c) = n + statementSize (machine e) c := by
  induction n with
  | zero => simp [fill]
  | succ n ih => change 1 + statementSize (machine e) (fill k n c) = _; omega

theorem control (e : ℕ) : controlSize (machine e) = e+123 := by
  have stackCount : Nat.card Stack = 5 := by rw [Nat.card_eq_fintype_card]; decide
  have size := fillSize e .exponent e (fill .width 64 (jump 1))
  rw [fillSize e .width 64 (jump 1)] at size
  change _ = e + (64 + 2) at size
  simp [machine, code, pop, push, jump] at size
  simp [controlSize, machine, Nat.card_eq_fintype_card] at stackCount ⊢
  simp [Fin.sum_univ_succ, code, pop, push, jump, statementSize, stackCount]
  omega

private def memory (b s w p r : ℕ) (k : Stack) : List Bool :=
  List.replicate (match k with | .base => b | .saved => s | .width => w | .product => p | .exponent => r) false

private def state (e : ℕ) (l : Option (Fin 6)) (b s w p r : ℕ) : (machine e).Cfg :=
  ⟨l,false,memory b s w p r⟩

local macro "one" e:ident l:num : tactic => `(tactic|
  (apply runs_step
   change some (TM2.stepAux (code $e $l) _ _) = _
   simp [code, pop, push, jump, TM2.stepAux, state, memory, List.replicate_succ]
   all_goals first | rfl | (congr 2; funext k; cases k <;> rfl)))

private theorem copyBase (e b s w p r : ℕ) :
    Runs (machine e) (state e (some 3) b s w p r)
      (state e (some 4) 0 (s+b) w (p+b) r) (b+1) := by
  induction b generalizing s p with
  | zero => one e 3
  | succ b ih =>
    have step : Runs (machine e) (state e (some 3) (b+1) s w p r)
        (state e (some 3) b (s+1) w (p+1) r) 1 := by one e 3
    simpa [Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using runs_join step (ih (s+1) (p+1))

private theorem restoreBase (e b s w p r : ℕ) :
    Runs (machine e) (state e (some 4) b s w p r)
      (state e (some 2) (b+s) 0 w p r) (s+1) := by
  induction s generalizing b with
  | zero => one e 4
  | succ s ih =>
    have step : Runs (machine e) (state e (some 4) b (s+1) w p r)
        (state e (some 4) (b+1) s w p r) 1 := by one e 4
    simpa [Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using runs_join step (ih (b+1))

private theorem multiply (e b w p r : ℕ) :
    Runs (machine e) (state e (some 2) b 0 w p r)
      (state e (some 5) b 0 0 (p+w*b) r) (w*(2*b+3)+1) := by
  induction w generalizing p with
  | zero => simp only [Nat.zero_mul, Nat.add_zero, Nat.zero_add]; one e 2
  | succ w ih =>
    have step : Runs (machine e) (state e (some 2) b 0 (w+1) p r)
        (state e (some 3) b 0 w p r) 1 := by one e 2
    have c := copyBase e b 0 w p r
    have d := restoreBase e 0 b w (p+b) r
    simp only [Nat.zero_add] at c d
    have all := runs_join (runs_join (runs_join step c) d) (ih (p+b))
    rw [show p+(w+1)*b = p+b+w*b by ring,
      show (w+1)*(2*b+3)+1 = 1+(b+1)+(b+1)+(w*(2*b+3)+1) by ring]
    exact all

private theorem transfer (e b w p r : ℕ) :
    Runs (machine e) (state e (some 5) b 0 w p r)
      (state e (some 1) b 0 (w+p) 0 r) (p+1) := by
  induction p generalizing w with
  | zero => one e 5
  | succ p ih =>
    have step : Runs (machine e) (state e (some 5) b 0 w (p+1) r)
        (state e (some 5) b 0 (w+1) p r) 1 := by one e 5
    simpa [Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using runs_join step (ih (w+1))

def loopTime (base width : ℕ) : ℕ → ℕ
  | 0 => 1
  | r+1 => width*(2*base+3) + width*base + 3 + loopTime base (width*base) r

theorem loopTime_bound (b w r : ℕ) (h : 2 ≤ b) :
    loopTime b w r + 9*w ≤ 9*(w*b^r) + 3*r + 1 := by
  induction r generalizing w with
  | zero => simp [loopTime, Nat.add_comm]
  | succ r ih =>
    have next := ih (w*b)
    have growth := Nat.mul_le_mul_left w h
    rw [loopTime, pow_succ', show w*(b*b^r) = w*b*b^r by ring,
      show w*(2*b+3) = 2*(w*b)+3*w by ring]
    omega

private theorem power (e b w r : ℕ) :
    Runs (machine e) (state e (some 1) b 0 w 0 r)
      (state e none b 0 (w*b^r) 0 0) (loopTime b w r) := by
  induction r generalizing w with
  | zero => simp only [pow_zero, Nat.mul_one, loopTime]; one e 1
  | succ r ih =>
    have step : Runs (machine e) (state e (some 1) b 0 w 0 (r+1))
        (state e (some 2) b 0 w 0 r) 1 := by one e 1
    have m := multiply e b w 0 r
    have t := transfer e b 0 (w*b) r
    simp only [Nat.zero_add] at m t
    have all := runs_join (runs_join (runs_join step m) t) (ih (w*b))
    rw [loopTime, pow_succ', ← Nat.mul_assoc,
      show w*(2*b+3)+w*b+3+loopTime b (w*b) r =
        1+(w*(2*b+3)+1)+(w*b+1)+loopTime b (w*b) r by omega]
    exact all

private theorem fillRun (k : Stack) (n : ℕ) (c : Code) (v : Bool) (st : Stack → List Bool) :
    TM2.stepAux (fill k n c) v st =
      TM2.stepAux c v (Function.update st k (List.replicate n false ++ st k)) := by
  induction n generalizing st with
  | zero => simp [fill]
  | succ n ih =>
    simp [fill, push, TM2.stepAux, ih, List.replicate_succ', List.append_assoc]

def ready (e b : ℕ) := state e none b 0 (64*b^e) 0 0

theorem load (e b : ℕ) :
    Runs (machine e) (initList (machine e) (List.replicate b false)) (ready e b) (1+loopTime b 64 e) := by
  have initial : initList (machine e) (List.replicate b false) = state e (some 0) b 0 0 0 0 := by
    unfold initList state
    congr 1
    funext k; cases k <;> rfl
  have first : Runs (machine e) (state e (some 0) b 0 0 0 0) (state e (some 1) b 0 64 0 e) 1 := by
    apply runs_step
    change some (TM2.stepAux (fill .exponent e (fill .width 64 (jump 1))) _ _) = _
    rw [fillRun, fillRun]
    simp [jump, TM2.stepAux, state, memory]
    congr 2
    funext k; cases k <;> rfl
  rw [initial]
  exact runs_join first (power e b 64 e)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthPower
