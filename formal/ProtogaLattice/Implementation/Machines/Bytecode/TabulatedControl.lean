import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime
import Mathlib.Data.Nat.Log

/-! # Finite control with explicit instruction tables -/

namespace ProtogaLattice.Protocols.IVC.TabulatedControl

/-- Bits for a function table under fixed enumerations of its domain and codomain. -/
def tableBits (rows outputs : ℕ) := rows * Nat.clog 2 outputs

/-- Function payloads of every instruction, including both subtrees of each branch. -/
noncomputable def statementBits (tm : Turing.FinTM2) : tm.Stmt → ℕ
  | .push k _ rest => tableBits (Nat.card tm.σ) (Nat.card (tm.Γ k)) + statementBits tm rest
  | .peek k _ rest | .pop k _ rest =>
    tableBits (Nat.card tm.σ * (Nat.card (tm.Γ k) + 1)) (Nat.card tm.σ) + statementBits tm rest
  | .load _ rest => tableBits (Nat.card tm.σ) (Nat.card tm.σ) + statementBits tm rest
  | .branch _ yes no => Nat.card tm.σ + statementBits tm yes + statementBits tm no
  | .goto _ => tableBits (Nat.card tm.σ) (Nat.card tm.Λ)
  | .halt => 0

/-- Structural units plus instruction-table bits and the input/output alphabet maps used by
`ExpectedTime.computes` (three two-bit entries and two one-bit entries). -/
noncomputable def size (tm : Turing.FinTM2) : ℕ :=
  letI := tm.ΛFin
  controlSize tm + (∑ l, statementBits tm (tm.m l)) + 8

def Admits (p : MachineProfile) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) : Prop :=
  (∀ n, bits n ≤ p.tape.eval n) ∧
    ∃ cert : ExpectedTime p.time bits run, size cert.machine.tm ≤ p.control

theorem structural_of_admits {p : MachineProfile} {bits run} (h : Admits p bits run) :
    p.Admits bits run := by
  obtain ⟨tape, cert, cost⟩ := h
  exact ⟨tape, cert, by unfold size at cost; omega⟩

def maxTableBits (c : ℕ) := (c + 1) * (c + 1) * (Nat.clog 2 c + 1)

theorem table_le {rows outputs c : ℕ} (r : rows ≤ (c+1)*(c+1)) (o : outputs ≤ c) :
    tableBits rows outputs ≤ maxTableBits c := by
  apply Nat.mul_le_mul r
  exact (Nat.clog_monotone 2 o).trans (Nat.le_succ _)

theorem statement_bound (tm : Turing.FinTM2) (c : ℕ) (stmt : tm.Stmt)
    (states : Nat.card tm.σ ≤ c) (labels : Nat.card tm.Λ ≤ c)
    (alphabet : ∀ k, Nat.card (tm.Γ k) ≤ c) :
    statementBits tm stmt ≤ statementSize tm stmt * maxTableBits c := by
  have rows : Nat.card tm.σ ≤ (c+1)*(c+1) :=
    (Nat.le_succ_of_le states).trans (Nat.le_mul_of_pos_right _ (Nat.succ_pos _))
  have push k := table_le rows (alphabet k)
  have read k := table_le (Nat.mul_le_mul (Nat.le_succ_of_le states) (Nat.succ_le_succ (alphabet k))) states
  have load := table_le rows states
  have jump := table_le rows labels
  have branch : Nat.card tm.σ ≤ maxTableBits c :=
    rows.trans (Nat.le_mul_of_pos_right _ (Nat.succ_pos _))
  induction stmt with
  | push k _ rest ih =>
    simpa only [statementBits, statementSize, Nat.add_mul, Nat.one_mul] using Nat.add_le_add (push k) ih
  | peek k _ rest ih =>
    simpa only [statementBits, statementSize, Nat.add_mul, Nat.one_mul] using Nat.add_le_add (read k) ih
  | pop k _ rest ih =>
    simpa only [statementBits, statementSize, Nat.add_mul, Nat.one_mul] using Nat.add_le_add (read k) ih
  | load _ rest ih =>
    simpa only [statementBits, statementSize, Nat.add_mul, Nat.one_mul] using Nat.add_le_add load ih
  | branch _ yes no ih jh =>
    simpa only [statementBits, statementSize, Nat.add_mul, Nat.one_mul] using
      Nat.add_le_add (Nat.add_le_add branch ih) jh
  | goto _ => simpa only [statementBits, statementSize, Nat.one_mul] using jump
  | halt => simp only [statementBits, Nat.zero_le]

/-- A uniform worst-case translation for existing structural certificates. -/
def translated (p : MachineProfile) : MachineProfile :=
  { p with control := p.control + p.control * maxTableBits p.control + 8 }

theorem size_le_translated (tm : Turing.FinTM2) (p : MachineProfile) (bound : controlSize tm ≤ p.control) :
    size tm ≤ (translated p).control := by
  let _ := tm.kFin
  let _ := tm.ΛFin
  have total := bound
  unfold controlSize at total
  have alphabet k : Nat.card (tm.Γ k) ≤ p.control := by
    have part := Finset.single_le_sum (s := Finset.univ) (f := fun j => Nat.card (tm.Γ j))
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)
    omega
  have statements : (∑ l, statementSize tm (tm.m l)) ≤ p.control := by omega
  have tables := Finset.sum_le_sum (s := (Finset.univ : Finset tm.Λ)) fun l _ =>
    statement_bound tm p.control (tm.m l) (by omega) (by omega) alphabet
  rw [← Finset.sum_mul] at tables
  exact Nat.add_le_add_right (Nat.add_le_add bound (tables.trans (Nat.mul_le_mul_right _ statements))) 8

theorem admits_translated {p : MachineProfile} {bits run} (h : p.Admits bits run) :
    Admits (translated p) bits run := by
  obtain ⟨tape, cert, cost⟩ := h
  exact ⟨tape, cert, size_le_translated _ _ cost⟩

end ProtogaLattice.Protocols.IVC.TabulatedControl
