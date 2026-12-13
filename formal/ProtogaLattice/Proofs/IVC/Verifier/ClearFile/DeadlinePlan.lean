import ProtogaLattice.Proofs.Cost.Clocked
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerWork

/-! # Finite restart schedules and the transition budget after the first query -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
open Protocols.IVC Producer

def widths (bits : ℕ → ℕ) : ℕ → ℕ → List ℕ
  | 0, _ => []
  | q+1, n => bits (n+1024) :: widths bits q (n+1024)

def routing : List ℕ → ℕ
  | [] => 0
  | m :: ms => 1 + m + routing ms

def later (p : MachineProfile) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | q+1, n =>
    let m := n+1024
    p.time.eval m * 2 ^ p.tape.eval m + later p q m

structure Device where
  machine : Turing.TM2ComputableAux (Option Bool) Bool
  finiteAlphabet : ∀ k, Finite (machine.tm.Γ k)
  width : ℕ
  replies : List ℕ
  fuel : ℕ

noncomputable def Device.bill (D : Device) :=
  TabulatedControl.size D.machine.tm + D.width + routing D.replies + D.fuel

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits}
  (C : ExpectedTime p.time bits A)

abbrev device (q T : ℕ) : Device :=
  ⟨C.machine,C.finiteAlphabet,bits 256,widths bits q 256,T + later p q 256⟩

theorem schedule_price (tape : ∀ n, bits n ≤ p.tape.eval n) (q n : ℕ) :
    routing (widths bits q n) + later p q n ≤ reserve p q n := by
  induction q generalizing n with
  | zero => exact le_rfl
  | succ q ih =>
    simp only [widths,routing,later,reserve]
    have := ih (n+1024)
    have := tape (n+1024)
    omega

theorem bill (tape : ∀ n, bits n ≤ p.tape.eval n)
    (size : TabulatedControl.size C.machine.tm ≤ p.control) (q T : ℕ) :
    (device (p := p) C q T).bill + p.time.eval 256 ≤ cost p q + T := by
  have := schedule_price tape q 256
  have := tape 256
  simp only [Device.bill,cost,price]
  omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
