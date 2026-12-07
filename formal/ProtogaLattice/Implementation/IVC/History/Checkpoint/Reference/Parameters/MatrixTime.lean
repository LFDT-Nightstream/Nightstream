import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.MatrixMachine
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Descriptor

/-! # Bounding the four-matrix traversal from its initial cursor -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterMatrixTime
open Protocols.IVC AdaptiveFoldGame PhysicalBitProgram CheckpointParameterMatrixMachine CheckpointParameterRowScan
open Polynomial (C X)
local notation "SparseCell" => CheckpointParameterCell.Cell

def matrices (p : Cursor) := CheckpointParameterFourForms.pack (fun i => body (p.forms.2 i))
def core (p : Cursor) := 6*p.limit + 2*(matrices p).length + 4

theorem suffix_le (r : ℕ) (cs : List SparseCell) :
    (body (CheckpointParameterRows.takeRow r cs).2).length ≤ (body cs).length := by
  have split := (split_row r cs).1
  generalize h : (CheckpointParameterRows.takeRow r cs).1 = pre at split
  generalize g : (CheckpointParameterRows.takeRow r cs).2 = rest at split ⊢
  subst cs
  clear h g
  induction pre with
  | nil => exact le_rfl
  | cons c pre ih =>
    simp only [List.cons_append,body,CanonicalStageWire.listBody,FramedMSIS.frame_length] at *
    omega

theorem core_next (p : Cursor) : core (next p) ≤ core p := by
  have shrink (i : Fin 4) := suffix_le p.forms.1 (p.forms.2 i)
  have h0 := shrink 0
  have h1 := shrink 1
  have h2 := shrink 2
  have h3 := shrink 3
  simp only [core,next,matrices,CheckpointParameterFourForms.parts,CheckpointParameterFourForms.pack,FramedMSIS.frame_length]
  omega

theorem initial_size (p : Cursor) (within : p.forms.1 ≤ p.limit) :
    (state p).length ≤ core p + p.written.length := by
  have h := CheckpointParameterRowMachine.counter_size p.forms.1
  have k := CheckpointParameterRowMachine.counter_size p.limit
  simp only [state,CheckpointParameterFourForms.source,FramedMSIS.frame_length,core,matrices]
  omega

theorem form_growth : ∃ q : Polynomial ℕ, ∀ p : Cursor, p.forms.1 ≤ p.limit →
    (CheckpointParameterFourForms.bytes p.forms).length ≤ q.eval (core p) := by
  obtain ⟨m,cost,_,run⟩ := CheckpointParameterFourForms.computes
  refine ⟨PhysicalPolynomial.size m cost,fun p within => ?_⟩
  have sz := PhysicalPolynomial.length_le (run p.forms)
  have h := CheckpointParameterRowMachine.counter_size p.forms.1
  have small : (CheckpointParameterFourForms.source p.forms).length ≤ core p := by
    simp only [CheckpointParameterFourForms.source,core,matrices,FramedMSIS.frame_length]; omega
  have bound := sz.trans (BytePipeline.monotone_eval _ small)
  simp only [CheckpointParameterFourForms.output,FramedMSIS.frame_length] at bound
  omega

def space (q : Polynomial ℕ) (p : Cursor) (n : ℕ) := core p + p.written.length + n*q.eval (core p)

theorem space_next {q : Polynomial ℕ} (growth : ∀ p : Cursor, p.forms.1 ≤ p.limit →
    (CheckpointParameterFourForms.bytes p.forms).length ≤ q.eval (core p))
    (p : Cursor) (n : ℕ) (within : p.forms.1 ≤ p.limit) : space q (next p) n ≤ space q p (n+1) := by
  have c := core_next p
  have bytes := growth p within
  have rest := Nat.mul_le_mul_left n (BytePipeline.monotone_eval q c)
  dsimp only at rest
  simp only [space,Nat.succ_mul]
  change core (next p) + (p.written ++ _).length + _ ≤ _
  rw [List.length_append]; omega

def visit (cost : Polynomial ℕ) (size : ℕ) := cost.eval size + 2*size + 3

theorem total_bound {q : Polynomial ℕ} (growth : ∀ p : Cursor, p.forms.1 ≤ p.limit →
    (CheckpointParameterFourForms.bytes p.forms).length ≤ q.eval (core p))
    (cost : Polynomial ℕ) (p : Cursor) (n : ℕ) (limit : p.limit = p.forms.1+n) :
    total cost p n ≤ (n+1)*visit cost (space q p n) := by
  have within : p.forms.1 ≤ p.limit := by omega
  have sz : (state p).length ≤ space q p n :=
    (initial_size p within).trans (Nat.le_add_right ..)
  have here := BytePipeline.monotone_eval cost sz
  dsimp only at here
  induction n generalizing p with
  | zero =>
    simp only [total,Nat.zero_add,Nat.one_mul,visit]
    omega
  | succ n ih =>
    have nl : (next p).limit = (next p).forms.1+n := by change p.limit=p.forms.1+1+n; omega
    have shrink := space_next growth p n within
    have nextSize := (initial_size (next p) (by omega)).trans ((Nat.le_add_right ..).trans shrink)
    have mono := BytePipeline.monotone_eval cost shrink
    dsimp only at mono
    have nsz : (state (next p)).length ≤ space q (next p) n := (initial_size _ (by omega)).trans (Nat.le_add_right ..)
    have nextCost := ih (next p) nl (by omega) nsz (BytePipeline.monotone_eval cost nsz)
    have tail := nextCost.trans (Nat.mul_le_mul_left (n+1)
      (show visit cost (space q (next p) n) ≤ visit cost (space q p (n+1)) by unfold visit; omega))
    rw [total,Nat.succ_mul (n+1) (visit cost (space q p (n+1)))]
    unfold visit at tail ⊢
    omega

end ProtogaLattice.Exec.IVC.CheckpointParameterMatrixTime
