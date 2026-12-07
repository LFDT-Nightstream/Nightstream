import ProtogaLattice.Implementation.Machines.Bytecode.BitByteCall
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixTape
import ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall

/-! # Loading the column-first matrix into the programmed reply stack -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixLoader

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame ModuleSISExperiment

variable {K J L M V W P S : Type} [DecidableEq K] [DecidableEq J]
variable [Fintype K] [Fintype J] [Fintype P] [Fintype S]
variable (a : Program K L V) (b : Program J M W) (next : Program (ByteReplyCall.Slot K J) P S)

def entry : Program (ByteReplyCall.Slot K J) P S := { next with io := Sum.inr (.inl b.io) }

abbrev machine := BitByteCall.machine (entry b next)

def ready (key : MatrixInput) (coins : List Bool) : (machine b next).tm.Cfg :=
  ⟨some (.inl next.main),.inl next.init,
    BitByteCall.extend (ByteReplyCall.memory a b [] (KeyOracleMatrixTape.bytes key) [] [] []) (coins.map some) [] []⟩

theorem timed (key : MatrixInput) (coins : List Bool) :
    controlSize (machine b next).tm = controlSize (entry b next).tm + 301 ∧
    BlockMap.Runs (machine b next).tm
      (initList (machine b next).tm (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) coins))
      (ready a b next key coins) 41070624770 := by
  refine ⟨BitByteCall.control _,?_⟩
  have run := BitByteCall.load_input (entry b next) (KeyOracleMatrixTape.bytes key) coins
  rw [KeyOracleMatrixTape.size] at run
  have layout : (fun k => if k = (entry b next).io then KeyOracleMatrixTape.bytes key else []) =
      ByteReplyCall.memory a b [] (KeyOracleMatrixTape.bytes key) [] [] [] := by
    funext k
    rcases k with k | (j|f)
    · simp [entry,ByteReplyCall.memory]
    · by_cases h : j = b.io <;> simp [entry,ByteReplyCall.memory,h]
    · fin_cases f <;> rfl
  unfold BitByteCall.mem at run
  rw [layout] at run
  exact run

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixLoader
