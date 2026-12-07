import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.BitFixing
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Implementation.Machines.Bytecode.PrefixOutput

/-! # Loading preset bits alongside the uniform matrix adapter's output -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing
open KeyOracleByteCache LaneCost Protocols.IVC Turing

def literal (z : List Bool) (rs : Records) := z ++ seedBits (encode rs []).1

theorem literal_size (z : List Bool) (rs : Records) :
    (literal z rs).length = z.length + 6056*rs.length := by
  rw [literal,List.length_append,seedBits_length,carried_bytes]
  omega

theorem literal_control (z : List Bool) (rs : Records) :
    controlSize (ConstantOutput.machine (literal z rs)) = z.length + 6056*rs.length + 14 := by
  rw [ConstantOutput.control,literal_size]

theorem literal_admitted (z : List Bool) (rs : Records) :
    (ConstantOutput.profile (z.length + 6056*rs.length)).Admits (fun _ => 0) (fun _ _ => literal z rs) := by
  rw [←literal_size]
  exact ConstantOutput.admitted _

open KeyOracleQueryMatrix in
theorem loaded_matrix (z : List Bool) (rs : Records) :
    let header := literal z rs
    let machine := PrefixOutput.machine adapter.tm header
    controlSize machine = z.length + 6056*rs.length + 3255 ∧
    ∀ (a : Params.ModuleSISGame.Input) (tail : List Bool),
      Nonempty (TM2OutputsInTime machine (machineInput (Params.ModuleSISWire.matrix a ++ tail) [])
        (some (header ++ seedBits (KeyOracleMatrixTape.bytes a))) (tail.length+78801534980)) := by
  intro header machine
  constructor
  · rw [PrefixOutput.control,adapter_resources.1]
    change 3253 + (literal z rs).length + 2 = _
    rw [literal_size]
    omega
  · intro a tail
    obtain ⟨run⟩ := adapter_resources.2 a tail
    exact PrefixOutput.outputs adapter.tm header _ _ run

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing
