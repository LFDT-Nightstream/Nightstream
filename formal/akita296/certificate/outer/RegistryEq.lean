import BinaryData
open ProtogaLattice.Akita.Fresh24
open NightstreamFPrime.Spec.Compression.Akita.Replay
set_option maxHeartbeats 2500000
set_option maxRecDepth 20000
namespace BinaryReceipt
private theorem getByte (bytes : ByteArray) (at_ : Nat) :
    bytes.get! at_ = bytes.data.toList[at_]?.getD 0 := by
  cases bytes with
  | mk data =>
    change data[at_]! = _
    rw [← Array.getElem!_toList, List.getElem!_eq_getElem?_getD]
    rfl
theorem registryEq : final = verifierRows := by
  have n : prefixRows = 32 := by decide +kernel
  simp only [verifierRows,recordRows,registryHeaderBytes,registryRecordBytes,slotBytes,n,Wire.word,getByte,Nat.reduceMul,Nat.reduceAdd]
  decide +kernel
end BinaryReceipt
