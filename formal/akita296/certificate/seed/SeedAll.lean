import Word
import AllHeaders
import NormalAll
import ValidAll
import GoodAll
import Fresh24Setup
open Sweep ProtogaLattice.Compression.Akita.AjtaiSetupV1 ProtogaLattice.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24
namespace VerifiedSeed
set_option maxRecDepth 10000
set_option maxHeartbeats 2000000
theorem recurrence (start : Shake128.State) (n : Nat) : iterState start n = stateAfter start n := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg Shake128.permute ih

def actualPage (p : Fin 256) := Sweep.packedWords p blockMap
theorem page (p : Fin 256) : Setup.page Setup.sampleSeed p.val 4096 = some (actualPage p) := by
  let start := Keccak.toState (Checkpoint.absorb (Setup.pageHeader Setup.sampleSeed p.val))
  apply packedPageCanonical p Setup.sampleSeed blockMap start (normalHeaders p)
  · intro n hn
    rw [recurrence]
    exact allBlocksGood (allHeaders p) n hn
  · intro n hn i hi
    unfold rateWord
    rw [recurrence]
    exact allValidWords (allHeaders p) n hn ⟨i,hi⟩

def concatenate (n : Nat) (pages : Nat → Array Fq) : Array Fq :=
  (List.range n).foldl (fun a j => a ++ pages j) #[]

theorem expansion (seed : ByteArray) (n : Nat) (pages : Nat → Array Fq)
    (checked : ∀ j < n, Setup.page seed j Setup.pageSize = some (pages j)) :
    Setup.expand seed (n * Setup.pageSize) = some (concatenate n pages) := by
  unfold Setup.expand concatenate
  rw [show (n * Setup.pageSize + Setup.pageSize - 1) / Setup.pageSize = n by
    unfold Setup.pageSize; omega]
  change _ = pure ((List.range n).foldl (fun (a : Array Fq) j => a ++ pages j) #[])
  rw [← List.foldlM_pure (m := Option)]
  apply foldlM_congr_mem
  intro j hj acc
  have lt := List.mem_range.mp hj
  rw [Nat.min_eq_left (show Setup.pageSize ≤ n * Setup.pageSize - j * Setup.pageSize by
    unfold Setup.pageSize; omega), checked j lt]
  rfl


def selected (n : Nat) := actualPage (Fin.ofNat 256 n)
def whole : Array Fq := concatenate 256 selected

theorem pinnedExpansion : seededPrefix = some whole := by
  apply expansion Setup.sampleSeed 256 selected
  intro j hj
  let p : Fin 256 := ⟨j,hj⟩
  have he : Fin.ofNat 256 j = p := Fin.ext (Nat.mod_eq_of_lt hj)
  change Setup.page Setup.sampleSeed j 4096 = some (actualPage (Fin.ofNat 256 j))
  rw [he]
  exact page ⟨j,hj⟩

#audit_axioms VerifiedSeed.page
#audit_axioms VerifiedSeed.pinnedExpansion
end VerifiedSeed
