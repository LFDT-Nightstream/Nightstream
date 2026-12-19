import ProtogaLattice.Implementation.Nebula.Circuit.WitnessWords

/-!
# The auxiliary words of a memory step

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/FactorWords.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. DR-033's
factor `η − word` is affine in the words, so a product row `next = prod · f` is one product of two
linear forms and needs no factor word. The auxiliary words are the counters, one start product a
copy, and the gated write stamp `wt′ = (1 − pad) · wt` of each operation slot.

Owns the auxiliary words of a memory step (SuperNeo's SPEC.md section 7.3): the
counter `cnt_j` of each operation slot, the four start products of each copy, and the gated write
stamps. It holds the honest values of the words and their decoding from a word vector. It does
not own any row. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-- The auxiliary words of a step, in the order of `Words.cnt` to `Words.gatedWt`. -/
structure AuxWords (p : Geometry) where
  cnt : Fin p.bOps → F
  start : Fin 4 → Fin 3 → F
  gatedWt : Fin p.bOps → F

/-- The auxiliary words of a word vector. -/
def AuxWords.ofWords (p : Geometry) (v : ℕ → F) : AuxWords p where
  cnt j := v (Words.cnt p j)
  start s copy := v (Words.start p s copy)
  gatedWt j := v (Words.gatedWt p j)

namespace StepWitness

variable {p : Geometry} {a : AppShape} (w : StepWitness p a)

/-- The honest auxiliary words of a step witness. -/
def auxWords : AuxWords p where
  cnt j := w.cntBefore (j.val + 1)
  start s copy := w.startProduct (6 + 3 * s.val + copy.val)
  gatedWt j := w.gatedWt j

theorem cntBefore_succ (j : Fin p.bOps) : w.cntBefore (j.val + 1) = w.cntBefore j.val + (1 - w.pad j) := by
  simp only [cntBefore]
  rw [List.take_add_one, List.sum_append, List.getElem?_ofFn]
  simp [j.isLt]

end StepWitness

/-- The auxiliary words of a word vector are the honest words of its decoded
witness. -/
def AuxHonest (p : Geometry) (a : AppShape) (v : ℕ → F) : Prop :=
  AuxWords.ofWords p v = (StepWitness.ofWords p a v).auxWords

namespace MemoryApp

/-- Witness word `k` of a witness value list. -/
def wordOf (witness : List F) (k : ℕ) : F := witness.getD k 0

end MemoryApp

end ProtogaLattice.Exec.Memory
