import W22NativeCheckpoints

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

namespace SetupRows

abbrev length := 112 * Replay.Setup.pageSize

theorem sizes :
    length = 458752 ∧ length ≤ 2^24 ∧
    (∀ l, (fold22 l).setupCount ≤ length) ∧ Registered.layout.terminal.setupCount = 131072 ∧
    (fold22 3).setupCount = length := by decide +kernel

def fromSupply (s : Supply) : Array Fq :=
  Array.ofFn fun i : Fin length => Fq.ofNat (s (i.castLE sizes.2.1)).val

theorem size (s : Supply) : (fromSupply s).size = length := by simp [fromSupply]

theorem word (s : Supply) (i : Fin (2 ^ 24)) (inside : i.val < length) :
    (Poly.get (fromSupply s) i.val).toZq = s i := by
  have seen : i.val < (fromSupply s).size := by rwa [size]
  rw [Poly.get, Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem seen, Option.getD_some]
  simp [fromSupply, Fq.toZq_ofNat, Fin.castLE]

variable {s : Supply} {pub : Public} (same : pub.setup = fromSupply s)
include same

theorem exact_slice {n : ℕ} (le : n ≤ length) :
    pub.setupFor n = some ((fromSupply s).extract 0 n) := by
  simp [Public.setupFor, same, size, le]

theorem projected {n : ℕ} {a : Array Fq} (le : n ≤ length) (found : pub.setupFor n = some a)
    (i : Fin (2 ^ 24)) (inside : i.val < n) : (Poly.get a i.val).toZq = s i := by
  have eq := Option.some.inj (found.symm.trans (exact_slice same le))
  subst a
  have atIndex : ((fromSupply s).extract 0 n)[i.val]? = (fromSupply s)[i.val]? := by
    rw [← Array.getElem?_toList, Array.toList_extract, List.extract_eq_take_drop, List.drop_zero,
      Nat.sub_zero, List.getElem?_take_of_lt inside, Array.getElem?_toList]
  refine Eq.trans ?_ (word s i (inside.trans_le le))
  simp only [Poly.get, Array.getD_eq_getD_getElem?, atIndex]

theorem folds (l : Fin 6) (i : Fin (2 ^ 24)) (inside : i.val < (fold22 l).setupCount) :
    (Poly.get (foldSetup pub l) i.val).toZq = s i := by
  refine projected same (sizes.2.2.1 l) ?_ i inside
  simp [foldSetup, exact_slice same (sizes.2.2.1 l)]

theorem terminal {full : Array Fq} (layout : pub.layout = Registered.layout)
    (found : pub.setupFor pub.layout.terminal.setupCount = some full)
    (i : Fin (2 ^ 24)) (inside : i.val < 131072) : (Poly.get full i.val).toZq = s i := by
  rw [layout, sizes.2.2.2.1] at found
  exact projected same (by decide) found i inside

end SetupRows

end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.SetupRows.sizes
#audit_axioms ProtogaLattice.Akita.W22.Native.SetupRows.word
#audit_axioms ProtogaLattice.Akita.W22.Native.SetupRows.folds
#audit_axioms ProtogaLattice.Akita.W22.Native.SetupRows.terminal
