import W24MediumRegistration
import W24CreateRunWords

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 480000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Exec Exec.IVC
open Exec.Memory (F)
open Wire.Native (stateHash initialDigest)

variable {l : Ledger}

def Entry.starts (e : Entry l) : Fin 5 → Root :=
  ![(e.claims 0).z0, e.midpoints 0, (e.claims 1).z0, e.midpoints 1, (e.claims 2).z0]

def Entry.ends (e : Entry l) : Fin 5 → Root :=
  ![e.midpoints 0, (e.claims 0).zn, e.midpoints 1, (e.claims 1).zn, (e.claims 2).zn]

theorem Registration.links (r : Registration l) (e : Entry l) :
    let h := (r.protocol.registry e).hdr
    (h 0).zn = e.midpoints 0 ∧ (h 1).z0 = e.midpoints 0 ∧
    (h 2).zn = e.midpoints 1 ∧ (h 3).z0 = e.midpoints 1 :=
  ⟨rfl, rfl, rfl, rfl⟩

namespace Native

def runWords (l : Ledger) (e : Entry l) (i : Fin 5) : List F :=
  let key := (l.start (laneRun i)).key
  List.ofFn key ++ [1, 524288, 4] ++ List.ofFn (e.inputs i) ++
    List.ofFn (stateHash key (e.starts i) (e.ends i))

theorem runWords_length (e : Entry l) (i : Fin 5) : (runWords l e i).length = 15 := by
  simp [runWords]

theorem runWords_eq (r : Registration l) (e : Entry l) (i : Fin 5) :
    let st := r.protocol.registry e
    runWords l e i = List.ofFn (st.lane i).ppElems ++ [1, 524288, 4] ++ List.ofFn (st.hdr i).state := by
  obtain ⟨_, _, input, output⟩ := (r.statement e).originalHeader i
  dsimp only [runWords]
  rw [r.key i, List.append_assoc _ (List.ofFn (e.inputs i))]
  apply congrArg (List.append _)
  refine Eq.trans ?_ (List.ofFn_add (n := 4) (m := 4)
    (f := ((r.protocol.registry e).hdr i).state)).symm
  apply congrArg₂ List.append
  · exact congrArg List.ofFn (funext input).symm
  · apply congrArg List.ofFn
    refine Eq.trans ?_ (funext output).symm
    dsimp only [Pieces.V2.Registered.link, stateHash, IVC.CompactLane.compactStateHash,
      IVC.CompactLane.compactStateWords, IVC.CompactLane.compactStateTag, initialDigest]
    rfl

end Native
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.links
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.runWords_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.runWords_eq
