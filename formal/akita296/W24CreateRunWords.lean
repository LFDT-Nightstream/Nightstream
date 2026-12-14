import W24CreateRegistry

set_option autoImplicit false
set_option maxRecDepth 16384

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec Exec.IVC
open Exec.Memory (F)
open Exec.IVC.DirectFresh.ThreeRunCreate (lanes)

def initialDigest : List F :=
  let acc : LaneAccC (RqC Params.v1Modulus 64) (Fq2 Params.v1Modulus 2) 17 6 19 4 3 1 64 :=
    laneInitAcc
  Circuit.CompactLane.nativeDigest Params.v1.words (Exec.CompactLane.project acc)

def stateHash (key z0 zn : Root) : Root :=
  let tag := Duplex.tag "ProtogaLattice/v2/state-c0/poseidon2" Params.v1.words
    (StackIVC.statePattern 4 4)
  let words := List.ofFn key ++ [Fin.ofNat Params.v1Modulus 1] ++
    List.ofFn z0 ++ List.ofFn zn ++ initialDigest
  let digest := Duplex.hash Duplex.v1 tag words 4
  fun j => digest.getD j.val 0

def runWords (l : Ledger) (e : Entry l) (i : Fin 3) : List F :=
  let key := (l.start i).key
  let claim := e.claims i
  List.ofFn key ++ [1, 524288, 4] ++ List.ofFn (e.inputs i) ++
    List.ofFn (stateHash key claim.z0 claim.zn)

variable {l : Ledger}

theorem runWords_length (e : Entry l) (i : Fin 3) : (runWords l e i).length = 15 := by
  simp [runWords]

theorem runWords_eq (r : Registration l) (e : Entry l) (i : Fin 3) :
    let st := r.protocol.registry e
    runWords l e i = List.ofFn (lanes (IVC.CompactLane.Direct.ThreeRun.rows st.claims) i).ppElems ++
      [1, 524288, 4] ++ List.ofFn (st.rows.header i).state := by
  obtain ⟨input, key, output⟩ := r.header e i
  dsimp only [runWords]
  rw [key, List.append_assoc _ (List.ofFn (e.inputs i))]
  apply congrArg (List.append _)
  refine Eq.trans ?_ (List.ofFn_add (n := 4) (m := 4)
    (f := ((r.protocol.registry e).rows.header i).state)).symm
  apply congrArg₂ List.append
  · exact congrArg List.ofFn (funext input).symm
  · apply congrArg List.ofFn
    refine Eq.trans ?_ output.symm
    dsimp only [Compact.Statement.rows, IVC.CompactLane.Direct.ThreeRun.link, stateHash,
      IVC.CompactLane.compactStateHash, IVC.CompactLane.compactStateWords,
      IVC.CompactLane.compactStateTag, initialDigest]
    rfl

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.runWords_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.runWords_eq
