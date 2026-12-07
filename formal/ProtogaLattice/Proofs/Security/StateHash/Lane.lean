import ProtogaLattice.Proofs.IVC.Scheme.Update.Size

/-!
# DR-018 state digest for the deployed lane
-/

namespace ProtogaLattice.Exec.IVC.LaneCost

open Protocols.IVC CompilerModel Circuit
attribute [local instance] fact_nonSquare_v1

namespace VerifierCompact

abbrev Q := Params.v1Modulus

abbrev Acc := LaneAccC (RqC Q 64) (Fq2 Q 2) 17 6 19 4 3 1 64

def hash : LaneHash Q 2 64 17 6 19 4 3 1 := laneHash Duplex.v1 Params.v1.words 64 17 6 19 (mergedKh 2 7) 4 3 1 4

end VerifierCompact

namespace UpdateInput.Fresh

abbrev PublicState := Fin 4 → F

def hash (key : PublicState) (i : ℕ) (z0 zi : PublicState) (acc : VerifierCompact.Acc) : PublicState :=
  fun j => (Duplex.hash Duplex.v1 (Duplex.tag (q:=Params.v1Modulus) StackIVC.ivcDomainLabel Params.v1.words
    (StackIVC.statePattern 4 4)) (List.ofFn key ++ [Fin.ofNat Params.v1Modulus i] ++ List.ofFn z0 ++ List.ofFn zi ++
      Duplex.elemsOfBytes (VerifierCompact.hash.digest acc)) 4).getD j.val 0

end UpdateInput.Fresh

end ProtogaLattice.Exec.IVC.LaneCost
