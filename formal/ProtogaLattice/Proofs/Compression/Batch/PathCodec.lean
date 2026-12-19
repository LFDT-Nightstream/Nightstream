import ProtogaLattice.Proofs.Compression.Batch.Capacity
import ProtogaLattice.Proofs.Compression.Batch.Profile

/-! # Explicit order of the boundary, running, fresh and fold proof fields -/

namespace ProtogaLattice.RoK.Batch.BitCodec

open Protocols.IVC Exec
local notation "Q" => Params.v1Modulus

def residue : BitCodec (Fin Q) 64 := bounded (by decide)

def rq : BitCodec (RqC Q 64) 4096 :=
  (residue.array 64).map RqC.coeff RqC.ofFn RqC.ofFn_coeff

def extension : BitCodec (Fq2 Q 2) 128 :=
  (residue.pair residue).map (fun z => (z.re,z.im)) (fun x => ⟨x.1,x.2⟩) (fun _ => rfl)

def proof : BitCodec (StackProof Q 2 64 6 19 8 8 6 1) 47616 :=
  let fields := ((extension.array 8).array 6).pair (((extension.array 8).array 19).pair
    ((extension.array 6).pair ((extension.array 6).pair ((rq.array 2).pair
    ((rq.array 2).pair (rq.array 1))))))
  fields.map (fun p => (p.lo,p.hi,p.v1,p.v0,p.Y1,p.Y0,p.F))
    (fun (lo,hi,v1,v0,Y1,Y0,F) => ⟨lo,hi,v1,v0,Y1,Y0,F⟩) (fun _ => rfl)

def running : BitCodec (LaneAccC (RqC Q 64) (Fq2 Q 2) 17 6 19 4 3 1 64) 126592 :=
  let fields := (rq.array 17).pair ((extension.array 25).pair ((extension.array 3).pair
    (extension.pair (((extension.array 64).array 4).pair ((rq.array 2).pair
    ((rq.array 1).pair (rq.pair rq)))))))
  fields.map (fun p => (p.cm,p.r,p.lam,p.μ0,p.K,p.Y,p.β,p.e,p.u))
    (fun (cm,r,lam,mu,K,Y,b,e,u) => ⟨cm,r,lam,mu,K,Y,b,e,u⟩) (fun _ => rfl)

def trace {T : Types} {s r f p : ℕ}
    (state : BitCodec T.State s) (acc : BitCodec T.Running r) (fresh : BitCodec T.Fresh f)
    (proof : BitCodec T.Proof p) :
    BitCodec (Trace T) (8+(65*(s+(r+f))+64*p)) :=
  let boundary : BitCodec (Boundary T) (s+(r+f)) :=
    (state.pair (acc.pair fresh)).map (fun h => (h.state,h.running,h.fresh))
      (fun (z,u,v) => ⟨z,u,v⟩) (fun _ => rfl)
  let last := (fin 6).pad (by decide : 6 ≤ 8)
  (last.pair ((boundary.array 65).pair (proof.array 64))).map
    (fun h => (h.last,h.boundary,h.proof)) (fun (n,b,pf) => ⟨n,b,pf⟩) (fun _ => rfl)

end ProtogaLattice.RoK.Batch.BitCodec
