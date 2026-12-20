import ProtogaLattice.Proofs.Compression.Batch.Coefficients
import ProtogaLattice.Proofs.Compression.Batch.PathCodec

/-! # Row-major enumeration and canonical header at the registered dimensions -/

namespace ProtogaLattice.RoK.Batch.Profile

open Exec Exec.IVC Exec.Circuit
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

variable {e k : ℕ} (P : Profile e k)

def pathCodec : BitCodec P.Paths (k*15851912) :=
  BitCodec.dependent (Equiv.refl (Fin k)) (fun c =>
    BitCodec.trace (T := (P.lane c).types) (BitCodec.residue.array 4) BitCodec.running
      ((BitCodec.rq.array 17).pair (BitCodec.residue.array 8)) BitCodec.proof)

theorem slots (c : Fin k) : (laneInSlot (laneFprimeShape (P.base c) P.h8)).width = 3843 :=
  laneInSlot_width_v1 P.h8 Lane.ScheduledFile.pinnedSeed (P.app c) (P.spans c)

def freshOrder : FreshIndex 17 6 19 ≃ Fin 67109952 :=
  let entries := (Equiv.sumCongr finProdFinEquiv finProdFinEquiv).trans finSumFinEquiv
  (Equiv.sumCongr entries (BitCodec.binary 25)).trans finSumFinEquiv

def laneOrder (c : Fin k) : LaneIndex (P.base c) P.h8 ≃ Fin (64*67114947) :=
  let link := (Equiv.sumCongr freshOrder (finCongr (P.slots c))).trans finSumFinEquiv
  let running : RunningIndex 17 64 ≃ Fin 1152 :=
    (Equiv.sumCongr finProdFinEquiv (Equiv.refl _)).trans finSumFinEquiv
  let cell := (Equiv.sumCongr link running).trans finSumFinEquiv
  (Equiv.prodCongr (Equiv.refl _) cell).trans finProdFinEquiv

def indexOrder : P.Index ≃ Fin (k*(64*67114947)) :=
  (Equiv.sigmaCongrRight P.laneOrder).trans
    ((Equiv.sigmaEquivProd _ _).trans finProdFinEquiv)

theorem index_cells : Fintype.card P.Index = k * 64 * 67114947 := by
  rw [Fintype.card_congr P.indexOrder,Fintype.card_fin,Nat.mul_assoc]

include P in
theorem payload_size : k*15851912 + 9*(k*(64*67114947)*448) ≤ 2^49 := by
  have := P.lanes.2
  omega

noncomputable def payload : BitCodec (Payload P.Paths P.Index) (2^49) :=
  let checks := BitCodec.dependent (t := fun _ => Code Base) P.indexOrder (fun _ => BitCodec.check)
  (P.pathCodec.pair (checks.array 9)).pad (P.payload_size)

noncomputable def encoding : Encoding P.Paths P.Index :=
  ⟨P.payload.write,P.payload.read,P.payload.roundtrip⟩

theorem row_bound (cap : k ≤ 32) : Fintype.card (Row k) ≤ 2048 := by
  rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_fin]
  omega

end ProtogaLattice.RoK.Batch.Profile
