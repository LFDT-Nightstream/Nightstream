import ProtogaLattice.Proofs.Cost.Update.Digest
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Snapshot

/-!
# Affine preprocessing of a complete clear-prefix update
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCountSnapshot

open Turing Protocols.IVC CompilerModel UpdateCount
open KeyCellEnumeration (rowCap)

def bytes (a : AcceptedUpdate) := a.val.1.seed ++ (residue a.val ++ (circuitTable a.val ++ suffix a.val))

def bound := 32+8+4*(rowCap*(2^25*64))+UpdateInput.Snapshot.layoutBound

theorem length_bound (x y z w : List UInt8) (n m : ℕ) (hx : x.length=32) (hy : y.length=8)
    (hz : z.length=n) (hw : w.length≤m) : (x++(y++(z++w))).length ≤ 32+8+n+m := by
  simp only [List.length_append,hx,hy,hz]
  omega

theorem size (a : AcceptedUpdate) : (bytes a).length ≤ bound :=
  length_bound a.val.1.seed (residue a.val) (circuitTable a.val) (suffix a.val) _ _ a.property.1
    (length_wordBytes 8 _) (table_size rowCap (2^25) a.val) (UpdateInput.Snapshot.layout_size a.val a.property.2.1)

theorem writer : Affine (fun a : AcceptedUpdate => a.val.inputBytes) bytes := by
  have layout : Affine (fun a : AcceptedUpdate => a.val.inputBytes) (fun a => suffix a.val) :=
    ⟨_,20,8,UpdateInput.Snapshot.layout_writer⟩
  exact seed_time.append (residue_time.append ((table_time rowCap (2^25)).append layout))

theorem lane_eq (a : AcceptedUpdate) : (UpdateInput.key a).lane = a.val.1.lane := by
  change v1LaneIVC a.val.1.h8 (List.ofFn (UpdateInput.key a).seed) a.val.1.block a.val.1.spans = _
  rw [UpdateInput.key_seed]
  rfl

structure Agrees (a b : AcceptedUpdate) : Prop where
  seed : a.val.1.seed=b.val.1.seed
  layout : a.val.1.spans=b.val.1.spans
  circuit : FoldProverContext.circuit (UpdateInput.key a)=FoldProverContext.circuit (UpdateInput.key b)
  digest : a.val.1.lane.pp=b.val.1.lane.pp
  dynamic : UpdateInput.Snapshot.Agrees a.val b.val

theorem readback (a b : AcceptedUpdate) (same : bytes a=bytes b) : Agrees a b := by
  unfold bytes at same
  have seed := VerifierCompact.split_fixed (a.property.1.trans b.property.1.symm) same
  have dims : (residue a.val).length=(residue b.val).length := by simp only [residue,length_wordBytes]
  have dim := VerifierCompact.split_fixed dims seed.2
  have lengths : (circuitTable a.val).length=(circuitTable b.val).length := by simp only [circuitTable,table_size]
  have rows := VerifierCompact.split_fixed lengths dim.2
  have rest := UpdateInput.Snapshot.layout_readback a.val b.val rows.2
  have circuit := circuit_eq a b rest.2.block_columns rows.1
  have hseed : (UpdateInput.key a).seed = (UpdateInput.key b).seed :=
    List.ofFn_injective ((UpdateInput.key_seed a).trans (seed.1.trans (UpdateInput.key_seed b).symm))
  have digest := digest_eq (UpdateInput.key a) (UpdateInput.key b) hseed circuit rest.1 (residue_readback a b dim.1)
  rw [lane_eq a,lane_eq b] at digest
  exact ⟨seed.1,rest.1,circuit,digest,rest.2⟩

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCountSnapshot
