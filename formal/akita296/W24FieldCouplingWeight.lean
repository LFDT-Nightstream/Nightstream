import W24FieldCouplingReplay
import W24ReplayFoldOffload

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work (index bits state)

noncomputable section

private def key : Replay.Key := ⟨1, "row_coefficients", none⟩

private theorem before :
    drawnCount key ((skeleton (layout24 0 0)).zipIdx.take (index 149 + 1)) = some 0 := by
  decide +kernel

private theorem after : index 149 + 2 ≤ fusedIndex (layout24 0 0) 1 := by decide +kernel

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed

private theorem empty :
    (recordedIn (state pub proof messages (index 149 + 1)) key).size = 0 := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have count : drawnCount key (pub.ops.zipIdx.toList.take (index 149 + 1)) = some 0 := by
    rw [← drawnCount_erase, take_erase erased]
    exact before
  have h := size_drawnCount pub proof messages key _ _ count
    (before_of_replay pub proof messages replayed _)
  rw [channelStart_fresh] at h
  exact h

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]
  {reply : Answer E} {u : BytesFor 149} (reads : Reads 149 reply u)
  (work : workBytes pub proof messages 149 = Bytes.array u.1)
  (draw : pool pub proof messages 149 = Bytes.array u.2)

include reads work draw

theorem weights :
    ∀ i : Fin 2, ((recordedIn (foldState pub proof messages 1)
      ⟨1, "row_coefficients", none⟩).getD i.val Ext.zero).into =
      Extract.sample (Coord → CodeSlot E) (Fin 2 → E) (Extract.view reply) i := by
  have later : index 149 + 2 ≤ fusedIndex pub.layout 1 := by rw [layout]; exact after
  obtain ⟨k, out, op, decoded, _, right, slice⟩ := recorded layout scripted replayed
    (by decide : 75 ≤ 149) (by decide) (by decide) reads work draw later
  rw [rowCoefficients layout scripted] at op
  have eq : k = key := (Op.challenge.inj (Option.some.inj op)).1.symm
  subst k
  rw [empty layout scripted replayed, List.drop_zero] at slice
  have sample : Extract.sample (Coord → CodeSlot E) (Fin 2 → E) (Extract.view reply) =
      vector 2 out := right
  intro i
  have size : out.size = 2 := decodePool_size decoded
  have h : (recordedIn (foldState pub proof messages 1) key).toList[i.val]? = out.toList[i.val]? := by
    rw [← slice, List.getElem?_take_of_lt (show i.val < width 149 from i.isLt)]
    rfl
  rw [sample, vector_get _ size, Array.getD_eq_getD_getElem?, ← Array.getElem?_toList]
  unfold key at h
  rw [h, Array.getElem?_toList, Array.getElem?_eq_getElem (by rw [size]; exact i.isLt)]
  rfl

theorem weightDraw (data : Data E) (fields : OffloadPayload pub proof messages data) :
    data.weight = Extract.sample (Coord → CodeSlot E) (Fin 2 → E) (Extract.view reply) :=
  funext fun i => (fields.weight i).symm.trans (weights layout scripted replayed reads work draw i)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.weights
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.weightDraw

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling
