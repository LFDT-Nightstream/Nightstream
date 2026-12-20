import W22NativeReadsSites
import W22NativeReadsPaths

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.FieldReadout (arities leafAt binaryAt batchAt pointKey)
open Fresh24.W24Link.Work (state)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  {k n c : ℕ}
  (layout : pub.layout = layout22 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)
  (decoded : decode pub.ops proof = .ok (messages, 0))

local notation "s" => state pub proof messages

include layout scripted replayed decoded

private theorem products {l : ℕ} {ps : List (ℕ × ℕ)} (h : ProductSites c l n k ps)
    (facts : ∀ x ∈ ps, roundsAt (pub.ops.zipIdx.toList.take c) ⟨l, s!"range.{x.2}", none⟩ n x.1 = true) :
    ProductsRead E pub proof messages n k (ps.map fun (arity, j) =>
      { arity, rounds := roundsIn (s c) ⟨l, s!"range.{j}", none⟩
        children := (recordedIn (s c) ⟨l, s!"range.{j}.children", none⟩).toList
        gamma := firstIn (s c) ⟨l, s!"range.{j}.batch", none⟩ }) := by
  induction ps generalizing k with
  | nil => trivial
  | cons p ps ih =>
    rw [ProductSites] at h
    exact ⟨h.1.rounds layout scripted replayed decoded (facts p (by simp)), h.2.1.scalar layout scripted replayed,
      ih h.2.2 (fun x hx => facts x (List.mem_cons_of_mem _ hx))⟩

theorem FoldSites.read {l : ℕ} {F : Fold} (h : FoldSites k c l F)
    (game : gameShape (pub.ops.zipIdx.toList.take c) l F = true) :
    ReadFold E pub proof messages k (s c) l F := by
  obtain ⟨a, u, uLen, v, vLen, p, leaf, norm, bin, batch, fused⟩ := h
  simp only [gameShape, Bool.and_eq_true, List.all_eq_true] at game
  obtain ⟨⟨⟨_, rounds⟩, prods⟩, route⟩ := game
  refine ⟨a.scalar layout scripted replayed, u.vector layout scripted replayed uLen,
    v.vector layout scripted replayed vLen, products layout scripted replayed decoded p prods, ?_, ?_,
    fun flag => (bin flag).scalar layout scripted replayed, batch.scalar layout scripted replayed,
    fused.rounds layout scripted replayed decoded rounds⟩
  · intro plain
    rw [ite_eq_right (by simp [plain])] at route
    exact (leaf plain).rounds layout scripted replayed decoded route
  · intro sq
    rw [ite_eq_left sq, Bool.and_eq_true] at route
    obtain ⟨merge, point, eta⟩ := norm sq
    exact ⟨merge.scalar layout scripted replayed, point.rounds layout scripted replayed decoded route.1,
      eta.scalar layout scripted replayed⟩

theorem LevelSites.read {l : Fin 6} (h : LevelSites k l) :
    ReadFold E pub proof messages k (foldState pub proof messages l) l (fold22 l) := by
  have game := ((script22 (layout ▸ scripted)).2.2.2 l).1.game
  rw [foldState, layout]
  exact FoldSites.read layout scripted replayed decoded h game

theorem readFoldMoves {l : Fin 6} (h : LevelSites k l) :
    ReadPath E pub proof messages k (foldMoves pub proof messages E l) :=
  (LevelSites.read layout scripted replayed decoded h).fold (foldSetup pub l)

theorem TensorSites.read {a : Option TraceStage} (h : TensorSites k a) :
    ReadPath E pub proof messages k (tensorMoves E (tensorState pub proof messages a)
      (previousLevel a) ((fold22 (previousLevel a)).vars - 1)) := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]
    rfl
  have eq : tensorEndIndex pub a = tailAt a := by
    cases a with
    | some st => simp only [tensorEndIndex, tailAt, layout]; rfl
    | none =>
      exact (congrArg (· - 1) (size_skeleton erased)).trans
        (by decide +kernel : (skeleton (layout22 0 0)).length - 1 = 1397)
  rw [tensorState, eq]
  refine readTensor (h.1.scalar layout scripted replayed) (h.2.1.rounds layout scripted replayed decoded (d := 2) ?_)
  rw [← roundsAt_erase, take_erase erased]
  exact h.2.2

#audit_axioms ProtogaLattice.Akita.W22.Native.FoldSites.read
#audit_axioms ProtogaLattice.Akita.W22.Native.LevelSites.read
#audit_axioms ProtogaLattice.Akita.W22.Native.TensorSites.read
#audit_axioms ProtogaLattice.Akita.W22.Native.readFoldMoves

end
end ProtogaLattice.Akita.W22.Native
