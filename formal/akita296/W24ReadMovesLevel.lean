import W24ReadMovesSites

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work (state)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  {key : Replay.Key} {k n c : ℕ} {full : Array Fq} {z : Array ℤ}
  [Fintype E] [DecidableEq E]
  (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (cp : Checkpoints E pub proof messages full z)

local notation "s" => state pub proof messages

include layout scripted cp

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
    exact ⟨h.1.rounds layout scripted cp (facts p (by simp)), h.2.1.scalar layout scripted cp,
      ih h.2.2 (fun x hx => facts x (List.mem_cons_of_mem _ hx))⟩

theorem FoldSites.read {l : ℕ} {F : Fold} (h : FoldSites k c l F)
    (game : gameShape (pub.ops.zipIdx.toList.take c) l F = true) :
    ReadFold E pub proof messages k (s c) l F := by
  obtain ⟨a, u, uLen, v, vLen, p, leaf, norm, bin, batch, fused⟩ := h
  simp only [gameShape, Bool.and_eq_true, List.all_eq_true] at game
  obtain ⟨⟨⟨_, rounds⟩, prods⟩, route⟩ := game
  refine ⟨a.scalar layout scripted cp, u.vector layout scripted cp uLen,
    v.vector layout scripted cp vLen, products layout scripted cp p prods, ?_, ?_,
    fun flag => (bin flag).scalar layout scripted cp, batch.scalar layout scripted cp,
    fused.rounds layout scripted cp rounds⟩
  · intro plain
    rw [ite_eq_right (by simp [plain])] at route
    exact (leaf plain).rounds layout scripted cp route
  · intro sq
    rw [ite_eq_left sq, Bool.and_eq_true] at route
    obtain ⟨merge, point, eta⟩ := norm sq
    exact ⟨merge.scalar layout scripted cp, point.rounds layout scripted cp route.1,
      eta.scalar layout scripted cp⟩

theorem LevelSites.read {l : Fin 6} (h : LevelSites k l) :
    ReadFold E pub proof messages k (foldState pub proof messages l) l (fold24 l) := by
  have game := ((script24 (layout ▸ scripted)).2.2.2.2 l).1.game
  rw [foldState, layout]
  exact FoldSites.read layout scripted cp h game

theorem readRootMoves : ReadPath E pub proof messages 76 (rootMoves pub proof messages E) := by
  have setup := (script24 (layout ▸ scripted)).2.2.2.1.setup
  have rs := setupSites.rounds layout scripted cp setup
  have same : state pub proof messages (fusedIndex (layout24 0 0) 0) =
      foldState pub proof messages 0 := by rw [foldState, layout]; rfl
  rw [same] at rs
  exact (LevelSites.read layout scripted cp sites₀).root (foldSetup pub 0) rfl rs

theorem readFoldMoves {l : Fin 6} (h : LevelSites k l) :
    ReadPath E pub proof messages k (foldMoves pub proof messages E l) :=
  (LevelSites.read layout scripted cp h).fold (foldSetup pub l)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.FoldSites.read
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.LevelSites.read
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.readRootMoves
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.readFoldMoves

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
