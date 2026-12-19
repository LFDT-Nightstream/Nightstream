import W24CausalCellsFold

/-! Adapted from SuperNeo #296, 68b0b0d, Replay/CausalCells.lean and
Replay/CausalSegments.lean (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Canonical

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)
open Replayer
open Work (index state)

noncomputable section

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

private theorem offload_append {s t : Replayer} {pub : Public} {F : Fold}
    (plain : F.euclidean = false) (ok : (foldRunIn pub s 0 F).isSome = true)
    (claim : firstIn t ⟨0, "stage3.setup_claim", none⟩ = firstIn s ⟨0, "stage3.setup_claim", none⟩)
    (final : firstIn t ⟨0, "stage3.prefix_evaluation", none⟩ =
      firstIn s ⟨0, "stage3.prefix_evaluation", none⟩)
    (rounds : roundsIn s ⟨0, "stage3", none⟩ = roundsFrom t ⟨0, "stage3", none⟩ 20) :
    let setup := (pub.setupFor F.setupCount).getD #[]
    foldPathIn E pub s 0 F setup F.vars F.batch ++ offloadAt E t =
      offloadPathIn E pub s 0 F setup F.vars F.batch := by
  obtain ⟨r, pass⟩ := Option.isSome_iff_exists.mp (rangeRun_of_fold plain ok)
  unfold foldRunIn at ok
  cases found : pub.setupFor F.setupCount with
  | none => rw [found] at ok; contradiction
  | some setup =>
    rw [found] at ok
    simp only [Option.bind_some, plain, Bool.false_eq_true, ↓reduceIte, foldRun_if, pass,
      Option.isSome_some] at ok
    obtain ⟨v, ran⟩ := Option.isSome_iff_exists.mp ok
    simp only [foldPathIn, plain, Bool.false_eq_true, ↓reduceIte, foldPath, offloadPathIn,
      offloadPath, pass, Option.getD_some, ran, offloadAt, claim, final, ← rounds, fusedPath,
      List.cons_append, List.append_assoc, List.nil_append]

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

local notation "atOp" => state pub proof messages
local notation "atFold" => foldState pub proof messages

include layout scripted replayed

theorem localPath_root :
    localPath E pub (atOp (last 0)) 0 = rootMoves pub proof messages E := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have checked := checkRoot
  simp only [held, Bool.and_eq_true, decide_eq_true_eq] at checked
  obtain ⟨⟨le, held_⟩, rounds⟩ := checked
  have free := joined_frees erased _ _ _ _ held_
  have ok := before_of_replay pub proof messages replayed (last 0)
  have eq : atFold 0 = atOp (fused 0) := by rw [foldState, layout]; rfl
  rw [localPath_fold E layout scripted replayed]
  refine offload_append E (s := atFold 0) (t := atOp (last 0)) (F := fold24 0) rfl
    (foldPasses layout scripted replayed 0) ?_ ?_ ?_
  · rw [eq]
    exact firstIn_congr (same_between pub proof messages pub.ops le ok
      (frees_writes free List.mem_cons_self)).1
  · rw [eq]
    exact firstIn_congr (same_between pub proof messages pub.ops le ok
      (frees_writes free (List.mem_cons_of_mem _ List.mem_cons_self))).1
  · rw [eq]
    exact roundsIn_of_checked erased rounds ok

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.localPath_root

end
end ProtogaLattice.Akita.Fresh24.W24Link.Canonical
