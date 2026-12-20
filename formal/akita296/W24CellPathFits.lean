import W24CellPath
import W24ReplayCountLevels
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinCount

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CellPath

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}

theorem count_eq (path : List Move) : countDraws path = Factored.count path := by
  induction path with
  | nil => rfl
  | cons move path ih => cases move <;> simp only [countDraws, Factored.count, ih]

theorem space : ∀ ℓ : Fin 6, narrow 33 ((productStages (fold24 ℓ).logBasis).map (·.1)) 1 = true ∧
    rangeLeaf (2 ^ (fold24 ℓ).logBasis) ≤ 33 ∧
    Replay.leafDegree (fold24 ℓ).logBasis + 1 + 1 ≤ 33 ∧ (fold24 ℓ).limit ≤ 3029804899 := by
  decide +kernel

private theorem offloadFits (vars batch low b : ℕ) (bin : Bool) (W : FoldWords)
    (leaf : List (List Ext × Ext)) (claim : Ext) (finish : List Ext → FusedEnd) (σ : Ext)
    (setupRounds : List (List Ext × Ext)) (prefixValue : Ext)
    (wideLeaf : rangeLeaf b ≤ 33)
    (narrowed : narrow 33 (W.stages.map Product.arity) 1 = true) :
    Replay.Fits E 33 3029804899 4
      (offloadPath E vars batch low b bin W leaf claim finish σ setupRounds prefixValue) 0 3 := by
  have two : 2 ≤ 33 := by decide
  unfold offloadPath
  refine fits_draw _ (fits_draw _ (fits_draw _ ((fits_treePath two Ext.into (by decide) _
    (fun _ _ _ _ => fits_leafPath two _ _ wideLeaf (by decide) _ _) _ _ _ _ _ narrowed).append ?_)))
  split
  · exact fits_nil (by decide)
  · refine (fits_binPath bin _).append (fits_draw _
      ((fits_plainPath two Ext.into 2 (by decide) _ _ (by decide)).append ?_))
    refine fits_recv (by decide) ((Page.sends two).scalar _)
      (fits_recv (by decide) ((Page.sends two).scalar _) ?_)
    split
    · exact fits_nil (by decide)
    · exact (fits_plainPath two Ext.into 1 (by decide) _ _ (by decide)).append
        (fits_recv (by decide) ((Page.sends two).scalar _) (fits_nil le_rfl))

theorem packs₀ : Packs E 33 3029804899 4 (rootMoves pub proof messages E) 0 := by
  unfold rootMoves offloadPathIn
  refine (offloadFits _ _ _ _ _ _ _ _ _ _ _ _ (space 0).2.1 ?_).1
  exact (congrArg (fun xs => narrow 33 xs 1) (productsIn_arity _ _ _)).trans (space 0).1

variable {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed

/-- Adapted from SuperNeo #296, 68b0b0d, Replay.JoinRuns.energy20 (Apache-2.0, see NOTICE). -/
theorem energy (ℓ : Fin 6) (euclidean : (fold24 ℓ).euclidean = true) :
    (normsIn (foldState pub proof messages ℓ) ℓ).energy ≤ (fold24 ℓ).limit := by
  obtain ⟨_, _, _, _, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at levels
  obtain ⟨r, a, e, shape⟩ := (levels ℓ).1.shape
  have ran := foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ _ ℓ (fold24 ℓ) shape (replay_ran pub proof messages
      replayed (levels ℓ).1.at_)
  cases fits : energyFits (normsIn (foldState pub proof messages ℓ) ℓ).energy (fold24 ℓ).limit
  · have none : foldRunIn pub (foldState pub proof messages ℓ) ℓ (fold24 ℓ) = none := by
      unfold foldRunIn
      cases pub.setupFor (fold24 ℓ).setupCount with
      | none => rfl
      | some setup =>
          simp only [Option.bind_some, euclidean, ↓reduceIte]
          rw [foldRunSq_if, treeRun_normRun_none fits]
          rfl
    exact absurd (none.symm.trans ran) (by simp)
  · simp only [energyFits, Bool.and_eq_true, decide_eq_true_eq] at fits
    exact fits.1

theorem foldFits (ℓ : Fin 6) : Replay.Fits E 33 3029804899 4 (foldMoves pub proof messages E ℓ) 0 1 :=
  fits_foldPathIn (by decide) (by decide) (by decide) pub _ ℓ (fold24 ℓ) _ _ _
    (space ℓ).1 (space ℓ).2.1 (space ℓ).2.2.1
    (fun sq => (energy layout scripted replayed ℓ sq).trans (space ℓ).2.2.2)

theorem packs₁ : Packs E 33 3029804899 4 (foldMoves pub proof messages E 1) 0 :=
  (foldFits layout scripted replayed 1).1

theorem packsJoined (stage : Option TraceStage) :
    Packs E 33 3029804899 4 (joinedMoves pub proof messages E stage) 0 :=
  ((foldFits layout scripted replayed (previousLevel stage)).append
    (fits_tensoredPath (by decide) (by decide) _ _ _ _ _ _ _ (by decide))).1

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.count_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.space
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.packs₀
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.energy
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.foldFits
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.packs₁
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CellPath.packsJoined

end ProtogaLattice.Akita.Fresh24.W24Link.CellPath
