import W22NativeMoves
import W24CellPathFits

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}

theorem space : ∀ ℓ : Fin 6, narrow 33 ((productStages (fold22 ℓ).logBasis).map (·.1)) 1 = true ∧
    rangeLeaf (2 ^ (fold22 ℓ).logBasis) ≤ 33 ∧
    Replay.leafDegree (fold22 ℓ).logBasis + 1 + 1 ≤ 33 ∧ (fold22 ℓ).limit ≤ 3029804899 := by
  decide +kernel

def stageMoves (pub : Public) (proof : ByteArray) (messages : Array Message)
    (E : Type) [Field E] [Algebra Zq E] [Degree2 E] : Fin 6 → List Move
  | 0 => rootMoves pub proof messages E
  | 1 => foldMoves pub proof messages E 1
  | 2 => joinedMoves pub proof messages E (some .third)
  | 3 => joinedMoves pub proof messages E (some .fourth)
  | 4 => joinedMoves pub proof messages E (some .fifth)
  | 5 => joinedMoves pub proof messages E none

def stageCells (pub : Public) (proof : ByteArray) (messages : Array Message)
    (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (level : Fin 6) (j : ℕ) :
    Fin 4 → Cell E 33 3029804899 :=
  cellsOf (stageMoves pub proof messages E level) j

omit [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] in
private theorem packsAfter {path : List Move} {i j : ℕ}
    (packs : Packs E 33 3029804899 4 path i) :
    Packs E 33 3029804899 4 (afterDraws path (j + 1)) 0 := by
  induction path generalizing i j with
  | nil => trivial
  | cons move path ih =>
    cases move with
    | recv => exact ih packs.2.2
    | draw => cases j with
      | zero => rw [afterDraws, afterDraws_zero]; exact packs
      | succ _ => exact ih packs

omit [Fintype E] [Algebra Zq E] [Degree2 E] in
private theorem leadingMessage {path : List Move} {i slot : ℕ} {M : Type} [Nonempty M] {x : M}
    (packs : Packs E 33 3029804899 4 path i)
    (hit : (leading path)[slot]? = some (.recv x)) :
    ∃ h : i + slot < 4,
      (cellsFrom path i ⟨i + slot, h⟩ : Cell E 33 3029804899).message M = x := by
  induction path generalizing i slot with
  | nil => simp [leading] at hit
  | cons move path ih =>
    cases move with
    | draw => simp [leading] at hit
    | recv m =>
      obtain ⟨inside, sendable, later⟩ := packs
      cases slot with
      | zero =>
        simp only [leading, List.getElem?_cons_zero, Option.some.injEq] at hit
        cases hit
        exact ⟨inside, by simp only [cellsFrom, Nat.add_zero, ↓reduceIte]; exact cellFor_message sendable⟩
      | succ slot =>
        obtain ⟨h, eq⟩ := ih later (slot := slot) hit
        rw [show i + (slot + 1) = i + 1 + slot by omega]
        refine ⟨h, ?_⟩
        simp only [cellsFrom, ite_eq_right (show i + 1 + slot ≠ i by omega)]
        exact eq

variable {zMax rice : ℕ} (layout : pub.layout = layout22 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed

/-- Adapted from SuperNeo #296, 68b0b0d, Replay.JoinRuns.energy20 (Apache-2.0, see NOTICE). -/
theorem energy (ℓ : Fin 6) (euclidean : (fold22 ℓ).euclidean = true) :
    (normsIn (foldState pub proof messages ℓ) ℓ).energy ≤ (fold22 ℓ).limit := by
  obtain ⟨_, _, _, levels⟩ := script22 (layout ▸ scripted)
  rw [← layout] at levels
  obtain ⟨r, a, e, shape⟩ := (levels ℓ).1.shape
  have ran := foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ _ ℓ (fold22 ℓ) shape (replay_ran pub proof messages
      replayed (levels ℓ).1.at_)
  cases fits : energyFits (normsIn (foldState pub proof messages ℓ) ℓ).energy (fold22 ℓ).limit
  · have none : foldRunIn pub (foldState pub proof messages ℓ) ℓ (fold22 ℓ) = none := by
      unfold foldRunIn
      cases pub.setupFor (fold22 ℓ).setupCount with
      | none => rfl
      | some setup =>
          simp only [Option.bind_some, euclidean, ↓reduceIte]
          rw [foldRunSq_if, treeRun_normRun_none fits]
          rfl
    exact absurd (none.symm.trans ran) (by simp)
  · simp only [energyFits, Bool.and_eq_true, decide_eq_true_eq] at fits
    exact fits.1

theorem foldFits (ℓ : Fin 6) : Replay.Fits E 33 3029804899 4 (foldMoves pub proof messages E ℓ) 0 1 :=
  fits_foldPathIn (by decide) (by decide) (by decide) pub _ ℓ (fold22 ℓ) _ _ _
    (space ℓ).1 (space ℓ).2.1 (space ℓ).2.2.1
    (fun sq => (energy layout scripted replayed ℓ sq).trans (space ℓ).2.2.2)

theorem packs₀ : Packs E 33 3029804899 4 (rootMoves pub proof messages E) 0 :=
  (foldFits layout scripted replayed 0).1

theorem packs₁ : Packs E 33 3029804899 4 (foldMoves pub proof messages E 1) 0 :=
  (foldFits layout scripted replayed 1).1

theorem packsJoined (stage : Option TraceStage) :
    Packs E 33 3029804899 4 (joinedMoves pub proof messages E stage) 0 :=
  ((foldFits layout scripted replayed (previousLevel stage)).append
    (fits_tensoredPath (by decide) (by decide) _ _ _ _ _ _ _ (by decide))).1

theorem packsStage (level : Fin 6) :
    Packs E 33 3029804899 4 (stageMoves pub proof messages E level) 0 := by
  match level with
  | 0 => exact packs₀ layout scripted replayed
  | 1 => exact packs₁ layout scripted replayed
  | 2 => exact packsJoined layout scripted replayed (some .third)
  | 3 => exact packsJoined layout scripted replayed (some .fourth)
  | 4 => exact packsJoined layout scripted replayed (some .fifth)
  | 5 => exact packsJoined layout scripted replayed none

theorem stageCells_message (level : Fin 6) (j slot : ℕ) {M : Type} [Nonempty M] {x : M}
    (hit : (segments (stageMoves pub proof messages E level) j)[slot]? = some (.recv x)) :
    ∃ h : slot < 4, (stageCells pub proof messages E level j ⟨slot, h⟩).message M = x := by
  have packed : Packs E 33 3029804899 4 (afterDraws (stageMoves pub proof messages E level) j) 0 := by
    have p := packsStage (E := E) layout scripted replayed level
    cases j with
    | zero => rw [afterDraws_zero]; exact p
    | succ _ => exact packsAfter p
  unfold stageCells Extract.cellsOf segments
  rw [cellsFrom_leading]
  simpa only [Nat.zero_add] using leadingMessage packed hit

#audit_axioms ProtogaLattice.Akita.W22.Native.stageCells_message
#audit_axioms ProtogaLattice.Akita.W22.Native.packsStage
#audit_axioms ProtogaLattice.Akita.W22.Native.space
#audit_axioms ProtogaLattice.Akita.W22.Native.packs₀
#audit_axioms ProtogaLattice.Akita.W22.Native.energy
#audit_axioms ProtogaLattice.Akita.W22.Native.foldFits
#audit_axioms ProtogaLattice.Akita.W22.Native.packs₁
#audit_axioms ProtogaLattice.Akita.W22.Native.packsJoined

end
end ProtogaLattice.Akita.W22.Native
