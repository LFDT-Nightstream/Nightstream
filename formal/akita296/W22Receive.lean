import W22Body
import W24FactoredRunPath
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentGiven

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 650000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24
open Fresh24.W24Link (Reply)

noncomputable section

variable {Wire Slot α : Type} [Fintype Slot] {n : ℕ} {p : Prefix Wire (Reply Slot) n}
    {path : List Move} {game : Game α} {result : α} {k : ℕ}

def DrawsAt (p : Prefix Wire (Reply Slot) n) : ℕ → List Move → Prop
  | _, [] => True
  | k, .recv _ :: tail => DrawsAt p k tail
  | k, @Move.draw C x :: tail =>
      (∃ r, p.reply k = some r ∧ ∀ [Fintype C] [Nonempty C], sample (Coord → Slot) C (view r) = x) ∧
      DrawsAt p (k + 1) tail

omit [Fintype Slot] in
private theorem inputs_cons {r : Reply Slot} (found : p.reply k = some r) (m : ℕ) :
    Factored.inputs ((p.rest.drop k).take (m + 1)) =
      (view r, p.wire (k + 1)) :: Factored.inputs ((p.rest.drop (k + 1)).take m) := by
  obtain ⟨entry, at_k, rfl⟩ := Option.map_eq_some_iff.mp found
  obtain ⟨inside, eq⟩ := List.getElem?_eq_some_iff.mp at_k
  rw [List.drop_eq_getElem_cons inside, List.take_succ_cons, Prefix.wire, at_k, eq]
  rfl

variable {E : Type} [Zero E] {read : Reader Wire}

private theorem presentedFrom {index : ℕ} (run : game.Runs path result)
    (draws : DrawsAt p k path) (packs : Packs E 33 3029804899 4 path index)
    (first : ∀ (M : Type) [Nonempty M] (i : Fin 4), index ≤ i.val →
      read.message M (p.wire k) i = (cellsFrom path index i : Cell E 33 3029804899).message M)
    (later : ∀ j < countDraws path, ∀ (M : Type) [Nonempty M] (i : Fin 4),
      read.message M (p.wire (k + (j + 1))) i = (cellsOf path (j + 1) i : Cell E 33 3029804899).message M) :
    pathOf read game (p.wire k) index (Factored.inputs ((p.rest.drop k).take (countDraws path))) = path := by
  induction game generalizing k index path with
  | pure =>
    cases path with
    | nil => rfl
    | cons move path => cases move <;> exact run.elim
  | draw C bad next ih =>
    cases path with
    | nil => exact run.elim
    | cons move path =>
      cases move with
      | recv => exact run.elim
      | draw x =>
        obtain ⟨same, rest⟩ := run
        obtain rfl := same.symm
        obtain ⟨⟨r, found, drawn⟩, tail⟩ := draws
        have eq : sample (Coord → Slot) C (view r) = x := drawn
        rw [countDraws, inputs_cons found, pathOf]
        simp only [eq, List.cons.injEq, true_and]
        refine ih x rest tail packs ?_ ?_
        · intro M _ i _
          have h := later 0 (Nat.succ_pos _) M i
          change read.message M (p.wire (k + 1)) i = (cellsOf path 0 i : Cell E 33 3029804899).message M at h
          rwa [cellsOf_zero] at h
        · intro j lt M _ i
          rw [show k + 1 + (j + 1) = k + (j + 1 + 1) by omega]
          exact later (j + 1) (Nat.succ_lt_succ lt) M i
  | recv M next ih =>
    cases path with
    | nil => exact run.elim
    | cons move path =>
      cases move with
      | draw => exact run.elim
      | recv x =>
        obtain ⟨same, rest⟩ := run
        obtain rfl := same.symm
        obtain ⟨inside, sendable, tail⟩ := packs
        have msg : read.message M (p.wire k) index = x := by
          refine (first M ⟨index, inside⟩ le_rfl).trans ?_
          simp only [cellsFrom, ↓reduceIte]
          exact cellFor_message sendable
        rw [pathOf, msg]
        refine congrArg (List.cons (.recv x)) (ih x rest draws tail ?_ ?_)
        · intro B _ i lt
          have h := first B i (Nat.le_of_succ_le lt)
          simpa only [cellsFrom, ite_eq_right (show i.val ≠ index by omega)] using h
        · exact fun j lt M _ i => later j lt M i

theorem presented {len : ℕ} (run : game.Runs path result)
    (draws : DrawsAt p k path) (packs : Packs E 33 3029804899 4 path 0)
    (count : countDraws path = len)
    (cells : ∀ j ≤ countDraws path, ∀ (M : Type) [Nonempty M] (i : Fin 4),
      read.message M (p.wire (k + j)) i = (cellsOf path j i : Cell E 33 3029804899).message M) :
    pathOf read game (p.wire k) 0 (Factored.inputs ((p.rest.drop k).take len)) = path := by
  subst len
  refine presentedFrom run draws packs ?_ (fun j lt => cells (j + 1) lt)
  intro M _ i _
  have h := cells 0 (Nat.zero_le _) M i
  rwa [cellsOf_zero] at h

#audit_axioms ProtogaLattice.Akita.W22.Native.presented

end
end ProtogaLattice.Akita.W22.Native
