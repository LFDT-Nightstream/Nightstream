import W24ReadPath
import W24FieldReadoutPresentation
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentGiven

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay

variable {E A α : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {slots width cap : ℕ} {pub : Public} {proof : ByteArray} {messages : Array Message}
  {wire : ℕ → Page A E slots width cap} {k : ℕ} {path : List Move}

/-- Adapted from SuperNeo #296, 68b0b0d, Extract.PresentGiven.pathOf_of_samples_from
(Apache-2.0, see NOTICE). -/
theorem fieldPath_of_cells_from {game : Game α} {result : α} {index : ℕ}
    (run : game.Runs path result)
    (reads : ReadPath E pub proof messages k path)
    (packs : Packs E width cap slots path index)
    (first : ∀ j : Fin slots, index ≤ j → (wire k).cells j = cellsFrom path index j)
    (later : ∀ j < countDraws path, (wire (k + (j + 1))).cells = cellsOf path (j + 1)) :
    fieldPath E pub proof messages Page.read wire game k index = path := by
  induction game generalizing path k index with
  | pure =>
    cases path with
    | nil => rfl
    | cons m path => cases m <;> exact run.elim
  | draw C bad next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | recv => exact run.elim
      | draw x =>
        obtain ⟨same, rest⟩ := run
        obtain rfl := same.symm
        obtain ⟨here, after⟩ := reads
        have opened : (wire (k + 1)).cells = cellsFrom path 0 :=
          (later 0 (Nat.succ_pos _)).trans (cellsOf_zero path)
        have tail := ih x rest after packs (fun j _ => congrFun opened j)
          (fun j lt => by
            rw [show k + 1 + (j + 1) = k + (j + 1 + 1) by omega]
            exact later (j + 1) (Nat.succ_lt_succ lt))
        simp only [fieldPath, here, tail]
  | recv M next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | draw => exact run.elim
      | recv x =>
        obtain ⟨same, rest⟩ := run
        obtain rfl := same.symm
        obtain ⟨inside, sendable, packs⟩ := packs
        have here : (wire k).cells ⟨index, inside⟩ = cellFor x :=
          (first ⟨index, inside⟩ le_rfl).trans (ite_eq_left rfl)
        have msg : Page.read.message M (wire k) index = x := by
          show (if h : index < slots then ((wire k).cells ⟨index, h⟩).message M
            else Classical.arbitrary M) = x
          rw [dite_eq_left inside, here]
          exact cellFor_message sendable
        have tail := ih x rest reads packs
          (fun j after => (first j (Nat.le_of_succ_le after)).trans
            (ite_eq_right (by show (j : ℕ) ≠ index; omega))) (fun j lt => later j lt)
        simp only [fieldPath, msg, tail]

theorem fieldPath_of_cells {game : Game α} {result : α}
    (run : game.Runs path result)
    (reads : ReadPath E pub proof messages k path)
    (packs : Packs E width cap slots path 0)
    (cells : ∀ j ≤ countDraws path, (wire (k + j)).cells = cellsOf path j) :
    fieldPath E pub proof messages Page.read wire game k 0 = path :=
  fieldPath_of_cells_from run reads packs
    (fun j _ => congrFun ((cells 0 (Nat.zero_le _)).trans (cellsOf_zero path)) j)
    (fun j lt => cells (j + 1) lt)

theorem presented_of_cells [Fintype E] {Block : Type} {Ring : Block → Type}
    {Stmt Brk Wit Weak Result : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Page A E slots width cap) Coord (CodeSlot E) (Option Result) Table}
    {a : ℕ} {c : (i : Block) → Ring i} {result : Option Result}
    (reader : T.read = Page.read)
    (run : (T.check (wire a) c (fun _ => 0)).Runs path result)
    (reads : ReadPath E pub proof messages (a + 1) path)
    (packs : Packs E width cap slots path 0)
    (cells : ∀ j ≤ countDraws path, (wire (a + 1 + j)).cells = cellsOf path j) :
    Presented pub proof messages T wire a c path := by
  unfold Presented
  rw [reader]
  exact fieldPath_of_cells run reads packs cells

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.fieldPath_of_cells_from
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.fieldPath_of_cells
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.presented_of_cells

end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
