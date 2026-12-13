import W24FactoredRunPath

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Factored
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open W24Link (Coord Reply)
open ProtogaLattice.Exec
open Early.Transcript

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

theorem named_fits (v : Fin 3 → Fin 5 → E) : CanPack (Fin 3 → Fin 5 → E) v := by
  let ix : Fin 3 × Fin 5 ↪ Fin 33 :=
    finProdFinEquiv.toEmbedding.trans (Fin.castLEEmb (by decide))
  refine Cell.sendable_of_onto ⟨fun z i j => z (ix (i, j)), fun f => ?_⟩ _
  exact ⟨Function.extend ix (fun p => f p.1 p.2) 0,
    funext fun i => funext fun j => ix.injective.extend_apply _ _ _⟩

variable (Slot : Type) [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]

theorem rounds_layout {d : ℕ} (rows : List (Round E d)) (width : d + 1 ≤ 33) :
    Layout Slot (roundPath rows) rows.length 0 0 := by
  induction rows with
  | nil => exact .done _
  | cons row rest ih =>
    refine .recv row.1 (by decide) ?_ (.draw row.2 exists_fair_field ih)
    exact (Page.sends («E» := E) (width := 33) (cap := 3029804899) (by decide)).vector _ _ width

theorem batch_layout {n d : ℕ} (b : BatchTrace n d) (width : d + 1 ≤ 33) (room : n ≤ 128) :
    Layout Slot b.path (n + 3) 0 0 := by
  refine .draw b.α (exists_fair_fields (by rw [Fintype.card_fin]; exact room))
    (.draw b.γ exists_fair_field (.draw b.β exists_fair_field ?_))
  simpa only [b.length] using rounds_layout Slot b.rows width

theorem layout {r : Early.ApplicationRows} (t : Data r) :
    Layout Slot t.path 75 0 0 := by
  have first : Layout Slot (t.fresh 0).path 25 0 0 :=
    batch_layout Slot (t.fresh 0) (by decide : 9 ≤ 33) (by decide : 22 ≤ 128)
  have second : Layout Slot (t.fresh 1).path 24 0 0 :=
    batch_layout Slot (t.fresh 1) (by decide : 9 ≤ 33) (by decide : 21 ≤ 128)
  have scalar : Layout Slot (roundPath t.main) 24 0 0 := by
    simpa only [t.mainLength, r.width] using rounds_layout Slot t.main (by decide)
  have tail : Layout Slot (.recv t.named :: .draw t.ω :: .draw t.μ :: roundPath t.main) 26 0 0 :=
    .recv t.named (by decide) (named_fits _) (.draw t.ω exists_fair_field
      (.draw t.μ exists_fair_field scalar))
  have h := (first.append second).append tail
  simp only [Data.path, List.ofFn_succ, List.ofFn_zero, List.flatten_cons, List.flatten_nil,
    List.append_nil]
  exact h

variable {Slot} {D α : Type}

omit [FieldSlot Slot E] in
theorem Layout.present {path : List Move} {n : ℕ} (h : Layout Slot path n 0 0)
    (data : D) {g : Game α} {result : α} (runs : g.Runs path result) :
    ∃ (first : Message D) (moves : List (Reply Slot × Message D)),
      first.data = data ∧ Page.read.nonce first < responseTries ∧ moves.length = n ∧
      (∀ move ∈ moves, move.2.data = data ∧ Page.read.nonce move.2 < responseTries) ∧
      Presents Page.read first (inputs moves) path g := by
  obtain ⟨sent, moves, short, fits, length, held, realize⟩ := h.bundle data runs
  have car : Carries CanPack 4 Page.read (fun w : Message D => w.data) :=
    Page.carries id Function.surjective_id
  obtain ⟨first, eq, low, reads⟩ := car data sent short fits
  exact ⟨first, moves, eq, low, length, held, realize first fun place inside => by
    rw [Nat.zero_add]; exact reads _ inside⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.layout
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Layout.present

end
end ProtogaLattice.Akita.Fresh24.Factored
