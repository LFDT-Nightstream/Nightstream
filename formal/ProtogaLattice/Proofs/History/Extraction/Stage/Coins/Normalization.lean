import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game


/-!
# Reindexing recursive stages by their private bit tapes

HyperNova Lemma 18 and `Stage.next`. Each stage uses the product of its parent
tape and the new extractor coins, with an equivalence preserving uniform counts.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinNormalization

open Protocols.IVC

variable {T : Types} {P : Type} {S : Scheme T} {R : Relations T}

abbrev Bits (k : ℕ) := Fin k → Bool

structure Reindexed (original : Stage T P) (τ : Type) where
  tape : τ ≃ original.Tape

noncomputable def Reindexed.stage {original : Stage T P} {τ : Type} (view : Reindexed original τ) : Stage T P where
  Tape := τ
  fintype := Fintype.ofEquiv original.Tape view.tape.symm
  nonempty := Nonempty.map view.tape.symm inferInstance
  claim t := original.claim (view.tape t)
  pending t := original.pending (view.tape t)

noncomputable def Reindexed.extractor {original : Stage T P} {τ : Type} (view : Reindexed original τ)
    (E : NifsExtractor original.nifs) {k : ℕ} (coins : Bits k ≃ E.Coins) :
    NifsExtractor view.stage.nifs where
  Coins := Bits k
  run t r := E.run (view.tape t) (coins r)

def Reindexed.next {original : Stage T P} {τ : Type} (view : Reindexed original τ)
    (E : NifsExtractor original.nifs) {k : ℕ} (coins : Bits k ≃ E.Coins) :
    Reindexed (original.next S R E) (τ × Bits k) :=
  ⟨Equiv.prodCongr view.tape coins⟩

theorem Reindexed.next_claim {original : Stage T P} {τ : Type} (view : Reindexed original τ)
    (E : NifsExtractor original.nifs) {k : ℕ} (coins : Bits k ≃ E.Coins) (t : τ × Bits k) :
    ((view.next (S := S) (R := R) E coins).stage).claim t =
      (view.stage.next S R (view.extractor E coins)).claim t := rfl

theorem Reindexed.next_pending {original : Stage T P} {τ : Type} (view : Reindexed original τ)
    (E : NifsExtractor original.nifs) {k : ℕ} (coins : Bits k ≃ E.Coins) (t : τ × Bits k) :
    ((view.next (S := S) (R := R) E coins).stage).pending t =
      (view.stage.next S R (view.extractor E coins)).pending t := rfl

open Classical in
theorem Reindexed.count {original : Stage T P} {τ : Type} (view : Reindexed original τ)
    (event : original.Tape → Prop) :
    (Finset.univ.filter (fun t : view.stage.Tape => event (view.tape t))).card =
      (Finset.univ.filter event).card := by
  let concrete := view.stage
  let e : concrete.Tape ≃ original.Tape := view.tape
  change (Finset.univ.filter fun t : concrete.Tape => event (e t)).card = _
  have same : (Finset.univ.filter fun t : concrete.Tape => event (e t)).map e.toEmbedding =
      Finset.univ.filter event := by
    ext t
    simp only [Finset.mem_map, Finset.mem_filter, Finset.mem_univ, true_and, Equiv.toEmbedding_apply]
    exact ⟨fun ⟨t',ht,eq⟩ => eq ▸ ht,
      fun ht => ⟨e.symm t, by simpa only [Equiv.apply_symm_apply] using ht, e.apply_symm_apply t⟩⟩
  rw [← same, Finset.card_map]

open Classical in
theorem Reindexed.event_count {original : Stage T P} {τ : Type} (view : Reindexed original τ)
    (event : Claim T P → Pending T → Prop) :
    (Finset.univ.filter fun t : view.stage.Tape => event (view.stage.claim t) (view.stage.pending t)).card =
      (Finset.univ.filter fun t : original.Tape => event (original.claim t) (original.pending t)).card :=
  view.count (fun t => event (original.claim t) (original.pending t))

theorem Reindexed.tape_count {original : Stage T P} {τ : Type} (view : Reindexed original τ) :
    Fintype.card view.stage.Tape = Fintype.card original.Tape :=
  Fintype.card_congr view.tape

inductive Normalized (cap : ℕ) : {original : Stage T P} → {n : ℕ} →
    Chain S R original n → {τ : Type} → Reindexed original τ → Type 1
  | nil (original : Stage T P) {τ : Type} (view : Reindexed original τ) :
      Normalized cap (.nil original) view
  | cons {original : Stage T P} (E : NifsExtractor original.nifs) {n : ℕ}
      {rest : Chain S R (original.next S R E) n}
      {τ : Type} (view : Reindexed original τ) (k : ℕ) (small : k ≤ cap) (coins : Bits k ≃ E.Coins)
      (tail : Normalized cap rest (view.next E coins)) :
      Normalized cap (.cons original E rest) view

def Normalized.widths {cap : ℕ} {original : Stage T P} {n : ℕ} {ch : Chain S R original n}
    {τ : Type} {view : Reindexed original τ} : Normalized cap ch view → List ℕ
  | .nil .. => []
  | .cons _ _ k _ _ tail => k :: tail.widths

theorem Normalized.widths_length {cap : ℕ} {original : Stage T P} {n : ℕ} {ch : Chain S R original n}
    {τ : Type} {view : Reindexed original τ} (norm : Normalized cap ch view) : norm.widths.length = n := by
  induction norm with
  | nil => rfl
  | cons _ _ _ _ _ _ ih => simp [Normalized.widths, ih]

theorem Normalized.widths_le {cap : ℕ} {original : Stage T P} {n : ℕ} {ch : Chain S R original n}
    {τ : Type} {view : Reindexed original τ} (norm : Normalized cap ch view) :
    ∀ k ∈ norm.widths, k ≤ cap := by
  induction norm with
  | nil => simp [Normalized.widths]
  | cons _ _ _ small _ _ ih => simpa [Normalized.widths, List.forall_mem_cons, small] using ih

def tapeAlong (τ : Type) (widths : List ℕ) : Type :=
  widths.foldl (fun parent k => parent × Bits k) τ

def Normalized.lastView {cap : ℕ} {original : Stage T P} {n : ℕ} {ch : Chain S R original n}
    {τ : Type} {view : Reindexed original τ} (norm : Normalized cap ch view) :
    Reindexed ch.last (tapeAlong τ norm.widths) :=
  match norm with
  | .nil _ parent => parent
  | .cons _ _ _ _ _ tail => tail.lastView

def initial (original : Stage T P) : Reindexed original original.Tape :=
  ⟨Equiv.refl _⟩

/-- The extractor's tape function is constant, so its cap can be read at input length zero. -/
theorem coins_of_efficient (extractCost : MachineProfile) (wire : StageWire T)
    {A : NifsAdversary T} {E : NifsExtractor A} (efficient : extractorEfficient extractCost wire A E) :
    ∃ k ≤ extractCost.tape.eval 0, Nonempty (Bits k ≃ E.Coins) := by
  obtain ⟨k,coins,_,admitted,_⟩ := efficient
  exact ⟨k,admitted.1 0,⟨coins⟩⟩

/-- Reindex all stages of a supplied efficient chain by nested concrete bit tapes. -/
noncomputable def ofEfficient (extractCost : MachineProfile) (wire : StageWire T)
    {original : Stage T P} {n : ℕ} (ch : Chain S R original n)
    (efficient : ch.Efficient (extractorEfficient extractCost wire)) {τ : Type}
    (view : Reindexed original τ) : Normalized (extractCost.tape.eval 0) ch view := by
  classical
  induction ch generalizing τ with
  | nil st => exact .nil st view
  | cons st E rest ih =>
    let h := coins_of_efficient extractCost wire efficient.1
    let k := h.choose
    let coins := Classical.choice h.choose_spec.2
    exact .cons E view k h.choose_spec.1 coins (ih efficient.2 (view.next E coins))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinNormalization
