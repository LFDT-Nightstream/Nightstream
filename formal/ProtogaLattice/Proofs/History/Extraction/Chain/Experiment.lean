import ProtogaLattice.Proofs.History.Extraction.Physical.Output
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Extraction

/-! # Uniform history-chain tapes in the adaptive extraction experiment -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainExperiment

open Protocols.IVC CompactRecursiveChain HistoryChainLoss InitialHistoryChain InitialHistoryRecord
open scoped BigOperators

noncomputable def privateWidth {s : TapeState} {n : ℕ} (ch : Chain s n) : ℕ :=
  match ch with
  | .nil _ => 0
  | .cons k _ _ _ _ _ rest => k + privateWidth rest

noncomputable def flatten {s : TapeState} {n : ℕ} (ch : Chain s n) :
    ch.finalState.Tape ≃ s.Tape × Coins (privateWidth ch) :=
  match ch with
  | .nil _ => (Equiv.prodUnique s.Tape (Fin 0 → Bool)).symm
  | .cons k _ _ _ _ _ rest =>
    (flatten rest).trans ((Equiv.prodAssoc _ _ _).trans
      ((Equiv.refl _).prodCongr (splitCoins k (privateWidth rest)).symm))

theorem flatten_origin {s : TapeState} {n : ℕ} (ch : Chain s n) (t : ch.finalState.Tape) :
    (flatten ch t).1 = origin ch t := by
  induction ch with
  | nil s => rfl
  | cons k ext run answer admitted correct rest ih => exact congrArg Prod.fst (ih t)

abbrev Root (a : ℕ → ℕ) := SeededRecursiveUpdate.Seed × Coins (a 256)

def attackerCoins (a : ℕ → ℕ) (z : SeededRecursiveUpdate.Seed) :
    Coins (a 256) ≃ Coins (a (seedBits (List.ofFn z)).length) :=
  Equiv.cast (by simp only [seedBits_length,List.length_ofFn])

def attackOutput {a : ℕ → ℕ} (A : Run a) (u : Root a) : List Bool :=
  A (seedBits (List.ofFn u.1)) (attackerCoins a u.1 u.2)

def rootFrame {a : ℕ → ℕ} (u : Root a) : List Bool :=
  extractorInput (seedBits (List.ofFn u.1)) (List.ofFn u.2)

def readRoot (a : ℕ → ℕ) (input : List Bool) : Option (Root a) := do
  let (setup,tape) ← InteractiveGame.readFrame input
  let seed ← SeededRecursiveUpdate.seedWire.decode setup
  let coins ← (StageProduct.coinEncoding (a 256) (Equiv.refl _)).decode tape
  return (seed,coins)

theorem readRoot_frame {a : ℕ → ℕ} (u : Root a) : readRoot a (rootFrame u) = some u := by
  have seed := (SeededRecursiveUpdate.seedWire.canonical _ u.1).mpr rfl
  have coins := ((StageProduct.coinEncoding (a 256) (Equiv.refl _)).canonical _ u.2).mpr rfl
  change SeededRecursiveUpdate.seedWire.decode (seedBits (List.ofFn u.1)) = _ at seed
  change (StageProduct.coinEncoding (a 256) (Equiv.refl _)).decode (List.ofFn u.2) = _ at coins
  simp only [readRoot,rootFrame,InteractiveGame.readFrame_encode,Option.bind_eq_bind,Option.bind_some,
    seed,coins,Option.pure_def]

def rootEncoding (a : ℕ → ℕ) : Encoding (Root a) where
  encode := rootFrame
  decode x := (readRoot a x).filter (fun u => decide (rootFrame u = x))
  canonical x u := by
    constructor
    · intro h
      obtain ⟨_,h⟩ := Option.filter_eq_some_iff.mp h
      exact of_decide_eq_true h
    · rintro rfl
      simp [readRoot_frame]

abbrev ExperimentChain {a : ℕ → ℕ} (claim : Root a → Input) (n : ℕ) :=
  Chain (initialState (rootEncoding a) claim) n

noncomputable def extract {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ}
    (emit : AdaptiveChildStage.Record → List Bool) (ch : ExperimentChain claim n) : Run (fun _ => privateWidth ch) :=
  fun input v => (((rootEncoding a).decode input).map fun u =>
    emit (ch.finalState.record ((flatten ch).symm (u,v)))).getD []

theorem coin_bytes (a : ℕ → ℕ) (z : SeededRecursiveUpdate.Seed) (r : Coins (a 256)) :
    List.ofFn (attackerCoins a z r) = List.ofFn r := by
  have transport {m n : ℕ} (h : m = n) (r : Coins m) :
      List.ofFn ((Equiv.cast (congrArg Coins h)) r) = List.ofFn r := by subst n; rfl
  exact transport (show a 256 = a (seedBits (List.ofFn z)).length by simp [seedBits_length]) r

theorem extract_replay {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ}
    (emit : AdaptiveChildStage.Record → List Bool) (ch : ExperimentChain claim n) (u : Root a) (v : Coins (privateWidth ch)) :
    extract emit ch (extractorInput (seedBits (List.ofFn u.1)) (List.ofFn (attackerCoins a u.1 u.2))) v =
      emit (ch.finalState.record ((flatten ch).symm (u,v))) := by
  rw [coin_bytes]
  change (((rootEncoding a).decode ((rootEncoding a).encode u)).map _).getD [] = _
  rw [((rootEncoding a).canonical _ u).mpr rfl]
  rfl

open Classical in
theorem mean_advantage {a : ℕ → ℕ} (k : ℕ) (A : Run a) (E : Run (fun _ => k)) (event : Event) :
    advantage 32 event A E =
      mass (fun t : Root a × Coins k => let u := t.1
        event (List.ofFn u.1) (attackOutput A u) (E (rootFrame u) t.2)) := by
  classical
  let value (z : SeededRecursiveUpdate.Seed) (r : Coins (a (seedBits (List.ofFn z)).length)) (v : Coins k) :=
    if event (List.ofFn z) (A (seedBits (List.ofFn z)) r)
        (E (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)) v) then (1 : ℚ) else 0
  have per (z : SeededRecursiveUpdate.Seed) (r : Coins (a (seedBits (List.ofFn z)).length)) :
      loss event A E (List.ofFn z) r = 𝔼 v, value z r v := by
    rw [Fintype.expect_eq_sum_div_card]
    simp only [loss,value,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Finset.sum_boole,Nat.cast_pow,Nat.cast_ofNat]
  calc advantage 32 event A E = 𝔼 z, 𝔼 r, 𝔼 v, value z r v := by
         unfold advantage
         simp_rw [per]
         simp only [Fintype.expect_eq_sum_div_card,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat]
       _ = 𝔼 z, 𝔼 r : Coins (a 256), 𝔼 v, value z (attackerCoins a z r) v := by
         apply Finset.expect_congr rfl
         intro z _
         exact (Fintype.expect_equiv (attackerCoins a z)
           (fun r => 𝔼 v, value z (attackerCoins a z r) v) (fun r => 𝔼 v, value z r v) (fun _ => rfl)).symm
       _ = _ := by
         unfold mass
         rw [← Fintype.expect_eq_sum_div_card,← Finset.univ_product_univ,Finset.expect_product]
         rw [← Finset.univ_product_univ,Finset.expect_product]
         apply Finset.expect_congr rfl
         intro z _
         apply Finset.expect_congr rfl
         intro r _
         apply Finset.expect_congr rfl
         intro v _
         dsimp only [value,attackOutput,rootFrame]
         rw [coin_bytes a z r]
         split <;> rename_i h <;> simp only [h,ite_true,ite_false]

theorem experiment_mass {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ}
    (emit : AdaptiveChildStage.Record → List Bool) (ch : ExperimentChain claim n) (A : Run a) (event : Event) :
    advantage 32 event A (extract emit ch) =
      mass (fun t => let u := origin ch t
        event (List.ofFn u.1) (attackOutput A u) (emit (ch.finalState.record t))) := by
  classical
  rw [mean_advantage]
  unfold mass
  rw [← Fintype.expect_eq_sum_div_card,← Fintype.expect_eq_sum_div_card]
  symm
  apply Fintype.expect_equiv (flatten ch)
  intro t
  have replay := extract_replay emit ch (flatten ch t).1 (flatten ch t).2
  rw [coin_bytes,Prod.mk.eta,Equiv.symm_apply_apply] at replay
  change extract emit ch (rootFrame (flatten ch t).1) _ = _ at replay
  simp only [flatten_origin] at replay ⊢
  rw [replay]

theorem adaptive_report_loss {a : ℕ → ℕ} (A : Run a) (wire : Wire) (claim : Root a → Input)
    (setup : ∀ u, (claim u).1.seed = u.1)
    (decoded : ∀ u, decodedStatement wire (claim u) (attackOutput A u))
    {n : ℕ} (ch : ExperimentChain claim n) :
    advantage 32 (CompactKeyedHistory.missingReport wire n) A (extract (reportBytes wire) ch) ≤
      firstFailureSum ch (fun u => accepted n (claim u)) := by
  rw [experiment_mass]
  refine le_trans (mass_mono ?_) (wire_loss wire (rootEncoding a) claim (attackOutput A) decoded ch)
  intro t hit
  dsimp only
  rw [setup (origin ch t)]
  exact hit

theorem adaptive_history_reader_loss {a : ℕ → ℕ} (A : Run a) (base : Wire) (claim : Root a → Input)
    (setup : ∀ u, (claim u).1.seed = u.1)
    (decoded : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
    {n : ℕ} (ch : ExperimentChain claim n) :
    let eligible := fun u => accepted n (claim u)
    advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) n) A (extract PhysicalHistoryOutput.output ch) ≤
      firstFailureSum ch eligible +
        mass (fun t => eligible (origin ch t) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) := by
  intro eligible
  rw [experiment_mass]
  refine le_trans (mass_mono ?_) (PhysicalHistoryOutput.loss base (rootEncoding a) claim (attackOutput A) decoded ch)
  intro t hit
  dsimp only
  rw [setup (origin ch t)]
  exact hit

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainExperiment
