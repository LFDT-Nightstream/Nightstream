import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.OutputWidth
import ProtogaLattice.Proofs.History.Recovery.Terminal.Table.Realization

/-!
# Optimal finite-table extraction for the adaptive fixed-hash fold
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FoldSelection

open Protocols.IVC

/-- The submitted claim is accepted and admits neither an opening pair nor valid break evidence. -/
def unopenable (wire : Wire) (seed : List UInt8) (raw : List Bool) : Prop :=
  ∃ a c, (wire.claim seed).decode raw = some ⟨a,c⟩ ∧ c.Accepted (a.scheme seed) (a.relation seed) ∧
    ¬ ∃ o, c.Extracted (a.relation seed) o

def recovers (wire : Wire) (seed : List UInt8) (raw : List Bool) (o : Opening (2^19)) : Prop :=
  ∃ a c, (wire.claim seed).decode raw = some ⟨a,c⟩ ∧ c.Extracted (a.relation seed) o

open Classical in
noncomputable def answer (wire : Wire) (seed : List UInt8) (raw : List Bool) : List Bool :=
  if h : ∃ o, recovers wire seed raw o then openingEncoding.encode h.choose else []

theorem answer_length (wire : Wire) (seed : List UInt8) (raw : List Bool) :
    (answer wire seed raw).length ≤ 4294967304 := by
  classical
  unfold answer
  split
  · rename_i h
    cases h.choose with
    | inl ws => exact (InteractiveGame.OutputWidth.pair ws.1 ws.2).le
    | inr v => exact (InteractiveGame.OutputWidth.collision v).le.trans (by decide)
  · exact Nat.zero_le _

theorem always_fails {wire : Wire} {seed : List UInt8} {raw : List Bool}
    (h : unopenable wire seed raw) (out : List Bool) : failed wire seed raw out := by
  obtain ⟨a,c,ok,accepted,missing⟩ := h
  exact ⟨a,c,ok,accepted,fun ⟨o,_,valid⟩ => missing ⟨o,valid⟩⟩

theorem exact_event (wire : Wire) (seed : List UInt8) (raw : List Bool) :
    failed wire seed raw (answer wire seed raw) ↔ unopenable wire seed raw := by
  classical
  refine ⟨?_,fun h => always_fails h _⟩
  rintro ⟨a,c,ok,accepted,miss⟩
  refine ⟨a,c,ok,accepted,?_⟩
  rintro ⟨o,valid⟩
  have existsO : ∃ w, recovers wire seed raw w := ⟨o,a,c,ok,valid⟩
  obtain ⟨b,d,decoded,found⟩ := existsO.choose_spec
  obtain h : (⟨a,c⟩ : (a : Application) × FoldClaim (a.lane seed).types) = ⟨b,d⟩ :=
    Option.some.inj (ok.symm.trans decoded)
  cases h
  apply miss ⟨existsO.choose,?_,found⟩
  simp only [answer,dite_eq_left existsO]
  exact (openingEncoding.canonical _ _).mpr rfl

theorem ignores_extractor {b e : ℕ → ℕ} (A : Run b) (E : Run e) (event : List UInt8 → List Bool → Prop) :
    advantage 32 (fun s x _ => event s x) A E = evidenceChance 32 A event := by
  classical
  have row (s : List UInt8) (r : Coins (b (seedBits s).length)) :
      loss (fun z x _ => event z x) A E s r = if event s (A (seedBits s) r) then 1 else 0 := by
    simp only [loss,Finset.filter_const]
    split
    · simp only [Finset.card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat]
      exact div_self (by positivity)
    · simp only [Finset.card_empty,Nat.cast_zero,zero_div]
  simp only [advantage,evidenceChance,row,Finset.sum_boole]

theorem lower_bound {b e : ℕ → ℕ} (wire : Wire) (A : Run b) (E : Run e) :
    evidenceChance 32 A (unopenable wire) ≤ advantage 32 (failed wire) A E := by
  rw [← ignores_extractor A E]
  exact advantage_mono 32 A E fun _ _ out h => always_fails h out

noncomputable def profile (attack : MachineProfile) := TerminalTable.extractProfile attack 0 4294967304

/-- A deterministic extractor fixed before setup fails exactly on the unopenable outputs of
the original machine. Admission charges a finite table and its full canonical evidence width. -/
theorem machine (wire : Wire) (attack : MachineProfile) {b : ℕ → ℕ} (A : Run b) (adm : attack.Admits b A) :
    ∃ E : Run (fun _ => 0), (profile attack).Admits (fun _ => 0) E ∧
      advantage 32 (failed wire) A E = evidenceChance 32 A (unopenable wire) := by
  classical
  let f : TerminalTable.Renderer b 0 := fun z r _ => answer wire (List.ofFn z) (A (seedBits (List.ofFn z)) r)
  obtain ⟨E,cost,_,agree⟩ := TerminalTable.machines attack A adm 0 4294967304 f (fun z r _ => answer_length ..)
  refine ⟨E,cost,?_⟩
  have row (z : Fin 32 → UInt8) (r : Coins (b (seedBits (List.ofFn z)).length)) :
      loss (failed wire) A E (List.ofFn z) r = if unopenable wire (List.ofFn z) (A (seedBits (List.ofFn z)) r) then 1 else 0 := by
    simp only [loss,agree,f,exact_event,pow_zero,div_one]
    rw [Finset.filter_const]
    split
    · simp only [Finset.card_univ,Fintype.card_unique,Nat.cast_one]
    · simp only [Finset.card_empty,Nat.cast_zero]
  simp only [advantage,evidenceChance,row,Finset.sum_boole]

def security (wire : Wire) (attack : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (e : ℕ → ℕ) (E : Run e), (profile attack).Admits e E ∧ advantage 32 (failed wire) A E ≤ ε

theorem characterization (wire : Wire) (attack : MachineProfile) (ε : ℚ) :
    security wire attack ε ↔ BoundedSuccess (unopenable wire) attack ε := by
  constructor
  · intro bound b A adm
    obtain ⟨_,E,_,loss⟩ := bound b A adm
    exact (lower_bound wire A E).trans loss
  · intro bound b A adm
    obtain ⟨E,cost,loss⟩ := machine wire attack A adm
    exact ⟨fun _ => 0,E,cost,loss.le.trans (bound b A adm)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FoldSelection
