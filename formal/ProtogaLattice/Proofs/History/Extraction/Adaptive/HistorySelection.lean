import ProtogaLattice.Proofs.History.Extraction.Block.Game
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Selection
import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport

/-!
# Exact witness-only extraction loss at a finite-table profile

HyperNova Definition 29 and DR-018, assumptions A1–A4. A valid history must describe the decoded
application's accepted execution at the stated depth. The selected history is
encoded with that application's seed-specific wire.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistorySelection

open Protocols.IVC OutputSupport
attribute [local instance] Circuit.fact_nonSquare_v1

def unattainable (depth : ℕ) (wire : Wire) (seed : List UInt8) (raw : List Bool) : Prop :=
  ∃ a c, (wire.statement seed).decode raw = some ⟨a,c⟩ ∧ c.steps ≤ depth ∧
    (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧
    ¬ ∃ ws, (Extraction.history ws).Valid (a.lane seed).scheme (a.relation seed) c

def Reports (depth : ℕ) (wire : Wire) (seed : List UInt8) (raw out : List Bool) : Prop :=
  ∃ a c ws, (wire.statement seed).decode raw = some ⟨a,c⟩ ∧ c.steps ≤ depth ∧
    (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧
    (Extraction.history ws).Valid (a.lane seed).scheme (a.relation seed) c ∧
    out = (wire.history seed a).encode ws

noncomputable def chosen (depth : ℕ) (wire : Wire) (seed : List UInt8) (raw : List Bool) : List Bool :=
  match (wire.statement seed).decode raw with
  | some ⟨a,c⟩ =>
    if c.steps ≤ depth ∧ (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () then
      ((BlockHistoryGame.recover a seed c).map (wire.history seed a).encode).getD []
    else []
  | none => []

theorem always_missing {depth : ℕ} {wire : Wire} {seed : List UInt8} {raw : List Bool}
    (h : unattainable depth wire seed raw) (out : List Bool) : missingHistory wire depth seed raw out := by
  obtain ⟨a,c,ok,within,accepted,absent⟩ := h
  exact ⟨a,c,ok,within,accepted,fun ⟨ws,_,valid⟩ => absent ⟨ws,valid⟩⟩

theorem exact_event (depth : ℕ) (wire : Wire) (seed : List UInt8) (raw : List Bool) :
    missingHistory wire depth seed raw (chosen depth wire seed raw) ↔ unattainable depth wire seed raw := by
  refine ⟨?_,fun h => always_missing h _⟩
  rintro ⟨a,c,read,within,accepted,miss⟩
  refine ⟨a,c,read,within,accepted,(BlockHistoryGame.none_iff a seed c).mp ?_⟩
  cases hit : BlockHistoryGame.recover a seed c with
  | none => rfl
  | some ws =>
    apply False.elim
    apply miss
    refine ⟨ws,?_,BlockHistoryGame.sound a seed c ws hit⟩
    rw [show chosen depth wire seed raw = (wire.history seed a).encode ws by
      simp only [chosen,read,within,accepted,and_self,ite_true,hit]
      rfl]
    exact ((wire.history seed a).canonical ..).mpr rfl

theorem lower_bound {b e : ℕ → ℕ} (depth : ℕ) (wire : Wire) (A : Run b) (E : Run e) :
    evidenceChance 32 A (unattainable depth wire) ≤ advantage 32 (missingHistory wire depth) A E := by
  rw [← FoldSelection.ignores_extractor A E]
  exact advantage_mono 32 A E fun _ _ out h => always_missing h out

/-- Charge the maximum selected history length over every 32-byte seed and every raw
statement within the admitted attack's output cap. -/
noncomputable def width (depth : ℕ) (wire : Wire) (attack : MachineProfile) : ℕ :=
  Finset.univ.sup fun z : Seed => (strings (cap attack)).sup fun raw => (chosen depth wire (List.ofFn z) raw).length

attribute [local irreducible] strings chosen

set_option maxRecDepth 4000 in
theorem chosen_le (depth : ℕ) (wire : Wire) (attack : MachineProfile) (z : Seed) (raw : List Bool)
    (room : raw.length ≤ cap attack) : (chosen depth wire (List.ofFn z) raw).length ≤ width depth wire attack :=
  (Finset.le_sup (f := fun x => (chosen depth wire (List.ofFn z) x).length) ((mem_strings ..).mpr room)).trans
    (Finset.le_sup (f := fun z : Seed => (strings (cap attack)).sup fun x =>
      (chosen depth wire (List.ofFn z) x).length) (Finset.mem_univ z))

noncomputable def profile (depth : ℕ) (wire : Wire) (attack : MachineProfile) :=
  TerminalTable.extractProfile attack 0 (width depth wire attack)

theorem machine (depth : ℕ) (wire : Wire) (attack : MachineProfile) {bits : ℕ → ℕ}
    (A : Run bits) (adm : attack.Admits bits A) :
    ∃ E : Run (fun _ => 0), (profile depth wire attack).Admits (fun _ => 0) E ∧
      advantage 32 (missingHistory wire depth) A E = evidenceChance 32 A (unattainable depth wire) := by
  classical
  let f : TerminalTable.Renderer bits 0 := fun z r _ => chosen depth wire (List.ofFn z) (A (seedBits (List.ofFn z)) r)
  have size (z : Seed) (r : Coins (bits (seedBits (List.ofFn z)).length)) :=
    output_le adm (List.ofFn z) List.length_ofFn r
  obtain ⟨E,cost,_,agree⟩ := TerminalTable.machines attack A adm 0 (width depth wire attack) f
    (fun z r _ => chosen_le depth wire attack z _ (size z r))
  refine ⟨E,cost,?_⟩
  have row (z : Seed) (r : Coins (bits (seedBits (List.ofFn z)).length)) :
      loss (missingHistory wire depth) A E (List.ofFn z) r =
        if unattainable depth wire (List.ofFn z) (A (seedBits (List.ofFn z)) r) then 1 else 0 := by
    simp only [loss,agree,f,exact_event,pow_zero,div_one,Finset.filter_const]
    split
    · simp only [Finset.card_univ,Fintype.card_unique,Nat.cast_one]
    · simp only [Finset.card_empty,Nat.cast_zero]
  simp only [advantage,evidenceChance,row,Finset.sum_boole]

theorem characterization (depth : ℕ) (wire : Wire) (attack : MachineProfile) (ε : ℚ) :
    (∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A →
      ∃ (e : ℕ → ℕ) (E : Run e), (profile depth wire attack).Admits e E ∧
        advantage 32 (missingHistory wire depth) A E ≤ ε) ↔ BoundedSuccess (unattainable depth wire) attack ε := by
  constructor
  · intro bound b A adm
    obtain ⟨_,E,_,h⟩ := bound b A adm
    exact (lower_bound depth wire A E).trans h
  · intro bound b A adm
    obtain ⟨E,cost,loss⟩ := machine depth wire attack A adm
    exact ⟨_,E,cost,loss.le.trans (bound b A adm)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistorySelection
