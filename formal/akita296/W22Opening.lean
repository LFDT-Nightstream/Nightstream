import W22Checks
import W22Loss
import W22Report
import W24ReportLocal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Fresh24.W24

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (value : Wire → Fin 1 → E) (point : Wire → Fin 1 → List E)
  (accept : Path E Wire → Prop)

local notation "open64Slot" => Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits
local notation "open128Slot" => Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits
local notation "kept64Slot" => Replay.CodeSlot.kept64 (E := E)

theorem valid₀ : (tier₀ s read d payload).Valid :=
  liftBatch_valid (peak := fun _ => 2) index₀.injective
    (fun _ => Key20.units_of_mem (decode := open64Slot) (ones := 31) (twos := 10)
      5 rfl fun decoded => (Replay.open_mem decoded).1)
    (fun _ => Key20.sparse_of_mem (decode := open64Slot) (ones := 31) (twos := 10)
      fun decoded => (Replay.open_mem decoded).1)
    rootSized.2.2.2.1 rootSized.2.2.2.2.1 rootSized.2.2.2.2.2
    (by rw [Fintype.card_fin]; decide) (by rw [Fintype.card_fin]; decide)

theorem valid₁ : (tier₁ s read d).Valid :=
  liftFold_valid index₁.injective
    (Key20.units_of_mem (decode := open128Slot) (ones := 31) (twos := 0)
      6 rfl fun decoded => (Replay.open_mem decoded).1)
    (Key20.sparse_of_mem (decode := open128Slot) (ones := 31) (twos := 0)
      fun decoded => (Replay.open_mem decoded).1)
    (by decide) (by decide) (by rw [Fintype.card_fin]; decide) (by rw [Fintype.card_fin]; decide)

theorem valid₂ : (tier₂ s read d).Valid :=
  LevelSized.lift ⟨index₂.injective,
    Key20.units_of_mem (decode := open64Slot) (ones := 31) (twos := 10)
      5 rfl fun decoded => (Replay.open_mem decoded).1,
    ⟨2, Key20.sparse_of_mem (decode := open64Slot) (ones := 31) (twos := 10)
      fun decoded => (Replay.open_mem decoded).1⟩,
    by decide, by decide, by rw [Fintype.card_fin]; decide, by rw [Fintype.card_fin]; decide⟩

theorem valid₃ : (tier₃ s read d).Valid :=
  LevelSized.traceSq ⟨index₃.injective,
    Key20.units_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
      5 rfl fun decoded => (Replay.kept64_mem decoded).1,
    ⟨2, Key20.sparse_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
      fun decoded => (Replay.kept64_mem decoded).1⟩,
    by decide, by decide, by rw [Fintype.card_fin]; decide, by rw [Fintype.card_fin]; decide⟩
    ⟨fun _ member => (TrigTable.filtered_code (by decide) _).mulBound (by decide)
        (Replay.kept64_mem member.choose_spec).2,
      by decide, (normsFit (trace₃, norm₃) (by simp)).2⟩

theorem valid₄ : (tier₄ s read d).Valid :=
  LevelSized.traceSq ⟨index₄.injective,
    Key20.units_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
      5 rfl fun decoded => (Replay.kept64_mem decoded).1,
    ⟨2, Key20.sparse_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
      fun decoded => (Replay.kept64_mem decoded).1⟩,
    by decide, by decide, by rw [Fintype.card_fin]; decide, by rw [Fintype.card_fin]; decide⟩
    ⟨fun _ member => (TrigTable.filtered_code (by decide) _).mulBound (by decide)
        (Replay.kept64_mem member.choose_spec).2,
      by decide, (normsFit (trace₄, norm₄) (by simp)).2⟩

theorem valid₅ : (tier₅ s read d).Valid :=
  LevelSized.traceSq ⟨index₅.injective,
    Key20.units_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
      5 rfl fun decoded => (Replay.kept64_mem decoded).1,
    ⟨2, Key20.sparse_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
      fun decoded => (Replay.kept64_mem decoded).1⟩,
    by decide, by decide, by rw [Fintype.card_fin]; decide, by rw [Fintype.card_fin]; decide⟩
    ⟨fun _ member => (TrigTable.filtered_code (by decide) _).mulBound (by decide)
        (Replay.kept64_mem member.choose_spec).2,
      by decide, (normsFit (trace₅, norm₅) (by simp)).2⟩

def body :=
  FlatTower.directRoot (weight₃ := 53) (weight₄ := 53) (weight₅ := 53)
    (route₃ := Route.euclidean norm₃.operator norm₃.limit)
    (route₄ := Route.euclidean norm₄.operator norm₄.limit)
    (route₅ := Route.euclidean norm₅.operator norm₅.limit)
    accept (tier₀ s read d payload) (tier₁ s read d) (tier₂ s read d)
      (tier₃ s read d) (tier₄ s read d) (tier₅ s read d) (last s read d)
      16 16 16 16 payload value point

theorem suffix (checked : ∀ p, accept p → Checks s read d payload value point p) :
    Tier.Suffix accept 71 (OpensAt 71 payload value point (keys s) (fun _ => 51))
      (body s read d payload value point accept) (towerError E) 225 35608854528 := by
  have unitsL : UnitDifferences (last s read d).family :=
    Key20.units_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
      5 rfl fun decoded => (Replay.kept64_mem decoded).1
  have boundedL : ∀ c ∈ (last s read d).family, MulBound normTerminal.operator c := by
    intro c member
    exact (TrigTable.filtered_code (by decide) _).mulBound (by decide)
      (Replay.kept64_mem member.choose_spec).2
  have result := FlatTower.singletonTower_suffix (weight₃ := 53) (weight₄ := 53) (weight₅ := 53)
    (route₃ := Route.euclidean norm₃.operator norm₃.limit)
    (route₄ := Route.euclidean norm₄.operator norm₄.limit)
    (route₅ := Route.euclidean norm₅.operator norm₅.limit)
    (m₃ := 16) (m₄ := 16) (m₅ := 16) (m₆ := 16)
    (accept := accept) (T₀ := tier₀ s read d payload) (T₁ := tier₁ s read d) (T₂ := tier₂ s read d)
    (T₃ := tier₃ s read d) (T₄ := tier₄ s read d) (T₅ := tier₅ s read d) (L := last s read d)
    (β := fun _ => Replay.basis20 E) (β₁ := Replay.basis20 E) (β₂ := Replay.basis20 E)
    (commit := payload) (value := value) (place := point)
    root.card_block (valid₀ s read d payload) (valid₁ s read d) (valid₂ s read d)
    (valid₃ s read d) (valid₄ s read d) (valid₅ s read d)
    rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
    (by change 506 < 507; decide) rfl rfl rfl rfl
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ r2 v opened => ⟨r2, v, rfl, opened⟩)
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ r2 v opened => ⟨r2, v, rfl, opened⟩)
    (Tier.tensored_uniform fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform) (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform) (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform) (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    indexL.injective unitsL boundedL (fun w => (d w).commit₁) (fun w => (d w).commit₂)
    (fun w => (d w).commit₃) (fun w => (d w).commit₄) (fun w => (d w).commit₅)
    (fun w => (d w).state) (fun p ok => linked (checked p ok))
  have rate :
      (tier₀ s read d payload).levelError + ((tier₁ s read d).levelError +
        ((tier₂ s read d).levelError + ((tier₃ s read d).levelError +
          ((tier₄ s read d).levelError + ((tier₅ s read d).levelError +
            (last s read d).termError))))) = towerError E := by
    dsimp only [Tier.levelError, Tier.chance, tier₀, tier₁, tier₂, tier₃, tier₄, tier₅,
      last, liftBatch, Tier.tensored, liftFold, committedTraceSq, Terminal.termError,
      towerError, rootError, firstError, packingError, traceError]
    rfl
  rw [← rate]
  exact result

structure Engine where
  Cert : Type
  Cand : Type
  KeyT : Type
  body : Structure (Address Wire 507) (Path E Wire) (Option Coord) (Replay.CodeSlot E)
    (ℕ → Wire) Cert (Break s) Cand KeyT (Option root.Weak)
  suffix : Tier.Suffix accept 71 (OpensAt 71 payload value point (keys s) (fun _ => 51))
    body (towerError E) 225 35608854528
  binding : body.breaks = Held s
  localRule : Meter.Local body

def engine (checked : ∀ p, accept p → Checks s read d payload value point p) :
    Engine s payload value point accept :=
  ⟨_, _, _, body s read d payload value point accept,
    suffix s read d payload value point accept checked, rfl, by
      unfold body FlatTower.directRoot
      apply Meter.tier_local
      apply Meter.tier_local
      apply Meter.tier_local
      apply Meter.tier_local
      apply Meter.tier_local
      apply Meter.tier_local
      exact Meter.terminal_local⟩

end
end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.valid₀
#audit_axioms ProtogaLattice.Akita.W22.valid₁
#audit_axioms ProtogaLattice.Akita.W22.valid₂
#audit_axioms ProtogaLattice.Akita.W22.valid₃
#audit_axioms ProtogaLattice.Akita.W22.valid₄
#audit_axioms ProtogaLattice.Akita.W22.valid₅
#audit_axioms ProtogaLattice.Akita.W22.suffix
#audit_axioms ProtogaLattice.Akita.W22.engine
