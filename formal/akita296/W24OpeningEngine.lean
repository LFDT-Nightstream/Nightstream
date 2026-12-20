import W24LinkCertified
import W24OpeningSuffixCost
import W24ReportExperiment

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open W24Link

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

structure Format (Wire : Type) where
  reader : Reader Wire
  message : Wire → Data E
  commitment : Wire → (g : Fin 1) → (root.shape g).Payload
  value : Wire → Fin 1 → E
  point : Wire → Fin 1 → List E

variable {Wire : Type} (f : Format Wire) (s : SetupVector)

def Format.accepts : Path E Wire → Prop :=
  Checks s f.reader f.message f.commitment f.value f.point

theorem Format.point_length {p : Path E Wire} (h : f.accepts s p) :
    (f.point (p.wire 75) 0).length = 24 := by
  rw [h.rootPoint]
  simp [Row.coords]

def Format.opens : Path E Wire → Option root.Weak → Prop :=
  OpensAt (B := root) 75 f.commitment f.value f.point (rootKey s) (fun _ => 31)

structure Engine (accept : Path E Wire → Prop) where
  Cert : Type
  Cand : Type
  KeyT : Type
  body : Structure (Address Wire 568) (Path E Wire) (Option Coord) Slot (ℕ → Wire)
    Cert (Break s) Cand KeyT (Option root.Weak)
  suffix : Tier.Suffix accept 75 (f.opens s) body
    (towerError E Replay.CodeSlot.kept64) 267 226492858368
  binding : body.breaks = Held s
  localRule : Meter.Local body

variable {accept : Path E Wire → Prop}

private def fromTower {Inner CandT KeyT : Type}
    {c : Structure (Address Wire 568) (Path E Wire) (Option Coord) Slot (ℕ → Wire)
      Inner (Break s) CandT KeyT (Option root.Weak)} {loss : ℝ}
    (h : Tier.Suffix accept 75 (f.opens s) c loss 267 226492858368)
    (rate : loss = towerError E Replay.CodeSlot.kept64)
    (held : c.breaks = Held s) (rule : Meter.Local c) : Engine f s accept := by
  subst loss
  exact ⟨_, _, _, c, h, held, rule⟩

def forVerifier (checked : ∀ p, accept p → f.accepts s p) : Engine f s accept :=
  let d := f.message
  let c₃ := claim₃ d
  let c₄ := claim₄ d
  let c₅ := claim₅ d
  let L := last s f.reader d
  let links := fun p (ok : accept p) => linked (checked p ok)
  fromTower f s
    (tower_suffix («E» := E) (Wire := Wire) (start := 75) (Coord := Coord) (total := 568)
      (read := f.reader) (accept := accept)
      (key := rootKey s) (openKey := Batch.OpenKey.ofSetup s root)
      (key₁ := fun g => Key.ofSetup s (offload.shape g)) (openKey₁ := Batch.OpenKey.ofSetup s offload)
      (key₂ := Key.ofSetup s packing.shape) (openKey₂ := OpeningKey.ofSetup s packing.opening)
      (key₃ := Key.ofSetup s trace₃.shape) (openKey₃ := OpeningKey.ofSetup s trace₃.opening)
      (key₄ := Key.ofSetup s trace₄.shape) (openKey₄ := OpeningKey.ofSetup s trace₄.opening)
      (key₅ := Key.ofSetup s trace₅.shape) (openKey₅ := OpeningKey.ofSetup s trace₅.opening)
      (β := fun _ => Replay.basis20 E) (claim := claim₀ d f.commitment) (block := index₀)
      (flat := flat s) (scan := scan s d f.commitment)
      (β₁ := fun _ => Replay.basis20 E) (claim₁ := claim₁ s d) (block₁ := index₁)
      (registry := (reg s).1) (reference := (reg s).2)
      (β₂ := Replay.basis20 E) (claim₂ := claim₂ d) (block₂ := index₂)
      (claim₃ := c₃) (block₃ := index₃) (claim₄ := c₄) (block₄ := index₄)
      (claim₅ := c₅) (block₅ := index₅) (L := L)
      (commit := f.commitment) (value := f.value) (place := f.point) (commits := commits s d)
      (values := values d) (places := places d) (commit₁ := fun w => (d w).commit₁)
      (commit₂ := fun w => (d w).commit₂) (commit₃ := fun w => (d w).commit₃)
      (commit₄ := fun w => (d w).commit₄) (commit₅ := fun w => (d w).commit₅)
      (stateOf := fun w => (d w).state)
      (by rw [Fintype.card_fin]; decide) index₀.injective index₁.injective index₂.injective
      index₃.injective index₄.injective index₅.injective (pinned s) rfl
      (by change 567 < 568; decide) indexL.injective rfl
      links)
    (by
      dsimp only [Tier.levelError, Tier.chance, offBatch, Tier.pinned, liftBatch, Tier.tensored,
        liftFold, committedTraceSq, committedTrace, towerError, Terminal.termError]
      rfl)
    rfl (by
      unfold FreshTower.directRoot
      apply Meter.tier_local
      apply Meter.segment_local
      apply Meter.tier_local
      apply Meter.tier_local
      apply Meter.tier_local
      apply Meter.tier_local
      apply Meter.tier_local
      exact Meter.terminal_local)

/-- Akita Theorem 10.46, one root group, with the W24 statement selected at stage 75. -/
def standalone : Engine f s (f.accepts s) := forVerifier f s (fun _ h => h)

end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Format.point_length
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.forVerifier
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.standalone
