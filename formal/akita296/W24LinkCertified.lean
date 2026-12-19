import W24Link
import W24ReportCreate
import W24Error

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

variable {Wire Inner CandT KeyT : Type} {s : Supply}
  {accept : Path E Wire → Prop} {registered : Wire → Early.ProtocolRows}
  {initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload} {error : ℝ}

private def withError
    {commit : Wire → (g : Fin 1) → (root.shape g).Payload}
    {value : Wire → Fin 1 → E} {point : Wire → Fin 1 → List E}
    (row : {r : W24.BoundCreate (Inner := Inner) (CandT := CandT) (KeyT := KeyT)
      s accept registered initialCommit error //
      Early.CarriesOpening r.row.checkpoint (OpensAt 75 commit value point (W24.rootKey s) (fun _ => 31))})
    (eq : error = towerError E Replay.CodeSlot.kept64) :
    {r : W24.BoundCreate (Inner := Inner) (CandT := CandT) (KeyT := KeyT)
      s accept registered initialCommit (towerError E Replay.CodeSlot.kept64) //
      Early.CarriesOpening r.row.checkpoint (OpensAt 75 commit value point (W24.rootKey s) (fun _ => 31))} := by
  subst error
  exact row

/-- The DR-034 W24 extractor for an application verifier that enforces the typed
opening checks, preserves the wire-zero commitment and presents its application
transcript. Its break predicate uses the same setup as the recomputed registry. -/
def certified (s : Supply) (read : Reader Wire) (d : Wire → Data E)
    (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
    (value : Wire → Fin 1 → E) (point : Wire → Fin 1 → List E)
    (accept : Path E Wire → Prop)
    (checked : ∀ p, accept p → Checks s read d payload value point p)
    (registered : Wire → Early.ProtocolRows)
    (initialCommit : Wire → (g : Fin 1) → (root.shape g).Payload)
    (bound : ∀ p, accept p → payload (p.wire 75) = initialCommit (p.wire 0))
    (prefixRun : ∀ p, accept p → Early.PublicRun read registered value point p) :=
  let c₃ := claim₃ d
  let c₄ := claim₄ d
  let c₅ := claim₅ d
  let L := last s read d
  let links := fun p (ok : accept p) => linked (checked p ok)
  withError
    (W24.boundCreate (Wire := Wire) (Coord := Coord) (total := 568) s
      (read := read) (accept := accept)
      (β := fun _ => Replay.basis20 E) (claim := claim₀ d payload) (block := index₀)
      (flat := flat s) (scan := scan s d payload)
      (β₁ := fun _ => Replay.basis20 E) (claim₁ := claim₁ s d) (block₁ := index₁)
      (registry := (reg s).1) (reference := (reg s).2)
      (β₂ := Replay.basis20 E) (claim₂ := claim₂ d) (block₂ := index₂)
      (claim₃ := c₃) (block₃ := index₃) (claim₄ := c₄) (block₄ := index₄)
      (claim₅ := c₅) (block₅ := index₅) (L := L)
      (commit := payload) (value := value) (place := point) (commits := commits s d)
      (values := values d) (places := places d) (commit₁ := fun w => (d w).commit₁)
      (commit₂ := fun w => (d w).commit₂) (commit₃ := fun w => (d w).commit₃)
      (commit₄ := fun w => (d w).commit₄) (commit₅ := fun w => (d w).commit₅)
      (stateOf := fun w => (d w).state)
      (by rw [Fintype.card_fin]; decide) index₀.injective index₁.injective index₂.injective
      index₃.injective index₄.injective index₅.injective (pinned s) rfl
      (by change 567 < 568; decide) indexL.injective rfl
      links registered initialCommit (by decide) bound prefixRun)
    (by
      dsimp only [Tier.levelError, Tier.chance, offBatch, Tier.pinned, liftBatch, Tier.tensored,
        liftFold, committedTraceSq, committedTrace, towerError, Terminal.termError]
      rfl)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.certified
end
end ProtogaLattice.Akita.Fresh24.W24Link
