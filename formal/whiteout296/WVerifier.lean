import WChain
import WLevels
import WRows

/-! Adapted from SuperNeo #296 at 68b0b0d, Akita/Key20Tower.lean and
Akita/Extract/Tower.lean. The public root claim is fixed before the first fold. -/

namespace Whiteout.WVerifier
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument (E)
attribute [local instance low] Classical.propDecidable

run_cmd do
  for m in [`WRoot, `WLevels, `WChain, `WRows] do
    let ns := Lean.mkPrivateNameCore m (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] Circuit.fact_nonSquare_v1 v1Algebra

-- formal/akita296/PglEvaluation.lean, challengeDegreeTwo.
private abbrev degree : Degree2 E :=
  ⟨AlgEquiv.ofRingEquiv (f := Fq2.equivQA) (fun c => by
    change ZMod Memory.fieldModulus at c
    change Fq2.toQA (algebraMap (ZMod Memory.fieldModulus) E c) = ⟨c, 0⟩
    rw [Fq2.algebraMap_eq, Fq2.toQA_ofBase, toZ_ofZ])⟩

attribute [local instance] degree

variable {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {total : ℕ}

private structure VerifierInputs (Wire Coord Slot : Type) [Fintype Coord] [DecidableEq Coord]
    [Fintype Slot] [Nonempty Slot] (total : ℕ) where
  read : Reader Wire
  β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E
  key : (g : Fin 2) → Key (root.shape g)
  openKey : root.OpenKey
  claim : root.Claim E
  block : root.Block → Coord
  decode : (g : Fin 2) → Slot → Option (Rq (root.carrierDegree g))
  β₁ : Module.Basis (Fin level₁.opening.planes) Zq E
  key₁ : Key level₁.shape
  openKey₁ : OpeningKey level₁.opening
  claim₁ : Wire → Claim level₁.opening E
  block₁ : Fin level₁.shape.blocks → Coord
  decode₁ : Slot → Option (Rq level₁.opening.carrierDegree)
  key₂ : Key level₂.shape
  openKey₂ : OpeningKey level₂.opening
  claim₂ : Wire → TraceClaim level₂.opening E
  block₂ : Fin level₂.shape.blocks → Coord
  decode₂ : Slot → Option (Rq level₂.shape.innerDegree)
  key₃ : Key level₃.shape
  openKey₃ : OpeningKey level₃.opening
  claim₃ : Wire → TraceClaim level₃.opening E
  block₃ : Fin level₃.shape.blocks → Coord
  decode₃ : Slot → Option (Rq level₃.shape.innerDegree)
  key₄ : Key level₄.shape
  openKey₄ : OpeningKey level₄.opening
  claim₄ : Wire → TraceClaim level₄.opening E
  block₄ : Fin level₄.shape.blocks → Coord
  decode₄ : Slot → Option (Rq level₄.shape.innerDegree)
  L : Terminal terminal E Wire Coord Slot total (.euclidean normTerminal.operator normTerminal.limit)
  commit₁ : Wire → level₁.shape.Payload
  commit₂ : Wire → level₂.shape.Payload
  commit₃ : Wire → level₃.shape.Payload
  commit₄ : Wire → level₄.shape.Payload
  stateOf : Wire → Fin terminal.blocks → Fin terminal.innerRank → Rq terminal.innerDegree

variable (s : VerifierInputs Wire Coord Slot total)

private def withClaim (claim : root.Claim E) := { s with claim }

private abbrev mass (g : Fin 2) := (root.fold g).challengeMass

local notation "zeroth" =>
  liftBatch s.β s.key s.openKey (fun _ => s.claim) 22 (And.left root_sized) 8 22 root_room
    5 (And.left (And.right root_sized)) s.block s.decode s.read mass 0

local notation "first" =>
  Tier.tensored (liftFold s.β₁ s.key₁ s.openKey₁ s.claim₁ level₁.vars (And.left level₁_sized)
    16 (And.left (And.right level₁_sized)) level₁.batch
    (And.left (And.right (And.right level₁_sized))) s.block₁ s.decode₁ s.read level₁.fold.challengeMass
    (Tier.finish zeroth)) level₁.tail

local notation "second" =>
  Tier.tensored (committedTrace (fold := level₂.fold) s.key₂ s.openKey₂ s.claim₂ level₂.vars
    (And.left sized₂) level₂.batch (And.left (And.right sized₂)) s.block₂ s.decode₂ s.read
    level₂.fold.challengeMass
    (Tier.finish first)) level₂.tail

local notation "third" =>
  Tier.tensored (committedTraceSq (fold := level₃.fold) s.key₃ s.openKey₃ s.claim₃ level₃.vars
    (And.left sized₃) level₃.batch (And.left (And.right sized₃)) s.block₃ s.decode₃ s.read
    level₃.fold.challengeMass norm₃.operator norm₃.limit (Tier.finish second)) level₃.tail

local notation "fourth" =>
  Tier.tensored (committedTraceSq (fold := level₄.fold) s.key₄ s.openKey₄ s.claim₄ level₄.vars
    (And.left sized₄) level₄.batch (And.left (And.right sized₄)) s.block₄ s.decode₄ s.read
    level₄.fold.challengeMass norm₄.operator norm₄.limit (Tier.finish third)) level₄.tail


private def accepts (p : Prefix Wire (Option Coord → Slot) total) : Prop :=
  Tier.Linked zeroth first s.commit₁ p ∧
  Tier.TraceLinked first second (m := 32) rfl s.commit₂ p ∧
  Tier.TraceLinked second third (m := 16) rfl s.commit₃ p ∧
  Tier.TraceLinked third fourth (m := 16) rfl s.commit₄ p ∧
  Terminal.Linked fourth s.L (m := 16) rfl s.stateOf p ∧ s.L.Passed p

private noncomputable def body :=
  chain₀ (weight₂ := level₂.fold.challengeMass) (weight₃ := level₃.fold.challengeMass)
    (weight₄ := level₄.fold.challengeMass) (route₂ := .coefficient)
    (route₃ := .euclidean norm₃.operator norm₃.limit)
    (route₄ := .euclidean norm₄.operator norm₄.limit)
    (accepts s) zeroth first second third fourth s.L 32 16 16 16

private noncomputable def stageError : ℝ :=
  Tier.levelError zeroth + (Tier.levelError first + (Tier.levelError second +
    (Tier.levelError third + (Tier.levelError fourth + s.L.termError))))

private def opened (_ : Prefix Wire (Option Coord → Slot) total) (cert : Option root.Weak) : Prop :=
  ∃ ω, cert = some ω ∧ ω.Opens s.β (fun g => (root.fold g).factorBound)
    (fun g => (root.fold g).sourceBound (root.shape g)) (s.claim.statement s.key s.openKey)
    (fun g => (root.shape g).decode (ω.certified g).source)

private structure Checks : Prop where
  slots : 22 ≤ Fintype.card Coord
  injective : Function.Injective s.block
  units : ∀ g, UnitDifferences {challenge | ∃ slot, s.decode g slot = some challenge}
  sparse : ∃ peak : Fin 2 → ℕ, ∀ g challenge, (∃ slot, s.decode g slot = some challenge) →
      Sparse (mass g) (peak g) challenge
  injective₁ : Function.Injective s.block₁
  units₁ : UnitDifferences {challenge | ∃ slot, s.decode₁ slot = some challenge}
  sparse₁ : ∃ peak, ∀ challenge, (∃ slot, s.decode₁ slot = some challenge) →
      Sparse level₁.fold.challengeMass peak challenge
  injective₂ : Function.Injective s.block₂
  units₂ : UnitDifferences {challenge | ∃ slot, s.decode₂ slot = some challenge}
  sparse₂ : ∃ peak, ∀ challenge, (∃ slot, s.decode₂ slot = some challenge) →
      Sparse level₂.fold.challengeMass peak challenge
  injective₃ : Function.Injective s.block₃
  units₃ : UnitDifferences {challenge | ∃ slot, s.decode₃ slot = some challenge}
  sparse₃ : ∃ peak, ∀ challenge, (∃ slot, s.decode₃ slot = some challenge) →
      Sparse level₃.fold.challengeMass peak challenge
  bounded₃ : ∀ challenge, (∃ slot, s.decode₃ slot = some challenge) →
      MulBound norm₃.operator challenge
  injective₄ : Function.Injective s.block₄
  units₄ : UnitDifferences {challenge | ∃ slot, s.decode₄ slot = some challenge}
  sparse₄ : ∃ peak, ∀ challenge, (∃ slot, s.decode₄ slot = some challenge) →
      Sparse level₄.fold.challengeMass peak challenge
  bounded₄ : ∀ challenge, (∃ slot, s.decode₄ slot = some challenge) →
      MulBound norm₄.operator challenge
  next : s.L.start = Tier.finish fourth
  inside : s.L.start < total
  injectiveL : Function.Injective s.L.block
  unitsL : UnitDifferences s.L.family
  boundedL : ∀ challenge ∈ s.L.family, MulBound normTerminal.operator challenge

set_option maxHeartbeats 4000000 in
private theorem suffix (ok : Checks s) :
    Tier.Suffix (accepts s) 0 (opened s) (body s) (stageError s) 118 277228224 := by
  obtain ⟨peak, sparse⟩ := ok.sparse
  have ready₁ := Key20.levelSized (μ := level₁.vars) (batch := level₁.batch)
    ok.slots (by decide) (by decide) level₁_sized.2.2.2.1 level₁_sized.2.2.2.2
    ok.injective₁ ok.units₁ ok.sparse₁
  have ready₂ := Key20.levelSized (μ := level₂.vars) (batch := level₂.batch)
    ok.slots (by decide) (by decide) sized₂.2.2.1 sized₂.2.2.2 ok.injective₂ ok.units₂ ok.sparse₂
  have ready₃ := Key20.levelSized (μ := level₃.vars) (batch := level₃.batch)
    ok.slots (by decide) (by decide) sized₃.2.2.1 sized₃.2.2.2 ok.injective₃ ok.units₃ ok.sparse₃
  have ready₄ := Key20.levelSized (μ := level₄.vars) (batch := level₄.batch)
    ok.slots (by decide) (by decide) sized₄.2.2.1 sized₄.2.2.2 ok.injective₄ ok.units₄ ok.sparse₄
  have width : Fintype.card root.Block = 40 :=
    root.card_block.trans (by decide)
  exact chain_suffix (weight₂ := level₂.fold.challengeMass) (weight₃ := level₃.fold.challengeMass)
    (weight₄ := level₄.fold.challengeMass) (route₂ := .coefficient)
    (route₃ := .euclidean norm₃.operator norm₃.limit)
    (route₄ := .euclidean norm₄.operator norm₄.limit)
    (accepts s) zeroth first second third fourth s.L 32 16 16 16 width
    (liftBatch_valid ok.injective ok.units sparse root_sized.2.2.1 root_sized.2.2.2.1
      root_sized.2.2.2.2 ok.slots ((by decide : 5 ≤ 22).trans ok.slots))
    ready₁.lift ready₂.trace
    (ready₃.traceSq ⟨ok.bounded₃, (norms_sized (level₃, norm₃) (by simp)).1,
      (norms_sized (level₃, norm₃) (by simp)).2⟩)
    (ready₄.traceSq ⟨ok.bounded₄, (norms_sized (level₄, norm₄) (by simp)).1,
      (norms_sized (level₄, norm₄) (by simp)).2⟩)
    rfl rfl rfl rfl rfl rfl rfl rfl ok.next ok.inside rfl rfl rfl rfl
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ r2 v opened => ⟨r2, v, rfl, opened⟩)
    (Tier.tensored_uniform fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTrace_uniform) (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    ok.injectiveL ok.unitsL ok.boundedL s.commit₁ s.commit₂ s.commit₃ s.commit₄ s.stateOf
    (fun _ h => h.1) (fun _ h => h.2.1) (fun _ h => h.2.2.1)
    (fun _ h => h.2.2.2.1) (fun _ h => h.2.2.2.2.1) (fun _ h => h.2.2.2.2.2)

end Whiteout.WVerifier
