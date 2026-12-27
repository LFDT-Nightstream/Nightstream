import tests.V1R.TwoSlotRRun

/-!
# Non-vacuity of deployed variant R's completeness at its sizes

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Roadmap
of variant R, unit U10. `V1RComplete` (`tests.V1R.TwoSlotRRun`) says nothing if no block meets
its fit or if no run is valid. The conventions are those of `tests.Meta.NonVacuity`.

* `exists_scheduledRun`, `exists_runOnSchedule`: an application whose every state has a valid
  witness has a run on the schedule of every length from every state, with the rest's witness at
  each refresh step.
* `baseLayout`: a layout of the two-slot scheme from a layout of variant R, for the lattice
  prover.
* `V1RCompleteNonVacuous`: **the reference block fits, and for every number of steps `n < q`
  there is a run on the schedule of `n` steps whose honest claim the deployed final verifier accepts
  on Poseidon2**, for every base list, seed, circuits and lane words, at the deployed words and tags
  (`rWords`, `rCertTags`).
* `refreshCount_r`: a run of 66 steps has one refresh fold, and one of 65 steps has none.
* `restCount_r`: the 66th step of a run is its first refresh step, which rests, and a run of
  132 steps has two.

The accepted claims are on Poseidon2 as the certificates' permutation. Poseidon2 is a function
on the sponge's states here; this file states nothing over the permutations of those states.
-/

namespace ProtogaLattice.Tests.TwoSlotRNonVacuity

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-- A step with a valid witness for each kind at every state has a run on the schedule of
every length from every state and schedule. -/
theorem exists_scheduledRun {σ ω : Type} (cap : ℕ) (valid : CircuitKind → σ → ω → Prop)
    (step : σ → ω → σ) (w : CircuitKind → σ → ω) (hw : ∀ kind z, valid kind z (w kind z))
    (n : ℕ) (s : Schedule) (z0 : σ) :
    ∃ ωs : List ω, ωs.length = n ∧ ScheduledRun cap valid step s z0 ωs := by
  induction n generalizing s z0 with
  | zero => exact ⟨[], rfl, trivial⟩
  | succ n ih =>
    obtain ⟨ωs, hlen, hrun⟩ := ih (s.advance cap) (step z0 (w s.previous z0))
    exact ⟨w s.previous z0 :: ωs, congrArg (· + 1) hlen, hw _ _, hrun⟩

/-- A scheme with a valid witness at every state has a valid run of every length from every
state. -/
theorem exists_validRun {T : Types} (S : IVC.Scheme T) (w : T.State → T.Witness)
    (hw : ∀ z, S.valid z (w z)) (n : ℕ) (z0 : T.State) :
    ∃ ωs : List T.Witness, ωs.length = n ∧ S.ValidRun z0 ωs := by
  induction n generalizing z0 with
  | zero => exact ⟨[], rfl, trivial⟩
  | succ n ih =>
    obtain ⟨ωs, hlen, hrun⟩ := ih (S.step z0 (w z0))
    exact ⟨w z0 :: ωs, congrArg (· + 1) hlen, hw _, hrun⟩

/-- At a cap of 64 a run on the schedule with 66 application steps holds a rest. -/
theorem restCount_pos_of_sixty_six {l : ℕ} (h : l - restCount 64 base l = 66) :
    0 < restCount 64 base l := by
  by_contra h0
  have hz : restCount 64 base l = 0 := by omega
  have hl : l = 66 := by omega
  have h1 : restCount 64 base 66 = 1 := by decide +kernel
  rw [hl, h1] at hz
  exact one_ne_zero hz

/-- An application whose every state has a valid witness has a run on the schedule of variant R
of every length from every state: the application's witness at a light step and the rest's at a
refresh step. -/
theorem exists_runOnSchedule {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type}
    [Field K] [Algebra (ZMod q) K] {cp ν lam l₂ sp tq ρ : ℕ}
    (R : X.VariantR K cp ν lam l₂ sp tq ρ) (w : X.shape.State → X.shape.Witness)
    (hw : ∀ z, X.app.valid z (w z)) (n : ℕ) (z0 : X.shape.State) :
    ∃ ωs : List X.shape.Witness, ωs.length = n ∧ R.ScheduledRun base z0 ωs :=
  exists_scheduledRun X.cap X.kindValid X.F
    (fun kind z => match kind with
      | .light => w z
      | .refresh => X.restWitness z)
    (fun kind z => by
      cases kind
      · exact hw z
      · rfl) n base z0

/-- A layout of the two-slot scheme from a layout of variant R: it reads the same input and
output without the side state and the exported statement. -/
def baseLayout {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type}
    [Field K] [Algebra (ZMod q) K] {cp ν lam l₂ sp tq ρ : ℕ}
    (R : X.VariantR K cp ν lam l₂ sp tq ρ) {kind : CircuitKind} (lay : R.Layout kind) :
    X.Layout kind where
  read z :=
    (⟨(lay.read z).1.key, (lay.read z).1.iteration, (lay.read z).1.z0, (lay.read z).1.zi,
        (lay.read z).1.running.1, (lay.read z).1.fresh, (lay.read z).1.witness,
        (lay.read z).1.proof.1⟩,
      ⟨(lay.read z).2.zNext, (lay.read z).2.runningNext.1, (lay.read z).2.x⟩)
  write _ _ _ := 0
  read_priv z z' h := by rw [lay.read_priv z z' h]

/-- The statement of `V1RCompleteNonVacuous` at a parameter list, a seed and any five tags. -/
def V1RCompleteNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (n : ℕ), n < Q →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
        words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
        words
      let lay := rDeployedLayout 9 nine_children params seed circuits chainApp.block T
        (rLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
              (Duplex.poseidonZ Q) z0 ωs⟩

theorem v1RCompleteNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteNonVacuousAt params seed T := by
  refine ⟨rStepFits_chain.1, fun circuits words n hn => ?_⟩
  obtain ⟨ωs, hlen, hrun⟩ := exists_runOnSchedule
    (rScheme 9 nine_children params seed circuits chainApp.block T
      (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
      words) chainApp.witness (fun z => (chainApp.block_complete z).1) n fun _ => 0
  have h := fun lat => (v1RCompleteAt params seed T circuits chainApp.block chainApp.block.fields words
    rStepFits_chain.1).1
    lat (fun _ => 0) ωs hrun
    (hlen ▸ hn)
  exact ⟨_, ωs, hlen, hrun, h⟩

/-- **The hypotheses of `V1RComplete` hold together and its conclusion is not empty.** The reference
block fits on its `field` spans from row 1,374,051 and column 1,445,848, and for every base list,
seed, circuits and lane words, at the deployed words and tags (`rWords`, `rCertTags`), and every `n
< q`, the deployed final verifier of variant R with 9 children accepts on Poseidon2 the claim of the
honest prover of `V1RComplete` for a run on the schedule of `n` steps, which the statement names
with its initial state and witnesses, on every choice of lattice layouts. The prover's certificates
are chosen among those that exist; `tests.V1R.TwoSlotRHonest` states the same for the prover as a
function.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RCompleteNonVacuous : Prop :=
  AtDeployed V1RCompleteNonVacuousAt

theorem v1RCompleteNonVacuous : V1RCompleteNonVacuous := fun _ _ =>
  v1RCompleteNonVacuousAt _ _ _

/-- At a cap of 64 the 65 folds of a run of 66 steps hold one refresh fold, after a light step,
and the 64 folds of a run of 65 steps hold none. -/
theorem refreshCount_r :
    refreshCount 64 .light 65 = 1 ∧ refreshCount 64 .refresh 65 = 0 ∧
      refreshCount 64 .light 64 = 0 := by
  decide

/-- At a cap of 64 a run of 65 steps has no refresh step, one of 66 steps has one, its last,
and one of 132 steps has two. A run on the schedule of at least 66 steps holds a rest. -/
theorem restCount_r :
    restCount 64 base 65 = 0 ∧ restCount 64 base 66 = 1 ∧ restCount 64 base 132 = 2 ∧
      (afterFolds 64 65).previous = .refresh := by
  decide +kernel

end ProtogaLattice.Tests.TwoSlotRNonVacuity

#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.exists_scheduledRun
#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.exists_validRun
#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.restCount_pos_of_sixty_six
#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.exists_runOnSchedule
#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.v1RCompleteNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.v1RCompleteNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.refreshCount_r
#audit_axioms ProtogaLattice.Tests.TwoSlotRNonVacuity.restCount_r
