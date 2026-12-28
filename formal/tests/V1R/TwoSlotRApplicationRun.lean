import tests.V1R.TwoSlotRDirectCloseTen
import tests.V1R.TwoSlotRNonVacuity
import tests.Meta.AxiomAudit

/-!
# The application's run of variant R at its sizes, at each scheme and number of children

Decision record: `paper/decisions/DR-046-application-free-refresh.md`.
`tests.V1R.TwoSlotRIdealRun` states the application's run for the ideal scheme with 9 children
(`V1RIdealApplicationSound`, `V1RIdealApplicationNonVacuous`). Here are the same two claims
for the ideal scheme with 10 children and for the ideal direct close with 9 and 10, and the
acceptance of a run that holds a rest by the deployed final verifiers on Poseidon2. Each
`def … : Prop` states one claim, and the `theorem` after it proves it from the targets of the
scheme it names.

* `exists_restedRun`: at a cap of 64, an application with a valid witness at every state has a
  valid run of 66 steps from every state whose run on the schedule holds a rest.
* `V1RIdealApplicationSoundTen`, `V1RDirectCloseApplicationSound`,
  `V1RDirectCloseApplicationSoundTen`: **the extraction is a valid run of the application of
  the claim's steps less the schedule's refresh steps or a collision of a fixed sponge**, on
  all but the bound's share, which is below `2^-54`.
* `V1RIdealApplicationNonVacuousTen`, `V1RDirectCloseApplicationNonVacuous`,
  `V1RDirectCloseApplicationNonVacuousTen`: the verifier of each of those claims accepts the
  honest claim of a run of 66 application steps with its rest.
* `V1RApplicationNonVacuous`, `V1RApplicationNonVacuousTen`,
  `V1RDirectCloseDeployedApplicationNonVacuous`,
  `V1RDirectCloseDeployedApplicationNonVacuousTen`: **the deployed final verifiers accept on
  Poseidon2 the honest claim of that run.**
-/

namespace ProtogaLattice.Tests.TwoSlotRApplicationRun

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRProverExplicit ProtogaLattice.Tests.DirectCloseNumbers
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseTen
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-- **A valid run of 66 steps of the application whose run on the schedule holds a rest**, at
a cap of 64: for an application with a valid witness at every state and every first state,
the run with its rests (`withRests`) is a run on the schedule to the application's last state,
of at most 198 steps, with at least one refresh step and exactly 66 steps that are not. -/
theorem exists_restedRun {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hcap : X.cap = 64) (w : X.shape.State → X.shape.Witness)
    (hw : ∀ z, X.scheme.valid z (w z)) (z0 : X.shape.State) :
    ∃ ωs : List X.shape.Witness, ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
      X.ScheduledRun base z0 (X.withRests z0 ωs) ∧
      (X.withRests z0 ωs).foldl X.F z0 = ωs.foldl X.F z0 ∧
      (X.withRests z0 ωs).length ≤ 198 ∧
      0 < restCount 64 base (X.withRests z0 ωs).length ∧
      (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 := by
  obtain ⟨ωs, hlen, hvalid⟩ := exists_validRun X.scheme w hw 66 z0
  have hpos : 0 < X.cap := hcap ▸ (by norm_num : (0 : ℕ) < 64)
  obtain ⟨hrun, -, hend⟩ := X.scheduledRun_withRests hpos hvalid
  have hcount : (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
      66 := by
    have h := X.withRests_length hpos z0 ωs
    rw [hcap] at h
    exact h.trans hlen
  exact ⟨ωs, hlen, hvalid, hrun, hend, (X.withRests_length_le z0 ωs).trans (by omega),
    restCount_pos_of_sixty_six hcount, hcount⟩

/-! ## The ideal scheme with 10 children -/

open Classical in
/-- The statement of `V1RIdealApplicationSoundTen` at a parameter list, a seed and any five
tags. -/
def V1RIdealApplicationSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) lays words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) lays words
    let L := rIdealLayout 10 ten_children params seed circuits B T lays words
    ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal))) (n : ℕ),
      A.QueryBound n → n ≤ 2 ^ 64 →
      ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
        ∀ ε : ℝ,
          (#{σ : Perm (Block (ZMod Q) 12 4) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
            R.IsCollision (R.idealExtractionOf L rStepCode (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
            ε * (Fintype.card (Block (ZMod Q) 12 4)).factorial →
          (#{σ : Perm (Block (ZMod Q) 12 4) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
            ¬ R.IsApplicationRun (A.run (answer σ)) (R.idealExtractionOf L rStepCode
              (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
            (((rIdealError (bound .light) (bound .refresh)
              (n + rIdealCalls (bound .light) (bound .refresh)) : ℚ) : ℝ) + ε) *
              (Fintype.card (Block (ZMod Q) 12 4)).factorial

theorem v1RIdealApplicationSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealApplicationSoundTenAt params seed T := by
  intro circuits B lays words hR X R L A n hA hn bound hb ε hcol
  exact (R.card_not_application_le _ _ _).trans
    ((v1RIdealSoundTenAt params seed T circuits B lays words hR A n hA hn bound hb).2.2 ε
      hcol)

/-- **The ideal scheme of variant R with 10 children extracts the application's own run or a
collision of a fixed sponge, except on a share below `2^-54`.**
Under the hypotheses of `V1RIdealSoundTen`, with a block whose rows from row 120,278 end
within `2^26`, for every `ε` that bounds the share of the permutations on which the verifier
accepts and the extractor returns a collision of a fixed sponge: the share on which the
verifier accepts a claim of `n` steps and the extraction is not `IsApplicationRun` is at most
`rIdealError + ε`, and `rIdealError` is below `2^-54` (`V1RIdealSoundTen`).

`IsApplicationRun` says that the extraction is the witnesses of the claim's `n` steps and that
its light steps are a valid run of the application from the claim's first state to its last,
of exactly `n − restCount 64 base n` steps (`restCount_r`). `ε` is a hypothesis: no theorem
bounds it. The scope is that of `V1RIdealSoundTen`. -/
def V1RIdealApplicationSoundTen : Prop :=
  AtDeployed V1RIdealApplicationSoundTenAt

theorem v1RIdealApplicationSoundTen : V1RIdealApplicationSoundTen := fun _ _ =>
  v1RIdealApplicationSoundTenAt _ _ _

/-- The statement of `V1RIdealApplicationNonVacuousTen` at a parameter list, a seed and any
five tags. -/
def V1RIdealApplicationNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (σ : Perm (Block (ZMod Q) 12 4)),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let L := rIdealLayout 10 ten_children params seed circuits chainApp.block T
      (rIdealLaysTen chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.IdealAccepts σ (fun _ => 2 ^ 49) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            R.proveIdeal (X.prover lat) (R.certifier σ rStepCode) L σ z0 (X.withRests z0 ωs)⟩

theorem v1RIdealApplicationNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RIdealApplicationNonVacuousTenAt params seed T := by
  intro circuits words σ X R L
  obtain ⟨ωs, hlen, hvalid, hrun, hend, hle, hrest, hcount⟩ := exists_restedRun X rfl
    chainApp.witness (fun z => (chainApp.block_complete z).1) fun _ => 0
  refine ⟨_, ωs, hlen, hvalid, hrest, hcount, fun lat => ?_⟩
  have h := v1RIdealCompleteTenAt params seed T circuits chainApp.block
    chainApp.block.fields words rStepFits_chain.1 σ lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num)) (fun _ => 2 ^ 49)
    fun kind => refreshCount_run kind (hle.trans (by norm_num))
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **`V1RIdealApplicationSoundTen` is not empty on a run with a rest.** For every base
list, seed, circuits and lane words, at the deployed words and tags, and every permutation
`σ`, there is a valid run of 66 steps of the reference application whose run on the schedule
holds a rest: its length less its refresh steps is 66 and it has at least one refresh step.
The ideal final verifier of variant R with 10 children accepts on `σ`, at the bound of
`2^49` exported certificates a kind, the honest prover's claim of that many steps from the
first state to the application's last state, on every choice of lattice layouts. -/
def V1RIdealApplicationNonVacuousTen : Prop :=
  AtDeployed V1RIdealApplicationNonVacuousTenAt

theorem v1RIdealApplicationNonVacuousTen : V1RIdealApplicationNonVacuousTen :=
  fun _ _ => v1RIdealApplicationNonVacuousTenAt _ _ _

/-! ## The ideal direct close -/

open Classical in
/-- The statement of `V1RDirectCloseApplicationSound` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseApplicationSoundAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) lays words
    let L := rIdealLayout 9 nine_children params seed circuits B T lays words
    ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (R.DirectCloseIdealClaim (rSpot params))) (n : ℕ),
      A.QueryBound n → n ≤ 2 ^ 64 →
      ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
        ∀ ε : ℝ,
          (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.DirectCloseIdealAccepts (rSpot params) σ bound (A.run (answer σ)) ∧
            R.IsCollision (R.directExtractionOf (rSpot params) L rStepCode
              (rStepCorrector RField)
              ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
            ε * (Fintype.card (Block (ZMod Q) 12 4)).factorial →
          (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.DirectCloseIdealAccepts (rSpot params) σ bound (A.run (answer σ)) ∧
            ¬ R.IsApplicationRun (A.run (answer σ)).1.statement
              (R.directExtractionOf (rSpot params) L rStepCode (rStepCorrector RField)
                ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
                (A.run (answer σ)))} : ℝ) ≤
            (((rDirectError 134 (bound .light) (bound .refresh)
              (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) + ε) *
              (Fintype.card (Block (ZMod Q) 12 4)).factorial

theorem v1RDirectCloseApplicationSoundAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseApplicationSoundAt params seed T := by
  intro circuits B lays words hR R L A n hA hn bound hb ε hcol
  exact (R.card_not_application_le _ _ _).trans
    ((v1RDirectCloseSoundAt params seed T circuits B lays words hR A n hA hn bound
      hb).2.2.2 ε hcol)

/-- **The ideal direct close of variant R with 9 children extracts the application's own
run or a collision of a fixed sponge, except on a share below `2^-54`.** Under the hypotheses of `V1RDirectCloseSound`, with a block whose rows from row
120,278 end within `2^26`, for every `ε` that bounds the share of the permutations on which
the direct close accepts and the extractor returns a collision of a fixed sponge: the share
on which it accepts a claim of `n` steps and the extraction is not `IsApplicationRun` is at
most `rDirectError + ε`, and `rDirectError` is below `2^-54` (`V1RDirectCloseSound`).

`IsApplicationRun` says that the extraction is the witnesses of the claim's `n` steps and that
its light steps are a valid run of the application from the claim's first state to its last,
of exactly `n − restCount 64 base n` steps (`restCount_r`). `ε` is a hypothesis: no theorem
bounds it. The scope is that of `V1RDirectCloseSound`. -/
def V1RDirectCloseApplicationSound : Prop :=
  AtDeployed V1RDirectCloseApplicationSoundAt

theorem v1RDirectCloseApplicationSound : V1RDirectCloseApplicationSound :=
  fun _ _ => v1RDirectCloseApplicationSoundAt _ _ _

/-- The statement of `V1RDirectCloseApplicationNonVacuous` at a parameter list, a seed
and any five tags. -/
def V1RDirectCloseApplicationNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.DirectCloseIdealAccepts (rSpot params) O (fun _ => 2 ^ 49)
            (⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
                rProveDirectIdealAt 9 nine_children params seed circuits chainApp.block T
                  (rIdealLays chainApp.block.fields) words params O lat z0
                  (X.withRests z0 ωs)⟩,
              rDirectExportsAt 9 nine_children params seed circuits chainApp.block T
                (rIdealLays chainApp.block.fields) words O lat z0 (X.withRests z0 ωs))

theorem v1RDirectCloseApplicationNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseApplicationNonVacuousAt params seed T := by
  intro circuits words O X R
  obtain ⟨ωs, hlen, hvalid, hrun, hend, hle, hrest, hcount⟩ := exists_restedRun X rfl
    chainApp.witness (fun z => (chainApp.block_complete z).1) fun _ => 0
  refine ⟨_, ωs, hlen, hvalid, hrest, hcount, fun lat => ?_⟩
  have h := (v1RDirectCloseIdealCompleteAt params seed T circuits chainApp.block
    chainApp.block.fields words rStepFits_chain.1 O lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num)) (fun _ => 2 ^ 49)
    fun kind => refreshCount_run kind (hle.trans (by norm_num))).1
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **`V1RDirectCloseApplicationSound` is not empty on a run with a rest.** For every
base list, seed, circuits and lane words, at the deployed words and tags, and every function
`O` on the sponge's states, so every permutation, there is a valid run of 66 steps of the
reference application whose run on the schedule holds a rest: its length less its refresh
steps is 66 and it has at least one refresh step. The ideal direct close of variant R with
9 children accepts on `O`, at the bound of `2^49` exported certificates a kind, the claim of
that many steps from the first state to the application's last state with the final proof
`rProveDirectIdealAt` and the certificates `rDirectExportsAt`, on every choice of lattice
layouts. -/
def V1RDirectCloseApplicationNonVacuous : Prop :=
  AtDeployed V1RDirectCloseApplicationNonVacuousAt

theorem v1RDirectCloseApplicationNonVacuous :
    V1RDirectCloseApplicationNonVacuous :=
  fun _ _ => v1RDirectCloseApplicationNonVacuousAt _ _ _

open Classical in
/-- The statement of `V1RDirectCloseApplicationSoundTen` at a parameter list, a seed and any
five tags. -/
def V1RDirectCloseApplicationSoundTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) lays words
    let L := rIdealLayout 10 ten_children params seed circuits B T lays words
    ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (R.DirectCloseIdealClaim (rSpot params))) (n : ℕ),
      A.QueryBound n → n ≤ 2 ^ 64 →
      ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
        ∀ ε : ℝ,
          (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.DirectCloseIdealAccepts (rSpot params) σ bound (A.run (answer σ)) ∧
            R.IsCollision (R.directExtractionOf (rSpot params) L rStepCode
              (rStepCorrector RField)
              ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
            ε * (Fintype.card (Block (ZMod Q) 12 4)).factorial →
          (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.DirectCloseIdealAccepts (rSpot params) σ bound (A.run (answer σ)) ∧
            ¬ R.IsApplicationRun (A.run (answer σ)).1.statement
              (R.directExtractionOf (rSpot params) L rStepCode (rStepCorrector RField)
                ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
                (A.run (answer σ)))} : ℝ) ≤
            (((rDirectError 134 (bound .light) (bound .refresh)
              (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) + ε) *
              (Fintype.card (Block (ZMod Q) 12 4)).factorial

theorem v1RDirectCloseApplicationSoundTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseApplicationSoundTenAt params seed T := by
  intro circuits B lays words hR R L A n hA hn bound hb ε hcol
  exact (R.card_not_application_le _ _ _).trans
    ((v1RDirectCloseSoundTenAt params seed T circuits B lays words hR A n hA hn bound
      hb).2.2.2 ε hcol)

/-- **The ideal direct close of variant R with 10 children extracts the application's own
run or a collision of a fixed sponge, except on a share below `2^-54`.** Under the hypotheses of `V1RDirectCloseSoundTen`, with a block whose rows from row
120,278 end within `2^26`, for every `ε` that bounds the share of the permutations on which
the direct close accepts and the extractor returns a collision of a fixed sponge: the share
on which it accepts a claim of `n` steps and the extraction is not `IsApplicationRun` is at
most `rDirectError + ε`, and `rDirectError` is below `2^-54` (`V1RDirectCloseSoundTen`).

`IsApplicationRun` says that the extraction is the witnesses of the claim's `n` steps and that
its light steps are a valid run of the application from the claim's first state to its last,
of exactly `n − restCount 64 base n` steps (`restCount_r`). `ε` is a hypothesis: no theorem
bounds it. The scope is that of `V1RDirectCloseSoundTen`. -/
def V1RDirectCloseApplicationSoundTen : Prop :=
  AtDeployed V1RDirectCloseApplicationSoundTenAt

theorem v1RDirectCloseApplicationSoundTen : V1RDirectCloseApplicationSoundTen :=
  fun _ _ => v1RDirectCloseApplicationSoundTenAt _ _ _

/-- The statement of `V1RDirectCloseApplicationNonVacuousTen` at a parameter list, a seed
and any five tags. -/
def V1RDirectCloseApplicationNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.DirectCloseIdealAccepts (rSpot params) O (fun _ => 2 ^ 49)
            (⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
                rProveDirectIdealAt 10 ten_children params seed circuits chainApp.block T
                  (rIdealLaysTen chainApp.block.fields) words params O lat z0
                  (X.withRests z0 ωs)⟩,
              rDirectExportsAt 10 ten_children params seed circuits chainApp.block T
                (rIdealLaysTen chainApp.block.fields) words O lat z0 (X.withRests z0 ωs))

theorem v1RDirectCloseApplicationNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseApplicationNonVacuousTenAt params seed T := by
  intro circuits words O X R
  obtain ⟨ωs, hlen, hvalid, hrun, hend, hle, hrest, hcount⟩ := exists_restedRun X rfl
    chainApp.witness (fun z => (chainApp.block_complete z).1) fun _ => 0
  refine ⟨_, ωs, hlen, hvalid, hrest, hcount, fun lat => ?_⟩
  have h := (v1RDirectCloseIdealCompleteTenAt params seed T circuits chainApp.block
    chainApp.block.fields words rStepFits_chain.1 O lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num)) (fun _ => 2 ^ 49)
    fun kind => refreshCount_run kind (hle.trans (by norm_num))).1
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **`V1RDirectCloseApplicationSoundTen` is not empty on a run with a rest.** For every
base list, seed, circuits and lane words, at the deployed words and tags, and every function
`O` on the sponge's states, so every permutation, there is a valid run of 66 steps of the
reference application whose run on the schedule holds a rest: its length less its refresh
steps is 66 and it has at least one refresh step. The ideal direct close of variant R with
10 children accepts on `O`, at the bound of `2^49` exported certificates a kind, the claim of
that many steps from the first state to the application's last state with the final proof
`rProveDirectIdealAt` and the certificates `rDirectExportsAt`, on every choice of lattice
layouts. -/
def V1RDirectCloseApplicationNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseApplicationNonVacuousTenAt

theorem v1RDirectCloseApplicationNonVacuousTen :
    V1RDirectCloseApplicationNonVacuousTen :=
  fun _ _ => v1RDirectCloseApplicationNonVacuousTenAt _ _ _

/-! ## The deployed final verifiers -/

/-- The statement of `V1RApplicationNonVacuous` at a parameter list, a seed and any five
tags. -/
def V1RApplicationNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
      words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
      words
    let lay := rDeployedLayout 9 nine_children params seed circuits chainApp.block T
      (rLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.RAccepts (Duplex.poseidonZ Q) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
              (Duplex.poseidonZ Q) z0 (X.withRests z0 ωs)⟩

theorem v1RApplicationNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RApplicationNonVacuousAt params seed T := by
  intro circuits words X R lay
  obtain ⟨ωs, hlen, hvalid, hrun, hend, hle, hrest, hcount⟩ := exists_restedRun X rfl
    chainApp.witness (fun z => (chainApp.block_complete z).1) fun _ => 0
  refine ⟨_, ωs, hlen, hvalid, hrest, hcount, fun lat => ?_⟩
  have h := (v1RCompleteAt params seed T circuits chainApp.block chainApp.block.fields
    words rStepFits_chain.1).1 lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num))
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **The deployed final verifier of variant R with 9 children accepts, on Poseidon2, a run
of the application that holds a rest.** For every base list, seed, circuits and lane words, at
the deployed words and tags, there is a valid run of 66 steps of the reference application
whose run on the schedule holds a rest: its length less its refresh steps is 66 and it has at
least one refresh step. The deployed final verifier, whose refresh circuit verifies a
certificate on Poseidon2 and holds the rest block, accepts the honest prover's claim of that
many steps from the first state to the application's last state, on every choice of lattice
layouts. So the claims that the open transfer `OpenSecurity.two_slot_recursion_transfer` is
about include one of a run past its first refresh, with the application's last state. -/
def V1RApplicationNonVacuous : Prop :=
  AtDeployed V1RApplicationNonVacuousAt

theorem v1RApplicationNonVacuous : V1RApplicationNonVacuous := fun _ _ =>
  v1RApplicationNonVacuousAt _ _ _

/-- The statement of `V1RDirectCloseDeployedApplicationNonVacuous` at a parameter list, a
seed and any five tags. -/
def V1RDirectCloseDeployedApplicationNonVacuousAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
      words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rSideGadgets 9 params seed circuits chainApp.block T) (rLays chainApp.block.fields)
      words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
            ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
              rProveDirectAt 9 nine_children params seed circuits chainApp.block T
                (rLays chainApp.block.fields) words params lat z0 (X.withRests z0 ωs)⟩

theorem v1RDirectCloseDeployedApplicationNonVacuousAt (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseDeployedApplicationNonVacuousAt params seed T := by
  intro circuits words X R
  obtain ⟨ωs, hlen, hvalid, hrun, hend, hle, hrest, hcount⟩ := exists_restedRun X rfl
    chainApp.witness (fun z => (chainApp.block_complete z).1) fun _ => 0
  refine ⟨_, ωs, hlen, hvalid, hrest, hcount, fun lat => ?_⟩
  have h := v1RDirectCloseCompleteAt params seed T circuits chainApp.block
    chainApp.block.fields words rStepFits_chain.1 lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num))
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **The clear direct close of deployed variant R with 9 children accepts, on Poseidon2, a
run of the application that holds a rest**: the claim of `V1RApplicationNonVacuous` with
the final proof `rProveDirectAt` of the run with its rest. -/
def V1RDirectCloseDeployedApplicationNonVacuous : Prop :=
  AtDeployed V1RDirectCloseDeployedApplicationNonVacuousAt

theorem v1RDirectCloseDeployedApplicationNonVacuous :
    V1RDirectCloseDeployedApplicationNonVacuous :=
  fun _ _ => v1RDirectCloseDeployedApplicationNonVacuousAt _ _ _

/-- The statement of `V1RApplicationNonVacuousTen` at a parameter list, a seed and any five
tags. -/
def V1RApplicationNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rSideGadgets 10 params seed circuits chainApp.block T) (rLaysTen chainApp.block.fields)
      words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rSideGadgets 10 params seed circuits chainApp.block T) (rLaysTen chainApp.block.fields)
      words
    let lay := rDeployedLayout 10 ten_children params seed circuits chainApp.block T
      (rLaysTen chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.RAccepts (Duplex.poseidonZ Q) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
              (Duplex.poseidonZ Q) z0 (X.withRests z0 ωs)⟩

theorem v1RApplicationNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RApplicationNonVacuousTenAt params seed T := by
  intro circuits words X R lay
  obtain ⟨ωs, hlen, hvalid, hrun, hend, hle, hrest, hcount⟩ := exists_restedRun X rfl
    chainApp.witness (fun z => (chainApp.block_complete z).1) fun _ => 0
  refine ⟨_, ωs, hlen, hvalid, hrest, hcount, fun lat => ?_⟩
  have h := (v1RCompleteTenAt params seed T circuits chainApp.block chainApp.block.fields
    words rStepFits_chain.1).1 lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num))
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **The deployed final verifier of variant R with 10 children accepts, on Poseidon2, a run
of the application that holds a rest.** For every base list, seed, circuits and lane words, at
the deployed words and tags, there is a valid run of 66 steps of the reference application
whose run on the schedule holds a rest: its length less its refresh steps is 66 and it has at
least one refresh step. The deployed final verifier, whose refresh circuit verifies a
certificate on Poseidon2 and holds the rest block, accepts the honest prover's claim of that
many steps from the first state to the application's last state, on every choice of lattice
layouts. So the claims that the open transfer `OpenSecurity.two_slot_recursion_transfer` is
about include one of a run past its first refresh, with the application's last state. -/
def V1RApplicationNonVacuousTen : Prop :=
  AtDeployed V1RApplicationNonVacuousTenAt

theorem v1RApplicationNonVacuousTen : V1RApplicationNonVacuousTen := fun _ _ =>
  v1RApplicationNonVacuousTenAt _ _ _

/-- The statement of `V1RDirectCloseDeployedApplicationNonVacuousTen` at a parameter list, a
seed and any five tags. -/
def V1RDirectCloseDeployedApplicationNonVacuousTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rSideGadgets 10 params seed circuits chainApp.block T) (rLaysTen chainApp.block.fields)
      words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rSideGadgets 10 params seed circuits chainApp.block T) (rLaysTen chainApp.block.fields)
      words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
            ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
              rProveDirectAt 10 ten_children params seed circuits chainApp.block T
                (rLaysTen chainApp.block.fields) words params lat z0 (X.withRests z0 ωs)⟩

theorem v1RDirectCloseDeployedApplicationNonVacuousTenAt (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseDeployedApplicationNonVacuousTenAt params seed T := by
  intro circuits words X R
  obtain ⟨ωs, hlen, hvalid, hrun, hend, hle, hrest, hcount⟩ := exists_restedRun X rfl
    chainApp.witness (fun z => (chainApp.block_complete z).1) fun _ => 0
  refine ⟨_, ωs, hlen, hvalid, hrest, hcount, fun lat => ?_⟩
  have h := v1RDirectCloseCompleteTenAt params seed T circuits chainApp.block
    chainApp.block.fields words rStepFits_chain.1 lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num))
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **The clear direct close of deployed variant R with 10 children accepts, on Poseidon2, a
run of the application that holds a rest**: the claim of `V1RApplicationNonVacuousTen` with
the final proof `rProveDirectAt` of the run with its rest. -/
def V1RDirectCloseDeployedApplicationNonVacuousTen : Prop :=
  AtDeployed V1RDirectCloseDeployedApplicationNonVacuousTenAt

theorem v1RDirectCloseDeployedApplicationNonVacuousTen :
    V1RDirectCloseDeployedApplicationNonVacuousTen :=
  fun _ _ => v1RDirectCloseDeployedApplicationNonVacuousTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRApplicationRun

#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.exists_restedRun
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RIdealApplicationSoundTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RIdealApplicationSoundTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RIdealApplicationNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RIdealApplicationNonVacuousTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationSoundAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationSound
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationSoundTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationSoundTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseApplicationNonVacuousTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RApplicationNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RApplicationNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseDeployedApplicationNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseDeployedApplicationNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RApplicationNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RApplicationNonVacuousTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseDeployedApplicationNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationRun.v1RDirectCloseDeployedApplicationNonVacuousTen
