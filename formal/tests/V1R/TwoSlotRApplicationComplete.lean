import tests.V1R.TwoSlotRApplicationRun
import tests.V1.TwoSlotStepCount
import tests.Meta.AxiomAudit

/-!
# Completeness of variant R at its sizes for every run of the application

Decision record: `paper/decisions/DR-046-application-free-refresh.md`.
`tests.V1R.TwoSlotRApplicationRun` shows one run of 66 application steps that each final
verifier accepts. Here each verifier accepts the honest claim of every valid run of the
application at every block that fits, and the schedule's refresh steps are counted in closed
form at the cap of 64.

* `restCount_eq_kindCount`, `restCount_v1`: **the refresh steps among the first `n` steps at
  the cap of 64 are `v1RefreshSteps n`**: none up to 65, and from 66,
  `1 + 65 ⌊(n − 66)/4225⌋ + ⌊((n − 66) mod 4225)/66⌋`.
* `restCount_double_refresh`: the count is 64, 65, 66 and 66 at 4,289, 4,290, 4,291 and
  4,292 steps, so steps 4,290 and 4,291 are both refresh steps.
* `applicationSteps_same`: the claims of 65 and 66 steps hold 65 application steps, and those
  of 4,289, 4,290 and 4,291 steps hold 4,225.
* `applicationSteps_within_two`, `length_of_4226`: lengths with one number of application
  steps differ by at most 2, and 4,226 application steps are held by 4,292 steps alone.
* `V1RIdealApplicationComplete`, `V1RApplicationComplete`,
  `V1RDirectCloseApplicationComplete`, `V1RDirectCloseDeployedApplicationComplete` and their
  twins with 10 children: **for every block that fits and every valid run of the
  application whose run with rests has fewer than `q` steps, the verifier accepts the honest
  claim, and the claim's steps less the schedule's refresh steps are the application's.**
* `V1RApplicationPastDoubleRefresh`: **the deployed final verifier accepts on Poseidon2 a
  claim of 4,292 steps**, past the two refresh steps in a row, for 4,226 application steps.
-/

namespace ProtogaLattice.Tests.TwoSlotRApplicationComplete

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseTen ProtogaLattice.Tests.TwoSlotStepCount
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The schedule's refresh steps at the cap of 64 -/

/-- The refresh steps of a whole run are the steps whose kind is the refresh one. -/
theorem restCount_eq_kindCount (cap : ℕ) :
    ∀ n, restCount cap base n = kindCount cap .refresh n
  | 0 => rfl
  | n + 1 => by
    rw [restCount_base_succ, kindCount_succ, restCount_eq_kindCount cap n, previous_afterFolds]

/-- **The refresh steps among the first `n` steps at the cap of 64, in closed form**: none up
to `n = 65`, and from `n = 66`, `1 + 65 ⌊(n − 66)/4225⌋ + ⌊((n − 66) mod 4225)/66⌋`
(`v1RefreshSteps`). -/
theorem restCount_v1 (n : ℕ) : restCount 64 base n = v1RefreshSteps n := by
  rw [restCount_eq_kindCount, kindCount_refresh_v1]

/-- **The count past the two refresh steps in a row**: 64 refresh steps among the first
4,289 steps, 65 among 4,290, and 66 among 4,291 and among 4,292. Steps 4,290 and 4,291 are
refresh steps and step 4,292 is light. -/
theorem restCount_double_refresh :
    restCount 64 base 4289 = 64 ∧ restCount 64 base 4290 = 65 ∧
      restCount 64 base 4291 = 66 ∧ restCount 64 base 4292 = 66 := by
  simp only [restCount_v1, v1RefreshSteps]
  norm_num

/-- **Several lengths of a claim hold one number of application steps.** A claim of 65 steps
and one of 66 hold 65 application steps, and claims of 4,289, 4,290 and 4,291 steps hold
4,225: the longer ones end in refresh steps, which run no application. -/
theorem applicationSteps_same :
    65 - restCount 64 base 65 = 65 ∧ 66 - restCount 64 base 66 = 65 ∧
      4289 - restCount 64 base 4289 = 4225 ∧ 4290 - restCount 64 base 4290 = 4225 ∧
      4291 - restCount 64 base 4291 = 4225 := by
  simp only [restCount_v1, v1RefreshSteps]
  norm_num

/-- **A number of application steps is held by at most three lengths in a row.** At the cap
of 64, two lengths with the same number of application steps differ by at most 2. -/
theorem applicationSteps_within_two {n n' : ℕ}
    (same : n - restCount 64 base n = n' - restCount 64 base n') : n' ≤ n + 2 := by
  simp only [restCount_v1, v1RefreshSteps] at same
  split_ifs at same <;> omega

/-- At the cap of 64 the one length with 4,226 application steps is 4,292. -/
theorem length_of_4226 {l : ℕ} (count : l - restCount 64 base l = 4226) : l = 4292 := by
  simp only [restCount_v1, v1RefreshSteps] at count
  split_ifs at count <;> omega

/-- The run with rests of a valid run of the application, at a cap of 64: it is a run on the
schedule to the application's last state, and its steps less its refresh steps are the
application's. -/
theorem withRests_run {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hcap : X.cap = 64) {z0 : X.shape.State} {ωs : List X.shape.Witness}
    (valid : X.scheme.ValidRun z0 ωs) :
    X.ScheduledRun base z0 (X.withRests z0 ωs) ∧
      (X.withRests z0 ωs).foldl X.F z0 = ωs.foldl X.F z0 ∧
      (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
        ωs.length := by
  have hpos : 0 < X.cap := hcap ▸ (by norm_num : (0 : ℕ) < 64)
  obtain ⟨hrun, -, hend⟩ := X.scheduledRun_withRests hpos valid
  have h := X.withRests_length hpos z0 ωs
  rw [hcap] at h
  exact ⟨hrun, hend, h⟩

/-! ## The ideal scheme -/

/-- The statement of `V1RIdealApplicationComplete` at a parameter list, a seed and any
five tags. -/
def V1RIdealApplicationCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let L := rIdealLayout 9 nine_children params seed circuits B T (rIdealLays spans) words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, X.Layout kind)
      (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((X.withRests z0 ωs).length - 1) ≤ bound kind) →
        R.IdealAccepts O bound ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            R.proveIdeal (X.prover lat) (R.certifier O rStepCode) L O z0
              (X.withRests z0 ωs)⟩ ∧
          (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
            ωs.length

theorem v1RIdealApplicationCompleteAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RIdealApplicationCompleteAt params seed T := by
  intro circuits B spans words fits X R L O lat z0 ωs valid short bound hbound
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := v1RIdealCompleteAt params seed T circuits B spans words fits O lat z0 _ hrun
    short bound hbound
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The ideal final verifier of variant R with 9 children accepts the honest claim of
every run of the application.** Take any base list and seed, at the deployed words and tags,
and a block that fits the ideal circuits with its spans from row 120,278 and column 126,071.
For every valid run `ωs` of the application whose run with rests (`withRests`) has fewer than
`q` steps and every function `O` on the sponge's states, the ideal final verifier accepts on
`O` the honest prover's claim of that many steps from the first state to the application's
last state, at every bound that is at least each kind's number of refresh folds, and the
claim's steps less the `restCount 64 base` refresh steps of the schedule are the
application's steps. The honest claim never ends in a rest. -/
def V1RIdealApplicationComplete : Prop :=
  AtDeployed V1RIdealApplicationCompleteAt

theorem v1RIdealApplicationComplete : V1RIdealApplicationComplete := fun _ _ =>
  v1RIdealApplicationCompleteAt _ _ _

/-- The statement of `V1RIdealApplicationCompleteTen` at a parameter list, a seed and any
five tags. -/
def V1RIdealApplicationCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let L := rIdealLayout 10 ten_children params seed circuits B T (rIdealLaysTen spans) words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, X.Layout kind)
      (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((X.withRests z0 ωs).length - 1) ≤ bound kind) →
        R.IdealAccepts O bound ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            R.proveIdeal (X.prover lat) (R.certifier O rStepCode) L O z0
              (X.withRests z0 ωs)⟩ ∧
          (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
            ωs.length

theorem v1RIdealApplicationCompleteTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RIdealApplicationCompleteTenAt params seed T := by
  intro circuits B spans words fits X R L O lat z0 ωs valid short bound hbound
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := v1RIdealCompleteTenAt params seed T circuits B spans words fits O lat z0 _ hrun
    short bound hbound
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The ideal final verifier of variant R with 10 children accepts the honest claim of
every run of the application.** Take any base list and seed, at the deployed words and tags,
and a block that fits the ideal circuits with its spans from row 120,278 and column 126,071.
For every valid run `ωs` of the application whose run with rests (`withRests`) has fewer than
`q` steps and every function `O` on the sponge's states, the ideal final verifier accepts on
`O` the honest prover's claim of that many steps from the first state to the application's
last state, at every bound that is at least each kind's number of refresh folds, and the
claim's steps less the `restCount 64 base` refresh steps of the schedule are the
application's steps. The honest claim never ends in a rest. -/
def V1RIdealApplicationCompleteTen : Prop :=
  AtDeployed V1RIdealApplicationCompleteTenAt

theorem v1RIdealApplicationCompleteTen : V1RIdealApplicationCompleteTen := fun _ _ =>
  v1RIdealApplicationCompleteTenAt _ _ _

/-! ## The deployed final verifier -/

/-- The statement of `V1RApplicationComplete` at a parameter list, a seed and any five
tags. -/
def V1RApplicationCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let lay := rDeployedLayout 9 nine_children params seed circuits B T (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      R.RAccepts (Duplex.poseidonZ Q) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
          R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
            (Duplex.poseidonZ Q) z0 (X.withRests z0 ωs)⟩ ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
          ωs.length

theorem v1RApplicationCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RApplicationCompleteAt params seed T := by
  intro circuits B spans words fits X R lay lat z0 ωs valid short
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := (v1RCompleteAt params seed T circuits B spans words fits).1 lat z0 _ hrun
    short
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The deployed final verifier of variant R with 9 children accepts on Poseidon2 the
honest claim of every run of the application.** Take any base list and seed, at the deployed
words and tags, and a block that fits with its spans from row 120,278 and column 126,071. For
every valid run `ωs` of the application whose run with rests (`withRests`) has fewer than `q`
steps, the deployed final verifier, whose refresh circuit verifies a certificate on Poseidon2
and holds the rest block, accepts the honest prover's claim of that many steps from the first
state to the application's last state, and the claim's steps less the `restCount 64 base`
refresh steps of the schedule are the application's steps. The honest claim never ends in a
rest. This is not a statement on a random permutation. -/
def V1RApplicationComplete : Prop :=
  AtDeployed V1RApplicationCompleteAt

theorem v1RApplicationComplete : V1RApplicationComplete := fun _ _ =>
  v1RApplicationCompleteAt _ _ _

/-- The statement of `V1RApplicationCompleteTen` at a parameter list, a seed and any five
tags. -/
def V1RApplicationCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let lay := rDeployedLayout 10 ten_children params seed circuits B T (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      R.RAccepts (Duplex.poseidonZ Q) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
          R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
            (Duplex.poseidonZ Q) z0 (X.withRests z0 ωs)⟩ ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
          ωs.length

theorem v1RApplicationCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RApplicationCompleteTenAt params seed T := by
  intro circuits B spans words fits X R lay lat z0 ωs valid short
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := (v1RCompleteTenAt params seed T circuits B spans words fits).1 lat z0 _ hrun
    short
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The deployed final verifier of variant R with 10 children accepts on Poseidon2 the
honest claim of every run of the application.** Take any base list and seed, at the deployed
words and tags, and a block that fits with its spans from row 120,278 and column 126,071. For
every valid run `ωs` of the application whose run with rests (`withRests`) has fewer than `q`
steps, the deployed final verifier, whose refresh circuit verifies a certificate on Poseidon2
and holds the rest block, accepts the honest prover's claim of that many steps from the first
state to the application's last state, and the claim's steps less the `restCount 64 base`
refresh steps of the schedule are the application's steps. The honest claim never ends in a
rest. This is not a statement on a random permutation. -/
def V1RApplicationCompleteTen : Prop :=
  AtDeployed V1RApplicationCompleteTenAt

theorem v1RApplicationCompleteTen : V1RApplicationCompleteTen := fun _ _ =>
  v1RApplicationCompleteTenAt _ _ _

/-! ## The ideal direct close -/

/-- The statement of `V1RDirectCloseApplicationComplete` at a parameter list, a seed
and any five tags. -/
def V1RDirectCloseApplicationCompleteAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, X.Layout kind)
      (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((X.withRests z0 ωs).length - 1) ≤ bound kind) →
        R.DirectCloseIdealAccepts (rSpot params) O bound
            (⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
                rProveDirectIdealAt 9 nine_children params seed circuits B T
                  (rIdealLays spans) words params O lat z0 (X.withRests z0 ωs)⟩,
              rDirectExportsAt 9 nine_children params seed circuits B T (rIdealLays spans)
                words O lat z0 (X.withRests z0 ωs)) ∧
          (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
            ωs.length

theorem v1RDirectCloseApplicationCompleteAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseApplicationCompleteAt params seed T := by
  intro circuits B spans words fits X R O lat z0 ωs valid short bound hbound
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := (v1RDirectCloseIdealCompleteAt params seed T circuits B spans words fits O
    lat z0 _ hrun short bound hbound).1
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The ideal direct close of variant R with 9 children accepts the honest claim of
every run of the application.** Take any base list and seed, at the deployed words and tags,
and a block that fits the ideal circuits with its spans from row 120,278 and column 126,071.
For every valid run `ωs` of the application whose run with rests (`withRests`) has fewer than
`q` steps and every function `O` on the sponge's states, the ideal direct close accepts on `O`
the claim of that many steps from the first state to the application's last state with the
final proof `rProveDirectIdealAt` and the certificates `rDirectExportsAt`, at every bound that
is at least each kind's number of refresh folds, and the claim's steps less the
`restCount 64 base` refresh steps of the schedule are the application's steps. The honest
claim never ends in a rest. -/
def V1RDirectCloseApplicationComplete : Prop :=
  AtDeployed V1RDirectCloseApplicationCompleteAt

theorem v1RDirectCloseApplicationComplete :
    V1RDirectCloseApplicationComplete :=
  fun _ _ => v1RDirectCloseApplicationCompleteAt _ _ _

/-- The statement of `V1RDirectCloseApplicationCompleteTen` at a parameter list, a seed
and any five tags. -/
def V1RDirectCloseApplicationCompleteTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, X.Layout kind)
      (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind ((X.withRests z0 ωs).length - 1) ≤ bound kind) →
        R.DirectCloseIdealAccepts (rSpot params) O bound
            (⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
                rProveDirectIdealAt 10 ten_children params seed circuits B T
                  (rIdealLaysTen spans) words params O lat z0 (X.withRests z0 ωs)⟩,
              rDirectExportsAt 10 ten_children params seed circuits B T (rIdealLaysTen spans)
                words O lat z0 (X.withRests z0 ωs)) ∧
          (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
            ωs.length

theorem v1RDirectCloseApplicationCompleteTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RDirectCloseApplicationCompleteTenAt params seed T := by
  intro circuits B spans words fits X R O lat z0 ωs valid short bound hbound
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := (v1RDirectCloseIdealCompleteTenAt params seed T circuits B spans words fits O
    lat z0 _ hrun short bound hbound).1
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The ideal direct close of variant R with 10 children accepts the honest claim of
every run of the application.** Take any base list and seed, at the deployed words and tags,
and a block that fits the ideal circuits with its spans from row 120,278 and column 126,071.
For every valid run `ωs` of the application whose run with rests (`withRests`) has fewer than
`q` steps and every function `O` on the sponge's states, the ideal direct close accepts on `O`
the claim of that many steps from the first state to the application's last state with the
final proof `rProveDirectIdealAt` and the certificates `rDirectExportsAt`, at every bound that
is at least each kind's number of refresh folds, and the claim's steps less the
`restCount 64 base` refresh steps of the schedule are the application's steps. The honest
claim never ends in a rest. -/
def V1RDirectCloseApplicationCompleteTen : Prop :=
  AtDeployed V1RDirectCloseApplicationCompleteTenAt

theorem v1RDirectCloseApplicationCompleteTen :
    V1RDirectCloseApplicationCompleteTen :=
  fun _ _ => v1RDirectCloseApplicationCompleteTenAt _ _ _

/-! ## The clear direct close of the deployed circuits -/

/-- The statement of `V1RDirectCloseDeployedApplicationComplete` at a parameter list, a
seed and any five tags. -/
def V1RDirectCloseDeployedApplicationCompleteAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
          ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            rProveDirectAt 9 nine_children params seed circuits B T (rLays spans) words
              params lat z0 (X.withRests z0 ωs)⟩ ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
          ωs.length

theorem v1RDirectCloseDeployedApplicationCompleteAt (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseDeployedApplicationCompleteAt params seed T := by
  intro circuits B spans words fits X R lat z0 ωs valid short
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := v1RDirectCloseCompleteAt params seed T circuits B spans words fits lat z0 _
    hrun short
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The clear direct close of deployed variant R with 9 children accepts on Poseidon2
the honest claim of every run of the application.** Take any base list and seed, at the
deployed words and tags, and a block that fits with its spans from row 120,278 and column
126,071. For every valid run `ωs` of the application whose run with rests (`withRests`) has
fewer than `q` steps, the clear final verifier of the direct close accepts on Poseidon2 the
claim of that many steps from the first state to the application's last state with the final
proof `rProveDirectAt`, and the claim's steps less the `restCount 64 base` refresh steps of
the schedule are the application's steps. The honest claim never ends in a rest. This is not
a statement on a random permutation. -/
def V1RDirectCloseDeployedApplicationComplete : Prop :=
  AtDeployed V1RDirectCloseDeployedApplicationCompleteAt

theorem v1RDirectCloseDeployedApplicationComplete :
    V1RDirectCloseDeployedApplicationComplete :=
  fun _ _ => v1RDirectCloseDeployedApplicationCompleteAt _ _ _

/-- The statement of `V1RDirectCloseDeployedApplicationCompleteTen` at a parameter list, a
seed and any five tags. -/
def V1RDirectCloseDeployedApplicationCompleteTenAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    let X := rSteps 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    let R := rScheme 10 ten_children params seed circuits B T
      (rSideGadgets 10 params seed circuits B T) (rLaysTen spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      X.scheme.ValidRun z0 ωs → (X.withRests z0 ωs).length < Q →
      R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q)
          ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            rProveDirectAt 10 ten_children params seed circuits B T (rLaysTen spans) words
              params lat z0 (X.withRests z0 ωs)⟩ ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length =
          ωs.length

theorem v1RDirectCloseDeployedApplicationCompleteTenAt (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseDeployedApplicationCompleteTenAt params seed T := by
  intro circuits B spans words fits X R lat z0 ωs valid short
  obtain ⟨hrun, hend, hcount⟩ := withRests_run X rfl valid
  refine ⟨?_, hcount⟩
  have h := v1RDirectCloseCompleteTenAt params seed T circuits B spans words fits lat z0 _
    hrun short
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The clear direct close of deployed variant R with 10 children accepts on Poseidon2
the honest claim of every run of the application.** Take any base list and seed, at the
deployed words and tags, and a block that fits with its spans from row 120,278 and column
126,071. For every valid run `ωs` of the application whose run with rests (`withRests`) has
fewer than `q` steps, the clear final verifier of the direct close accepts on Poseidon2 the
claim of that many steps from the first state to the application's last state with the final
proof `rProveDirectAt`, and the claim's steps less the `restCount 64 base` refresh steps of
the schedule are the application's steps. The honest claim never ends in a rest. This is not
a statement on a random permutation. -/
def V1RDirectCloseDeployedApplicationCompleteTen : Prop :=
  AtDeployed V1RDirectCloseDeployedApplicationCompleteTenAt

theorem v1RDirectCloseDeployedApplicationCompleteTen :
    V1RDirectCloseDeployedApplicationCompleteTen :=
  fun _ _ => v1RDirectCloseDeployedApplicationCompleteTenAt _ _ _

/-! ## A claim past the two refresh steps in a row -/

/-- The statement of `V1RApplicationPastDoubleRefresh` at a parameter list, a seed and any
five tags. -/
def V1RApplicationPastDoubleRefreshAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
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
      ωs.length = 4226 ∧ X.scheme.ValidRun z0 ωs ∧ (X.withRests z0 ωs).length = 4292 ∧
        restCount 64 base 4292 = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.RAccepts (Duplex.poseidonZ Q) ⟨4292, z0, ωs.foldl X.F z0,
            R.prove (X.prover lat) (R.certifier (Duplex.poseidonZ Q) rStepCode) lay
              (Duplex.poseidonZ Q) z0 (X.withRests z0 ωs)⟩

theorem v1RApplicationPastDoubleRefreshAt (params : List ℕ) (seed : List UInt8)
    (T : V1Tags) : V1RApplicationPastDoubleRefreshAt params seed T := by
  intro circuits words X R lay
  obtain ⟨ωs, hlen, hvalid⟩ := exists_validRun X.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) 4226 fun _ => 0
  obtain ⟨-, -, hcount⟩ := withRests_run X rfl hvalid
  have hlength : (X.withRests (fun _ => 0) ωs).length = 4292 := length_of_4226 (hlen ▸ hcount)
  refine ⟨_, ωs, hlen, hvalid, hlength, restCount_double_refresh.2.2.2, fun lat => ?_⟩
  have h := (v1RApplicationCompleteAt params seed T circuits chainApp.block
    chainApp.block.fields words rStepFits_chain.1 lat (fun _ => 0) ωs hvalid
    (by rw [hlength, Params.v1Modulus_eq]; norm_num)).1
  rwa [hlength] at h

/-- **The deployed final verifier of variant R with 9 children accepts on Poseidon2 a claim
past the two refresh steps in a row.** For every base list, seed, circuits and lane words, at
the deployed words and tags and the reference block, there is a valid run of 4,226 steps of
the reference application whose run with rests has exactly 4,292 steps, 66 of them refresh
steps: 65 refreshes of the light slot and, at step 4,290, the first refresh of the refresh
slot, which step 4,291 follows with a refresh of the light slot. The deployed final verifier
accepts the honest prover's claim of 4,292 steps from the first state to the application's
last state, on every choice of lattice layouts. So the completeness of
`V1RApplicationComplete` and the count `restCount_v1` are about a claim that exists past
step 4,291. -/
def V1RApplicationPastDoubleRefresh : Prop :=
  AtDeployed V1RApplicationPastDoubleRefreshAt

theorem v1RApplicationPastDoubleRefresh : V1RApplicationPastDoubleRefresh := fun _ _ =>
  v1RApplicationPastDoubleRefreshAt _ _ _

end ProtogaLattice.Tests.TwoSlotRApplicationComplete

#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.restCount_eq_kindCount
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.restCount_v1
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.restCount_double_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.applicationSteps_same
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.applicationSteps_within_two
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.length_of_4226
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.withRests_run
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RIdealApplicationCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RIdealApplicationComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RIdealApplicationCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RIdealApplicationCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RApplicationCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RApplicationComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RApplicationCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RApplicationCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseApplicationCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseApplicationComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseApplicationCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseApplicationCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseDeployedApplicationCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseDeployedApplicationComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseDeployedApplicationCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RDirectCloseDeployedApplicationCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RApplicationPastDoubleRefreshAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRApplicationComplete.v1RApplicationPastDoubleRefresh
