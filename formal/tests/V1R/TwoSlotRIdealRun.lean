import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepIdealComplete
import tests.V1RIdeal.RStepIdealCount
import tests.V1R.TwoSlotRIdeal
import tests.V1R.TwoSlotRNonVacuity

/-!
# The ideal scheme of variant R at its sizes, over the ideal step circuits

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Roadmap of variant R, unit U10. The ideal step circuits are `rSteps` at
`rIdealSides`: the refresh circuit exports the statement of a certificate and runs no compiled
verifier (`Proofs.FPrime.TwoSlot.RStepIdealSound`). The ideal final verifier is given the
certificates and checks them on the permutation that the bound counts. Each `def … : Prop`
states one claim, and the `theorem` after it proves it from the library.

Two permutations appear. The step circuits, the state hash and the pending, accumulator and
export digests use DR-008's fixed Poseidon2 sponge. The certificates' transcript and trees call
a permutation `σ`, uniform among the permutations of the sponge's states, which the adversary
queries forward and backward.

* `rIdealSides`, `rIdeal_light`, `rIdeal_refresh`: the ideal updates of the side state, and the
  circuits' last columns and rows with 9 children: 126,062 and 120,270, and 330,801 and
  314,301.
* `rIdealLays`, `rIdealLayout`, `rStepFits_chain.1`: the span layouts, each kind's layout, which
  writes an opening of the exported statement chosen among those that exist, and the reference
  block fits.
* `rIdealStep_sound`, `rIdealStep_ranged`, `rIdealStep_complete`: each kind's ideal step circuit
  is sound with nothing asked of the exported statement, its layout is ranged, and it is
  complete when the exported statement is certified on any function.
* `V1RIdealSound`: **knowledge soundness of the ideal scheme of variant R with 9 children, at
  most a `2^-54` share of the permutations**, with no hypothesis on a step circuit.
* `V1RIdealComplete`: **the ideal final verifier accepts the honest prover on every function on
  the sponge's states.**
* `V1RIdealNonVacuous`: the reference block fits, and on every permutation the ideal final
  verifier accepts at the bound `2^49` the honest claim of a run on the schedule of `n` steps, for
  every `n ≤ 65 · 2^49`. -/

namespace ProtogaLattice.Tests.TwoSlotRIdealRun

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepIdealCount
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

section Steps

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)

/-- **Both kinds' ideal updates of the side state**: the light one, and the refresh one, which
hashes what the exported statement opens and runs no compiled verifier. -/
noncomputable def rIdealSides : CircuitKind → SideGadget :=
  idealSides (rTags children params seed circuits B T) (rVerifierStep T).fresh.width
    (rVerifierStep T).acc.digest (6 + 20) (4 + 4) 25

local notation "𝐈" => rIdealSides children params seed circuits B T

/-- The ideal light circuit is the deployed one: its columns end at 126,062, and it has 120,270
rows. -/
theorem rIdeal_light :
    rEnd (rFolds children hK params seed circuits B .light)
        (rTags children params seed circuits B T) (𝐈 .light) = 126062 ∧
      (rRows (rFolds children hK params seed circuits B .light)
        (rTags children params seed circuits B T) (𝐈 .light)).length = 120270 :=
  rLight_end (rTwoSlot children params seed circuits B) rColumns rfl v1_hk rfl rfl rfl _

/-- The ideal refresh circuit's columns with 9 children end at 330,801, and it has 314,301
rows. -/
theorem rIdeal_refresh :
    rEnd (rFolds 9 nine_children params seed circuits B .refresh)
        (rTags 9 params seed circuits B T) (rIdealSides 9 params seed circuits B T .refresh) =
        330801 ∧
      (rRows (rFolds 9 nine_children params seed circuits B .refresh)
        (rTags 9 params seed circuits B T)
        (rIdealSides 9 params seed circuits B T .refresh)).length = 314301 :=
  idealRefresh_end (rTwoSlot 9 params seed circuits B) rColumns rfl nine_children cap_lt rfl rfl
    rfl _

variable (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

local notation "𝐑" => rScheme children hK params seed circuits B T
  (rIdealSides children params seed circuits B T) lays words

/-- **A kind's layout of the ideal scheme.** It reads the inputs, the side state, the
application's witness, the exported statement and the outputs off the circuit's columns, and
writes the prover's assignment. In the refresh circuit's opening columns it writes public
inputs and two accumulators whose digests are the exported statement's, chosen among those that
exist. -/
noncomputable def rIdealLayout (kind : CircuitKind) : (𝐑).Layout kind :=
  rStepLayout (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐈
    lays words (rVerifierStep T) (rSystems children hK params seed circuits B T 𝐈 lays words)
    Nat.one_pos
    (idealCols (rTwoSlot children params seed circuits B) rColumns
      (rFolds children hK params seed circuits B) lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T 𝐈 lays words) Nat.one_pos)
    kind

/-- Each kind's ideal step circuit is sound for its layout with nothing asked of the exported
statement, for every block whose rows fit after the link rows and the refresh circuit's `rows`,
which are at least the light one's 120,270. -/
theorem rIdealStep_sound {rows : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hrest : 4 + 4 + rows + 4 ≤ 2 ^ 26) (hR : 4 + 4 + 120270 + B.rows.length ≤ 2 ^ 26)
    (kind : CircuitKind) :
    (𝐑).StepSound kind (rIdealLayout children hK params seed circuits B T lays words kind)
      fun _ _ => True := by
  refine idealStep_sound (rTwoSlot children params seed circuits B) rColumns _ lays words
    (rVerifierStep T) _ Nat.one_pos rfl _ kind ?_
  cases kind
  · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length)
      (rIdeal_light children hK params seed circuits B T).2) hR
  · exact le_of_eq_of_le
      (by rw [kindBlock_refresh_rows]; exact congrArg (fun n => 4 + 4 + n + 4) hrows) hrest

/-- Each kind's layout of the ideal scheme reads both depths below `q`. -/
theorem rIdealStep_ranged (kind : CircuitKind) :
    (𝐑).StepRanged kind (rIdealLayout children hK params seed circuits B T lays words kind) :=
  idealStep_ranged (rTwoSlot children params seed circuits B) rColumns _ lays words
    (rVerifierStep T) _ Nat.one_pos _ kind

end Steps

section Complete

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)

local notation "𝐈" => rIdealSides children params seed circuits B T

/-- On the span layouts from column 126,071 for the light kind and the first column past the
refresh circuit for the refresh kind, each kind's ideal step circuit is complete for its layout
when a refresh circuit's exported statement is certified on `O`, for every function `O` on the
sponge's states and every block that fits with its spans after the refresh circuit's `rows`
rows and `fin` columns. The circuit asks only that the statement has an opening, which every
certificate's statement has. -/
theorem rIdealStep_complete {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span) (words : Slots (List ℕ))
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (kind : CircuitKind) :
    (rScheme children hK params seed circuits B T 𝐈 (rSpanLays 126071 (1 + 4 + 4 + fin) spans)
        words).StepComplete kind
      (rIdealLayout children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words kind)
      ((rScheme children hK params seed circuits B T 𝐈
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Certified O) := by
  have hl := rIdeal_light children hK params seed circuits B T
  refine VariantR.StepComplete.mono _ (fun k St hc => ?_)
    (idealStep_complete (rTwoSlot children params seed circuits B) rColumns
      (rFolds children hK params seed circuits B) (rSpanLays 126071 (1 + 4 + 4 + fin) spans)
      words (rVerifierStep T)
      (rSystems children hK params seed circuits B T 𝐈
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos rfl cap_lt
      (rCompiled_towerCoords rBaseSystem T) kind ?_ ?_ fun inp out hb _ _ => ?_)
  · obtain ⟨C, hC, -⟩ := hc
    exact hC ▸ stmtOpened_stmt (rTwoSlot children params seed circuits B) rColumns
      (rFolds children hK params seed circuits B) (rSpanLays 126071 (1 + 4 + 4 + fin) spans)
      words (rVerifierStep T) _ Nat.one_pos rfl k C
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length) hl.2) fits.1
    · exact le_of_eq_of_le
        (by rw [kindBlock_refresh_rows]; exact congrArg (fun n => 4 + 4 + n + 4) hrows) rest.1
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + B.k) hl.1) fits.2.1
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + 0) hend) rest.2.1
  · cases kind
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐈
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐈
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .light 126071 spans
        rfl (congrArg (fun n => 1 + 4 + 4 + n) hl.1)
        fits.2.2.1 fits.2.2.2.1 fits.2.2.2.2 inp out hb.2.1
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐈
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐈
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .refresh
        (1 + 4 + 4 + fin) [] rfl
        (congrArg (fun n => 1 + 4 + 4 + n) hend) rfl rest.2.2 (kindBlock_refresh_fitsSpans _)
        inp out hb.2.1

end Complete

/-! ## The claims with 9 children -/

/-- The span layouts of the ideal circuits with 9 children: the light kind's from column
126,071 with the block's spans, and the refresh kind's from column 330,810 with none. -/
def rIdealLays (spans : List Span) : Slots (LaneLayoutC 21 (2 ^ 20) 64) :=
  rSpanLays 126071 330810 spans

/-- The ideal refresh circuit with 9 children holds the rest block. -/
theorem rIdealRestFits : RRestFits 314301 330801 := by
  unfold RRestFits spanElements spanLanes
  exact ⟨by norm_num, by norm_num, by decide⟩

open Classical in
/-- The statement of `V1RIdealSound` at a parameter list, a seed and any five tags. -/
def V1RIdealSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) lays words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) lays words
    let L := rIdealLayout 9 nine_children params seed circuits B T lays words
    ∀ (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal))) (n : ℕ),
      A.QueryBound n → n ≤ 2 ^ 64 →
      ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
        (#{σ : Perm (Block (ZMod Q) 12 4) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
            ¬ R.IdealValid (A.run (answer σ)) (R.idealExtractionOf L rStepCode
              (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
          ((rIdealError (bound .light) (bound .refresh)
            (n + rIdealCalls (bound .light) (bound .refresh)) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
        rIdealError (bound .light) (bound .refresh)
          (n + rIdealCalls (bound .light) (bound .refresh)) < 1 / 2 ^ 54 ∧
        ∀ ε : ℝ,
          (#{σ : Perm (Block (ZMod Q) 12 4) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
            R.IsCollision (R.idealExtractionOf L rStepCode (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
            ε * (Fintype.card (Block (ZMod Q) 12 4)).factorial →
          (#{σ : Perm (Block (ZMod Q) 12 4) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
            ¬ R.IsHistory (A.run (answer σ)) (R.idealExtractionOf L rStepCode
              (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
              (A.run (answer σ)))} : ℝ) ≤
            (((rIdealError (bound .light) (bound .refresh)
              (n + rIdealCalls (bound .light) (bound .refresh)) : ℚ) : ℝ) + ε) *
              (Fintype.card (Block (ZMod Q) 12 4)).factorial

theorem v1RIdealSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealSoundAt params seed T := by
  intro circuits B lays words hR X R L A n hA hn bound hb
  have sound := fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
    (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind
  have ranged := rIdealStep_ranged 9 nine_children params seed circuits B T lays words
  have h := rIdeal_sound 9 nine_children params seed circuits B T _ lays words L sound ranged A
    hA hn bound hb
  exact ⟨h.1, h.2, fun ε hcol => rIdeal_history 9 nine_children params seed circuits B T _ lays
    words L sound ranged A hA hn bound hb hcol⟩

/-- **Knowledge soundness of the ideal scheme of variant R with 9 children**, in the random
permutation model of the certificates. The instance is rank 17, a key of `2^20` ring elements,
`2^26` rows, `2^21` columns, a cap of 64 and certificates of `rCompiled` over `RField`. The step
circuits are the ideal ones: the refresh circuit exports the statement of a certificate and
checks none. The final verifier `IdealAccepts` is given each kind's certificates, checks that
their statements open the kind's export digest, and checks each of at most `bound kind` of them
and the tail certificate on the permutation `σ`.

Take any base list, seed and lane layouts, at the deployed words and tags (`rWords`, `rCertTags`),
and a block whose rows from row 120,278 end within `2^26`. For every adversary of at most `n ≤ 2^64`
forward and backward queries to `σ` and every bound of at most `2^49` exported certificates a kind:

* the permutations `σ` on which the verifier accepts the adversary's claim and the extractor, on
  the trace of the adversary and the verifier, returns neither the witnesses of a run on the
  schedule of the claim's length from the claim's first state to its last nor a collision of a fixed
  Poseidon2 sponge on two different lists of elements are at most an `rIdealError` share, at the
  adversary's and the verifier's queries;
* that share is below `2^-54`. It has each kind's step error once and no factor in the number
  of steps or certificates; the verifier's own calls enter it (`rIdealCalls`);
* for every `ε` that bounds the share on which the verifier accepts and the extractor returns
  such a collision, the share on which the verifier accepts and the extractor does not return
  the witnesses of a run on the schedule is at most `rIdealError + ε`.

The value of the bound and its reach are `rIdealError_values` and `refreshCount_run`. At `2^64`
queries the bound is above `2^-55` at every export bound and above `2^-54` at `2^50` exported
certificates a kind: these are values of the bound, and no attack is shown. `2^49` a kind cover
every run of at most `65 · 2^49` steps, and so every adversary that exports up to `2^49`
certificates a kind. The reference computation of the honest
prover reaches fewer: `SpongeTree.commitM` recomputes the two
commitments of one certificate leaf by leaf within 344,373,767 calls, so `2^64` calls hold fewer
than `2^36` certificates at that count (`rCommitCalls` in `tests.V1R.TwoSlotRHonest`). That is
the count of one computation and no bound on every prover. For a computation that is right on
every function on the sponge's states and asks forward queries only, commitments to words whose
rows all differ in their first 12 elements take at least one call a row, so `2^64` calls return
at most `2^39` of them at `2^25` rows, and the commitment to the zero word takes 22 calls
(`V1RCommitLower`, `rCommitReach`, `V1RCommitZero` in `tests.V1R.TwoSlotRCommitLower`). When
the rows also differ in their first 12 elements from the zero row, a word takes every call of
every row's hash and one call a node above a row, which at `3^16` rows is the count of
`commitM` (`V1RCommitLowerAll`, `V1RCommitTight`, same module). That lower bound is not on the
adversaries of this statement, which query a permutation in both directions and need a share of
the permutations only. No theorem bounds the certificates of an
accepted claim within `2^64` calls below `2^49` a kind.
`V1RIdealHonest` in `tests.V1R.TwoSlotRHonest` is an adversary with 9 children within the query
bound that the verifier accepts on every permutation.

Scope. `σ` is the certificates' permutation alone; the step circuits and all digests use fixed
Poseidon2, and its collisions are outcomes of the extractor, never excluded. `ε` is a hypothesis.
The verifier reads every certificate, so its work grows with the run: this is the scheme of the
security argument, not the deployed one, whose refresh circuit checks certificates on Poseidon2.
No hypothesis is left on a step circuit, a compiled step or a system's degree.

The proof uses no property of the lattice fold: the fold verifier and the lattice final check are
part of `IdealAccepts`, and soundness of the fold is not used. The extractor is a function of the
trace, and no bound on its running time is stated. The certificates' five tags are those of
`rCertTags`. The proof reads no property of them: the statement holds at any five tags, and
`V1RTagSeparation` (`tests.V1R.TwoSlotRTagSeparation`) proves the separation of the deployed ones.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealSound : Prop :=
  AtDeployed V1RIdealSoundAt

theorem v1RIdealSound : V1RIdealSound := fun _ _ =>
  v1RIdealSoundAt _ _ _

/-- The statement of `V1RIdealComplete` at a parameter list, a seed and any five tags. -/
def V1RIdealCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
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
      R.ScheduledRun base z0 ωs → ωs.length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) →
        R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          R.proveIdeal (X.prover lat) (R.certifier O rStepCode) L O z0 ωs⟩

theorem v1RIdealCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealCompleteAt params seed T :=
  fun circuits B spans words fits O lat z0 ωs valid short bound hbound =>
    (rScheme_run 9 nine_children params seed circuits B T _ (rIdealLays spans) words
      Params.TwoSlot.fits_nine O lat _
      (rIdealStep_complete 9 nine_children params seed circuits B T
        (rIdeal_refresh params seed circuits B T).2 (rIdeal_refresh params seed circuits B T).1
        rIdealRestFits spans words fits O) z0 ωs valid short).2 bound hbound

/-- **The ideal final verifier of variant R with 9 children accepts the honest prover on every
function on the sponge's states**, so on every permutation. Take any base list and seed, at the
deployed words and tags (`rWords`, `rCertTags`), and a block that fits the ideal circuits with its
spans from row 120,278 and column 126,071. For every run on the schedule of fewer than `q` steps and
every function `O`, the ideal final verifier accepts on `O` the honest prover's claim with its
certificates, at every bound that is at least each kind's number of refresh folds among the run's `n
− 1` folds.

The honest prover's certificates are those of the compiled step's completeness on `O`, chosen
among the accepted ones that exist (`VariantR.certifier`), and the opening that a refresh
circuit holds is chosen among the exported statement's openings; neither is an algorithm. No
hypothesis is left on a step circuit, a fold, a certificate or a system's degree.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealComplete : Prop :=
  AtDeployed V1RIdealCompleteAt

theorem v1RIdealComplete : V1RIdealComplete := fun _ _ =>
  v1RIdealCompleteAt _ _ _

/-- The statement of `V1RIdealNonVacuous` at a parameter list, a seed and any five tags. -/
def V1RIdealNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (σ : Perm (Block (ZMod Q) 12 4)) (n : ℕ),
      n ≤ 65 * 2 ^ 49 →
      let X := rSteps 9 nine_children params seed circuits chainApp.block T
        (rIdealSides 9 params seed circuits chainApp.block T)
        (rIdealLays chainApp.block.fields) words
      let R := rScheme 9 nine_children params seed circuits chainApp.block T
        (rIdealSides 9 params seed circuits chainApp.block T)
        (rIdealLays chainApp.block.fields) words
      let L := rIdealLayout 9 nine_children params seed circuits chainApp.block T
        (rIdealLays chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.IdealAccepts σ (fun _ => 2 ^ 49) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            R.proveIdeal (X.prover lat) (R.certifier σ rStepCode) L σ z0 ωs⟩

theorem v1RIdealNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealNonVacuousAt params seed T := by
  refine ⟨rStepFits_chain.1, fun circuits words σ n hn => ?_⟩
  obtain ⟨ωs, hlen, hrun⟩ := exists_runOnSchedule
    (rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T) (rIdealLays chainApp.block.fields)
      words) chainApp.witness (fun z => (chainApp.block_complete z).1) n fun _ => 0
  have hq : n < Q := lt_of_le_of_lt hn (by rw [Params.v1Modulus_eq]; norm_num)
  have h := fun lat => v1RIdealCompleteAt params seed T circuits chainApp.block chainApp.block.fields words
    rStepFits_chain.1 σ
    lat (fun _ => 0) ωs hrun
    (hlen ▸ hq) (fun _ => 2 ^ 49) fun kind => refreshCount_run kind (hlen ▸ hn)
  exact ⟨_, ωs, hlen, hrun, h⟩

/-- **The hypotheses of `V1RIdealSound` hold together and its acceptance event is not empty.** The
reference block fits the ideal circuits on its `field` spans from row 120,278 and column 126,071,
and for every base list, seed, circuits and lane words, at the deployed words and tags (`rWords`,
`rCertTags`), every permutation `σ` of the sponge's states and every `n ≤ 65 · 2^49`, the ideal
final verifier of variant R with 9 children accepts on `σ`, at the bound of `2^49` exported
certificates a kind, the claim of the honest prover of `V1RIdealComplete` for a run on the schedule
of `n` steps, which the statement names with its initial state and witnesses, on every choice of
lattice layouts. The prover's certificates are chosen among those that exist.
`tests.V1R.TwoSlotRHonest` states the same for the prover as a function, with the number of
certificates it exports, and gives an adversary of `V1RIdealSound` within its query bound.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealNonVacuous : Prop :=
  AtDeployed V1RIdealNonVacuousAt

theorem v1RIdealNonVacuous : V1RIdealNonVacuous := fun _ _ =>
  v1RIdealNonVacuousAt _ _ _

open Classical in
/-- The statement of `V1RIdealApplicationSound` at a parameter list, a seed and any five tags. -/
def V1RIdealApplicationSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) lays words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) lays words
    let L := rIdealLayout 9 nine_children params seed circuits B T lays words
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

theorem v1RIdealApplicationSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealApplicationSoundAt params seed T := by
  intro circuits B lays words hR X R L A n hA hn bound hb ε hcol
  exact (R.card_not_application_le _ _ _).trans
    ((v1RIdealSoundAt params seed T circuits B lays words hR A n hA hn bound hb).2.2 ε hcol)

/-- **The ideal scheme of variant R with 9 children extracts the application's own run or a
collision of a fixed sponge, except on a share below `2^-54`.** Under
the hypotheses of `V1RIdealSound`, with a block whose rows from row 120,278 end within `2^26`,
for every `ε` that bounds the share of the permutations on which the verifier accepts and the
extractor returns a collision of a fixed sponge: the share on which the verifier accepts a claim
of `n` steps and the extraction is not `IsApplicationRun` is at most `rIdealError + ε`, and
`rIdealError` is below `2^-54` (`V1RIdealSound`).

`IsApplicationRun` says that the extraction is the witnesses of a run on the schedule of `n`
steps and that its light steps are a valid run of the application from the claim's first state
to its last, of exactly `n − restCount 64 base n` steps. `restCount 64 base n` is the number of
refresh steps among the first `n`: 0 at 65, 1 at 66, 2 at 132 (`restCount_r`). A refresh step
runs no step of the application (DR-046).

`ε` is a hypothesis: no theorem bounds it. The scope is that of `V1RIdealSound`. -/
def V1RIdealApplicationSound : Prop :=
  AtDeployed V1RIdealApplicationSoundAt

theorem v1RIdealApplicationSound : V1RIdealApplicationSound := fun _ _ =>
  v1RIdealApplicationSoundAt _ _ _

/-- The statement of `V1RIdealApplicationNonVacuous` at a parameter list, a seed and any five
tags. -/
def V1RIdealApplicationNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (σ : Perm (Block (ZMod Q) 12 4)),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let L := rIdealLayout 9 nine_children params seed circuits chainApp.block T
      (rIdealLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ X.scheme.ValidRun z0 ωs ∧
        0 < restCount 64 base (X.withRests z0 ωs).length ∧
        (X.withRests z0 ωs).length - restCount 64 base (X.withRests z0 ωs).length = 66 ∧
        ∀ lat : ∀ kind, X.Layout kind,
          R.IdealAccepts σ (fun _ => 2 ^ 49) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
            R.proveIdeal (X.prover lat) (R.certifier σ rStepCode) L σ z0 (X.withRests z0 ωs)⟩

theorem v1RIdealApplicationNonVacuousAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealApplicationNonVacuousAt params seed T := by
  intro circuits words σ X R L
  obtain ⟨ωs, hlen, hvalid⟩ := exists_validRun X.scheme chainApp.witness
    (fun z => (chainApp.block_complete z).1) 66 fun _ => 0
  have hpos : 0 < X.cap := (by norm_num : (0 : ℕ) < 64)
  obtain ⟨hrun, -, hend⟩ := X.scheduledRun_withRests hpos hvalid
  have hcount : (X.withRests (fun _ => 0) ωs).length -
      restCount 64 base (X.withRests (fun _ => 0) ωs).length = 66 :=
    (X.withRests_length hpos _ ωs).trans hlen
  have hle : (X.withRests (fun _ => 0) ωs).length ≤ 198 :=
    (X.withRests_length_le _ ωs).trans (by omega)
  refine ⟨_, ωs, hlen, hvalid, restCount_pos_of_sixty_six hcount, hcount, fun lat => ?_⟩
  have h := v1RIdealCompleteAt params seed T circuits chainApp.block chainApp.block.fields words
    rStepFits_chain.1 σ lat (fun _ => 0) _ hrun
    (lt_of_le_of_lt hle (by rw [Params.v1Modulus_eq]; norm_num)) (fun _ => 2 ^ 49)
    fun kind => refreshCount_run kind (hle.trans (by norm_num))
  have e : (X.withRests (fun _ => 0) ωs).foldl R.scheme.step (fun _ => 0) =
      ωs.foldl X.F (fun _ => 0) := hend
  rw [← e]
  exact h

/-- **`V1RIdealApplicationSound` is not empty on a run with a rest.** For every base list, seed,
circuits and lane words, at the deployed words and tags, and every permutation `σ`, there is a
valid run of 66 steps of the reference application whose run on the schedule holds a rest: its
length less its refresh steps is 66 and it has at least one refresh step. The ideal final
verifier of variant R with 9 children accepts on `σ`, at the bound of `2^49` exported
certificates a kind, the honest prover's claim of that many steps from the first state to the
application's last state, on every choice of lattice layouts. The extraction that
`V1RIdealApplicationSound` asks for exists for this claim: the application's 66 witnesses with
the rest put in. -/
def V1RIdealApplicationNonVacuous : Prop :=
  AtDeployed V1RIdealApplicationNonVacuousAt

theorem v1RIdealApplicationNonVacuous : V1RIdealApplicationNonVacuous := fun _ _ =>
  v1RIdealApplicationNonVacuousAt _ _ _

example (params : List ℕ) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)) (T : V1Tags)
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (rScheme 9 nine_children params seed circuits chainApp.block T
          (rIdealSides 9 params seed circuits chainApp.block T)
          (rIdealLays chainApp.block.fields) words).types
        (Slots (rSteps 9 nine_children params seed circuits chainApp.block T
            (rIdealSides 9 params seed circuits chainApp.block T)
            (rIdealLays chainApp.block.fields) words).shape.AccWitness ×
          (rScheme 9 nine_children params seed circuits chainApp.block T
            (rIdealSides 9 params seed circuits chainApp.block T)
            (rIdealLays chainApp.block.fields) words).IdealFinal)))
    (n : ℕ) (hA : A.QueryBound n) (hn : n ≤ 2 ^ 64) : True :=
  (fun _ => trivial) (v1RIdealSoundAt params seed T circuits chainApp.block
    (rIdealLays chainApp.block.fields) words rStepFits_chain.1.1 A n hA hn (fun _ => 2 ^ 49)
    fun _ => le_rfl)

end ProtogaLattice.Tests.TwoSlotRIdealRun

#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.rIdeal_light
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.rIdeal_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.rIdealStep_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.rIdealStep_ranged
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.rIdealStep_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.rIdealRestFits
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealSoundAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealSound
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealNonVacuous
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealApplicationSoundAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealApplicationSound
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealApplicationNonVacuousAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealRun.v1RIdealApplicationNonVacuous
