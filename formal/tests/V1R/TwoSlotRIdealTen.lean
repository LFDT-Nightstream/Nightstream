import tests.V1R.RStepCountTen
import tests.V1R.TwoSlotRIdealRun

/-!
# The ideal scheme of variant R with 10 children, over the ideal step circuits

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". The claims of `tests.V1R.TwoSlotRIdealRun` at 10 children a refresh, the
other supported count (`Params.TwoSlot.fits_ten`). The ideal step circuits are `rSteps` at
`rIdealSides`: the refresh circuit exports the statement of a certificate and runs no compiled
verifier. The ideal final verifier is given the certificates and checks them on the permutation
that the bound counts. Each `def … : Prop` states one claim, and the `theorem` after it proves
it from the library.

Two permutations appear. The step circuits, the state hash and the pending, accumulator and
export digests use DR-008's fixed Poseidon2 sponge. The certificates' transcript and trees call
a permutation `σ`, uniform among the permutations of the sponge's states, which the adversary
queries forward and backward.

What the tenth child changes is the refresh circuit alone: 19,806 more columns and 18,592 more
rows (`rIdealTen_growth`). The error `rIdealError` and the verifier's calls `rIdealCalls` read
the compiled steps and the export bounds, not the number of children, so the bound below
`2^-54`, its tightness (`rIdealError_values`) and its reach (`refreshCount_run`) are those with
9 children.

* `rIdeal_refresh_ten`: the ideal refresh circuit with 10 children ends at column 350,607 with
  332,893 rows.
* `rIdealTen_growth`: the first row and column of the rest block in the refresh circuit with
  10 children, 332,901 and 350,616, and their distance from those with 9 children. The
  application's block is in the light circuit, from row 120,278 and column 126,071.
* `rIdealLaysTen`, `rIdealRestFits_ten`: the span layouts, and the refresh circuit holds the
  rest block.
* `V1RIdealSoundTen`: **knowledge soundness of the ideal scheme of variant R with 10 children,
  at most a `2^-54` share of the permutations**, with no hypothesis on a step circuit.
* `V1RIdealCompleteTen`: **the ideal final verifier accepts the honest prover on every function
  on the sponge's states.**
* `V1RIdealNonVacuousTen`: the reference block fits, and on every permutation the ideal final
  verifier accepts at the bound `2^49` the honest claim of a run on the schedule of `n` steps, for
  every `n ≤ 65 · 2^49`. -/

namespace ProtogaLattice.Tests.TwoSlotRIdealTen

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
  ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The sizes with 10 children -/

/-- The ideal refresh circuit's columns with 10 children end at 350,607, and it has 332,893
rows. -/
theorem rIdeal_refresh_ten (params : List ℕ) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags) :
    rEnd (rFolds 10 ten_children params seed circuits B .refresh)
        (rTags 10 params seed circuits B T) (rIdealSides 10 params seed circuits B T .refresh) =
        350607 ∧
      (rRows (rFolds 10 ten_children params seed circuits B .refresh)
        (rTags 10 params seed circuits B T)
        (rIdealSides 10 params seed circuits B T .refresh)).length = 332893 :=
  idealRefresh_end_ten (rTwoSlot 10 params seed circuits B) rColumns rfl ten_children cap_lt rfl
    rfl rfl _

/-- **The rest block of the ideal refresh circuit with 10 children starts at row 332,901 and
column 350,616**: the 8 link rows and the refresh circuit's 332,893 rows, and the constant's
column, the 8 public ones and the refresh circuit's 350,607. They are 18,592 rows and 19,806
columns past those with 9 children, 314,309 and 330,810, the growth of the deployed circuits.
No block of the application starts there: it is in the light circuit, from row 120,278 and
column 126,071 (`paper/decisions/DR-046-application-free-refresh.md`). -/
theorem rIdealTen_growth :
    4 + 4 + 332893 = 332901 ∧ 1 + 4 + 4 + 350607 = 350616 ∧
      314309 + 18592 = 332901 ∧ 330810 + 19806 = 350616 := by
  norm_num

/-- The span layouts of the ideal circuits with 10 children: the light kind's from column
126,071 with the block's spans, and the refresh kind's from column 350,616 with none. -/
def rIdealLaysTen (spans : List Span) : Slots (LaneLayoutC 21 (2 ^ 20) 64) :=
  rSpanLays 126071 350616 spans

/-- The ideal refresh circuit with 10 children holds the rest block. -/
theorem rIdealRestFits_ten : RRestFits 332893 350607 := by
  unfold RRestFits spanElements spanLanes
  exact ⟨by norm_num, by norm_num, by decide⟩

/-! ## The claims with 10 children -/

open Classical in
/-- The statement of `V1RIdealSoundTen` at a parameter list, a seed and any five tags. -/
def V1RIdealSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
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

theorem v1RIdealSoundTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealSoundTenAt params seed T := by
  intro circuits B lays words hR X R L A n hA hn bound hb
  have sound := fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
    (rIdeal_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind
  have ranged := rIdealStep_ranged 10 ten_children params seed circuits B T lays words
  have h := rIdeal_sound 10 ten_children params seed circuits B T _ lays words L sound ranged A
    hA hn bound hb
  exact ⟨h.1, h.2, fun ε hcol => rIdeal_history 10 ten_children params seed circuits B T _ lays
    words L sound ranged A hA hn bound hb hcol⟩

/-- **Knowledge soundness of the ideal scheme of variant R with 10 children**, in the random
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
  of steps, certificates or children; the verifier's own calls enter it (`rIdealCalls`);
* for every `ε` that bounds the share on which the verifier accepts and the extractor returns
  such a collision, the share on which the verifier accepts and the extractor does not return
  the witnesses of a run on the schedule is at most `rIdealError + ε`.

The value of the bound and its reach are `rIdealError_values` and `refreshCount_run`, which do
not read the number of children. At `2^64` queries the bound is above `2^-55` at every export
bound and above `2^-54` at `2^50` exported certificates a kind: these are values of the bound,
and no attack is shown. `2^49` a kind cover every run of at most `65 · 2^49` steps, and so every
adversary that exports up to `2^49` certificates a kind. The reference computation of the honest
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
def V1RIdealSoundTen : Prop :=
  AtDeployed V1RIdealSoundTenAt

theorem v1RIdealSoundTen : V1RIdealSoundTen := fun _ _ =>
  v1RIdealSoundTenAt _ _ _

/-- The statement of `V1RIdealCompleteTen` at a parameter list, a seed and any five tags. -/
def V1RIdealCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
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
      R.ScheduledRun base z0 ωs → ωs.length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) →
        R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          R.proveIdeal (X.prover lat) (R.certifier O rStepCode) L O z0 ωs⟩

theorem v1RIdealCompleteTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealCompleteTenAt params seed T :=
  fun circuits B spans words fits O lat z0 ωs valid short bound hbound =>
    (rScheme_run 10 ten_children params seed circuits B T _ (rIdealLaysTen spans) words
      Params.TwoSlot.fits_ten O lat _
      (rIdealStep_complete 10 ten_children params seed circuits B T
        (rIdeal_refresh_ten params seed circuits B T).2
        (rIdeal_refresh_ten params seed circuits B T).1
        rIdealRestFits_ten spans words fits O) z0 ωs valid short).2 bound hbound

/-- **The ideal final verifier of variant R with 10 children accepts the honest prover on every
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
def V1RIdealCompleteTen : Prop :=
  AtDeployed V1RIdealCompleteTenAt

theorem v1RIdealCompleteTen : V1RIdealCompleteTen := fun _ _ =>
  v1RIdealCompleteTenAt _ _ _

/-- The statement of `V1RIdealNonVacuousTen` at a parameter list, a seed and any five tags. -/
def V1RIdealNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (words : Slots (List ℕ)) (σ : Perm (Block (ZMod Q) 12 4)) (n : ℕ),
      n ≤ 65 * 2 ^ 49 →
      let X := rSteps 10 ten_children params seed circuits chainApp.block T
        (rIdealSides 10 params seed circuits chainApp.block T)
        (rIdealLaysTen chainApp.block.fields) words
      let R := rScheme 10 ten_children params seed circuits chainApp.block T
        (rIdealSides 10 params seed circuits chainApp.block T)
        (rIdealLaysTen chainApp.block.fields) words
      let L := rIdealLayout 10 ten_children params seed circuits chainApp.block T
        (rIdealLaysTen chainApp.block.fields) words
      ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
        ωs.length = n ∧ R.ScheduledRun base z0 ωs ∧ ∀ lat : ∀ kind, X.Layout kind,
          R.IdealAccepts σ (fun _ => 2 ^ 49) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            R.proveIdeal (X.prover lat) (R.certifier σ rStepCode) L σ z0 ωs⟩

theorem v1RIdealNonVacuousTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealNonVacuousTenAt params seed T := by
  refine ⟨rStepFits_chain.1, fun circuits words σ n hn => ?_⟩
  obtain ⟨ωs, hlen, hrun⟩ := exists_runOnSchedule
    (rScheme 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words) chainApp.witness
    (fun z => (chainApp.block_complete z).1) n fun _ => 0
  have hq : n < Q := lt_of_le_of_lt hn (by rw [Params.v1Modulus_eq]; norm_num)
  have h := fun lat => v1RIdealCompleteTenAt params seed T circuits chainApp.block chainApp.block.fields words
    rStepFits_chain.1 σ
    lat (fun _ => 0) ωs hrun
    (hlen ▸ hq) (fun _ => 2 ^ 49) fun kind => refreshCount_run kind (hlen ▸ hn)
  exact ⟨_, ωs, hlen, hrun, h⟩

/-- **The hypotheses of `V1RIdealSoundTen` hold together and its acceptance event is not empty.**
The reference block fits the ideal circuits on its `field` spans from row 120,278 and column
126,071, and for every base list, seed, circuits and lane words, at the deployed words and tags
(`rWords`, `rCertTags`), every permutation `σ` of the sponge's states and every `n ≤ 65 · 2^49`, the
ideal final verifier of variant R with 10 children accepts on `σ`, at the bound of `2^49` exported
certificates a kind, the claim of the honest prover of `V1RIdealCompleteTen` for a run on the
schedule of `n` steps, which the statement names with its initial state and witnesses, on every
choice of lattice layouts.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealNonVacuousTen : Prop :=
  AtDeployed V1RIdealNonVacuousTenAt

theorem v1RIdealNonVacuousTen : V1RIdealNonVacuousTen := fun _ _ =>
  v1RIdealNonVacuousTenAt _ _ _

example (params : List ℕ) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (words : Slots (List ℕ)) (T : V1Tags)
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (rScheme 10 ten_children params seed circuits chainApp.block T
          (rIdealSides 10 params seed circuits chainApp.block T)
          (rIdealLaysTen chainApp.block.fields) words).types
        (Slots (rSteps 10 ten_children params seed circuits chainApp.block T
            (rIdealSides 10 params seed circuits chainApp.block T)
            (rIdealLaysTen chainApp.block.fields) words).shape.AccWitness ×
          (rScheme 10 ten_children params seed circuits chainApp.block T
            (rIdealSides 10 params seed circuits chainApp.block T)
            (rIdealLaysTen chainApp.block.fields) words).IdealFinal)))
    (n : ℕ) (hA : A.QueryBound n) (hn : n ≤ 2 ^ 64) : True :=
  (fun _ => trivial) (v1RIdealSoundTenAt params seed T circuits chainApp.block
    (rIdealLaysTen chainApp.block.fields) words rStepFits_chain.1.1 A n hA hn
    (fun _ => 2 ^ 49) fun _ => le_rfl)

end ProtogaLattice.Tests.TwoSlotRIdealTen

#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.rIdeal_refresh_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.rIdealTen_growth
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.rIdealRestFits_ten
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.v1RIdealSoundTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.v1RIdealSoundTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.v1RIdealCompleteTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.v1RIdealCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.v1RIdealNonVacuousTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdealTen.v1RIdealNonVacuousTen
