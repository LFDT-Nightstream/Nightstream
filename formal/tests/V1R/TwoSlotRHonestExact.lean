import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRHonestExtract
import tests.V1R.TwoSlotRExplicitTen

/-!
# Variant R at its sizes: the extractor returns the honest run

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". `V1RIdealHonestRun` (`tests.V1R.TwoSlotRHonest`) leaves two outcomes of the
extractor on the honest claim: the honest run or a collision of a fixed sponge. This file
excludes the collision for a computation that returns the same honest claim and has also
recomputed the fresh commitment of every certificate that the prover holds on its way. Each
`def … : Prop` states one claim, and the `theorem` after it proves it from the library
(`VariantR.ideal_honest_explicit`).

* `rIdealHonestExact_at`: the claim at any number of children, given the sizes of its refresh
  circuit and that the reference block fits after it.
* `V1RIdealHonestExact`: **with 9 children, the extractor returns the honest run of 66 steps
  itself on all but a `2^-54` share of the permutations**, for a computation of at most
  6,681,329,932,689 queries.
* `V1RIdealHonestExactTen`: the same with 10 children.

The query count. The computation of `V1RIdealHonest` makes at most 6,644,395,846,137 queries.
This one makes at most 36,934,086,552 more: 279,803,686 (`rCommitCalls`) for each of the two
kinds at each of the 66 states of the prover.
-/

namespace ProtogaLattice.Tests.TwoSlotRHonestExact

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Code
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepIdealCount
  ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRProverExplicit ProtogaLattice.Tests.TwoSlotRHonest
open ProtogaLattice.Params.TwoSlot (limit digitRange)
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The honest run on the reference block, at any number of children -/

section Reference

variable (children : ℕ) (hK : children + 1 < 2 ^ 32)
  (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
  (params : List ℕ) (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (T : V1Tags) {row col : ℕ} (hrow : 4 + 4 + rows = row)
  (hcol : 1 + 4 + 4 + fin = col)

local notation "𝐋" => rSpanLays 126071 col chainApp.block.fields
local notation "𝐅" => rSpanLays 126071 (1 + 4 + 4 + fin) chainApp.block.fields
local notation "𝐈" => rIdealSides children params seed circuits chainApp.block T

include fitsK hrow hcol in
open Classical in
set_option maxRecDepth 100000 in
/-- **The extractor returns the honest run itself**: for the run of `rIdealHonest_at` and every
choice of lattice layouts, one computation of at most 6,681,329,932,689 queries returns the
honest claim of 66 steps on every permutation, the ideal final verifier accepts it on every
permutation, and on its trace the extractor returns the list of the run's own witnesses on all
but an `rIdealError` share of the permutations, below `2^-54`. At any number of children whose
honest bound fits its digits, when the reference block fits after the ideal refresh circuit's
`rows` rows and `fin` columns. -/
theorem rIdealHonestExact_at
    (hrows : (rRows (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits chainApp.block .refresh)
      (rTags children params seed circuits chainApp.block T) (𝐈 .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin)
    (fits : RStepFits row col chainApp.block chainApp.block.fields) :
    let X := rSteps children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let R := rScheme children hK params seed circuits chainApp.block T 𝐈 𝐋 words
    let L := rIdealLayout children hK params seed circuits chainApp.block T 𝐋 words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.scheme.ValidRun z0 ωs ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6681329932689 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt children hK params seed circuits chainApp.block T 𝐋 words σ lat z0
              ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ))) ∧
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.idealExtractionOf L rStepCode (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField)
                fun _ => 2 ^ 49)).trace (answer σ))
              (A.run (answer σ)) ≠ .history ωs} : ℝ) ≤
          ((rIdealError (2 ^ 49) (2 ^ 49)
            (6681329932689 + rIdealCalls (2 ^ 49) (2 ^ 49)) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
        rIdealError (2 ^ 49) (2 ^ 49) (6681329932689 + rIdealCalls (2 ^ 49) (2 ^ 49)) <
          1 / 2 ^ 54 := by
  subst hrow hcol
  intro X R L
  obtain ⟨z0, ωs, hlen, hrun, -⟩ := rIdealExplicitNonVacuous_at children hK fitsK params
    seed circuits words T rfl rfl hrows hend hle hfin fits id (n := 66) (by norm_num)
  obtain _ | ⟨ω, ωs⟩ := ωs
  · simp at hlen
  refine ⟨z0, ω :: ωs, hlen, hrun, fun lat => ?_⟩
  obtain ⟨A, hA, hσ⟩ := R.exists_honest_adversary (fun O => R.honestCertifier O rStepCode)
    (rComputes_startAcc children hK params seed circuits chainApp.block T _ 𝐅 words)
    (rComputes_certifier children hK params seed circuits chainApp.block T _ 𝐅 words)
    (X.prover lat)
    (rIdealLayoutWith children hK params seed circuits chainApp.block T 𝐅 words)
    (rComputes_baseCert children hK params seed circuits chainApp.block T _ 𝐅 words)
    (fun kind => le_of_eq (rCommitCalls _ (rKindTags T kind)).1) rStepCode z0 ω ωs
  have hA' : A.QueryBound 6681329932689 := hA.mono (by rw [hlen])
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * (X.b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  have hl := rIdeal_light children hK params seed circuits chainApp.block T
  have fitsL : RStepFits (4 + 4 + 120270) 126071 chainApp.block chainApp.block.fields :=
    fits.mono (by omega) (by omega)
  have hread : ∀ kind, R.StepReadsWith kind
      (fun C => rIdealLayoutWith children hK params seed circuits chainApp.block T 𝐅 words C
        kind) (L kind) := fun kind => by
    refine idealStep_reads_with (rTwoSlot children params seed circuits chainApp.block) rColumns
      (rFolds children hK params seed circuits chainApp.block) 𝐅 words (rVerifierStep T)
      (rSystems children hK params seed circuits chainApp.block T 𝐈 𝐅 words) Nat.one_pos rfl
      cap_lt (rCompiled_towerCoords rBaseSystem T) kind ?_ ?_ _
    · cases kind
      · exact le_of_eq_of_le
          (congrArg (fun n => 4 + 4 + n + chainApp.block.rows.length) hl.2) fitsL.1
      · exact le_of_eq_of_le
          (congrArg (fun n => 4 + 4 + n + chainApp.block.rows.length) hrows) fits.1
    · cases kind
      · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + chainApp.block.k) hl.1)
          fitsL.2.1
      · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + chainApp.block.k) hend)
          fits.2.1
  have hdist : HasDist (rStepCode.words : Set (Fin (2 ^ 25) → ZMod Q)) (2 ^ 25 - 2 ^ 21 + 1) := by
    rw [rStepCode, ReedSolomon.words_code]
    exact ReedSolomon.hasDist_words rStepPoints_injective
  have short : (ω :: ωs).length < Q := by rw [hlen, Params.v1Modulus_eq]; norm_num
  have hfl : ∀ kind, ((rScheme children hK params seed circuits chainApp.block T 𝐈 𝐅
      words).steps kind).fresh.leafRoot ∈ rRoots T := fun _ => by
    simp [rRoots, rScheme_steps, rCompiled, rKindTags]
  have hfn : ∀ kind, ((rScheme children hK params seed circuits chainApp.block T 𝐈 𝐅
      words).steps kind).fresh.nodeRoot ∈ rRoots T := fun _ => by
    simp [rRoots, rScheme_steps, rCompiled, rKindTags]
  have hal : ∀ kind, ((rScheme children hK params seed circuits chainApp.block T 𝐈 𝐅
      words).steps kind).acc.leafRoot ∈ rRoots T := fun _ => by
    simp [rRoots, rScheme_steps, rCompiled, rKindTags]
  have han : ∀ kind, ((rScheme children hK params seed circuits chainApp.block T 𝐈 𝐅
      words).steps kind).acc.nodeRoot ∈ rRoots T := fun _ => by
    simp [rRoots, rScheme_steps, rCompiled, rKindTags]
  have hlast : ∀ kind, (afterFolds 64 65).depths.get kind +
      (if kind = (afterFolds 64 65).previous then 1 else 0) ≤ 1 := by
    intro kind
    cases kind <;> decide
  have h := R.ideal_honest_explicit (rd := L) (roots := rRoots T) hq h5 le_rfl (le_refl 2)
    Params.nega64ChallengeSet hC hT le_rfl fitsK lat
    (rIdealStep_complete_with children hK params seed circuits chainApp.block T hrows hend hle
      hfin chainApp.block.fields words fits)
    (rSteps_compiles children hK params seed circuits chainApp.block T _ 𝐅 words)
    (fun _ => rfl)
    (fun kind =>
      (rSystems_degree children hK params seed circuits chainApp.block T _ 𝐅 words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) cap_lt hread
    (rScheme_stepSound children hK params seed circuits chainApp.block T _ 𝐅 words)
    hfl hfn hal han
    (fun _ => by show 0 < 4; norm_num) (fun _ => by show 4 ≤ 12; norm_num)
    (fun _ => by show 0 < 4; norm_num) (fun _ => by show 4 ≤ 12; norm_num) (by norm_num)
    (fun _ => by show 0 < 4; norm_num) (fun _ => by show 0 < 164; norm_num) hdist
    (fun _ => by show 15728640 < 2 ^ 25 - 2 ^ 21 + 1; norm_num) ω ωs hrun short
    (by rw [hlen]; exact hlast) hA' (fun _ => 2 ^ 49)
    (fun kind => refreshCount_run kind (by rw [hlen]; norm_num)) (fun σ => (hσ σ).1)
    fun σ => (hσ σ).2
  rw [rScheme_idealCalls] at h
  have hN : 6681329932689 + rIdealCalls (2 ^ 49) (2 ^ 49) ≤ 2 ^ 128 := by
    norm_num [rIdealCalls]
  exact ⟨A, hA', fun σ => ⟨(hσ σ).1, h.1 σ⟩,
    h.2.trans (mul_le_mul_of_nonneg_right
      (rScheme_idealError_le children hK params seed circuits chainApp.block T _ 𝐅 words
        (fun _ => 2 ^ 49) hN) (Nat.cast_nonneg _)),
    lt_of_le_of_lt (rIdealError_mono le_rfl le_rfl (Nat.add_le_add_right (by norm_num) _))
      rIdealError_values.2.1⟩

end Reference

/-! ## The claim with 9 children -/

open Classical in
/-- The statement of `V1RIdealHonestExact` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestExactAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let R := rScheme 9 nine_children params seed circuits chainApp.block T
      (rIdealSides 9 params seed circuits chainApp.block T)
      (rIdealLays chainApp.block.fields) words
    let L := rIdealLayout 9 nine_children params seed circuits chainApp.block T
      (rIdealLays chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.scheme.ValidRun z0 ωs ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6681329932689 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt 9 nine_children params seed circuits chainApp.block T
              (rIdealLays chainApp.block.fields) words σ lat z0 ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ))) ∧
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.idealExtractionOf L rStepCode (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField)
                fun _ => 2 ^ 49)).trace (answer σ))
              (A.run (answer σ)) ≠ .history ωs} : ℝ) ≤
          ((rIdealError (2 ^ 49) (2 ^ 49)
            (6681329932689 + rIdealCalls (2 ^ 49) (2 ^ 49)) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
        rIdealError (2 ^ 49) (2 ^ 49) (6681329932689 + rIdealCalls (2 ^ 49) (2 ^ 49)) <
          1 / 2 ^ 54

open Classical in

theorem v1RIdealHonestExactAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestExactAt params seed T :=
  fun circuits words =>
    rIdealHonestExact_at 9 nine_children Params.TwoSlot.fits_nine params seed circuits words T
      rfl rfl (rIdeal_refresh params seed circuits chainApp.block T).2
      (rIdeal_refresh params seed circuits chainApp.block T).1 (by norm_num) (by norm_num)
      rIdealFits_chain

/-- **`V1RIdealSound` at an honest adversary: the extractor returns the honest run itself on all
but a `2^-54` share of the permutations.** For every base list, seed, circuits and lane words,
at the deployed words and tags (`rWords`, `rCertTags`) there are an initial state `z0` and the
witnesses `ωs` of a valid run of 66 steps of the reference application, with nine children,
such that for every choice of lattice layouts there is one computation `A` for which

* `A` makes at most 6,681,329,932,689 queries;
* on every permutation `σ` it returns the honest claim of that run, with the final proof
  `rProveIdeal` on `σ`, and the ideal final verifier accepts that claim at the bound of `2^49`
  exported certificates a kind;
* the permutations on which the extractor of `V1RIdealSound`, on the trace of `A` and the
  verifier, returns anything other than the list `ωs` are at most an `rIdealError` share at the
  queries of `A` and the verifier, which is below `2^-54`.

What is excluded. On the counted permutations the outcome is `.history ωs`, so it is not a
collision of a fixed sponge and not another run. `V1RIdealHonestRun` left the collision open.

Which adversary. `A` is not the computation of `V1RIdealHonest`. It returns the same claim
and, for each of the 66 states of the honest prover and each kind, also recomputes leaf by leaf
(`SpongeTree.commitM`) the fresh commitment of the certificate that the state holds for that
kind: 36,934,086,552 queries more than the 6,644,395,846,137 of `V1RIdealHonest`. With those
queries in its trace, the fresh words that the extractor reads under an honest fresh root are
the honest codewords (`CompiledStep.readFresh_freshCommit`), so the assignments it decodes are
the honest prover's. No theorem here states the same of a computation of the honest claim whose
trace does not hold those calls.

Which permutations. The share is that of `card_le_idealError`: the permutations with the bad
event of a kind's checked certificates (`CompiledStep.PicksFirstBad`), the event that
`V1RIdealSound` counts.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonestExact : Prop :=
  AtDeployed V1RIdealHonestExactAt

theorem v1RIdealHonestExact : V1RIdealHonestExact := fun _ _ =>
  v1RIdealHonestExactAt _ _ _

/-! ## The claim with 10 children -/

open Classical in
/-- The statement of `V1RIdealHonestExactTen` at a parameter list, a seed and any five tags. -/
def V1RIdealHonestExactTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)),
    let X := rSteps 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let R := rScheme 10 ten_children params seed circuits chainApp.block T
      (rIdealSides 10 params seed circuits chainApp.block T)
      (rIdealLaysTen chainApp.block.fields) words
    let L := rIdealLayout 10 ten_children params seed circuits chainApp.block T
      (rIdealLaysTen chainApp.block.fields) words
    ∃ (z0 : X.shape.State) (ωs : List X.shape.Witness),
      ωs.length = 66 ∧ R.scheme.ValidRun z0 ωs ∧
      ∀ lat : ∀ kind, X.Layout kind,
      ∃ A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        A.QueryBound 6681329932689 ∧
        (∀ σ : Perm (Block (ZMod Q) 12 4),
          A.run (answer σ) = ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
            rProveIdealAt 10 ten_children params seed circuits chainApp.block T
              (rIdealLaysTen chainApp.block.fields) words σ lat z0 ωs⟩ ∧
          R.IdealAccepts σ (fun _ => 2 ^ 49) (A.run (answer σ))) ∧
        (#{σ : Perm (Block (ZMod Q) 12 4) |
            R.idealExtractionOf L rStepCode (rStepCorrector RField)
              ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField)
                fun _ => 2 ^ 49)).trace (answer σ))
              (A.run (answer σ)) ≠ .history ωs} : ℝ) ≤
          ((rIdealError (2 ^ 49) (2 ^ 49)
            (6681329932689 + rIdealCalls (2 ^ 49) (2 ^ 49)) : ℚ) : ℝ) *
            (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
        rIdealError (2 ^ 49) (2 ^ 49) (6681329932689 + rIdealCalls (2 ^ 49) (2 ^ 49)) <
          1 / 2 ^ 54

open Classical in

theorem v1RIdealHonestExactTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealHonestExactTenAt params seed T :=
  fun circuits words =>
    rIdealHonestExact_at 10 ten_children Params.TwoSlot.fits_ten params seed circuits words T
      rfl rfl (rIdeal_refresh_ten params seed circuits chainApp.block T).2
      (rIdeal_refresh_ten params seed circuits chainApp.block T).1 (by norm_num) (by norm_num)
      rIdealFits_chain_ten

/-- **`V1RIdealSoundTen` at an honest adversary: the extractor returns the honest run itself on all
but a `2^-54` share of the permutations.** For every base list, seed, circuits and lane words,
at the deployed words and tags (`rWords`, `rCertTags`) there are an initial state `z0` and the
witnesses `ωs` of a valid run of 66 steps of the reference application, with ten children,
such that for every choice of lattice layouts there is one computation `A` for which

* `A` makes at most 6,681,329,932,689 queries;
* on every permutation `σ` it returns the honest claim of that run, with the final proof
  `rProveIdeal` on `σ`, and the ideal final verifier accepts that claim at the bound of `2^49`
  exported certificates a kind;
* the permutations on which the extractor of `V1RIdealSoundTen`, on the trace of `A` and the
  verifier, returns anything other than the list `ωs` are at most an `rIdealError` share at the
  queries of `A` and the verifier, which is below `2^-54`.

What is excluded. On the counted permutations the outcome is `.history ωs`, so it is not a
collision of a fixed sponge and not another run. `V1RIdealHonestRunTen` left the collision open.

Which adversary. `A` is not the computation of `V1RIdealHonestTen`. It returns the same claim
and, for each of the 66 states of the honest prover and each kind, also recomputes leaf by leaf
(`SpongeTree.commitM`) the fresh commitment of the certificate that the state holds for that
kind: 36,934,086,552 queries more than the 6,644,395,846,137 of `V1RIdealHonestTen`. With those
queries in its trace, the fresh words that the extractor reads under an honest fresh root are
the honest codewords (`CompiledStep.readFresh_freshCommit`), so the assignments it decodes are
the honest prover's. No theorem here states the same of a computation of the honest claim whose
trace does not hold those calls.

Which permutations. The share is that of `card_le_idealError`: the permutations with the bad
event of a kind's checked certificates (`CompiledStep.PicksFirstBad`), the event that
`V1RIdealSound` counts.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealHonestExactTen : Prop :=
  AtDeployed V1RIdealHonestExactTenAt

theorem v1RIdealHonestExactTen : V1RIdealHonestExactTen := fun _ _ =>
  v1RIdealHonestExactTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRHonestExact

#audit_axioms ProtogaLattice.Tests.TwoSlotRHonestExact.rIdealHonestExact_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonestExact.v1RIdealHonestExactAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonestExact.v1RIdealHonestExact
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonestExact.v1RIdealHonestExactTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRHonestExact.v1RIdealHonestExactTen
