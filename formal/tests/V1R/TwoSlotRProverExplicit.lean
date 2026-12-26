import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepExplicit
import tests.V1R.TwoSlotRIdealRun
import tests.Meta.ExplicitAudit

/-!
# Variant R at its sizes: completeness for the honest prover as a function

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`V1RComplete` and `V1RIdealComplete` accept an honest prover whose certificates and refresh
witness columns are chosen among those that exist. The claims here are for a prover that is
written out: every certificate is the output of `CompiledStep.prove`, and a refresh circuit's
witness columns are those of the certificate of its fold. Each `def … : Prop` states one claim,
and the `theorem` after it proves it from the library.

* `rNodes_injective`: the nodes `0, …, 34` of the round messages are distinct in `RField`.
* `rProver_encoder`: **the encoder that the prover runs.** The base code's is Lagrange
  interpolation from the first `2^21` of the points `2^j` to all `2^25`; the step's is its
  extension to `RField`, read on the cube.
* `rBaseOlds`, `rBase_proved`, `rBaseCert`, `rBaseCert_verified`: the certificate of the base
  step as the output of `CompiledStep.prove` on the zero inputs, accepted on every function `O`.
* `rDeployedLayoutWith`, `rDeployed_complete_with`, `rIdealLayoutWith`,
  `rIdealStep_complete_with`: each kind's layout from given certificates, and its completeness.
* `rScheme_runWith`, `rScheme_idealRunWith`: both final verifiers accept the prover as a
  function, at any number of children whose honest bound fits its digits.
* `rProveAt`, `rProveIdealAt`, `rCompleteExplicit_at`, `rIdealCompleteExplicit_at`: the prover
  as a function and both final verifiers' acceptance of it, at any number of children with the
  sizes of its refresh circuit.
* `rProve`, `V1RCompleteExplicit`: **completeness of deployed variant R with 9 children on
  Poseidon2 for the prover `rProve`.**
* `rProveIdeal`, `V1RIdealCompleteExplicit`: **the ideal final verifier with 9 children accepts
  the prover `rProveIdeal` on every function on the sponge's states.**

Nothing is left chosen. The step's code is `LinearCode.extendOnCube`, the extension encoder read
on the cube with no decoder (`rProver_encoder`), so the audits below pass with no definition of
this package exempted. The audits walk through Mathlib and the toolchain. They find that the
provers decide by the excluded middle inside Mathlib's `Finsupp.single`, `Finsupp.zipWith` and
`Finsupp.onFinsetSupport` alone, which decide whether two exponents are equal and whether a
coefficient is zero, and that list is pinned below. They also pin that the provers of
`V1RComplete` and `V1RIdealComplete` are refused, and that `LinearCode.extend`, which the step
no longer holds, is refused for its decoder.
-/

namespace ProtogaLattice.Tests.TwoSlotRProverExplicit

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepIdealCount
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdealRun
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The round nodes and the encoder -/

/-- **The nodes `0, …, 34` of the round messages are distinct in `RField`**: the step's round
degree is 34 and the field has characteristic `q`. -/
theorem rNodes_injective {κ : ℕ} (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) (T : V1Tags) :
    Function.Injective fun j : Fin ((rCompiled S T).step.roundDegree + 1) => (j.val : RField) := by
  have : CharP RField Q :=
    charP_of_injective_algebraMap (algebraMap (ZMod Q) RField).injective Q
  have hd : (rCompiled S T).step.roundDegree = 34 := rfl
  have hQ : (rCompiled S T).step.roundDegree + 1 ≤ Q := by
    rw [hd]
    norm_num [Params.v1Modulus]
  intro a b h
  exact Fin.ext (CharP.natCast_injOn_Iio RField Q (lt_of_lt_of_le a.2 hQ)
    (lt_of_lt_of_le b.2 hQ) h)

/-- The Reed-Solomon encoder on the points `x` is Lagrange's formula from the first `k` points. -/
theorem code_enc_apply {F : Type*} [Field F] [DecidableEq F] {n k : ℕ} (x : Fin n → F)
    (hx : Function.Injective x) (hk : k ≤ n) (m : Fin k → F) (j : Fin n) :
    (Code.ReedSolomon.code x hx hk).enc m j =
      Code.ReedSolomon.lagrangeAt (fun s : Fin k => x (Fin.castLE hk s)) univ m (x j) :=
  rfl

/-- The extension of a code of length `2^ν`, read on the cube, sends a message to the
combination of the base codewords of the unit messages. -/
theorem onCube_extend_encode {F K : Type*} [Field F] [Field K] [Algebra F K] {k ν : ℕ}
    (C : Code.LinearCode F k (2 ^ ν)) (w : Fin k → K) (b : Fin ν → Bool) :
    (C.extend K).onCube.encode w b =
      ∑ i, w i * algebraMap F K (C.enc (Pi.single i 1) (binEquiv ν b)) :=
  rfl

/-- **The encoder that the prover runs.** The base code `rStepCode` sends a message of `2^21`
elements to the values at the `2^25` points `2^j` of the polynomial that has the message at the
first `2^21` of them, by Lagrange's formula. The step's code sends a message over `RField` to
the combination of the base codewords of the unit messages, read on the cube `{0,1}^25`. -/
theorem rProver_encoder {κ : ℕ} (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) (T : V1Tags) :
    (∀ (m : Fin (2 ^ 21) → ZMod Q) (j : Fin (2 ^ 25)),
      rStepCode.enc m j = Code.ReedSolomon.lagrangeAt
        (fun s : Fin (2 ^ 21) => (2 : ZMod Q) ^ (s : ℕ)) univ m (2 ^ (j : ℕ))) ∧
      ∀ (w : Fin (2 ^ 21) → RField) (b : Fin 25 → Bool),
        (rCompiled S T).step.code.encode w b =
          ∑ i, w i *
            algebraMap (ZMod Q) RField (rStepCode.enc (Pi.single i 1) (binEquiv 25 b)) := by
  refine ⟨fun m j => code_enc_apply _ rStepPoints_injective _ m j, fun w b => ?_⟩
  rw [rCompiled_code]
  exact onCube_extend_encode rStepCode w b

/-! ## The certificate of the base step -/

section Instance

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- The old accumulator of the base step on `O`: the commitment to the zero word and the dummy
claim of the system with no equation. -/
noncomputable def rBaseOlds (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    Fin 1 → AccInstance (rVerifierStep T).acc.Digest RField (6 + 20) (4 + 4) 25 :=
  fun _ => ⟨treeCommit (rVerifierStep T).acc O (rVerifierStep T).accHeight
    (rVerifierStep T).coords (0 : (Fin 25 → Bool) → RField), dummyClaim rBaseSystem⟩

/-- **The verifier of `rVerifierStep` accepts on `O` what `CompiledStep.prove` outputs for the
base step**: the zero public inputs and witnesses, which satisfy the system with no equation,
and the old accumulator `rBaseOlds` with the dummy witness. -/
theorem rBase_proved (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    (rVerifierStep T).AcceptsOn O
      ((rVerifierStep T).honestStatement O rStepCode 0 0 (rBaseOlds T O))
      ((rVerifierStep T).prove O rStepCode 0 0 (rBaseOlds T O) fun _ => dummyWitness).1
      ((rVerifierStep T).prove O rStepCode 0 0 (rBaseOlds T O) fun _ => dummyWitness).2.1 :=
  ((rVerifierStep T).prove_accepts O rStepCode (rCompiled_code rBaseSystem T)
    ((zero_system (l := 0) nofun nofun).1.trans_le (Nat.zero_le _))
    (rNodes_injective rBaseSystem T) (rCompiled_freshLeaves rBaseSystem T)
    (rCompiled_accLeaves rBaseSystem T) 0 0 (zero_system _ _).2 (rBaseOlds T O)
    (fun _ => dummyWitness) fun _ => accRelation_dummy _ _ _).1

/-- **The certificate of each kind for the base step, as a function of `O`**: the honest
statement of the zero public inputs and witnesses with the old accumulator `rBaseOlds`, and the
new accumulator and the proof that `CompiledStep.prove` outputs for them with the dummy witness,
read as a certificate of the kind's compiled step, at the kind's tags (`rKindTags`). -/
noncomputable def rBaseCert (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (kind : CircuitKind) : (𝐑).Cert kind :=
  let Z := rVerifierStep (rKindTags T kind)
  ⟨(Z.honestStatement O rStepCode 0 0 (rBaseOlds (rKindTags T kind) O)).onSystem _,
    (Z.prove O rStepCode 0 0 (rBaseOlds (rKindTags T kind) O) fun _ => dummyWitness).1,
    (Z.prove O rStepCode 0 0 (rBaseOlds (rKindTags T kind) O)
      fun _ => dummyWitness).2.1.onSystem _⟩

/-- **The compiled verifier of each kind accepts `rBaseCert` on `O`**, for every function `O` on
the sponge's states. -/
theorem rBaseCert_verified (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (kind : CircuitKind) :
    (𝐑).Verified O kind (rBaseCert children hK params seed circuits B T Ms lays words O kind) :=
  (acceptsOn_onSystem (Z := rVerifierStep (rKindTags T kind)) _
    (rSystems_dummy children hK params seed circuits B T Ms lays words kind) O
    _ _ _).mpr (rBase_proved (rKindTags T kind) O)

/-! ## The run -/

set_option maxRecDepth 100000 in
/-- The deployed final verifier accepts on `O` the prover as a function, at variant R's sizes:
for any number of children whose honest bound fits its digits, layouts that are complete when
given certificates that the compiled verifier accepts on `O`, and default certificates that it
accepts. -/
theorem rScheme_runWith (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) ((𝐑).Verified O))
    (hD : ∀ k, (𝐑).Verified O k (D k))
    (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).scheme.ValidRun z0 ωs) (short : ωs.length < Q) :
    (𝐑).RAccepts O ⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0,
      (𝐑).proveWith ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode) lay D O z0 ωs⟩ := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (𝐑).r_complete_explicit hq h5 le_rfl (le_refl 2) Params.nega64ChallengeSet hC hT le_rfl
    fits lat lay D hlay hD (rSteps_compiles children hK params seed circuits B T Ms lays words)
    rStepCode (fun _ => rfl)
    (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ωs valid short

set_option maxRecDepth 100000 in
/-- The ideal final verifier accepts on `O` the prover as a function with its certificates, at
variant R's sizes: for any number of children whose honest bound fits its digits, layouts that
are complete when given any certificates, and any default certificates. -/
theorem rScheme_idealRunWith (fits : limit children Params.TwoSlot.cap ≤ digitRange children)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, (𝐒).Layout kind)
    (lay : (∀ k, (𝐑).Cert k) → ∀ kind, (𝐑).Layout kind) (D : ∀ k, (𝐑).Cert k)
    (hlay : ∀ kind, (𝐑).StepCompleteWith kind (fun C => lay C kind) fun _ _ => True)
    (z0 : (𝐒).shape.State) (ωs : List (𝐒).shape.Witness)
    (valid : (𝐑).scheme.ValidRun z0 ωs) (short : ωs.length < Q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount (𝐒).cap kind (ωs.length - 1) ≤ bound kind) :
    (𝐑).IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl (𝐑).scheme.step z0,
      (𝐑).proveIdealWith ((𝐒).prover lat) ((𝐑).honestCertifier O rStepCode) lay D O z0 ωs⟩ := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hT : Params.nega64ChallengeSet.T * ((𝐒).b - 1) ≤ Params.TwoSlot.expansion := by
    rw [Params.nega64ChallengeSet_T]
    exact le_refl 128
  exact (𝐑).ideal_complete_explicit hq h5 le_rfl (le_refl 2) Params.nega64ChallengeSet hC hT
    le_rfl fits lat lay D (fun _ _ => True) hlay (fun _ _ _ => trivial) (fun _ => trivial)
    (rSteps_compiles children hK params seed circuits B T Ms lays words) rStepCode
    (fun _ => rfl)
    (fun kind => (rSystems_degree children hK params seed circuits B T Ms lays words kind).2)
    (fun kind => rNodes_injective _ (rKindTags T kind))
    (fun kind => rCompiled_freshLeaves _ (rKindTags T kind))
    (fun kind => rCompiled_accLeaves _ (rKindTags T kind)) (fun _ => rfl) z0 ωs valid short bound
    hbound

end Instance

/-! ## The layouts from given certificates -/

section Layouts

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)

local notation "𝐌" => rSideGadgets children params seed circuits B T
local notation "𝐈" => rIdealSides children params seed circuits B T

/-- **A kind's layout of the deployed scheme, from given certificates.** It is `rDeployedLayout`
with the refresh circuit's certificate columns holding the certificate `C k` of the kind `k`
that the fold refreshes (`certCols`). -/
noncomputable def rDeployedLayoutWith (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ))
    (C : ∀ k, (rScheme children hK params seed circuits B T 𝐌 lays words).Cert k)
    (kind : CircuitKind) :
    (rScheme children hK params seed circuits B T 𝐌 lays words).Layout kind :=
  rStepLayout (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐌
    lays words (rVerifierStep T) (rSystems children hK params seed circuits B T 𝐌 lays words)
    Nat.one_pos
    (certCols (rFolds children hK params seed circuits B) 𝐌 lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T 𝐌 lays words) Nat.one_pos C)
    kind

/-- **A kind's layout of the ideal scheme, from given certificates.** It is `rIdealLayout` with
the refresh circuit's opening columns holding what the certificate `C k` of the kind `k` that
the fold refreshes opens (`openCols`). -/
noncomputable def rIdealLayoutWith (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ))
    (C : ∀ k, (rScheme children hK params seed circuits B T 𝐈 lays words).Cert k)
    (kind : CircuitKind) :
    (rScheme children hK params seed circuits B T 𝐈 lays words).Layout kind :=
  rStepLayout (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐈
    lays words (rVerifierStep T) (rSystems children hK params seed circuits B T 𝐈 lays words)
    Nat.one_pos
    (openCols (rFolds children hK params seed circuits B) 𝐈 lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T 𝐈 lays words) Nat.one_pos C)
    kind

/-- On the span layouts of `rDeployed_complete`, each kind's deployed step circuit is complete
for the layouts `rDeployedLayoutWith` of certificates that the compiled verifier accepts on
Poseidon2, for every block that fits with its spans after the refresh circuit's `rows` rows and
`fin` columns. -/
theorem rDeployed_complete_with {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐌 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐌 .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin) (spans : List Span) (words : Slots (List ℕ))
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) B spans) (kind : CircuitKind) :
    (rScheme children hK params seed circuits B T 𝐌 (rSpanLays 126071 (1 + 4 + 4 + fin) spans)
        words).StepCompleteWith kind
      (fun C => rDeployedLayoutWith children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words C kind)
      ((rScheme children hK params seed circuits B T 𝐌
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Verified (Duplex.poseidonZ Q)) := by
  have hl := rDeployed_light children hK params seed circuits B T
  have fitsL : RStepFits (4 + 4 + 120270) 126071 B spans := fits.mono (by omega) (by omega)
  refine rstep_complete_with (rTwoSlot children params seed circuits B) rColumns _ _ words
    (rVerifierStep T) _ Nat.one_pos (rCompiled_arities rBaseSystem T) (rEta rBaseSystem)
    (by norm_num) rfl cap_lt (rCompiled_fits rBaseSystem T)
    (rSystems_dummy children hK params seed circuits B T 𝐌 _ words) kind ?_ ?_
    fun C inp out hb _ _ => ?_
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length) hl.2) fitsL.1
    · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length) hrows) fits.1
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + B.k) hl.1) fitsL.2.1
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + B.k) hend) fits.2.1
  · cases kind
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐌
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐌
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .light 126071 spans
        rfl (congrArg (fun n => 1 + 4 + 4 + n) hl.1)
        fitsL.2.2.1 fitsL.2.2.2.1 fitsL.2.2.2.2 inp out hb.1
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐌
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐌
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .refresh
        (1 + 4 + 4 + fin) spans rfl
        (congrArg (fun n => 1 + 4 + 4 + n) hend) fits.2.2.1 fits.2.2.2.1 fits.2.2.2.2 inp out
        hb.1

/-- On the span layouts of `rIdealStep_complete`, each kind's ideal step circuit is complete for
the layouts `rIdealLayoutWith` of any certificates, for every block that fits with its spans
after the refresh circuit's `rows` rows and `fin` columns. -/
theorem rIdealStep_complete_with {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐈 .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin) (spans : List Span) (words : Slots (List ℕ))
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) B spans) (kind : CircuitKind) :
    (rScheme children hK params seed circuits B T 𝐈 (rSpanLays 126071 (1 + 4 + 4 + fin) spans)
        words).StepCompleteWith kind
      (fun C => rIdealLayoutWith children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words C kind)
      fun _ _ => True := by
  have hl := rIdeal_light children hK params seed circuits B T
  have fitsL : RStepFits (4 + 4 + 120270) 126071 B spans := fits.mono (by omega) (by omega)
  refine idealStep_complete_with (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rSpanLays 126071 (1 + 4 + 4 + fin) spans)
    words (rVerifierStep T)
    (rSystems children hK params seed circuits B T 𝐈
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos rfl cap_lt
    (rCompiled_towerCoords rBaseSystem T) kind ?_ ?_ fun C inp out hb _ _ => ?_
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length) hl.2) fitsL.1
    · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length) hrows) fits.1
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + B.k) hl.1) fitsL.2.1
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + B.k) hend) fits.2.1
  · cases kind
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐈
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐈
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .light 126071 spans
        rfl (congrArg (fun n => 1 + 4 + 4 + n) hl.1)
        fitsL.2.2.1 fitsL.2.2.2.1 fitsL.2.2.2.2 inp out hb.1
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐈
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐈
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .refresh
        (1 + 4 + 4 + fin) spans rfl
        (congrArg (fun n => 1 + 4 + 4 + n) hend) fits.2.2.1 fits.2.2.2.1 fits.2.2.2.2 inp out
        hb.1

end Layouts

/-! ## The prover as a function, at any number of children -/

section Provers

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The honest prover of deployed variant R on Poseidon2, as a function of the run**, at
`children` children and the lane layouts `lays`: the final proof `VariantR.proveWith` of the
lattice prover `X.prover lat`, with

* each fold's certificate the output of `CompiledStep.prove` on Poseidon2 with the base code
  `rStepCode` (`VariantR.honestCertifier`);
* each refresh circuit's certificate columns those of the certificate of its fold
  (`rDeployedLayoutWith`), and at the base step those of `rBaseCert`.

It is `none` for the run of no step. -/
noncomputable def rProveAt
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).shape.Witness) :=
  (rScheme children hK params seed circuits B T (rSideGadgets children params seed circuits B T)
      lays words).proveWith
    ((rSteps children hK params seed circuits B T (rSideGadgets children params seed circuits B T)
      lays words).prover lat)
    ((rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T) lays words).honestCertifier
        (Duplex.poseidonZ Q) rStepCode)
    (rDeployedLayoutWith children hK params seed circuits B T lays words)
    (rBaseCert children hK params seed circuits B T _ lays words (Duplex.poseidonZ Q))
    (Duplex.poseidonZ Q) z0 ωs

/-- **The honest prover of the ideal scheme of variant R on `O`, as a function of the run**, at
`children` children and the lane layouts `lays`: the final proof `VariantR.proveIdealWith` of
the lattice prover `X.prover lat`, with

* each fold's certificate the output of `CompiledStep.prove` on `O` with the base code
  `rStepCode` (`VariantR.honestCertifier`);
* each refresh circuit's opening columns holding what the certificate of its fold opens
  (`rIdealLayoutWith`), and at the base step what `rBaseCert` opens;
* the certificates of the refresh folds, in the order of the run.

It is `none` for the run of no step. -/
noncomputable def rProveIdealAt (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness) :=
  (rScheme children hK params seed circuits B T (rIdealSides children params seed circuits B T)
      lays words).proveIdealWith
    ((rSteps children hK params seed circuits B T (rIdealSides children params seed circuits B T)
      lays words).prover lat)
    ((rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).honestCertifier O rStepCode)
    (rIdealLayoutWith children hK params seed circuits B T lays words)
    (rBaseCert children hK params seed circuits B T _ lays words O)
    O z0 ωs

/-- **The deployed final verifier on Poseidon2 accepts `rProveAt`**, at any number of children
whose honest bound fits its digits, on the span layouts after the refresh circuit's `rows` rows
and `fin` columns, for every block that fits there with its spans and every valid run of fewer
than `q` steps. -/
theorem rCompleteExplicit_at (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children)
    {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rSideGadgets children params seed circuits B T .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.ValidRun z0 ωs)
    (short : ωs.length < Q) :
    (rScheme children hK params seed circuits B T
      (rSideGadgets children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).RAccepts (Duplex.poseidonZ Q)
      ⟨ωs.length, z0, ωs.foldl (rScheme children hK params seed circuits B T
          (rSideGadgets children params seed circuits B T)
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words lat z0 ωs⟩ :=
  rScheme_runWith children hK params seed circuits B T _
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words fitsK (Duplex.poseidonZ Q) lat _ _
    (rDeployed_complete_with children hK params seed circuits B T hrows hend hle hfin spans words
      fits)
    (rBaseCert_verified children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
    z0 ωs valid short

/-- **The ideal final verifier accepts `rProveIdealAt` on every function `O`**, at any number of
children whose honest bound fits its digits, on the span layouts after the ideal refresh
circuit's `rows` rows and `fin` columns, for every block that fits there with its spans, every
valid run of fewer than `q` steps and every bound that is at least each kind's number of refresh
folds. -/
theorem rIdealCompleteExplicit_at
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh) = fin)
    (hle : 120270 ≤ rows) (hfin : 126062 ≤ fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + rows) (1 + 4 + 4 + fin) B spans)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.ValidRun z0 ωs)
    (short : ωs.length < Q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) :
    (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).IdealAccepts O bound
      ⟨ωs.length, z0, ωs.foldl (rScheme children hK params seed circuits B T
          (rIdealSides children params seed circuits B T)
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).scheme.step z0,
        rProveIdealAt children hK params seed circuits B T
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words O lat z0 ωs⟩ :=
  rScheme_idealRunWith children hK params seed circuits B T _
    (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words fitsK O lat _ _
    (rIdealStep_complete_with children hK params seed circuits B T hrows hend hle hfin spans
      words fits)
    z0 ωs valid short bound hbound

end Provers

/-! ## The claims with 9 children -/

section Claims

variable (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (spans : List Span) (words : Slots (List ℕ))

/-- **The honest prover of deployed variant R with 9 children on Poseidon2, as a function of the
run**: `rProveAt` at 9 children and the span layouts `rLays`. It is `none` for the run of no
step. -/
noncomputable def rProve
    (lat : ∀ kind, (rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words).Layout kind)
    (z0 : (rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words).shape.State)
    (ωs : List (rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words).shape.Witness) :=
  rProveAt 9 nine_children params seed circuits B T (rLays spans) words lat z0 ωs

/-- **The honest prover of the ideal scheme of variant R with 9 children on `O`, as a function
of the run**: `rProveIdealAt` at 9 children and the span layouts `rIdealLays`. It is `none` for
the run of no step. -/
noncomputable def rProveIdeal (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (lat : ∀ kind, (rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words).Layout kind)
    (z0 : (rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words).shape.State)
    (ωs : List (rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words).shape.Witness) :=
  rProveIdealAt 9 nine_children params seed circuits B T (rIdealLays spans) words O lat z0 ωs

end Claims

/-- The statement of `V1RCompleteExplicit` at a parameter list, a seed and any five tags. -/
def V1RCompleteExplicitAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 1374051 1445848 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rSideGadgets 9 params seed circuits B T) (rLays spans) words
    ∀ (lat : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.scheme.ValidRun z0 ωs → ωs.length < Q →
      R.RAccepts (Duplex.poseidonZ Q) ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
        rProve params seed circuits B T spans words lat z0 ωs⟩

theorem v1RCompleteExplicitAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RCompleteExplicitAt params seed T :=
  fun circuits B spans words fits lat z0 ωs valid short =>
    rCompleteExplicit_at 9 nine_children params seed circuits B T words Params.TwoSlot.fits_nine
      (rDeployed_refresh params seed circuits B T).2
      (rDeployed_refresh params seed circuits B T).1 (by norm_num) (by norm_num) spans fits lat
      z0 ωs valid short

/-- **Completeness of deployed variant R with 9 children on Poseidon2, for the honest prover as a
function.** The instance is that of `V1RComplete`. Take any base list and seed, at the deployed
words and tags (`rWords`, `rCertTags`), and a block that fits with its spans from row 1,374,051 and
column 1,445,848. For every valid run of fewer than `q` steps, the deployed final verifier on
Poseidon2 accepts the claim with the final proof `rProve` of the run.

`rProve` picks no certificate and no witness column among those that exist: each certificate is
the output of `CompiledStep.prove`, whose round messages are interpolated at the nodes
`0, …, 34` and whose codewords are those of the encoder of `rProver_encoder`, and the refresh
circuit's certificate columns are those of the certificate of its fold. The lattice prover's
layouts `lat` are an argument. No hypothesis is left on a step circuit, a fold, a certificate
or a system's degree.

The permutation of the certificates is Poseidon2 here, the one of the step circuits: this is
not a statement on a random permutation.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RCompleteExplicit : Prop :=
  AtDeployed V1RCompleteExplicitAt

theorem v1RCompleteExplicit : V1RCompleteExplicit := fun _ _ =>
  v1RCompleteExplicitAt _ _ _

/-- The statement of `V1RIdealCompleteExplicit` at a parameter list, a seed and any five tags. -/
def V1RIdealCompleteExplicitAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 314309 330810 B spans →
    let X := rSteps 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    let R := rScheme 9 nine_children params seed circuits B T
      (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
    ∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (lat : ∀ kind, X.Layout kind)
      (z0 : X.shape.State) (ωs : List X.shape.Witness),
      R.scheme.ValidRun z0 ωs → ωs.length < Q →
      ∀ bound : CircuitKind → ℕ,
        (∀ kind, refreshCount 64 kind (ωs.length - 1) ≤ bound kind) →
        R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          rProveIdeal params seed circuits B T spans words O lat z0 ωs⟩

theorem v1RIdealCompleteExplicitAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RIdealCompleteExplicitAt params seed T :=
  fun circuits B spans words fits O lat z0 ωs valid short bound hbound =>
    rIdealCompleteExplicit_at 9 nine_children params seed circuits B T words
      Params.TwoSlot.fits_nine (rIdeal_refresh params seed circuits B T).2
      (rIdeal_refresh params seed circuits B T).1 (by norm_num) (by norm_num) spans fits O lat
      z0 ωs valid short bound hbound

/-- **The ideal final verifier of variant R with 9 children accepts the honest prover as a function,
on every function on the sponge's states**, so on every permutation. The instance is that of
`V1RIdealComplete`. Take any base list and seed, at the deployed words and tags (`rWords`,
`rCertTags`), and a block that fits the ideal circuits with its spans from row 314,309 and column
330,810. For every valid run of fewer than `q` steps and every function `O`, the ideal final
verifier accepts on `O` the claim with the final proof `rProveIdeal` of the run, at every bound that
is at least each kind's number of refresh folds among the run's `n − 1` folds.

`rProveIdeal` picks no certificate and no opening among those that exist: each certificate is
the output of `CompiledStep.prove` on `O`, and a refresh circuit's opening columns hold what the
certificate of its fold opens. The lattice prover's layouts `lat` are an argument. No hypothesis
is left on a step circuit, a fold, a certificate or a system's degree.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def V1RIdealCompleteExplicit : Prop :=
  AtDeployed V1RIdealCompleteExplicitAt

theorem v1RIdealCompleteExplicit : V1RIdealCompleteExplicit := fun _ _ =>
  v1RIdealCompleteExplicitAt _ _ _

end ProtogaLattice.Tests.TwoSlotRProverExplicit

#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rNodes_injective
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.code_enc_apply
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.onCube_extend_encode
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rProver_encoder
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rBase_proved
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rBaseCert_verified
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rScheme_runWith
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rScheme_idealRunWith
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rDeployed_complete_with
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rIdealStep_complete_with
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rCompleteExplicit_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.rIdealCompleteExplicit_at
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.v1RCompleteExplicitAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.v1RCompleteExplicit
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.v1RIdealCompleteExplicitAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRProverExplicit.v1RIdealCompleteExplicit

#audit_explicit ProtogaLattice.RoK.Code.extendEnc
#audit_explicit ProtogaLattice.Tests.AccumulationStepR.rStepCode
#audit_explicit ProtogaLattice.Tests.TwoSlotRProverExplicit.rBaseCert
#audit_explicit ProtogaLattice.Tests.TwoSlotRProverExplicit.rDeployedLayoutWith
#audit_explicit ProtogaLattice.Tests.TwoSlotRProverExplicit.rIdealLayoutWith
#audit_explicit ProtogaLattice.Tests.TwoSlotRProverExplicit.rProveAt
#audit_explicit ProtogaLattice.Tests.TwoSlotRProverExplicit.rProveIdealAt
#audit_explicit ProtogaLattice.Tests.TwoSlotRProverExplicit.rProve
#audit_explicit ProtogaLattice.Tests.TwoSlotRProverExplicit.rProveIdeal

/-! The provers decide by the excluded middle only where Mathlib builds a finitely supported
function: whether two exponents are equal and whether a coefficient is zero. -/

/-- info: classical decisions reached: Finsupp.onFinsetSupport names Classical.decEq, Finsupp.single
names Classical.decEq, Finsupp.zipWith names Classical.decEq -/
#guard_msgs in #audit_classical_arithmetic
  ProtogaLattice.Tests.TwoSlotRProverExplicit.rProveAt
  ProtogaLattice.Tests.TwoSlotRProverExplicit.rProveIdealAt

/-! The provers of `V1RComplete` and `V1RIdealComplete` are refused: the audit names what each
chooses. -/

/-- error: ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.certifier is not explicit:
ProtogaLattice.Protocols.HashAccumulation.CompiledStep.certify names Classical.propDecidable,
ProtogaLattice.Protocols.HashAccumulation.CompiledStep.certify names Exists.choose -/
#guard_msgs in #audit_explicit ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.certifier

/-- error: ProtogaLattice.Tests.TwoSlotRSteps.rDeployedLayout is not explicit:
ProtogaLattice.Exec.Circuit.TwoSlotStep.rCert names Classical.choose,
ProtogaLattice.Exec.Circuit.TwoSlotStep.rCert names Classical.propDecidable,
ProtogaLattice.Tests.TwoSlotRInstance.rDefaultCert names Exists.choose -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.TwoSlotRSteps.rDeployedLayout

/-- error: ProtogaLattice.Tests.TwoSlotRIdealRun.rIdealLayout is not explicit:
ProtogaLattice.Exec.Circuit.TwoSlotStep.idealOpening names Classical.choose,
ProtogaLattice.Exec.Circuit.TwoSlotStep.idealOpening names Classical.propDecidable -/
#guard_msgs in #audit_explicit ProtogaLattice.Tests.TwoSlotRIdealRun.rIdealLayout

/-- error: ProtogaLattice.Protocols.HashAccumulation.fnPoly is not explicit:
ProtogaLattice.Protocols.HashAccumulation.fnPoly names Classical.propDecidable,
ProtogaLattice.Protocols.HashAccumulation.fnPoly names Exists.choose -/
#guard_msgs in #audit_explicit ProtogaLattice.Protocols.HashAccumulation.fnPoly

/-- error: ProtogaLattice.RoK.Code.LinearCode.extend is not explicit:
ProtogaLattice.RoK.Code.LinearCode.extend names Function.invFun -/
#guard_msgs in #audit_explicit ProtogaLattice.RoK.Code.LinearCode.extend
#audit_explicit ProtogaLattice.RoK.Code.LinearCode.extendOnCube
