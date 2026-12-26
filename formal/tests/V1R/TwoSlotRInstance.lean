import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepComplete
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Complete
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.OnSystem
import ProtogaLattice.Proofs.Accumulation.Hash.Degree
import tests.V1R.AccVerifierR
import tests.V1R.RStepCount
import tests.V1.TwoSlotClosed
import tests.Meta.AxiomAudit

/-!
# The instance of variant R at its sizes, and the certificate of its base step

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Roadmap
of variant R, unit U10. The two-slot IVC at variant R's sizes: commitment rank 17, a key of
`2^20` ring elements, `2^26` rows, `2^21` columns, a cap of 64 and `K` children a refresh. Its
two step circuits are those of variant R (`rStepIVC`), and the refresh circuit holds the
verifier of one compiled accumulation step `rVerifierStep`.

The compiled verifier reads its equation system through the dummy claim alone
(`acceptsOn_onSystem`), and the dummy claim of a step circuit's system is the value of the
circuit's row `0` at the assignment `(1, 0, …, 0)`. Row `0` is a link row, which holds there.
So both kinds' systems have the dummy claim of the system with no equation, the verifier's
circuit is built on that system before either step circuit exists, and a certificate that the
verifier accepts on any function comes from the completeness of the compiled step on that
system. No satisfying assignment of a step circuit is used, so the refresh circuit's need of an
accepted certificate at the base step is not circular.

* `linked_rowValC_unit`, `linked_dummyClaim`: row `0` of a linked CCS vanishes at
  `(1, 0, …, 0)`, and its system's dummy claim has `η = 0`.
* `zero_dummyClaim`, `zero_system`: the system with no equation has the same dummy claim and
  degree `0`, and holds of every pair.
* `rColumns`, `rTwoSlot`: `LaneTwoSlotIVC` at variant R's sizes.
* `rBaseSystem`, `rVerifierStep`: the system with no equation and the compiled step on it, the
  one whose verifier the refresh circuit holds.
* `rFolds`, `rTags`, `rSideGadgets`, `rSteps`, `rSystems`, `rScheme`: both fold verifiers, the
  circuits' constants, both updates of the side state, the IVC over the two step circuits, their
  equation systems, and variant R over them.
  The updates of the side state are a parameter `Ms` of the last three, and every statement
  below holds for any `Ms`; the deployed circuits are those at `rSideGadgets`.
* `rScheme_steps`, `rSteps_compiles`, `rSystems_dummy`: each kind's compiled step is `rCompiled`
  on that kind's system, and each system has the dummy claim of `rBaseSystem`.
* `rSystems_degree`: each kind's CCS has degree `7` and its system at most `7`.
* `rBase_accepted`, `rDefaultCert`, `rDefaultCert_verified`: **for every function `O` on the
  sponge's states, a certificate of each kind that the compiled verifier accepts on `O`.** The
  certificate is chosen among those that exist; no prover algorithm is given.
-/

namespace ProtogaLattice.Tests.TwoSlotRInstance

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.AccVerifierCount ProtogaLattice.Tests.RStepCount
open Poseidon2 (zAt)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The dummy claim of a linked CCS -/

section Dummy

variable {q : ℕ} [NeZero q]

open Fin.CommRing in
/-- **Row `0` of a linked CCS vanishes at `(1, 0, …, 0)`**: it is the link row of the first
public column, and both columns it reads hold `0`. -/
theorem linked_rowValC_unit {n M w : ℕ} (hn : 0 < n) (hM : 0 < M) (hw : 0 < w)
    (rows : List (Row q)) :
    (linkedCCS n w rows M).rowValC
      ((linkedCCS n w rows M).assign (fun _ => 0) fun _ => 0) ⟨0, hn⟩ = 0 := by
  set z := (linkedCCS n w rows M).assign (fun _ => 0) fun _ => 0 with hzdef
  have hz0 : zAt z 0 = 1 := by
    rw [zAt, dite_eq_left hM]
    exact (linkedCCS n w rows M).assign_zero _ _ rfl
  have hzero : ∀ c, 0 < c → zAt z c = 0 := fun c hc => by
    unfold zAt
    split_ifs with hlt
    · rw [hzdef, FqCCS.assign, ite_eq_right (by simp only; omega)]
      split_ifs
      · unfold FqCCS.pubAt
        split_ifs <;> rfl
      · rfl
    · rfl
  have hhead : ∀ sel : Row q → Lin q,
      (((linkRows w ++ rows.map (Row.shift (1 + w + w))).map fun r => (sel r).toForm M).getD
        (⟨0, hn⟩ : Fin n).val 0).eval z =
        (sel (Row.equal (Lin.var (1 + 0)) (Lin.var (1 + w + w + 0)))).eval (zAt z) := fun sel => by
    have hl : linkRows (q := q) w = Row.equal (Lin.var (1 + 0)) (Lin.var (1 + w + w + 0)) ::
        ((List.range (w + w)).tail.map fun j =>
          Row.equal (Lin.var (1 + j)) (Lin.var (1 + w + w + j))) := by
      unfold linkRows
      obtain ⟨m, hm⟩ : ∃ m, w + w = m + 1 := ⟨w + w - 1, by omega⟩
      rw [hm, List.range_succ_eq_map, List.map_cons, List.tail_cons]
    rw [hl, List.cons_append, List.map_cons, List.getD_cons_zero, Lin.eval_toForm z hz0]
  rw [linkedCCS, rowValC_compile, hhead Row.a, hhead Row.b, hhead Row.c, hhead Row.s,
    sub_add_eq_add_sub, sub_eq_zero, ← Row.Holds, Row.equal_holds, Lin.eval_var, Lin.eval_var,
    hzero _ (by omega), hzero _ (by omega)]

variable [Fact q.Prime]

/-- **The dummy claim of a linked CCS's system has `η = 0`**, over any field `K` above `ℤ_q`:
`P̂(0, 0)` is the system's equation `0` at the zero public input and the zero witness, which is
the CCS's row `0` at `(1, 0, …, 0)`. -/
theorem linked_dummyClaim (K : Type) [Field K] [Algebra (ZMod q) K] {m M w ν : ℕ} (hM : 0 < M)
    (hw : 0 < w) (rows : List (Row q)) :
    (dummyClaim (linkedCCS (2 ^ m) w rows M).toSystem :
      Claim K m ((linkedCCS (2 ^ m) w rows M).w + (linkedCCS (2 ^ m) w rows M).w) ν) =
      ⟨0, 0, 0, 0, 0⟩ := by
  have hcube : (0 : Fin m → K) = cube fun _ => false := by
    funext j
    simp [cube]
  have hidx : binEquiv m (fun _ => false) = ⟨0, Nat.pos_of_ne_zero (by positivity)⟩ :=
    Fin.ext ((binEquiv_eq_zero_iff m _).mpr rfl)
  have hrow : (linkedCCS (2 ^ m) w rows M).toSystem.rowVal (K := ZMod q) (fun _ => 0)
      (fun _ => 0) (fun _ => false) = 0 := by
    refine (congrArg₂ (fun a b => (linkedCCS (2 ^ m) w rows M).toSystem.rowVal (K := ZMod q) a b
      fun _ => false) (funext fun _ => toZ_zero.symm) (funext fun _ => toZ_zero.symm)).trans
      (((linkedCCS (2 ^ m) w rows M).eval_rowPoly (fun _ => 0) (fun _ => 0) _).trans ?_)
    rw [hidx, linked_rowValC_unit _ hM hw, toZ_zero]
  have hK := EquationSystem.rowVal_algebraMap (K := K) (linkedCCS (2 ^ m) w rows M).toSystem
    (fun _ => 0) (fun _ => 0) fun _ => false
  unfold dummyClaim
  congr 1
  rw [hcube, EquationSystem.bundle_cube]
  refine (congrArg₂ (fun a b => (linkedCCS (2 ^ m) w rows M).toSystem.rowVal (K := K) a b
    fun _ => false) (funext fun _ => (map_zero (algebraMap (ZMod q) K)).symm)
    (funext fun _ => (map_zero (algebraMap (ZMod q) K)).symm)).trans (hK.trans ?_)
  rw [hrow, map_zero]

omit [NeZero q] in
/-- The dummy claim of the system with no equation has `η = 0`. -/
theorem zero_dummyClaim (K : Type) [Field K] [Algebra (ZMod q) K] {m κ k ν : ℕ} :
    (dummyClaim (⟨fun _ => 0⟩ : EquationSystem (ZMod q) m κ k) : Claim K m κ ν) =
      ⟨0, 0, 0, 0, 0⟩ := by
  unfold dummyClaim
  congr 1
  exact Finset.sum_eq_zero fun i _ =>
    mul_eq_zero_of_right _ (map_zero (MvPolynomial.aeval (Sum.elim 0 0)))

omit [NeZero q] in
/-- The system with no equation has degree `0`, and every family of pairs satisfies it. -/
theorem zero_system {m κ k l : ℕ} (xs : Fin l → Fin κ → ZMod q) (ws : Fin l → Fin k → ZMod q) :
    (⟨fun _ => 0⟩ : EquationSystem (ZMod q) m κ k).degree = 0 ∧
      (⟨fun _ => 0⟩ : EquationSystem (ZMod q) m κ k).FamilySat xs ws :=
  ⟨Nat.le_zero.mp (Finset.sup_le fun _ _ => MvPolynomial.totalDegree_zero.le),
    fun j _ => map_zero (MvPolynomial.aeval (Sum.elim (xs j) (ws j)))⟩

end Dummy

/-! ## The instance -/

theorem rColumns : 4 + 4 < 2 ^ 21 := by norm_num

/-- `LaneTwoSlotIVC` at variant R's sizes: DR-008's sponge, the parameter list `params`,
`κ = 17` and `2^20` ring elements of `64` coefficients, `2^26` rows and `2^21` columns, the state
of 4, `b = 2`, a cap of `64` on a slot's depth, a refresh of `children` children, the coefficient
slots `binEquiv 6` and the readings' points `binBits` in `{0,1}^3`, for any seed, any two step
circuits and any application on states of 4. -/
def rTwoSlot (children : ℕ) (params : List ℕ) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) :
    LaneTwoSlotIVC Q 2 64 64 17 6 20 21 4 3 1 where
  sponge := Duplex.v1
  params := params
  seed := seed
  circuits := circuits
  w := 4
  two_w_lt := rColumns
  b := 2
  cap := Params.TwoSlot.cap
  K := children
  idx := binEquiv 6
  bits := Protocols.binBits (by norm_num : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := B

/-- The system of `2^26` equations in 8 public and `2^21` witness variables with every equation
the zero polynomial. -/
noncomputable def rBaseSystem : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21) :=
  ⟨fun _ => 0⟩

/-- **The compiled step whose verifier the refresh circuit holds**: `rCompiled` on the system
with no equation, under the tags `T`. It is defined before either step circuit. -/
noncomputable def rVerifierStep (T : V1Tags) :
    CompiledStep (ZMod Q) RField 4 (6 + 20) (4 + 4) (2 ^ 21) 25 7 1 123 132 8 :=
  rCompiled rBaseSystem T

/-- **A kind's certificate tags**: `T` with the kind's element added to the last capacity element
of the transcript's tag (`TwoSlotStep.kindTag`). Both kinds share the four tree capacities. -/
def rKindTags (T : V1Tags) (kind : CircuitKind) : V1Tags :=
  { T with transcript := TwoSlotStep.kindTag T.transcript (LaneTwoSlotIVC.kindElem kind) }

section Instance

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

/-- Both fold verifiers on the shape of `rTwoSlot`: the light one with the guard `depth < 2^6`
and the refresh one with the guard `depth = 2^6` and `children` children. -/
noncomputable def rFolds :
    ∀ kind, FoldGadget (stepShape (rTwoSlot children params seed circuits B) rColumns) kind :=
  stepGadgets (rTwoSlot children params seed circuits B) rColumns rfl (by norm_num) (by norm_num)
    hK le_rfl 6 v1_hk rfl

/-- The constants of the step circuits of `rTwoSlot`, for accumulators of `rVerifierStep`. -/
noncomputable def rTags : RConsts :=
  rConsts (rTwoSlot children params seed circuits B) (CompiledStep.accLen (rVerifierStep T))

/-- Both kinds' updates of the side state: the light one, and the refresh one, which verifies a
certificate of `rVerifierStep`. -/
noncomputable def rSideGadgets : CircuitKind → SideGadget :=
  rSides (rVerifierStep T) (rTags children params seed circuits B T)
    (rCompiled_arities rBaseSystem T) (rEta rBaseSystem) Nat.one_pos (by norm_num)

/-- **The two-slot IVC of variant R over its two step circuits**: each kind's circuit is the
link rows, that kind's rows of variant R with the update `Ms` of the side state and the block
`B`, under the lane layouts `lays` with the words `words`. The deployed circuits have
`Ms = rSideGadgets`. -/
noncomputable def rSteps : LaneTwoSlotIVC Q 2 64 64 17 6 20 21 4 3 1 :=
  rStepIVC (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T)
    Ms lays words

/-- Each kind's equation system: its step circuit's CCS as a system. -/
noncomputable def rSystems (kind : CircuitKind) :
    EquationSystem (ZMod Q) (6 + 20) (4 + 4) (2 ^ 21) :=
  ((rSteps children hK params seed circuits B T Ms lays words).cs kind).toSystem

/-- **Variant R at its sizes**: each kind's compiled step is `rVerifierStep` on that kind's
equation system, with one old accumulator. -/
noncomputable def rScheme :
    (rSteps children hK params seed circuits B T Ms lays words).VariantR RField 4 25 7 1 123 132
      8 :=
  rVariant (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T)
    Ms lays words (rVerifierStep T)
    (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- Each kind's compiled step is `rCompiled` on that kind's system, at that kind's tags. -/
theorem rScheme_steps (kind : CircuitKind) :
    (𝐑).steps kind =
      rCompiled (rSystems children hK params seed circuits B T Ms lays words kind)
        (rKindTags T kind) :=
  rfl

/-- **The compiled steps accumulate the step circuits**: each kind's compiled step has the
system of that kind's CCS. -/
theorem rSteps_compiles (kind : CircuitKind) :
    ((𝐑).steps kind).step.system = ((𝐒).cs kind).toSystem :=
  rfl

/-- **Each kind's system has the dummy claim of the system with no equation.** -/
theorem rSystems_dummy (kind : CircuitKind) :
    (dummyClaim (rSystems children hK params seed circuits B T Ms lays words kind) :
      Claim RField (6 + 20) (4 + 4) 25) = dummyClaim (rVerifierStep T).step.system := by
  have hbase : (dummyClaim (rVerifierStep T).step.system : Claim RField (6 + 20) (4 + 4) 25) =
      ⟨0, 0, 0, 0, 0⟩ := zero_dummyClaim RField
  rw [hbase]
  cases kind
  · exact linked_dummyClaim RField (by norm_num) (by norm_num) _
  · exact linked_dummyClaim RField (by norm_num) (by norm_num) _

/-- **Each kind's CCS has degree 7, and its system at most 7.** -/
theorem rSystems_degree (kind : CircuitKind) :
    ((𝐒).cs kind).degree = 7 ∧
      (rSystems children hK params seed circuits B T Ms lays words kind).degree ≤ 7 := by
  have h : ((𝐒).cs kind).degree = 7 := by cases kind <;> rfl
  exact ⟨h, h ▸ FqCCS.toSystem_degree_le _⟩

/-! ## The certificate of the base step -/

/-- **The verifier of `rVerifierStep` accepts a certificate on every function `O` on the sponge's
states.** The statement holds the zero public inputs, the commitment to the zero witnesses and
the dummy accumulator; the new accumulator and the proof are the honest prover's
(`compiled_complete`), which exist because the system with no equation holds of every pair. -/
theorem rBase_accepted (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    ∃ (x : (rVerifierStep T).Statement)
      (new : AccInstance (rVerifierStep T).acc.Digest RField (6 + 20) (4 + 4) 25)
      (π : (rVerifierStep T).Proof), (rVerifierStep T).AcceptsOn O x new π := by
  obtain ⟨new, π, -, h, -⟩ := (rVerifierStep T).compiled_complete O rStepCode
    (rCompiled_code rBaseSystem T) ((zero_system (l := 0) nofun nofun).1.trans_le (Nat.zero_le _))
    (rCompiled_freshLeaves rBaseSystem T) (rCompiled_accLeaves rBaseSystem T) 0 0
    (zero_system _ _).2
    (fun _ => ⟨treeCommit (rVerifierStep T).acc O (rVerifierStep T).accHeight
      (rVerifierStep T).coords 0, dummyClaim rBaseSystem⟩) (fun _ => dummyWitness)
    fun _ => accRelation_dummy _ _ _
  exact ⟨_, new, π, h⟩

/-- **A certificate of each kind for the base step**, on the function `O`: the certificate of
`rBase_accepted` at the kind's tags, chosen among those that exist, read as a certificate of the
kind's compiled step. -/
noncomputable def rDefaultCert (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (kind : CircuitKind) : (𝐑).Cert kind :=
  ⟨(rBase_accepted (rKindTags T kind) O).choose.onSystem _,
    (rBase_accepted (rKindTags T kind) O).choose_spec.choose,
    (rBase_accepted (rKindTags T kind) O).choose_spec.choose_spec.choose.onSystem _⟩

/-- **The compiled verifier of each kind accepts `rDefaultCert` on `O`**, for every function `O`
on the sponge's states: the verifier reads its system through the dummy claim alone, and each
kind's system has the dummy claim of the system with no equation. -/
theorem rDefaultCert_verified (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
    (kind : CircuitKind) :
    (𝐑).Verified O kind
      (rDefaultCert children hK params seed circuits B T Ms lays words O kind) :=
  (acceptsOn_onSystem (Z := rVerifierStep (rKindTags T kind)) _
    (rSystems_dummy children hK params seed circuits B T Ms lays words kind) O
    _ _ _).mpr (rBase_accepted (rKindTags T kind) O).choose_spec.choose_spec.choose_spec

end Instance

#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.linked_rowValC_unit
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.linked_dummyClaim
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.zero_dummyClaim
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.zero_system
/-- **The instance does not read the binder `circuits`**: `rSteps` is the same at any two values
of it, since `rStepIVC` puts the step circuits of variant R in their place. -/
theorem rSteps_circuits (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (c₁ c₂ : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) :
    rSteps children hK params seed c₁ B T Ms lays words =
      rSteps children hK params seed c₂ B T Ms lays words :=
  rfl

/-- The scheme of variant R is the same at any two values of the binder `circuits`. -/
theorem rScheme_circuits (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (c₁ c₂ : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) :
    HEq (rScheme children hK params seed c₁ B T Ms lays words)
      (rScheme children hK params seed c₂ B T Ms lays words) :=
  HEq.rfl

#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rColumns
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rSteps_circuits
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rScheme_circuits
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rScheme_steps
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rSteps_compiles
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rSystems_dummy
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rSystems_degree
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rBase_accepted
#audit_axioms ProtogaLattice.Tests.TwoSlotRInstance.rDefaultCert_verified

end ProtogaLattice.Tests.TwoSlotRInstance
