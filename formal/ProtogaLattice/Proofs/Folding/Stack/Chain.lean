import ProtogaLattice.Spec.Folding.Stack.Step

/-!
# The stacked step's run: extraction backwards over stacked folds

Decision record: `paper/decisions/DR-027-stacked-claims.md`, "Dropping the refresh". A run is one
slot of v1's step (`Spec.Folding.Stack.Step`) at every node, at most `L` folds per accumulator. A
deterministic prover over a run of `L` stacked folds is a tree (`StackTree`): a node carries the
fresh commitment `cm_1`, its public values `x`, the stacked front end's prover and the fold's
messages `F` and `G`, and has a child at each tuple `y = ((π, σ), δ, α_f, c)`, whose path
`π = (α, β_lo, γ, r', λ⃗)` includes `λ⃗`; a leaf is the final accumulator's witness.

* `StackChain`: what a run fixes: the ring setting, the key `A`, the CCS and its public columns
  `P`, the range parameter `b`, the ring twist `rt`, the readings' points `bits`, the front end's
  grid `S`, which is also the grid of `λ⃗`, the grid of `σ`, `δ`, `α_f` and `c`, and the final
  bound `γ_max`. `Leaf y`: every challenge of `y` lies in its grid, `λ⃗` in `S`.
* `stackNext`: the instance a child receives, the stacked step's output accumulator at `y`
  (`stackStepOut`), which carries the point `r'_hi` and the multipliers `G' = stackMult` of `y`'s
  path. So each child's relation is `StackAccRel` at its own point and multipliers.
* `Accepts`: at every node and on every branch of the grids, the stacked front end accepts and `G`
  passes DR-001's checks at degree `1`; the leaf's witness is in `StackAccRel` with bound `γ_max`.
* `stackExt`: the extractor. At a node it rewinds `c` at the strategy's choice
  `((π_0, σ_0), δ_0, α_0, c, c')`, on the witnesses it extracts for the children:
  `w̄_1 = (c − c')⁻¹(W(c) − W(c'))` and `w̄_0 = W(c) − c w̄_1`. These are `bindExtract` of the node's
  step prover (`stackNodeProver`), whose output at `y` is the witness extracted for that child.
* `AllZero`, `CollOK`, `FreshOK`: the collisions at a node are `bindCollision` of the node's
  prover at every leaf of the grids. `CollOK β`: at every node whose subtrees have only zero
  collisions, every collision of the node is `0` or a solution of `MSIS_{β L}`, for a node with
  `L` folds below it. `FreshOK`: the fresh opening `w̄_1` of every node is in `CCSFreshRelCoeff`
  with bound `b − 1`.
* `StackChain.extract_fold`: one node, `stack_step_tree_extract` on the full grids with the
  children's witnesses as the step's outputs: from children in `StackAccRel` with bound `γ`, every
  collision is `0` or a solution of `MSIS_{6Tγ}`, and with none the node's openings are valid at
  `γ + T(b − 1)`.
* `StackChain.extract`: by induction on the tree, with `extract_fold` at each node, every node's
  collisions are `0` or solutions of `MSIS_{6Tγ}` for the children's bound
  `γ = γ_max + L T (b − 1)`, and if every collision is `0` the extracted witness is in
  `StackAccRel` at the input's carried point and multipliers with bound `γ_max + L T (b − 1)` for a
  run of `L` folds, and every fresh opening is valid. `CollOK.mono` raises the node bounds.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

universe u v

/-- A stacked step's challenges `((π, σ), δ, α_f, c)`. -/
abbrev StackTuple (R E : Type*) (ℓ₀ ℓ ℓ₂ : ℕ) : Type _ :=
  (StackPath E ℓ₀ ℓ ℓ₂ × R) × R × R × R

/-- A deterministic prover over a run of `L` stacked folds. A `fold` node carries the fresh
commitment `cm_1`, its public values `x`, the stacked front end's prover `fe` and DR-001's
messages `F(π, σ, δ)` and `G(π, σ, δ, α_f)`, and its children are the continuations at each tuple
`((π, σ), δ, α_f, c)`. A `leaf` is the final accumulator's witness. -/
inductive StackTree (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [CommRing E]
    (κ ℓ₀ ℓ₁ ℓ₂ m J ν t : ℕ) : ℕ → Type (max u v)
  | leaf (w : Fin m → R) : StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m J ν t 0
  | fold {L : ℕ} (cm1 : Fin κ → R) (x : (Fin ℓ₁ → Bool) → ZMod q)
      (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
      (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
      (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
      (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m J ν t L) :
      StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m J ν t (L + 1)

/-- What a run fixes: the coefficients `cr`, the twist `ctw`, the coefficient slots `idx`, the
basis of `E`, the ring twist `rt`, the positions `pos`, the readings' points `bits`, the norm model,
the key `A`, the CCS with its public columns `P`, the range parameter `b`, the front end's grid
`S ⊆ E`, which is also the grid of `λ⃗`, the grid of `σ`, `δ`, `α_f` and `c`, and the final
accumulator's bound `γ_max`. -/
structure StackChain (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓ₂ m s κ : ℕ) where
  cr : CoeffRep q R D
  ctw : CtTwist E D
  idx : (Fin ℓ₀ → Bool) ≃ Fin M
  bE : Module.Basis (Fin ν) (ZMod q) E
  rt : RingTwist cr
  pos : (Fin ℓ₁ → Bool) ≃ Fin m
  bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)
  N : NormModel R
  A : Matrix (Fin κ) (Fin m) R
  cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s
  P : Finset (Fin ℓ₁ → Bool)
  b : ℕ
  S : Finset E
  grid : Finset R
  γmax : ℕ

/-- A rewinding choice at a node: the tuple `((π_0, σ_0), δ_0, α_0, c)` and the second value
`c'`. -/
structure StackPick (R E : Type*) (ℓ₀ ℓ ℓ₂ : ℕ) where
  τ : StackPath E ℓ₀ ℓ ℓ₂ × R
  δ : R
  α : R
  c : R
  c' : R

section Defs

variable {R E : Type*} [CommRing R] [CommRing E] {ℓ₀ ℓ₁ ℓ₂ m J ν t : ℕ}

/-- The step prover of a node: the stacked front end's prover `fe`, the fold's messages `F` and
`G`, and the output witness `W(y)` with slack `1` at each tuple `y`. -/
def stackNodeProver (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R) :
    StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν m t :=
  ⟨fun _ => fe, fun τ => ⟨F (τ 0), G (τ 0), fun δ α c => ⟨W (τ 0, δ, α, c 0), 1⟩⟩⟩

theorem stepOut1_stackNodeProver (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R) (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    stepOut1 (stackNodeProver fe F G W) y = W y :=
  rfl

/-- The fresh opening a node extracts at `((π_0, σ_0), δ_0, α_0)` from `c ≠ c'`:
`w̄_1 = (c − c')⁻¹(W(c) − W(c'))`. -/
theorem bindExtract_stackNodeProver_one (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R) (τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R)
    (δ α c c' : R) :
    bindExtract (stackNodeProver fe F G W) τ δ α c c' 1 =
      Ring.inverse (c - c') • (W (τ, δ, α, c) - W (τ, δ, α, c')) := by
  simp only [bindExtract, hfoldExtract, rewindExtract, rewindOpening, stackNodeProver,
    update_const_fin_one]
  rfl

/-- The accumulator's opening a node extracts: `w̄_0 = W(c) − c w̄_1`. -/
theorem bindExtract_stackNodeProver_zero (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R) (τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R)
    (δ α c c' : R) :
    bindExtract (stackNodeProver fe F G W) τ δ α c c' 0 =
      W (τ, δ, α, c) - c • (Ring.inverse (c - c') • (W (τ, δ, α, c) - W (τ, δ, α, c'))) := by
  simp only [bindExtract, hfoldExtract, rewindExtract, rewindOpening, stackNodeProver,
    update_const_fin_one, Fin.sum_univ_one, Fin.cons_zero]

/-- The collision at `y` against the openings extracted at `((π_0, σ_0), δ_0, α_0)` from `c ≠ c'`:
`(c − c')(W(y) − w̄_0 − c_y w̄_1)`. -/
theorem bindCollision_stackNodeProver (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R) (τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R)
    (δ α c c' : R) (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    bindCollision (stackNodeProver fe F G W) τ δ α c c' y =
      (c - c') • (W y - (bindExtract (stackNodeProver fe F G W) τ δ α c c' 0 +
        y.2.2.2 • bindExtract (stackNodeProver fe F G W) τ δ α c c' 1)) := by
  simp only [bindCollision, stepCollision, rewindCollision, rewindSlack, Fin.prod_univ_one,
    Fin.sum_univ_one]
  rfl

end Defs

section Chain

variable {q : ℕ} [Fact q.Prime] {R : Type u} {E : Type v} [CommRing R] [Algebra (ZMod q) R] [Field E]
  [Algebra (ZMod q) E] {D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t : ℕ}

/-- The instance a child receives at `y = ((π, σ), δ, α_f, c)`: the stacked step's output
accumulator `(cm_0 + c cm_1, r'_hi, G', Ŷ_0 + c Ŷ_1, σ⃗ + α_f δ⃗, ∑_i F_i α_f^i + G(c), u_0 + c)`,
with the multipliers `G' = stackMult` of `π`. -/
noncomputable def stackNext (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : StackAccInst R E κ ℓ₁ s D ν t :=
  stackInst (hfoldVerifier (stackFoldInput inst cm1 fe y.1) y.2.1 y.2.2.1 (F y.1 y.2.1)
      (G y.1 y.2.1 y.2.2.1) fun _ => y.2.2.2) (mergedHi y.1.1.1)
    (stackMult C.cr C.ctw C.idx C.bE C.bits (inst.toLin C.bE C.rt) y.1.1.1.2.1 y.1.1.1.2.2.2
      y.1.1.2)

/-- The output accumulator of a node's step prover is the instance its child receives. -/
theorem stackStepOut_stackNodeProver (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R) (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    stackStepOut C.cr C.ctw C.idx C.bE C.rt C.bits inst cm1 (stackNodeProver fe F G W) y =
      stackNext C inst cm1 fe F G y :=
  rfl

/-- The output accumulator in coordinates. -/
theorem stackNext_eq (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    stackNext C inst cm1 fe F G y =
      ⟨inst.cm + y.2.2.2 • cm1, fun j => y.1.1.1.2.2.2 (Fin.natAdd ℓ₀ j),
        stackMult C.cr C.ctw C.idx C.bE C.bits (inst.toLin C.bE C.rt) y.1.1.1.2.1 y.1.1.1.2.2.2
          y.1.1.2,
        fe.Y0 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2 +
          y.2.2.2 • fe.Y1 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2,
        fun l => y.1.2 ^ 2 ^ (l : ℕ) + y.2.2.1 * y.2.1 ^ 2 ^ (l : ℕ),
        ∑ i : Fin t, F y.1 y.2.1 i * y.2.2.1 ^ ((i : ℕ) + 1) +
          eval (fun _ => y.2.2.2) (G y.1 y.2.1 y.2.2.1),
        inst.u + y.2.2.2⟩ := by
  simp only [stackNext, stackInst, hfoldVerifier, stackFoldInput, pointFoldInput, sigmaVec,
    Fin.sum_univ_one, zero_add]
  rfl

/-- The extractor, from a strategy giving the rewinding choice at each node as a function of the
tuples sent before it (latest first). At a node it returns
`w̄_0 = W(c) − c (c − c')⁻¹(W(c) − W(c'))` for the witnesses `W` it returns for the children. -/
noncomputable def stackExt (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackAccInst R E κ ℓ₁ s D ν t →
      StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L → Fin m → R
  | _, _, _, .leaf w => w
  | _, h, inst, .fold cm1 _ fe F G next =>
      bindExtract (stackNodeProver fe F G fun y =>
          stackExt C st (y :: h) (stackNext C inst cm1 fe F G y) (next y))
        (st h).τ (st h).δ (st h).α (st h).c (st h).c' 0

namespace StackChain

variable (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)

/-- Every challenge of `y = ((π, σ), δ, α_f, c)` lies in its grid:
`π ∈ S^ℓ × S^{ℓ₀} × S × S^ℓ × S^{ℓ₂}` and `σ, δ, α_f, c` in the grid of `C`. -/
def Leaf (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  y.1.1 ∈ mergedPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => C.S) ∧
    y.1.2 ∈ C.grid ∧ y.2.1 ∈ C.grid ∧ y.2.2.1 ∈ C.grid ∧ y.2.2.2 ∈ C.grid

/-- The verifier accepts the tree on every branch of the grids: at each node the stacked front end
accepts the path and `G` passes DR-001's checks at degree `1`, and the leaf's witness is in
`StackAccRel` with bound `γ_max`. -/
def Accepts : {L : ℕ} → StackAccInst R E κ ℓ₁ s D ν t →
    StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L → Prop
  | _, inst, .leaf w => StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) C.γmax inst w
  | _, inst, .fold cm1 x fe F G next => ∀ y, C.Leaf y →
      fe.Accepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x inst y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1) ∧ Accepts (stackNext C inst cm1 fe F G y) (next y)

/-- Every collision of the tree is `0`: at each node, `bindCollision` of the node's prover at every
leaf of the grids. -/
def AllZero (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackAccInst R E κ ℓ₁ s D ν t →
      StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm1 _ fe F G next => ∀ y, C.Leaf y →
      bindCollision (stackNodeProver fe F G fun y' =>
          stackExt C st (y' :: h) (stackNext C inst cm1 fe F G y') (next y'))
        (st h).τ (st h).δ (st h).α (st h).c (st h).c' y = 0 ∧
      AllZero st (y :: h) (stackNext C inst cm1 fe F G y) (next y)

/-- At every node whose subtrees have only zero collisions, every collision of the node is `0` or
a solution of `MSIS_{β L}`, for a node with `L` folds below it. -/
def CollOK (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (β : ℕ → ℕ) : {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackAccInst R E κ ℓ₁ s D ν t → StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold (L := L) cm1 _ fe F G next =>
      ((∀ y, C.Leaf y → C.AllZero st (y :: h) (stackNext C inst cm1 fe F G y) (next y)) →
        ∀ y, C.Leaf y →
          bindCollision (stackNodeProver fe F G fun y' =>
              stackExt C st (y' :: h) (stackNext C inst cm1 fe F G y') (next y'))
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y = 0 ∨
          IsMSISSolution C.N C.A (β L) (bindCollision (stackNodeProver fe F G fun y' =>
              stackExt C st (y' :: h) (stackNext C inst cm1 fe F G y') (next y'))
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y)) ∧
      ∀ y, C.Leaf y → CollOK st β (y :: h) (stackNext C inst cm1 fe F G y) (next y)

/-- The fresh opening `w̄_1` of every node, on every branch, is in `CCSFreshRelCoeff` with bound
`b − 1` for the node's commitment and public values. -/
def FreshOK (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackAccInst R E κ ℓ₁ s D ν t →
      StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm1 x fe F G next =>
      CCSFreshRelCoeff C.cr C.pos C.N C.A C.cs C.P x (C.b - 1) cm1
        (bindExtract (stackNodeProver fe F G fun y =>
            stackExt C st (y :: h) (stackNext C inst cm1 fe F G y) (next y))
          (st h).τ (st h).δ (st h).α (st h).c (st h).c' 1) ∧
      ∀ y, C.Leaf y → FreshOK st (y :: h) (stackNext C inst cm1 fe F G y) (next y)

/-- A strategy is valid: every choice lies in the grids, with `c ≠ c'`. -/
def ValidStrategy
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  ∀ h, (st h).τ.1 ∈ mergedPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => C.S) ∧
    (st h).τ.2 ∈ C.grid ∧ (st h).δ ∈ C.grid ∧ (st h).α ∈ C.grid ∧ (st h).c ∈ C.grid ∧
    (st h).c' ∈ C.grid ∧ (st h).c ≠ (st h).c'

/-- A larger bound function keeps `CollOK`, at the nodes of a tree of `L` folds. -/
theorem CollOK.mono
    {st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    {β β' : ℕ → ℕ} :
    ∀ {L : ℕ} (tr : StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L) (h) (inst),
      (∀ j < L, β j ≤ β' j) → C.CollOK st β h inst tr → C.CollOK st β' h inst tr := by
  intro L tr
  induction tr with
  | leaf w => exact fun _ _ _ _ => trivial
  | fold cm1 x fe F G next ih =>
    rename_i L
    intro h inst hβ hok
    simp only [CollOK] at hok ⊢
    refine ⟨fun hz y hy => (hok.1 hz y hy).imp_right fun hs =>
      ⟨hs.1, hs.2.1, hs.2.2.trans (hβ L (Nat.lt_succ_self L))⟩, fun y hy =>
      ih y (y :: h) _ (fun j hj => hβ j (Nat.lt_succ_of_lt hj)) (hok.2 y hy)⟩

end StackChain

omit [Field E] in
/-- The paths of the stacked front end's tree whose every node has the children `S` are the paths
with every coordinate in `S`. -/
theorem mem_stackTree_const {S : Finset E} {π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂} :
    π ∈ stackTree (fun _ _ => S) (fun _ _ _ => S) (fun _ _ => S) (fun _ _ _ _ _ => S)
        (fun _ _ _ => S) ↔
      π ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => S) := by
  simp only [stackTree, Set.mem_ofPred_eq, mem_mergedTree_const, mem_product,
    Fintype.mem_piFinset, ChallengeTree.IsPath]

/-- The leaves of the stacked step's tree on the full grids are `C.Leaf`. -/
theorem StackChain.stepTreeLeaf_iff (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)
    (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    StepTreeLeaf (stackSTree (stackTree (fun _ _ => C.S) (fun _ _ _ => C.S) (fun _ _ => C.S)
        (fun _ _ _ _ _ => C.S) (fun _ _ _ => C.S)) fun _ => C.grid) (fun _ => C.grid)
        (fun _ _ => C.grid) (fun _ _ _ => C.grid) y ↔ C.Leaf y := by
  simp only [StepTreeLeaf, stackSTree, Set.mem_ofPred_eq, mem_stackTree_const, StackChain.Leaf,
    and_assoc]

/-- A stacked accumulator relation with a bound holds with every larger bound. -/
theorem StackAccRel.mono {cr : CoeffRep q R D} {bE : Module.Basis (Fin ν) (ZMod q) E}
    {rt : RingTwist cr} {pos : (Fin ℓ₁ → Bool) ≃ Fin m} {N : NormModel R}
    {A : Matrix (Fin κ) (Fin m) R} {cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s} {γ γ' : ℕ}
    {inst : StackAccInst R E κ ℓ₁ s D ν t} {w : Fin m → R}
    (h : StackAccRel bE rt pos N A cs γ inst w) (hγ : γ ≤ γ') :
    StackAccRel bE rt pos N A cs γ' inst w :=
  ⟨h.1, h.2.1.trans hγ, h.2.2⟩

namespace StackChain

variable (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)

/-- Extraction at one fold node, the induction step of `extract`, on the full grids. Let the norm
be the largest centred coefficient, `1 ≤ b`, `D ≤ M`, `ν ≤ 2^t` stacked rows, the grid inside `C`
with at least `ν` and `t + 1` elements, and `S` with at least `3` elements and more than
`max(2b, deg + 1)`. Take a node `(cm_1, x, fe, F, G)` from `inst` whose stacked front end and `G`
pass at every leaf of the grids, the witnesses `W(y)` of its children in `StackAccRel` with bound
`γ` at each leaf `y`, and a rewinding choice `((π_0, σ_0), δ_0, α_0, c, c')` of two leaves with
`c ≠ c'`. Then every collision of the node is `0` or a solution of `MSIS_{6Tγ}`, and if every
collision is `0` the extracted openings are valid (`StackBindValid`): the fresh opening in
`CCSFreshRelCoeff` with bound `b − 1`, and the accumulator's in `StackAccRel` at `inst`'s point and
multipliers with bound `γ + T(b − 1)`. -/
theorem extract_fold (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {inst : StackAccInst R E κ ℓ₁ s D ν t} {cm1 : Fin κ → R}
    {x : (Fin ℓ₁ → Bool) → ZMod q} {fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν}
    {F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R}
    {G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R}
    {W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R} {γ : ℕ}
    (hA : ∀ y, C.Leaf y →
      fe.Accepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x inst y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1))
    (hW : ∀ y, C.Leaf y →
      StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) γ (stackNext C inst cm1 fe F G y) (W y))
    {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R} {δ α c c' : R} (h₀ : C.Leaf (τ, δ, α, c))
    (h₀' : C.Leaf (τ, δ, α, c')) (hne : c ≠ c') :
    (∀ y, C.Leaf y → bindCollision (stackNodeProver fe F G W) τ δ α c c' y = 0 ∨
        IsMSISSolution C.N C.A (6 * Ch.T * γ)
          (bindCollision (stackNodeProver fe F G W) τ δ α c c' y)) ∧
      ((∀ y, C.Leaf y → bindCollision (stackNodeProver fe F G W) τ δ α c c' y = 0) →
        StackBindValid C.cr C.bE C.rt C.pos C.N C.A C.cs C.P x C.b γ Ch.T inst cm1
          (bindExtract (stackNodeProver fe F G W) τ δ α c c')) := by
  have hc2 : 2 ≤ #C.grid := one_lt_card.mpr ⟨_, h₀.2.2.2.2, _, h₀'.2.2.2.2, hne⟩
  have h1S : 1 < #C.S := by omega
  have key := stack_step_tree_extract (cr := C.cr) (ctw := C.ctw) (idx := C.idx) (bE := C.bE)
    (rt := C.rt) (pos := C.pos) (bits := C.bits) hN hb hDM hn Ch C.A C.cs C.P x inst cm1
    (stackNodeProver fe F G W) (γ := γ) (Tα := fun _ _ => C.S) (fun _ _ => h1S)
    (Tβ := fun _ _ _ => C.S) (fun _ _ _ => h1S) (Sγ := fun _ _ => C.S) (fun _ _ => hS3)
    (Tr := fun _ _ _ _ _ => C.S)
    (fun _ _ _ i _ => (mergedDeg_le_max C.b C.cs.degree i).trans_lt hSd)
    (Tlam := fun _ _ _ => C.S) (fun _ _ _ => h1S) (Sσ := fun _ => C.grid)
    (fun _ _ => ⟨hgrid, hσ⟩) (Sδ := fun _ => C.grid) (Sα := fun _ _ => C.grid)
    (Sc := fun _ _ _ => C.grid) (fun _ _ => ⟨hgrid, hσ⟩) (fun _ _ _ _ => ⟨hgrid, hα⟩)
    (fun _ _ _ _ _ _ => ⟨hgrid, hc2⟩)
    (fun y hy => by
      have hy' := (C.stepTreeLeaf_iff y).mp hy
      exact ⟨(hA y hy').1, (hA y hy').2, rfl,
        (stackAccRel_stackInst_iff C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) _ _ _ _ _).mp
          (hW y hy')⟩)
    ((C.stepTreeLeaf_iff _).mpr h₀) ((C.stepTreeLeaf_iff _).mpr h₀') hne
  exact ⟨fun y hy => key.1 y ((C.stepTreeLeaf_iff y).mpr hy),
    fun hz => key.2 fun y hy => hz y ((C.stepTreeLeaf_iff y).mp hy)⟩

/-- Extraction backwards over a run of stacked folds. Let the norm be the largest centred
coefficient, `1 ≤ b`, `D ≤ M`, `ν ≤ 2^t` stacked rows, the grid of `σ`, `δ`, `α_f` and `c` inside
`C` with at least `ν` and `t + 1` elements, the front end's grid `S` with at least `3` elements and
more than `max(2b, deg + 1)`, and a valid strategy. For every tree of `L` folds that the verifier
accepts from `inst`, by induction on the tree:

* `CollOK`: at every node whose subtrees have only zero collisions, every collision of the node is
  `0` or a solution of `MSIS_{6Tγ}`, with `γ = γ_max + L' T (b − 1)` the bound of the children's
  witnesses for a node with `L'` folds below it;
* if every collision is `0`, the extracted witness is in `StackAccRel` at the input's carried
  point and multipliers with bound `γ_max + L T (b − 1)`, and every fresh opening is valid
  (`FreshOK`). -/
theorem extract (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hst : C.ValidStrategy st) :
    ∀ {L : ℕ} (tr : StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L) (h)
      (inst : StackAccInst R E κ ℓ₁ s D ν t), C.Accepts inst tr →
      C.CollOK st (fun j => 6 * Ch.T * (C.γmax + j * Ch.T * (C.b - 1))) h inst tr ∧
        (C.AllZero st h inst tr →
          StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) (C.γmax + L * Ch.T * (C.b - 1))
              inst (stackExt C st h inst tr) ∧
            C.FreshOK st h inst tr) := by
  intro L tr
  induction tr with
  | leaf w =>
    intro h inst hA
    simp only [Accepts] at hA
    simp only [CollOK, AllZero, FreshOK, stackExt, zero_mul, add_zero]
    exact ⟨trivial, fun _ => ⟨hA, trivial⟩⟩
  | fold cm1 x fe F G next ih =>
    rename_i L
    intro h inst hA
    simp only [Accepts] at hA
    have hch := fun y (hy : C.Leaf y) =>
      ih y (y :: h) (stackNext C inst cm1 fe F G y) (hA y hy).2.2
    obtain ⟨hτ, hσ₀, hδ, hα₀, hc, hc', hne⟩ := hst h
    have key := fun (hz : ∀ y, C.Leaf y →
        C.AllZero st (y :: h) (stackNext C inst cm1 fe F G y) (next y)) =>
      C.extract_fold hN hb hDM hn Ch hgrid hσ hα hS3 hSd
        (fun y hy => ⟨(hA y hy).1, (hA y hy).2.1⟩) (fun y hy => ((hch y hy).2 (hz y hy)).1)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c) from ⟨hτ, hσ₀, hδ, hα₀, hc⟩)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c') from ⟨hτ, hσ₀, hδ, hα₀, hc'⟩) hne
    simp only [CollOK, AllZero, FreshOK, stackExt]
    refine ⟨⟨fun hz y hy => (key hz).1 y hy, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    have hz := fun y hy => (hzero y hy).2
    obtain ⟨hfr, hacc⟩ := (key hz).2 fun y hy => (hzero y hy).1
    refine ⟨hacc.mono (le_of_eq (by ring)), hfr, fun y hy => ((hch y hy).2 (hz y hy)).2⟩

end StackChain

end Chain

end ProtogaLattice.Protocols
