import ProtogaLattice.Spec.Folding.Lane.Step
import ProtogaLattice.Proofs.Folding.Stack.Chain

/-!
# DR-030: the run on the lane cube, extraction backwards over its folds

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, section 2 ("What the extractor
gives", item 4), and `paper/decisions/DR-027-stacked-claims.md`, "Dropping the refresh". It is
DR-027's run (`Proofs.Folding.Stack.Chain`) with the step on the lane cube (`Spec.Folding.Lane.Step`). A
run is one slot of the step at every node, at most `L` folds per accumulator.

* `LaneTree`: a deterministic prover over a run of `L` folds. A node carries the fresh commitment
  `cm_1`, its public values `x` on the CCS's columns, the front end's prover and the fold's
  messages `F` and `G`, and has a child at each tuple `y = ((π, σ), δ, α_f, c)` (DR-027's
  `StackTuple`); a leaf is the final accumulator's witness.
* `LaneChain`: what a run fixes, DR-027's `StackChain` with the layout `lay` and a CCS whose rows
  are the lane cube's points. `laneNext`: the instance a child receives, the step's output at `y`
  (`laneStepOut`), at the whole point `r'` of `y`'s path with the multipliers `laneMult`.
* `Accepts`, `AllZero`, `CollOK`, `FreshOK`, `ValidStrategy` and the extractor `laneExt` are
  DR-027's, on this step. The rewinding uses DR-027's `stackNodeProver` and `StackPick`.
* `LaneChain.extract_fold`: one node, `lane_step_tree_extract` on the full grids. From children in
  `LaneAccRel` with bound `γ`, every collision is `0` or a solution of `MSIS_{6Tγ}`, and with none
  the node's openings are valid at `γ + T(b − 1)`.
* `LaneChain.extract`: at a node with `j` folds below it, if all child subtrees satisfy `AllZero`,
  each local collision is `0` or an `MSIS_{6Tγ}` solution for the children's bound
  `γ = γ_max + j T (b − 1)` (`CollOK`). If every collision in the tree is `0`,
  the extracted witness is in `LaneAccRel` at the input's carried point and multipliers with bound
  `γ_max + L T (b − 1)` for a run of `L` folds, and every fresh opening is in `CCSFreshRelLane`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

universe u v

/-- A deterministic prover over a run of `L` folds on the lane cube. A `fold` node carries the
fresh commitment `cm_1`, its public values `x`, the front end's prover `fe` and DR-001's messages
`F(π, σ, δ)` and `G(π, σ, δ, α_f)`, and its children are the continuations at each tuple
`((π, σ), δ, α_f, c)`. A `leaf` is the final accumulator's witness. -/
inductive LaneTree (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [CommRing E]
    (κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t : ℕ) : ℕ → Type (max u v)
  | leaf (w : Fin m → R) : LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t 0
  | fold {L : ℕ} (cm1 : Fin κ → R) (x : (Fin ℓz → Bool) → ZMod q)
      (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
      (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
      (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
      (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t L) :
      LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t (L + 1)

/-- What a run fixes: the coefficients `cr`, the twist `ctw`, the coefficient slots `idx`, the
basis of `E`, the ring twist `rt`, the elements `pos`, the layout `lay`, the readings' points
`bits`, the norm model, the key `A`, the CCS on the lane cube with its public columns `P`, the
range parameter `b`, the front end's grid `S ⊆ E`, which is also the grid of `λ⃗`, the grid of
`σ`, `δ`, `α_f` and `c`, and the final accumulator's bound `γ_max`. -/
structure LaneChain (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] [Fact q.Prime] (D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ : ℕ) where
  cr : CoeffRep q R D
  ctw : CtTwist E D
  idx : (Fin ℓ₀ → Bool) ≃ Fin M
  bE : Module.Basis (Fin ν) (ZMod q) E
  rt : RingTwist cr
  pos : (Fin ℓ₁ → Bool) ≃ Fin m
  lay : Layout q ℓz m D
  bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)
  N : NormModel R
  A : Matrix (Fin κ) (Fin m) R
  cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s
  P : Finset (Fin ℓz → Bool)
  b : ℕ
  S : Finset E
  grid : Finset R
  γmax : ℕ

section Chain

variable {q : ℕ} [Fact q.Prime] {R : Type u} {E : Type v} [CommRing R] [Algebra (ZMod q) R]
  [Field E] [Algebra (ZMod q) E] {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ}

/-- The instance a child receives at `y = ((π, σ), δ, α_f, c)`: the step's output accumulator
`(cm_0 + c cm_1, r', G', Ŷ_0 + c Ŷ_1, σ⃗ + α_f δ⃗, ∑_i F_i α_f^i + G(c), u_0 + c)`, with the
multipliers `G' = laneMult` of `π`. -/
noncomputable def laneNext (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t :=
  stackInst (hfoldVerifier (laneFoldInput inst cm1 fe y.1) y.2.1 y.2.2.1 (F y.1 y.2.1)
      (G y.1 y.2.1 y.2.2.1) fun _ => y.2.2.2) y.1.1.1.2.2.2
    (laneMult C.cr C.ctw C.idx C.bE C.bits (inst.toLin C.bE C.rt) y.1.1.1.2.1 y.1.1.1.2.2.2
      y.1.1.2)

/-- The output accumulator of a node's step prover is the instance its child receives. -/
theorem laneStepOut_stackNodeProver (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R) (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    laneStepOut C.cr C.ctw C.idx C.bE C.rt C.bits inst cm1 (stackNodeProver fe F G W) y =
      laneNext C inst cm1 fe F G y :=
  rfl

/-- The extractor, from a strategy giving the rewinding choice at each node as a function of the
tuples sent before it (latest first). At a node it returns
`w̄_0 = W(c) − c (c − c')⁻¹(W(c) − W(c'))` for the witnesses `W` it returns for the children. -/
noncomputable def laneExt (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t →
      LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Fin m → R
  | _, _, _, .leaf w => w
  | _, h, inst, .fold cm1 _ fe F G next =>
      bindExtract (stackNodeProver fe F G fun y =>
          laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y))
        (st h).τ (st h).δ (st h).α (st h).c (st h).c' 0

namespace LaneChain

variable (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- Every challenge of `y = ((π, σ), δ, α_f, c)` lies in its grid:
`π ∈ S^ℓ × S^{ℓ₀} × S × S^ℓ × S^{ℓ₂}` and `σ, δ, α_f, c` in the grid of `C`. -/
def Leaf (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  y.1.1 ∈ mergedPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => C.S) ∧
    y.1.2 ∈ C.grid ∧ y.2.1 ∈ C.grid ∧ y.2.2.1 ∈ C.grid ∧ y.2.2.2 ∈ C.grid

/-- The verifier accepts the tree on every branch of the grids: at each node the front end accepts
the path and `G` passes DR-001's checks at degree `1`, and the leaf's witness is in `LaneAccRel`
with bound `γ_max`. -/
def Accepts : {L : ℕ} → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t →
    LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, inst, .leaf w =>
      LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) C.γmax inst w
  | _, inst, .fold cm1 x fe F G next => ∀ y, C.Leaf y →
      fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x inst y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1) ∧ Accepts (laneNext C inst cm1 fe F G y) (next y)

/-- Every collision of the tree is `0`: at each node, `bindCollision` of the node's prover at every
leaf of the grids. -/
def AllZero (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t →
      LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm1 _ fe F G next => ∀ y, C.Leaf y →
      bindCollision (stackNodeProver fe F G fun y' =>
          laneExt C st (y' :: h) (laneNext C inst cm1 fe F G y') (next y'))
        (st h).τ (st h).δ (st h).α (st h).c (st h).c' y = 0 ∧
      AllZero st (y :: h) (laneNext C inst cm1 fe F G y) (next y)

/-- At every node whose subtrees have only zero collisions, every collision of the node is `0` or
a solution of `MSIS_{β L}`, for a node with `L` folds below it. -/
def CollOK (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (β : ℕ → ℕ) : {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t → LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L →
        Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold (L := L) cm1 _ fe F G next =>
      ((∀ y, C.Leaf y → C.AllZero st (y :: h) (laneNext C inst cm1 fe F G y) (next y)) →
        ∀ y, C.Leaf y →
          bindCollision (stackNodeProver fe F G fun y' =>
              laneExt C st (y' :: h) (laneNext C inst cm1 fe F G y') (next y'))
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y = 0 ∨
          IsMSISSolution C.N C.A (β L) (bindCollision (stackNodeProver fe F G fun y' =>
              laneExt C st (y' :: h) (laneNext C inst cm1 fe F G y') (next y'))
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y)) ∧
      ∀ y, C.Leaf y → CollOK st β (y :: h) (laneNext C inst cm1 fe F G y) (next y)

/-- The fresh opening `w̄_1` of every node, on every branch, is in `CCSFreshRelLane` with bound
`b − 1` for the node's commitment and public values. -/
def FreshOK (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t →
      LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm1 x fe F G next =>
      CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P x (C.b - 1) cm1
        (bindExtract (stackNodeProver fe F G fun y =>
            laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y))
          (st h).τ (st h).δ (st h).α (st h).c (st h).c' 1) ∧
      ∀ y, C.Leaf y → FreshOK st (y :: h) (laneNext C inst cm1 fe F G y) (next y)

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
    ∀ {L : ℕ} (tr : LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L) (h) (inst),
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

/-- The leaves of the step's tree on the full grids are `C.Leaf`. -/
theorem stepTreeLeaf_iff (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    StepTreeLeaf (stackSTree (stackTree (fun _ _ => C.S) (fun _ _ _ => C.S) (fun _ _ => C.S)
        (fun _ _ _ _ _ => C.S) (fun _ _ _ => C.S)) fun _ => C.grid) (fun _ => C.grid)
        (fun _ _ => C.grid) (fun _ _ _ => C.grid) y ↔ C.Leaf y := by
  simp only [StepTreeLeaf, stackSTree, Set.mem_ofPred_eq, mem_stackTree_const, LaneChain.Leaf,
    and_assoc]

end LaneChain

/-- An accumulator relation on the lane cube with a bound holds with every larger bound. -/
theorem LaneAccRel.mono {cr : CoeffRep q R D} {bE : Module.Basis (Fin ν) (ZMod q) E}
    {rt : RingTwist cr} {pos : (Fin ℓ₁ → Bool) ≃ Fin m} {lay : Layout q ℓz m D}
    {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s}
    {γ γ' : ℕ} {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t} {w : Fin m → R}
    (h : LaneAccRel bE rt pos lay N A cs γ inst w) (hγ : γ ≤ γ') :
    LaneAccRel bE rt pos lay N A cs γ' inst w :=
  ⟨h.1, h.2.1.trans hγ, h.2.2⟩

namespace LaneChain

variable (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- Extraction at one fold node, the induction step of `extract`, on the full grids. Let the norm
be the largest centred coefficient, `1 ≤ b`, `D ≤ M`, `ν ≤ 2^t` stacked rows, the grid inside `C`
with at least `ν` and `t + 1` elements, and `S` with at least `3` elements and more than
`max(2b, deg + 1)`. Take a node `(cm_1, x, fe, F, G)` from `inst` whose front end and `G` pass at
every leaf of the grids, the witnesses `W(y)` of its children in `LaneAccRel` with bound `γ` at
each leaf `y`, and a rewinding choice `((π_0, σ_0), δ_0, α_0, c, c')` of two leaves with `c ≠ c'`.
Then every collision of the node is `0` or a solution of `MSIS_{6Tγ}`, and if every collision is
`0` the extracted openings are valid (`LaneBindValid`). -/
theorem extract_fold (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t} {cm1 : Fin κ → R}
    {x : (Fin ℓz → Bool) → ZMod q} {fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν}
    {F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R}
    {G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R}
    {W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R} {γ : ℕ}
    (hA : ∀ y, C.Leaf y →
      fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x inst y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1))
    (hW : ∀ y, C.Leaf y → LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) γ
      (laneNext C inst cm1 fe F G y) (W y))
    {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R} {δ α c c' : R} (h₀ : C.Leaf (τ, δ, α, c))
    (h₀' : C.Leaf (τ, δ, α, c')) (hne : c ≠ c') :
    (∀ y, C.Leaf y → bindCollision (stackNodeProver fe F G W) τ δ α c c' y = 0 ∨
        IsMSISSolution C.N C.A (6 * Ch.T * γ)
          (bindCollision (stackNodeProver fe F G W) τ δ α c c' y)) ∧
      ((∀ y, C.Leaf y → bindCollision (stackNodeProver fe F G W) τ δ α c c' y = 0) →
        LaneBindValid C.cr C.bE C.rt C.pos C.lay C.N C.A C.cs C.P x C.b γ Ch.T inst cm1
          (bindExtract (stackNodeProver fe F G W) τ δ α c c')) := by
  have hc2 : 2 ≤ #C.grid := one_lt_card.mpr ⟨_, h₀.2.2.2.2, _, h₀'.2.2.2.2, hne⟩
  have h1S : 1 < #C.S := by omega
  have key := lane_step_tree_extract (cr := C.cr) (ctw := C.ctw) (idx := C.idx) (bE := C.bE)
    (rt := C.rt) (pos := C.pos) (lay := C.lay) (bits := C.bits) hN hb hDM hn Ch C.A C.cs C.P x
    inst cm1 (stackNodeProver fe F G W) (γ := γ) (Tα := fun _ _ => C.S) (fun _ _ => h1S)
    (Tβ := fun _ _ _ => C.S) (fun _ _ _ => h1S) (Sγ := fun _ _ => C.S) (fun _ _ => hS3)
    (Tr := fun _ _ _ _ _ => C.S) (fun _ _ _ _ _ => hSd)
    (Tlam := fun _ _ _ => C.S) (fun _ _ _ => h1S) (Sσ := fun _ => C.grid)
    (fun _ _ => ⟨hgrid, hσ⟩) (Sδ := fun _ => C.grid) (Sα := fun _ _ => C.grid)
    (Sc := fun _ _ _ => C.grid) (fun _ _ => ⟨hgrid, hσ⟩) (fun _ _ _ _ => ⟨hgrid, hα⟩)
    (fun _ _ _ _ _ _ => ⟨hgrid, hc2⟩)
    (fun y hy => by
      have hy' := (C.stepTreeLeaf_iff y).mp hy
      exact ⟨(hA y hy').1, (hA y hy').2, rfl,
        (laneAccRel_stackInst_iff C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) _ _ _ _ _).mp
          (hW y hy')⟩)
    ((C.stepTreeLeaf_iff _).mpr h₀) ((C.stepTreeLeaf_iff _).mpr h₀') hne
  exact ⟨fun y hy => key.1 y ((C.stepTreeLeaf_iff y).mpr hy),
    fun hz => key.2 fun y hy => hz y ((C.stepTreeLeaf_iff y).mp hy)⟩

/-- Extraction backwards over a run of folds on the lane cube. Let the norm be the largest
centred coefficient, `1 ≤ b`, `D ≤ M`, `ν ≤ 2^t` stacked rows, the grid of `σ`, `δ`, `α_f` and
`c` inside `C` with at least `ν` and `t + 1` elements, the front end's grid `S` with at least `3`
elements and more than `max(2b, deg + 1)`, and a valid strategy. For every tree of `L` folds that
the verifier accepts from `inst`, by induction on the tree:

* `CollOK`: at every node whose subtrees have only zero collisions, every collision of the node is
  `0` or a solution of `MSIS_{6Tγ}`, with `γ = γ_max + L' T (b − 1)` the bound of the children's
  witnesses for a node with `L'` folds below it;
* if every collision is `0`, the extracted witness is in `LaneAccRel` at the input's carried point
  and multipliers with bound `γ_max + L T (b − 1)`, and every fresh opening is valid
  (`FreshOK`). -/
theorem extract (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hst : C.ValidStrategy st) :
    ∀ {L : ℕ} (tr : LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L) (h)
      (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t), C.Accepts inst tr →
      C.CollOK st (fun j => 6 * Ch.T * (C.γmax + j * Ch.T * (C.b - 1))) h inst tr ∧
        (C.AllZero st h inst tr →
          LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
              (C.γmax + L * Ch.T * (C.b - 1)) inst (laneExt C st h inst tr) ∧
            C.FreshOK st h inst tr) := by
  intro L tr
  induction tr with
  | leaf w =>
    intro h inst hA
    simp only [Accepts] at hA
    simp only [CollOK, AllZero, FreshOK, laneExt, zero_mul, add_zero]
    exact ⟨trivial, fun _ => ⟨hA, trivial⟩⟩
  | fold cm1 x fe F G next ih =>
    rename_i L
    intro h inst hA
    simp only [Accepts] at hA
    have hch := fun y (hy : C.Leaf y) =>
      ih y (y :: h) (laneNext C inst cm1 fe F G y) (hA y hy).2.2
    obtain ⟨hτ, hσ₀, hδ, hα₀, hc, hc', hne⟩ := hst h
    have key := fun (hz : ∀ y, C.Leaf y →
        C.AllZero st (y :: h) (laneNext C inst cm1 fe F G y) (next y)) =>
      C.extract_fold hN hb hDM hn Ch hgrid hσ hα hS3 hSd
        (fun y hy => ⟨(hA y hy).1, (hA y hy).2.1⟩) (fun y hy => ((hch y hy).2 (hz y hy)).1)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c) from ⟨hτ, hσ₀, hδ, hα₀, hc⟩)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c') from ⟨hτ, hσ₀, hδ, hα₀, hc'⟩) hne
    simp only [CollOK, AllZero, FreshOK, laneExt]
    refine ⟨⟨fun hz y hy => (key hz).1 y hy, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    have hz := fun y hy => (hzero y hy).2
    obtain ⟨hfr, hacc⟩ := (key hz).2 fun y hy => (hzero y hy).1
    refine ⟨hacc.mono (le_of_eq (by ring)), hfr, fun y hy => ((hch y hy).2 (hz y hy)).2⟩

end LaneChain

end Chain

end ProtogaLattice.Protocols
