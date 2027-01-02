import ProtogaLattice.Proofs.Folding.Lane.Chain
import ProtogaLattice.Proofs.Folding.Lane.Refresh
import ProtogaLattice.Proofs.Folding.Lane.RefreshStep
import ProtogaLattice.Spec.Folding.TwoSlot.Schedule
import ProtogaLattice.Spec.Parameters.TwoSlot

/-!
# The two-slot run on the lane cube: extraction backwards over light and refresh folds

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, and
`paper/decisions/DR-030-hybrid-encoding.md`, section 2. A two-slot run keeps two accumulators, the
slots of `Spec.Folding.TwoSlot.Schedule`. Each node folds onto the slot the schedule selects,
`sch.previous`, and leaves the other slot as it is: a light fold (`Spec.Folding.Lane.Step`) while
that slot's depth is below the cap, a refresh fold (`Spec.Folding.Lane.RefreshStep`) at the cap.
The schedule then advances (`Schedule.advance`).

* `TwoSlotTree`: a deterministic prover over a run. A `light` node is `LaneTree`'s fold node. A
  `refresh` node carries the fresh commitment `cm_f`, its public values `x`, the children's
  commitments `cm_j`, the refresh front end's prover and the fold's messages `F` and `G`, with a
  child at each tuple `((π, σ), δ, α_f, c)`, `c ∈ R^{K+1}`. A `leaf` is the two final witnesses.
* `TwoSlotChain`: `LaneChain`'s setting with the cap on a slot's depth, the refresh's radix and
  the final check's bound `γ_fin d` for a slot at depth `d`.
* `Accepts`: the schedule of the scheme's verifier (`Spec.IVC.Scheme.TwoSlot`, `verify` and
  `finalCheck`). A light node stands where the selected slot's depth is below the cap, a refresh
  node where it is the cap and at no other depth; at every leaf of the grids the front end accepts
  and `G` passes DR-001's checks at degree `1`; at a refresh node `∑_j radix^j cm_j = cm`; at the
  end both depths are within the cap and each final witness is in `LaneAccRel` with bound `γ_fin`
  of its slot's depth.
* `twoSlotExt`: the extractor, at a strategy that gives a light node's rewinding choice and a
  refresh node's node and star as functions of the tuples sent before. The folded slot's witness
  is `bindExtract`'s at a light node and the parent `∑_j radix^j w̄_{j+1}` of the star's openings
  at a refresh node. The other slot's witness is the one the child at the strategy's base tuple
  returns, for the same instance.
* `TwoSlotChain.extract_refresh`: one refresh node, `laneRefresh_step_tree_extract` on the full
  grids with one star at every node.
* `TwoSlotChain.extract`: with `γ(d) = γ_max + (cap − d) T (b − 1)`, every break of a light node
  that folds a slot at depth `d` is `0` or a solution of `MSIS_{6Tγ(d + 1)}`, and every break of a
  refresh node is `0` or a solution of `MSIS_{8Tγ(0)}`. If every break is `0`, both slots at every
  node open in `LaneAccRel` with bound `γ` of their depth, and every fresh opening is in
  `CCSFreshRelLane` with bound `b − 1` for its node's commitment and public values.
  The final check's bound is read at the depths up to the cap alone.
* `TwoSlotChain.extract_uniform`: every break is `0` or a solution of `MSIS_{8Tγ(0)}`, the largest
  norm of the run (`lightNorm_le_refreshNorm`). At radix `3` and `b = 2` it is
  `4T(3^K − 1) + 8 cap T²` (`twoSlotNorm_closed`).
* `TwoSlotChain.SomeMSIS`, `TwoSlotChain.CollOK.allZero_or_someMSIS`,
  `TwoSlotChain.extract_dichotomy`: an accepted tree has a node, on some branch of the grids,
  whose break is a solution of `MSIS_{8Tγ(0)}`, or every slot at every node opens and every fresh
  opening is valid.
* `TwoSlotChain.bounds_eq_params`, `TwoSlotChain.extract_params`: at `T = 128`, `b = 2`, radix
  `3`, cap `64` and `γ_max = (3^K − 1) / 2`, the bounds and norms of `extract` are
  `Params.TwoSlot.gamma K`, `Params.TwoSlot.lightNode K` and `Params.TwoSlot.refreshNode K`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

universe u v

namespace TwoSlot

theorem Schedule.kind_light_iff (sch : Schedule) (cap : ℕ) :
    sch.kind cap = .light ↔ sch.activeDepth < cap := by
  unfold Schedule.kind
  split_ifs with h <;> simp [h]

/-- A light fold raises the folded slot's depth by `1`. -/
theorem Schedule.depth_light (sch : Schedule) (cap : ℕ) (h : sch.kind cap = .light) :
    (sch.advance cap).depths.get sch.previous = sch.activeDepth + 1 := by
  simp only [Schedule.advance, Slots.selected, h]

/-- A refresh fold resets the folded slot's depth to `0`. -/
theorem Schedule.depth_refresh (sch : Schedule) (cap : ℕ) (h : sch.kind cap = .refresh) :
    (sch.advance cap).depths.get sch.previous = 0 := by
  simp only [Schedule.advance, Slots.selected, h]

end TwoSlot

open TwoSlot (CircuitKind Schedule)

/-- A tuple of either step: a light fold's `((π, σ), δ, α_f, c)`, or a refresh's with
`c ∈ R^{K+1}`. -/
abbrev TwoSlotTuple (R E : Type*) (ℓ₀ ℓ ℓ₂ K : ℕ) : Type _ :=
  StackTuple R E ℓ₀ ℓ ℓ₂ ⊕ LaneRefreshTuple R E ℓ₀ ℓ ℓ₂ K

/-- A deterministic prover over a two-slot run. A `light` node carries the fresh commitment
`cm_1`, its public values `x`, the front end's prover `fe` and DR-001's messages `F` and `G`, with
a child at each tuple `((π, σ), δ, α_f, c)`. A `refresh` node carries the fresh commitment `cm_f`,
its public values `x`, the children's commitments `cm_j`, the refresh front end's prover `fe` and
the fold's messages `F(π, σ, δ)` and `G(π, σ, δ, α_f)`, with a child at each tuple
`((π, σ), δ, α_f, c)`, `c ∈ R^{K+1}`. A `leaf` is the final witness of each slot. -/
inductive TwoSlotTree (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [CommRing E]
    (κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t K : ℕ) : Type (max u v)
  | leaf (w : CircuitKind → Fin m → R) : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t K
  | light (cm1 : Fin κ → R) (x : (Fin ℓz → Bool) → ZMod q)
      (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν)
      (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
      (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
      (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t K) :
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t K
  | refresh (cmf : Fin κ → R) (x : (Fin ℓz → Bool) → ZMod q) (cms : Fin K → Fin κ → R)
      (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν K)
      (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
      (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
      (next : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K →
        TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t K) :
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m J ν t K

/-- What a two-slot run fixes: `LaneChain`'s setting, with `γ_max` the bound a slot at the cap is
extracted at; the cap on a slot's depth; the refresh's radix; and the final check's bound
`γ_fin d` for a slot at depth `d`. -/
structure TwoSlotChain (q : ℕ) (R : Type u) (E : Type v) [CommRing R] [Algebra (ZMod q) R]
    [Field E] [Algebra (ZMod q) E] [Fact q.Prime] (D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ : ℕ)
    extends LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ where
  cap : ℕ
  radix : ℕ
  γfin : ℕ → ℕ

/-- A rewinding choice at a refresh node: the node `((π_0, σ_0), δ_0, α_0)` whose openings the
extractor returns, and the star `(c_b, c_a)` it rewinds every node on. -/
structure LaneRefreshPick (R E : Type*) (ℓ₀ ℓ ℓ₂ K : ℕ) where
  z : (RefreshPath E ℓ₀ ℓ ℓ₂ × R) × R × R
  cb : Fin (K + 1) → R
  ca : Fin (K + 1) → R

/-- The base tuple of a light choice, `((π_0, σ_0), δ_0, α_0, c)`. -/
def StackPick.base {R E : Type*} {ℓ₀ ℓ ℓ₂ : ℕ} (p : StackPick R E ℓ₀ ℓ ℓ₂) :
    StackTuple R E ℓ₀ ℓ ℓ₂ :=
  (p.τ, p.δ, p.α, p.c)

/-- The base tuple of a refresh choice, `((π_0, σ_0), δ_0, α_0, c_b)`. -/
def LaneRefreshPick.base {R E : Type*} {ℓ₀ ℓ ℓ₂ K : ℕ} (p : LaneRefreshPick R E ℓ₀ ℓ ℓ₂ K) :
    LaneRefreshTuple R E ℓ₀ ℓ ℓ₂ K :=
  (p.z.1, p.z.2.1, p.z.2.2, p.cb)

/-- A strategy: a light node's rewinding choice and a refresh node's, as a function of the tuples
sent before the node (latest first). -/
abbrev TwoSlotStrategy (R E : Type*) (ℓ₀ ℓ ℓ₂ K : ℕ) : Type _ :=
  List (TwoSlotTuple R E ℓ₀ ℓ ℓ₂ K) → StackPick R E ℓ₀ ℓ ℓ₂ × LaneRefreshPick R E ℓ₀ ℓ ℓ₂ K

/-- The paths of the refresh front end's tree whose every node has the children `S` are the paths
with every coordinate in `S`. -/
theorem mem_refreshTree_const {E : Type*} {ℓ₀ ℓ ℓ₂ : ℕ} {S : Finset E}
    {π : RefreshPath E ℓ₀ ℓ ℓ₂} :
    π ∈ refreshTree (fun _ _ => S) (fun _ _ _ => S) (fun _ _ => S) (fun _ _ _ => S)
        (fun _ _ _ _ _ _ => S) (fun _ _ _ => S) ↔ π ∈ refreshPaths S ℓ₀ ℓ ℓ₂ := by
  simp only [refreshTree, refreshFrontTree, Set.mem_ofPred_eq, refreshPaths, refreshFrontPaths,
    mem_product, Fintype.mem_piFinset, ChallengeTree.IsPath]

section Node

variable {R E : Type*} [CommRing R] [CommRing E] {ℓ₀ ℓ₁ ℓ₂ m J ν t κ K : ℕ}

/-- The step prover of a refresh node: the children's commitments `cms`, the refresh front end's
prover `fe`, the fold's messages `F` and `G`, and the output witness `W(y)` with slack `1` at each
tuple `y`. -/
def laneRefreshNodeProver (cms : Fin K → Fin κ → R)
    (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν K)
    (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
    (W : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K → Fin m → R) :
    LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ J ν m t κ K :=
  ⟨cms, fe, fun τ => ⟨F τ, G τ, fun δ α c => ⟨W (τ, δ, α, c), 1⟩⟩⟩

end Node

section Chain

variable {q : ℕ} [Fact q.Prime] {R : Type u} {E : Type v} [CommRing R] [Algebra (ZMod q) R]
  [Field E] [Algebra (ZMod q) E] {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ}

namespace TwoSlotChain

variable (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- The instance a refresh node's child receives at `y = ((π, σ), δ, α_f, c)`: the refresh step's
output accumulator over the fresh input and the children, at its own point `r'` with the
multipliers `laneMult` of `π`. -/
noncomputable def refreshNext (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (cms : Fin K → Fin κ → R) (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K)
    (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t :=
  stackInst (slackAcc (hfoldVerifier (laneRefreshFoldInput inst cmf cms fe y.1) y.2.1 y.2.2.1
      (F y.1 y.2.1) (G y.1 y.2.1 y.2.2.1) y.2.2.2))
    y.1.1.1.2.2.2.2
    (laneMult C.cr C.ctw C.idx C.bE C.bits (inst.toLin C.bE C.rt) y.1.1.1.2.1 y.1.1.1.2.2.2.2
      y.1.1.2)

/-- The output accumulator of a refresh node's step prover is the instance its child receives. -/
theorem laneRefreshStepOut_nodeProver (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cmf : Fin κ → R) (cms : Fin K → Fin κ → R)
    (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K)
    (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
    (W : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K → Fin m → R)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :
    laneRefreshStepOut C.cr C.ctw C.idx C.bE C.rt C.bits inst cmf
        (laneRefreshNodeProver cms fe F G W) y =
      C.refreshNext inst cmf cms fe F G y :=
  rfl

/-- The slots after a light fold at `y`: the selected slot holds the step's output accumulator. -/
noncomputable def lightSlots (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t :=
  Function.update insts sch.previous
    (laneNext C.toLaneChain (insts sch.previous) cm1 fe F G y)

/-- The slots after a refresh fold at `y`: the selected slot holds the refresh step's output
accumulator. -/
noncomputable def refreshSlots (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (cms : Fin K → Fin κ → R) (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K)
    (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :
    CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t :=
  Function.update insts sch.previous (C.refreshNext (insts sch.previous) cmf cms fe F G y)

end TwoSlotChain

/-- The extractor, from a strategy giving the rewinding choices at each node as a function of the
tuples sent before it (latest first). It returns a witness for each slot. At a light node the
selected slot's is `w̄_0 = W(c) − c (c − c')⁻¹(W(c) − W(c'))`; at a refresh node it is the parent
`∑_j radix^j w̄_{j+1}` of the star's openings at the strategy's node; for the witnesses `W` it
returns for the children's selected slot. The other slot's witness is the one it returns for the
child at the strategy's base tuple. -/
noncomputable def twoSlotExt (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :
    List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) → Schedule →
      (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K → CircuitKind → Fin m → R
  | _, _, _, .leaf w => w
  | h, sch, insts, .light cm1 _ fe F G next =>
      Function.update
        (twoSlotExt C st (.inl (st h).1.base :: h) (sch.advance C.cap)
          (C.lightSlots sch insts cm1 fe F G (st h).1.base) (next (st h).1.base))
        sch.previous
        (bindExtract (stackNodeProver fe F G fun y =>
            twoSlotExt C st (.inl y :: h) (sch.advance C.cap)
              (C.lightSlots sch insts cm1 fe F G y) (next y) sch.previous)
          (st h).1.τ (st h).1.δ (st h).1.α (st h).1.c (st h).1.c' 0)
  | h, sch, insts, .refresh cmf _ cms fe F G next =>
      Function.update
        (twoSlotExt C st (.inr (st h).2.base :: h) (sch.advance C.cap)
          (C.refreshSlots sch insts cmf cms fe F G (st h).2.base) (next (st h).2.base))
        sch.previous
        (recomb C.radix fun j => starExtract (laneRefreshNodeProver cms fe F G fun y =>
            twoSlotExt C st (.inr y :: h) (sch.advance C.cap)
              (C.refreshSlots sch insts cmf cms fe F G y) (next y) sch.previous).fold
          (st h).2.z (st h).2.cb (st h).2.ca j.succ)

namespace TwoSlotChain

variable (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- The witnesses the extractor returns for the child of a light node at `y`. -/
noncomputable def lightKids (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : CircuitKind → Fin m → R :=
  twoSlotExt C st (.inl y :: h) (sch.advance C.cap) (C.lightSlots sch insts cm1 fe F G y) (next y)

/-- The step prover of a light node: its output at `y` is the witness the extractor returns for
the selected slot of the child at `y`. -/
noncomputable def lightProver (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) :
    StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t :=
  stackNodeProver fe F G fun y => C.lightKids st h sch insts cm1 fe F G next y sch.previous

/-- The witnesses the extractor returns for the child of a refresh node at `y`. -/
noncomputable def refreshKids (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (cms : Fin K → Fin κ → R) (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K)
    (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
    (next : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) : CircuitKind → Fin m → R :=
  twoSlotExt C st (.inr y :: h) (sch.advance C.cap) (C.refreshSlots sch insts cmf cms fe F G y)
    (next y)

/-- The step prover of a refresh node: its output at `y` is the witness the extractor returns for
the selected slot of the child at `y`. -/
noncomputable def refreshProver (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (cms : Fin K → Fin κ → R) (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K)
    (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
    (next : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) :
    LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K :=
  laneRefreshNodeProver cms fe F G fun y =>
    C.refreshKids st h sch insts cmf cms fe F G next y sch.previous

/-- At a light node the extractor keeps the base child's witnesses and replaces the selected
slot's by `bindExtract`'s accumulator opening. -/
theorem twoSlotExt_light (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (x : (Fin ℓz → Bool) → ZMod q) (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) :
    twoSlotExt C st h sch insts (.light cm1 x fe F G next) =
      Function.update (C.lightKids st h sch insts cm1 fe F G next (st h).1.base) sch.previous
        (bindExtract (C.lightProver st h sch insts cm1 fe F G next)
          (st h).1.τ (st h).1.δ (st h).1.α (st h).1.c (st h).1.c' 0) := by
  rw [twoSlotExt]
  rfl

/-- At a refresh node the extractor keeps the base child's witnesses and replaces the selected
slot's by the parent of the star's openings. -/
theorem twoSlotExt_refresh (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (x : (Fin ℓz → Bool) → ZMod q) (cms : Fin K → Fin κ → R)
    (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K)
    (F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R)
    (next : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) :
    twoSlotExt C st h sch insts (.refresh cmf x cms fe F G next) =
      Function.update (C.refreshKids st h sch insts cmf cms fe F G next (st h).2.base)
        sch.previous
        (recomb C.radix fun j =>
          starExtract (C.refreshProver st h sch insts cmf cms fe F G next).fold
            (st h).2.z (st h).2.cb (st h).2.ca j.succ) := by
  rw [twoSlotExt]
  rfl

/-- A node `((π, σ), δ, α_f)` of a refresh step's grids: every coordinate of `π` in `S`, and
`σ, δ, α_f` in the grid of `C`. -/
def RNode (z : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R) : Prop :=
  z.1.1 ∈ refreshPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ∧ z.1.2 ∈ C.grid ∧ z.2.1 ∈ C.grid ∧ z.2.2 ∈ C.grid

/-- Every challenge of a refresh tuple `y = ((π, σ), δ, α_f, c)` lies in its grid, with
`c ∈ grid^{K+1}`. -/
def RLeaf (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) : Prop :=
  C.RNode (y.1, y.2.1, y.2.2.1) ∧ ∀ i, y.2.2.2 i ∈ C.grid

/-- The verifier accepts the tree from the schedule state `sch` and the slots `insts`, on every
branch of the grids, on the schedule of the scheme's `verify` and `finalCheck`
(`Spec.IVC.Scheme.TwoSlot`). A light node stands where the schedule's kind is `light`, the
selected slot's depth below the cap; at every leaf of the grids the front end accepts the path on
the selected slot and `G` passes DR-001's checks at degree `1`. A refresh node stands where the
kind is `refresh` and the selected slot's depth is at most the cap, so exactly the cap
(`Accepts.refresh_depth`); the children's commitments recombine to the selected slot's,
`∑_j radix^j cm_j = cm`, and at every leaf of the grids, `c ∈ grid^{K+1}`, the refresh front end
accepts the path and `G` passes. At the end both depths are within the cap and each final witness
is in `LaneAccRel` with bound `γ_fin` of its slot's depth. -/
def Accepts : Schedule → (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
    TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K → Prop
  | sch, insts, .leaf w => sch.within C.cap ∧
      ∀ k, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
        (C.γfin (sch.depths.get k)) (insts k) (w k)
  | sch, insts, .light cm1 x fe F G next => sch.kind C.cap = .light ∧ ∀ y, C.Leaf y →
      fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x (insts sch.previous)
          y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1) ∧
        Accepts (sch.advance C.cap) (C.lightSlots sch insts cm1 fe F G y) (next y)
  | sch, insts, .refresh cmf x cms fe F G next => sch.kind C.cap = .refresh ∧
      sch.activeDepth ≤ C.cap ∧ recomb C.radix cms = (insts sch.previous).cm ∧ ∀ y, C.RLeaf y →
        fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.radix C.b C.cs C.P x
            (insts sch.previous) y.1.1 ∧
          hfoldChecks 1 (G y.1 y.2.1 y.2.2.1) ∧
          Accepts (sch.advance C.cap) (C.refreshSlots sch insts cmf cms fe F G y) (next y)

/-- An accepted refresh node folds a slot at depth exactly the cap. -/
theorem Accepts.refresh_depth {sch : Schedule}
    {insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t} {cmf : Fin κ → R}
    {x : (Fin ℓz → Bool) → ZMod q} {cms : Fin K → Fin κ → R}
    {fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K}
    {F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R}
    {G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R}
    {next : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K}
    (hA : C.Accepts sch insts (.refresh cmf x cms fe F G next)) : sch.activeDepth = C.cap := by
  simp only [Accepts] at hA
  have hge : ¬ sch.activeDepth < C.cap := fun hlt => by
    have hkind := (TwoSlot.Schedule.kind_light_iff sch C.cap).mpr hlt
    rw [hA.1] at hkind
    cases hkind
  omega

/-- Every break of the tree is `0`: at a light node, `bindCollision` of the node's prover at every
leaf of the grids; at a refresh node, `starCollision` of every input between the openings of every
node of the grids and those of the strategy's node, on the strategy's star. -/
def AllZero (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :
    List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) → Schedule →
      (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K → Prop
  | _, _, _, .leaf _ => True
  | h, sch, insts, .light cm1 _ fe F G next => ∀ y, C.Leaf y →
      bindCollision (C.lightProver st h sch insts cm1 fe F G next)
        (st h).1.τ (st h).1.δ (st h).1.α (st h).1.c (st h).1.c' y = 0 ∧
      AllZero st (.inl y :: h) (sch.advance C.cap) (C.lightSlots sch insts cm1 fe F G y) (next y)
  | h, sch, insts, .refresh cmf _ cms fe F G next =>
      (∀ z, C.RNode z → ∀ i,
        starCollision (C.refreshProver st h sch insts cmf cms fe F G next).fold
          (st h).2.z (st h).2.cb (st h).2.ca z (st h).2.cb (st h).2.ca i = 0) ∧
      ∀ y, C.RLeaf y → AllZero st (.inr y :: h) (sch.advance C.cap)
        (C.refreshSlots sch insts cmf cms fe F G y) (next y)

/-- At every node whose subtrees have only zero breaks, every break of the node is `0` or a
solution of `MSIS_{βl d}` at a light node that folds a slot at depth `d`, of `MSIS_{βr}` at a
refresh node. -/
def CollOK (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) (βl : ℕ → ℕ) (βr : ℕ) :
    List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) → Schedule →
      (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K → Prop
  | _, _, _, .leaf _ => True
  | h, sch, insts, .light cm1 _ fe F G next =>
      ((∀ y, C.Leaf y → C.AllZero st (.inl y :: h) (sch.advance C.cap)
          (C.lightSlots sch insts cm1 fe F G y) (next y)) →
        ∀ y, C.Leaf y →
          bindCollision (C.lightProver st h sch insts cm1 fe F G next)
            (st h).1.τ (st h).1.δ (st h).1.α (st h).1.c (st h).1.c' y = 0 ∨
          IsMSISSolution C.N C.A (βl sch.activeDepth)
            (bindCollision (C.lightProver st h sch insts cm1 fe F G next)
              (st h).1.τ (st h).1.δ (st h).1.α (st h).1.c (st h).1.c' y)) ∧
      ∀ y, C.Leaf y → CollOK st βl βr (.inl y :: h) (sch.advance C.cap)
        (C.lightSlots sch insts cm1 fe F G y) (next y)
  | h, sch, insts, .refresh cmf _ cms fe F G next =>
      ((∀ y, C.RLeaf y → C.AllZero st (.inr y :: h) (sch.advance C.cap)
          (C.refreshSlots sch insts cmf cms fe F G y) (next y)) →
        ∀ z, C.RNode z → ∀ i,
          starCollision (C.refreshProver st h sch insts cmf cms fe F G next).fold
            (st h).2.z (st h).2.cb (st h).2.ca z (st h).2.cb (st h).2.ca i = 0 ∨
          IsMSISSolution C.N C.A βr
            (starCollision (C.refreshProver st h sch insts cmf cms fe F G next).fold
              (st h).2.z (st h).2.cb (st h).2.ca z (st h).2.cb (st h).2.ca i)) ∧
      ∀ y, C.RLeaf y → CollOK st βl βr (.inr y :: h) (sch.advance C.cap)
        (C.refreshSlots sch insts cmf cms fe F G y) (next y)

/-- Some node of the tree, on some branch of the grids, has a break that is a solution of
`MSIS_{βl d}` at a light node that folds a slot at depth `d`, of `MSIS_{βr}` at a refresh node. -/
def SomeMSIS (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) (βl : ℕ → ℕ) (βr : ℕ) :
    List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) → Schedule →
      (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K → Prop
  | _, _, _, .leaf _ => False
  | h, sch, insts, .light cm1 _ fe F G next =>
      (∃ y, C.Leaf y ∧ IsMSISSolution C.N C.A (βl sch.activeDepth)
        (bindCollision (C.lightProver st h sch insts cm1 fe F G next)
          (st h).1.τ (st h).1.δ (st h).1.α (st h).1.c (st h).1.c' y)) ∨
      ∃ y, C.Leaf y ∧ SomeMSIS st βl βr (.inl y :: h) (sch.advance C.cap)
        (C.lightSlots sch insts cm1 fe F G y) (next y)
  | h, sch, insts, .refresh cmf _ cms fe F G next =>
      (∃ z, C.RNode z ∧ ∃ i, IsMSISSolution C.N C.A βr
        (starCollision (C.refreshProver st h sch insts cmf cms fe F G next).fold
          (st h).2.z (st h).2.cb (st h).2.ca z (st h).2.cb (st h).2.ca i)) ∨
      ∃ y, C.RLeaf y ∧ SomeMSIS st βl βr (.inr y :: h) (sch.advance C.cap)
        (C.refreshSlots sch insts cmf cms fe F G y) (next y)

/-- Every fresh opening of the tree, on every branch, is in `CCSFreshRelLane` with bound `b − 1`
for its node's commitment and public values: a light node's `w̄_1`, a refresh node's `w̄_0`. -/
def FreshOK (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) :
    List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) → Schedule →
      (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K → Prop
  | _, _, _, .leaf _ => True
  | h, sch, insts, .light cm1 x fe F G next =>
      CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P x (C.b - 1) cm1
        (bindExtract (C.lightProver st h sch insts cm1 fe F G next)
          (st h).1.τ (st h).1.δ (st h).1.α (st h).1.c (st h).1.c' 1) ∧
      ∀ y, C.Leaf y → FreshOK st (.inl y :: h) (sch.advance C.cap)
        (C.lightSlots sch insts cm1 fe F G y) (next y)
  | h, sch, insts, .refresh cmf x cms fe F G next =>
      CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P x (C.b - 1) cmf
        (starExtract (C.refreshProver st h sch insts cmf cms fe F G next).fold
          (st h).2.z (st h).2.cb (st h).2.ca 0) ∧
      ∀ y, C.RLeaf y → FreshOK st (.inr y :: h) (sch.advance C.cap)
        (C.refreshSlots sch insts cmf cms fe F G y) (next y)

/-- The witness the extractor returns for each slot at every node, on every branch, is in
`LaneAccRel` at the slot's instance with bound `γ d` for a slot at depth `d`. -/
def AccOK (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) (γ : ℕ → ℕ) :
    List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) → Schedule →
      (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K → Prop
  | _, sch, insts, .leaf w => ∀ k, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
      (γ (sch.depths.get k)) (insts k) (w k)
  | h, sch, insts, .light cm1 x fe F G next =>
      (∀ k, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) (γ (sch.depths.get k))
        (insts k) (twoSlotExt C st h sch insts (.light cm1 x fe F G next) k)) ∧
      ∀ y, C.Leaf y → AccOK st γ (.inl y :: h) (sch.advance C.cap)
        (C.lightSlots sch insts cm1 fe F G y) (next y)
  | h, sch, insts, .refresh cmf x cms fe F G next =>
      (∀ k, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) (γ (sch.depths.get k))
        (insts k) (twoSlotExt C st h sch insts (.refresh cmf x cms fe F G next) k)) ∧
      ∀ y, C.RLeaf y → AccOK st γ (.inr y :: h) (sch.advance C.cap)
        (C.refreshSlots sch insts cmf cms fe F G y) (next y)

/-- A strategy is valid: every light choice is two leaves of the grids that differ in `c` alone,
and every refresh choice a node of the grids and a star of `grid^{K+1}` with
`c_{b,i} ≠ c_{a,i}`. -/
def ValidStrategy (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) : Prop :=
  ∀ h, C.Leaf (st h).1.base ∧ C.Leaf ((st h).1.τ, (st h).1.δ, (st h).1.α, (st h).1.c') ∧
    (st h).1.c ≠ (st h).1.c' ∧ C.RNode (st h).2.z ∧
    ∀ i, (st h).2.cb i ∈ C.grid ∧ (st h).2.ca i ∈ C.grid ∧ (st h).2.cb i ≠ (st h).2.ca i

/-- Larger bounds keep `CollOK`. -/
theorem CollOK.mono {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} {βl βl' : ℕ → ℕ} {βr βr' : ℕ}
    (hl : ∀ d, βl d ≤ βl' d) (hr : βr ≤ βr') :
    ∀ (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) (h) (sch) (insts),
      C.CollOK st βl βr h sch insts tr → C.CollOK st βl' βr' h sch insts tr := by
  intro tr
  induction tr with
  | leaf w => exact fun _ _ _ _ => trivial
  | light cm1 x fe F G next ih =>
    intro h sch insts hok
    simp only [CollOK] at hok ⊢
    exact ⟨fun hz y hy => (hok.1 hz y hy).imp_right fun hs =>
      ⟨hs.1, hs.2.1, hs.2.2.trans (hl _)⟩, fun y hy => ih y _ _ _ (hok.2 y hy)⟩
  | refresh cmf x cms fe F G next ih =>
    intro h sch insts hok
    simp only [CollOK] at hok ⊢
    exact ⟨fun hz z hz' i => (hok.1 hz z hz' i).imp_right fun hs =>
      ⟨hs.1, hs.2.1, hs.2.2.trans hr⟩, fun y hy => ih y _ _ _ (hok.2 y hy)⟩

/-- From `CollOK`, by induction on the tree: every break of the tree is `0`, or some node, on
some branch of the grids, has a break that is a Module-SIS solution at its node's bound. -/
theorem CollOK.allZero_or_someMSIS {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} {βl : ℕ → ℕ}
    {βr : ℕ} :
    ∀ (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) (h) (sch) (insts),
      C.CollOK st βl βr h sch insts tr →
        C.AllZero st h sch insts tr ∨ C.SomeMSIS st βl βr h sch insts tr := by
  intro tr
  induction tr with
  | leaf w => exact fun _ _ _ _ => Or.inl trivial
  | light cm1 x fe F G next ih =>
    intro h sch insts hok
    simp only [CollOK] at hok
    simp only [AllZero, SomeMSIS]
    refine or_iff_not_imp_right.mpr fun hno => ?_
    obtain ⟨hnode, hkid⟩ := not_or.mp hno
    have kids := fun y hy =>
      (ih y _ _ _ (hok.2 y hy)).resolve_right fun hs => hkid ⟨y, hy, hs⟩
    exact fun y hy =>
      ⟨(hok.1 kids y hy).resolve_right fun hs => hnode ⟨y, hy, hs⟩, kids y hy⟩
  | refresh cmf x cms fe F G next ih =>
    intro h sch insts hok
    simp only [CollOK] at hok
    simp only [AllZero, SomeMSIS]
    refine or_iff_not_imp_right.mpr fun hno => ?_
    obtain ⟨hnode, hkid⟩ := not_or.mp hno
    have kids := fun y hy =>
      (ih y _ _ _ (hok.2 y hy)).resolve_right fun hs => hkid ⟨y, hy, hs⟩
    exact ⟨fun z hz i => (hok.1 kids z hz i).resolve_right fun hs => hnode ⟨z, hz, i, hs⟩,
      kids⟩

/-- At one bound `β` for every node, `SomeMSIS` gives a solution of `MSIS_β` for the key. -/
theorem SomeMSIS.exists_solution {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} {β : ℕ} :
    ∀ (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) (h) (sch) (insts),
      C.SomeMSIS st (fun _ => β) β h sch insts tr → ∃ v, IsMSISSolution C.N C.A β v := by
  intro tr
  induction tr with
  | leaf w => exact fun _ _ _ hs => hs.elim
  | light cm1 x fe F G next ih =>
    intro h sch insts hs
    simp only [SomeMSIS] at hs
    rcases hs with ⟨y, -, hy⟩ | ⟨y, -, hy⟩
    · exact ⟨_, hy⟩
    · exact ih y _ _ _ hy
  | refresh cmf x cms fe F G next ih =>
    intro h sch insts hs
    simp only [SomeMSIS] at hs
    rcases hs with ⟨z, -, i, hz⟩ | ⟨y, -, hy⟩
    · exact ⟨_, hz⟩
    · exact ih y _ _ _ hy

/-- The root's extracted witnesses are in `LaneAccRel` with the bounds of their slots' depths. -/
theorem AccOK.root {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} {γ : ℕ → ℕ}
    {tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K}
    {h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)} {sch : Schedule}
    {insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t}
    (hok : C.AccOK st γ h sch insts tr) (k : CircuitKind) :
    LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) (γ (sch.depths.get k)) (insts k)
      (twoSlotExt C st h sch insts tr k) := by
  cases tr with
  | leaf w => exact hok k
  | light cm1 x fe F G next => exact hok.1 k
  | refresh cmf x cms fe F G next => exact hok.1 k

/-- The nodes of the refresh step's tree on the full grids are `C.RNode`. -/
theorem laneRefreshNode_iff (z : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R) :
    LaneRefreshNode (refreshTree (fun _ _ => C.S) (fun _ _ _ => C.S) (fun _ _ => C.S)
        (fun _ _ _ => C.S) (fun _ _ _ _ _ _ => C.S) (fun _ _ _ => C.S)) (fun _ => C.grid)
        (fun _ => C.grid) (fun _ _ => C.grid) z ↔ C.RNode z := by
  simp only [LaneRefreshNode, mem_refreshTree_const, RNode]

/-- Extraction at one refresh node, on the full grids. Let the norm be the largest centred
coefficient, `1 ≤ b`, `D ≤ M`, at least one child, `ν ≤ 2^t` stacked rows, the grid inside `C`
with at least `ν` and `t + 1` elements, and `S` with at least `3` and `K + 1` elements and more
than `max(2b, deg + 1)`. Take a node `(cm_f, x, cm_j, fe, F, G)` from `inst` whose children's
commitments recombine to `cm` and whose refresh front end and `G` pass at every leaf of the grids,
the witnesses `W(y)` of its children in `LaneAccRel` with bound `γ` at each leaf `y`, a node `z_0`
of the grids and a star `(c_b, c_a)` of `grid^{K+1}` with `c_{b,i} ≠ c_{a,i}`. Then the break of
every input between any node's openings on the star and `z_0`'s is `0` or a solution of
`MSIS_{8Tγ}`, and if every break is `0`, `z_0`'s openings are valid (`LaneRefreshBindValid`): the
fresh opening in `CCSFreshRelLane` with bound `b − 1`, and the parent in `LaneAccRel` at `inst`'s
point and multipliers with bound `(b − 1) ∑_{j < K} radix^j`, whatever `γ` is. -/
theorem extract_refresh
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid) (hS3 : 3 ≤ #C.S)
    (hSK : K + 1 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t} {cmf : Fin κ → R}
    {x : (Fin ℓz → Bool) → ZMod q} {cms : Fin K → Fin κ → R}
    {fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K}
    {F : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R}
    {G : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin (K + 1)) R}
    {W : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K → Fin m → R} {γ : ℕ}
    (hcms : recomb C.radix cms = inst.cm)
    (hA : ∀ y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K, C.RLeaf y →
      fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.radix C.b C.cs C.P x inst y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1))
    (hW : ∀ y, C.RLeaf y → LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) γ
      (C.refreshNext inst cmf cms fe F G y) (W y))
    {z₀ : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R} {cb ca : Fin (K + 1) → R}
    (h₀ : C.RNode z₀) (hstar : ∀ i, cb i ∈ C.grid ∧ ca i ∈ C.grid ∧ cb i ≠ ca i) :
    (∀ z, C.RNode z → ∀ i,
        starCollision (laneRefreshNodeProver cms fe F G W).fold z₀ cb ca z cb ca i = 0 ∨
          IsMSISSolution C.N C.A (8 * Ch.T * γ)
            (starCollision (laneRefreshNodeProver cms fe F G W).fold z₀ cb ca z cb ca i)) ∧
      ((∀ z, C.RNode z → ∀ i,
          starCollision (laneRefreshNodeProver cms fe F G W).fold z₀ cb ca z cb ca i = 0) →
        LaneRefreshBindValid C.cr C.bE C.rt C.pos C.lay C.radix C.N C.A C.cs C.P x C.b inst cmf
          (starExtract (laneRefreshNodeProver cms fe F G W).fold z₀ cb ca)) := by
  have h1S : 1 < #C.S := by omega
  have hleaf : ∀ y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K, LaneRefreshLeaf
      (refreshTree (fun _ _ => C.S) (fun _ _ _ => C.S) (fun _ _ => C.S) (fun _ _ _ => C.S)
        (fun _ _ _ _ _ _ => C.S) (fun _ _ _ => C.S))
      (fun _ => C.grid) (fun _ => C.grid) (fun _ _ => C.grid) (fun _ => cb) (fun _ => ca) y →
        C.RLeaf y := fun y hy => by
    refine ⟨(C.laneRefreshNode_iff _).mp hy.1, fun i => ?_⟩
    rcases hy.2 with e | ⟨j, e⟩
    · rw [e]
      exact (hstar i).1
    · rw [e]
      exact update_mem (fun l => (hstar l).1) (fun l => (hstar l).2.1) j i
  have key := laneRefresh_step_tree_extract (cr := C.cr) (ctw := C.ctw) (idx := C.idx)
    (bE := C.bE) (rt := C.rt) (pos := C.pos) (lay := C.lay) (bits := C.bits) (d := C.radix) hN hb
    hDM hK hn Ch C.A C.cs C.P x inst cmf (laneRefreshNodeProver cms fe F G W) (γ := γ)
    (Tα := fun _ _ => C.S) (fun _ _ => h1S) (Tβ := fun _ _ _ => C.S) (fun _ _ _ => h1S)
    (Sθ := fun _ _ => C.S) (fun _ _ => hSK) (Sγ := fun _ _ _ => C.S) (fun _ _ _ => hS3)
    (Tr := fun _ _ _ _ _ _ => C.S) (fun _ _ _ _ _ _ => hSd)
    (Tlam := fun _ _ _ => C.S) (fun _ _ _ => h1S)
    (Sσ := fun _ => C.grid) (fun _ _ => ⟨cb 0, (hstar 0).1⟩) (Sδ := fun _ => C.grid)
    (fun _ _ _ _ => ⟨hgrid, hσ⟩) (Sα := fun _ _ => C.grid) (fun _ _ _ _ _ _ => ⟨hgrid, hα⟩)
    (cb := fun _ => cb) (ca := fun _ => ca)
    (fun _ _ i => ⟨hgrid (hstar i).1, hgrid (hstar i).2.1, (hstar i).2.2⟩)
    (fun y hy => by
      have hy' := hleaf y hy
      exact ⟨hcms, (hA y hy').1, (hA y hy').2, rfl,
        (hAccRel_slackRowPoly_iff _ _ _ _ _ _).mpr
          ((laneAccRel_stackInst_iff C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) _ _ _ _ _).mp
            (hW y hy'))⟩)
    ((C.laneRefreshNode_iff z₀).mpr h₀)
  exact ⟨fun z hz i => key.1 z ((C.laneRefreshNode_iff z).mpr hz) i,
    fun hz => key.2 fun z hz' i => hz z ((C.laneRefreshNode_iff z).mp hz') i⟩

/-- Extraction backwards over a two-slot run. Let the norm be the largest centred coefficient,
`1 ≤ b`, `D ≤ M`, at least one child, `ν ≤ 2^t` stacked rows, the grid inside `C` with at least
`ν` and `t + 1` elements, `S` with at least `3` and `K + 1` elements and more than
`max(2b, deg + 1)`, a refresh's recovered bound `(b − 1) ∑_{j < K} radix^j` at most `γ_max`, the
final check's bound at most `γ(d) = γ_max + (cap − d) T (b − 1)` at every depth `d ≤ cap`, and a
valid strategy. For every tree that the verifier accepts from the schedule state `sch` and the slots
`insts`, by induction on the tree:

* `CollOK`: at every node whose subtrees have only zero breaks, every break of the node is `0` or
  a solution of `MSIS_{6Tγ(d + 1)}` at a light node that folds a slot at depth `d`, of
  `MSIS_{8Tγ(0)}` at a refresh node;
* if every break is `0`, at every node the extracted witness of each slot is in `LaneAccRel` at
  the slot's instance with bound `γ(d)` for a slot at depth `d` (`AccOK`), and every fresh opening
  is in `CCSFreshRelLane` with bound `b − 1` for its node's commitment and public values
  (`FreshOK`).

A light node recovers its input at its output bound plus `T(b − 1)`; a refresh node recovers its
parent at `(b − 1) ∑_{j < K} radix^j`, whatever its output bound is. No bound reads the run's
length. -/
theorem extract (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid) (hS3 : 3 ≤ #C.S)
    (hSK : K + 1 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    (hR : (C.b - 1) * ∑ j ∈ range K, C.radix ^ j ≤ C.γmax)
    (hfin : ∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1))
    {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} (hst : C.ValidStrategy st) :
    ∀ (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K) (h) (sch : Schedule)
      (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t), C.Accepts sch insts tr →
      C.CollOK st (fun d => 6 * Ch.T * (C.γmax + (C.cap - (d + 1)) * Ch.T * (C.b - 1)))
          (8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1))) h sch insts tr ∧
        (C.AllZero st h sch insts tr →
          C.AccOK st (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) h sch insts tr ∧
            C.FreshOK st h sch insts tr) := by
  intro tr
  induction tr with
  | leaf w =>
    intro h sch insts hA
    simp only [Accepts] at hA
    simp only [CollOK, AllZero, AccOK, FreshOK]
    exact ⟨trivial, fun _ => ⟨fun k => (hA.2 k).mono (hfin _ (hA.1 k)), trivial⟩⟩
  | light cm1 x fe F G next ih =>
    intro h sch insts hA
    simp only [Accepts] at hA
    obtain ⟨hkind, hA⟩ := hA
    have hlt : sch.activeDepth < C.cap := (TwoSlot.Schedule.kind_light_iff sch C.cap).mp hkind
    have hch := fun y (hy : C.Leaf y) =>
      ih y (.inl y :: h) (sch.advance C.cap) (C.lightSlots sch insts cm1 fe F G y) (hA y hy).2.2
    obtain ⟨h₀, h₀', hne, -⟩ := hst h
    have hkid : ∀ y, C.Leaf y → C.AllZero st (.inl y :: h) (sch.advance C.cap)
        (C.lightSlots sch insts cm1 fe F G y) (next y) →
        LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
          (C.γmax + (C.cap - (sch.activeDepth + 1)) * Ch.T * (C.b - 1))
          (laneNext C.toLaneChain (insts sch.previous) cm1 fe F G y)
          (C.lightKids st h sch insts cm1 fe F G next y sch.previous) := fun y hy hz => by
      have hroot := AccOK.root C ((hch y hy).2 hz).1 sch.previous
      rw [TwoSlot.Schedule.depth_light sch C.cap hkind, lightSlots, Function.update_self] at hroot
      exact hroot
    have key := fun (hz : ∀ y, C.Leaf y → C.AllZero st (.inl y :: h) (sch.advance C.cap)
        (C.lightSlots sch insts cm1 fe F G y) (next y)) =>
      C.toLaneChain.extract_fold hN hb hDM hn Ch hgrid hσ hα hS3 hSd
        (fun y hy => ⟨(hA y hy).1, (hA y hy).2.1⟩) (fun y hy => hkid y hy (hz y hy)) h₀ h₀' hne
    simp only [CollOK, AllZero, AccOK, FreshOK]
    refine ⟨⟨fun hz y hy => (key hz).1 y hy, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    have hz := fun y hy => (hzero y hy).2
    obtain ⟨hfr, hacc⟩ := (key hz).2 fun y hy => (hzero y hy).1
    refine ⟨⟨fun k => ?_, fun y hy => ((hch y hy).2 (hz y hy)).1⟩, hfr,
      fun y hy => ((hch y hy).2 (hz y hy)).2⟩
    rw [twoSlotExt_light]
    by_cases hk : k = sch.previous
    · subst hk
      rw [Function.update_self]
      refine hacc.mono (le_of_eq ?_)
      show C.γmax + (C.cap - (sch.activeDepth + 1)) * Ch.T * (C.b - 1) + Ch.T * (C.b - 1) =
        C.γmax + (C.cap - sch.activeDepth) * Ch.T * (C.b - 1)
      have e : C.cap - sch.activeDepth = C.cap - (sch.activeDepth + 1) + 1 := by omega
      rw [e]
      ring
    · rw [Function.update_of_ne hk]
      have hroot := AccOK.root C ((hch _ h₀).2 (hz _ h₀)).1 k
      rw [sch.unchanged C.cap k hk, lightSlots, Function.update_of_ne hk] at hroot
      exact hroot
  | refresh cmf x cms fe F G next ih =>
    intro h sch insts hA
    simp only [Accepts] at hA
    obtain ⟨hkind, -, hcms, hA⟩ := hA
    have hch := fun y (hy : C.RLeaf y) =>
      ih y (.inr y :: h) (sch.advance C.cap) (C.refreshSlots sch insts cmf cms fe F G y)
        (hA y hy).2.2
    obtain ⟨-, -, -, h₀, hstar⟩ := hst h
    have hbase : C.RLeaf (st h).2.base := ⟨h₀, fun i => (hstar i).1⟩
    have hkid : ∀ y, C.RLeaf y → C.AllZero st (.inr y :: h) (sch.advance C.cap)
        (C.refreshSlots sch insts cmf cms fe F G y) (next y) →
        LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
          (C.γmax + C.cap * Ch.T * (C.b - 1))
          (C.refreshNext (insts sch.previous) cmf cms fe F G y)
          (C.refreshKids st h sch insts cmf cms fe F G next y sch.previous) := fun y hy hz => by
      have hroot := AccOK.root C ((hch y hy).2 hz).1 sch.previous
      rw [TwoSlot.Schedule.depth_refresh sch C.cap hkind, refreshSlots, Function.update_self,
        Nat.sub_zero] at hroot
      exact hroot
    have key := fun (hz : ∀ y, C.RLeaf y → C.AllZero st (.inr y :: h) (sch.advance C.cap)
        (C.refreshSlots sch insts cmf cms fe F G y) (next y)) =>
      C.extract_refresh hN hb hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hcms
        (fun y hy => ⟨(hA y hy).1, (hA y hy).2.1⟩) (fun y hy => hkid y hy (hz y hy)) h₀ hstar
    simp only [CollOK, AllZero, AccOK, FreshOK]
    refine ⟨⟨fun hz z hz' i => (key hz).1 z hz' i, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    obtain ⟨hfr, hacc⟩ := (key hzero.2).2 hzero.1
    refine ⟨⟨fun k => ?_, fun y hy => ((hch y hy).2 (hzero.2 y hy)).1⟩, hfr,
      fun y hy => ((hch y hy).2 (hzero.2 y hy)).2⟩
    rw [twoSlotExt_refresh]
    by_cases hk : k = sch.previous
    · subst hk
      rw [Function.update_self]
      exact hacc.mono (hR.trans (Nat.le_add_right _ _))
    · rw [Function.update_of_ne hk]
      have hroot := AccOK.root C ((hch _ hbase).2 (hzero.2 _ hbase)).1 k
      rw [sch.unchanged C.cap k hk, refreshSlots, Function.update_of_ne hk] at hroot
      exact hroot

/-- A light node's norm is at most the refresh node's: `6Tγ(d + 1) ≤ 8Tγ(0)`. -/
theorem lightNorm_le_refreshNorm (T γ cap B d : ℕ) :
    6 * T * (γ + (cap - (d + 1)) * T * B) ≤ 8 * T * (γ + cap * T * B) := by
  have h : (cap - (d + 1)) * T * B ≤ cap * T * B :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.sub_le _ _))
  calc 6 * T * (γ + (cap - (d + 1)) * T * B) ≤ 6 * T * (γ + cap * T * B) :=
        Nat.mul_le_mul_left _ (Nat.add_le_add_left h _)
    _ ≤ 8 * T * (γ + cap * T * B) :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by norm_num))

/-- `TwoSlotChain.extract` at one norm: under its conditions, every break of every node of an
accepted tree, light or refresh, is `0` or a solution of `MSIS_{8Tγ(0)}` with
`γ(0) = γ_max + cap T (b − 1)`, the largest norm of the run. -/
theorem extract_uniform
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid) (hS3 : 3 ≤ #C.S)
    (hSK : K + 1 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    (hR : (C.b - 1) * ∑ j ∈ range K, C.radix ^ j ≤ C.γmax)
    (hfin : ∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1))
    {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} (hst : C.ValidStrategy st)
    (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (hA : C.Accepts sch insts tr) :
    C.CollOK st (fun _ => 8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1)))
      (8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1))) h sch insts tr :=
  CollOK.mono C (fun d => lightNorm_le_refreshNorm Ch.T C.γmax C.cap (C.b - 1) d) le_rfl tr h sch
    insts (C.extract hN hb hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hR hfin hst tr h sch insts hA).1

/-- `TwoSlotChain.extract` as one alternative: under its conditions, an accepted tree has a node,
on some branch of the grids, whose break is a solution of `MSIS_{8Tγ(0)}` for the key, or at every
node each slot's extracted witness is in `LaneAccRel` with bound `γ(d)` of its depth and every
fresh opening is in `CCSFreshRelLane` with bound `b − 1`. -/
theorem extract_dichotomy
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid) (hS3 : 3 ≤ #C.S)
    (hSK : K + 1 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    (hR : (C.b - 1) * ∑ j ∈ range K, C.radix ^ j ≤ C.γmax)
    (hfin : ∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1))
    {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} (hst : C.ValidStrategy st)
    (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (hA : C.Accepts sch insts tr) :
    C.SomeMSIS st (fun _ => 8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1)))
        (8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1))) h sch insts tr ∨
      (C.AccOK st (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) h sch insts tr ∧
        C.FreshOK st h sch insts tr) :=
  (CollOK.allZero_or_someMSIS C tr h sch insts
    (C.extract_uniform hN hb hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hR hfin hst tr h sch insts
      hA)).symm.imp_right
    (C.extract hN hb hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hR hfin hst tr h sch insts hA).2

end TwoSlotChain

end Chain

/-- The parent's bound at radix `3` with digits in `{−1, 0, 1}`: `2 ∑_{j < K} 3^j + 1 = 3^K`. -/
theorem two_mul_sum_three_pow (K : ℕ) : 2 * ∑ j ∈ range K, 3 ^ j + 1 = 3 ^ K := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [sum_range_succ, pow_succ]
    omega

/-- The largest Module-SIS norm of a two-slot run at radix `3` and `b = 2`, the refresh node's
`8Tγ(0)` with `γ(0) = ∑_{j < K} 3^j + cap T`, in closed form: `4T(3^K − 1) + 8 cap T²`. -/
theorem twoSlotNorm_closed (K cap T : ℕ) :
    8 * T * (∑ j ∈ range K, 3 ^ j + cap * T) = 4 * T * (3 ^ K - 1) + 8 * cap * T ^ 2 := by
  have h : 3 ^ K - 1 = 2 * ∑ j ∈ range K, 3 ^ j := by
    have := two_mul_sum_three_pow K
    omega
  rw [h]
  ring

/-- `K` balanced ternary digits hold `∑_{j < K} 3^j`. -/
theorem digitRange_eq_sum (K : ℕ) : Params.TwoSlot.digitRange K = ∑ j ∈ range K, 3 ^ j := by
  have h := two_mul_sum_three_pow K
  unfold Params.TwoSlot.digitRange
  omega

section Parameters

variable {q : ℕ} [Fact q.Prime] {R : Type u} {E : Type v} [CommRing R] [Algebra (ZMod q) R]
  [Field E] [Algebra (ZMod q) E] {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ}

namespace TwoSlotChain

variable (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- At `T = 128`, `b = 2`, cap `64` and `γ_max = (3^K − 1) / 2`, the bounds and norms of
`TwoSlotChain.extract` are the parameter module's: `γ(d)` is `Params.TwoSlot.gamma K d`, a light
node's `6Tγ(d + 1)` is `Params.TwoSlot.lightNode K d` and a refresh node's `8Tγ(0)` is
`Params.TwoSlot.refreshNode K`. -/
theorem bounds_eq_params (Ch : ChallengeSet C.N) (K : ℕ) (hT : Ch.T = Params.TwoSlot.expansion)
    (hb : C.b = 2) (hcap : C.cap = Params.TwoSlot.cap)
    (hγ : C.γmax = Params.TwoSlot.digitRange K) :
    (∀ d, C.γmax + (C.cap - d) * Ch.T * (C.b - 1) = Params.TwoSlot.gamma K d) ∧
      (∀ d, 6 * Ch.T * (C.γmax + (C.cap - (d + 1)) * Ch.T * (C.b - 1)) =
        Params.TwoSlot.lightNode K d) ∧
      8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1)) = Params.TwoSlot.refreshNode K := by
  have hg : ∀ d, C.γmax + (C.cap - d) * Ch.T * (C.b - 1) = Params.TwoSlot.gamma K d := fun d => by
    rw [hT, hb, hcap, hγ, Params.TwoSlot.gamma, Nat.add_one_sub_one, mul_one]
  refine ⟨hg, fun d => ?_, ?_⟩
  · rw [Params.TwoSlot.lightNode, ← hg (d + 1), hT]
  · rw [Params.TwoSlot.refreshNode, ← hg 0, Nat.sub_zero, hT]

/-- `TwoSlotChain.extract` at the parameter module's numbers. Under `extract`'s conditions on the
ring, the grids and the strategy, at `T = 128`, `b = 2`, radix `3`, cap `64` and
`γ_max = (3^K − 1) / 2` for the refresh's `K` children, with the final check's bound at most
`Params.TwoSlot.gamma K d` at every depth `d ≤ 64`: every break of an accepted tree is `0` or a
solution of `MSIS` at `Params.TwoSlot.lightNode K d` at a light node that folds a slot at depth
`d` and at `Params.TwoSlot.refreshNode K` at a refresh node; at every node it is `0` or a solution
at `Params.TwoSlot.refreshNode K`; and if every break is `0`, each slot at every node opens with
bound `Params.TwoSlot.gamma K` of its depth and every fresh opening is valid. -/
theorem extract_params
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B)
    (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid) (hS3 : 3 ≤ #C.S)
    (hSK : K + 1 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    (hT : Ch.T = Params.TwoSlot.expansion) (hb : C.b = 2) (hradix : C.radix = 3)
    (hcap : C.cap = Params.TwoSlot.cap) (hγ : C.γmax = Params.TwoSlot.digitRange K)
    (hfin : ∀ d ≤ Params.TwoSlot.cap, C.γfin d ≤ Params.TwoSlot.gamma K d)
    {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} (hst : C.ValidStrategy st)
    (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (hA : C.Accepts sch insts tr) :
    C.CollOK st (Params.TwoSlot.lightNode K) (Params.TwoSlot.refreshNode K) h sch insts tr ∧
      C.CollOK st (fun _ => Params.TwoSlot.refreshNode K) (Params.TwoSlot.refreshNode K) h sch
        insts tr ∧
      (C.AllZero st h sch insts tr →
        C.AccOK st (Params.TwoSlot.gamma K) h sch insts tr ∧ C.FreshOK st h sch insts tr) := by
  obtain ⟨hg, hl, hr⟩ := C.bounds_eq_params Ch K hT hb hcap hγ
  have hR : (C.b - 1) * ∑ j ∈ range K, C.radix ^ j ≤ C.γmax := by
    rw [hb, hradix, hγ, digitRange_eq_sum, Nat.add_one_sub_one, one_mul]
  have key := C.extract hN (by omega) hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hR
    (fun d hd => (hfin d (hcap ▸ hd)).trans_eq (hg d).symm) hst tr h sch insts hA
  have el : (fun d => 6 * Ch.T * (C.γmax + (C.cap - (d + 1)) * Ch.T * (C.b - 1))) =
      Params.TwoSlot.lightNode K := funext hl
  have eg : (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) = Params.TwoSlot.gamma K :=
    funext hg
  rw [el, hr, eg] at key
  exact ⟨key.1, CollOK.mono C (Params.TwoSlot.lightNode_le_refreshNode K) le_rfl tr h sch insts
    key.1, key.2⟩

end TwoSlotChain

end Parameters

end ProtogaLattice.Protocols
