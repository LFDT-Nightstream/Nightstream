import tests.Meta.AxiomAudit
import tests.V1.Knowledge
import tests.V1.Binding
import tests.V1.StackChain

/-!
# The stacked run: the model, completeness and non-vacuity

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 4 and 5, its section 8
("Completeness") and "Dropping the refresh": the stacked light step alone, in one slot, with at
most `64` folds per accumulator and no refresh. v1's step is DR-030's on the lane cube
(`tests/V1/LaneRun.lean`). Each `def … : Prop` states one claim, and the
`theorem` after it proves it from the library (`Proofs.Folding.Stack.Chain`,
`Spec.Folding.Stack.Schedule`). The run's extraction is
`StackChainExtraction` (`tests/V1/StackChain.lean`).

The run's model is `tests/V1/StackChain.lean`'s with one kind of node, since v1 has no boot
(DR-002) and no refresh: a deterministic prover over a run of `L` stacked folds is a tree
(`StackTree`) whose node carries the fresh commitment, its public values, the stacked front end's
prover and the fold's messages `F` and `G`, with a child at each tuple `((π, σ), δ, α_f, c)`, and
whose leaf is the final witness. The targets name the library's model: `StackChain`, `StackTree`,
`StackTuple`, `StackPick`, `stackNext`, `stackExt`, `Accepts`, `AllZero`, `CollOK`, `FreshOK`,
`honestTree`, `honestStep`, `honestRun` and `HonestRunAccepts`. `StackChainNodes`,
`StackHonestChainAccepts` and `StackScheduleComplete` pin them to explicit formulas.

* `StackChainNodes`: the leaves of the grids, the instance a child receives (DR-027's output
  accumulator at its own point `r'_hi` and multipliers `G'`), the verifier's checks (`G = 0` at
  degree `1`), the extracted openings and the collisions.
* `StackHonestChainAccepts`, `StackScheduleComplete`: the honest tree is accepted, and every
  honest run under the budget stays within it, every output in its relation with `e* = 0`, the run
  from the all-zero accumulator v1 starts from included.
* `StackChainNonVacuous`: `StackChainExtraction`'s hypotheses hold together at v1's instance for
  every key, on an honest run of `64` folds of a `2^20`-row CCS of degree `7`.

Each non-vacuity target is followed by an `example` that feeds its hypotheses to the theorem it
covers, so that a hypothesis copied wrongly fails the build.
-/

namespace ProtogaLattice.Tests.StackRun

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params
open scoped Matrix

universe u

/-! ## The run's model -/

/-- The run's model written out (DR-027 sections 4 and 5), over any ring setting. For a node
`.fold cm_1 x fe F G next` reached by the tuples `h` from the accumulator `inst`, write `W(y)` for
the witness the extractor returns for the child at `y`, and `((π_0, σ_0), δ_0, α_0, c, c')` for the
strategy's choice at `h`:

1. a leaf of the grids is a tuple whose path has every coordinate of `α`, `β_lo`, `γ`, `r'` and
   `λ⃗` in `S` and whose `σ`, `δ`, `α_f` and `c` lie in the grid;
2. the child at `y = ((π, σ), δ, α_f, c)` receives
   `(cm_0 + c cm_1, r'_hi, G', Ŷ_0 + c Ŷ_1, σ⃗ + α_f δ⃗, ∑_i F_i α_f^i + G(c), u_0 + c)`, with `Ŷ_0`
   and `Ŷ_1` the front end's claims on `π` and `G' = stackMult` the multipliers of `π`, so it
   carries its own point `r'_hi` and multipliers;
3. at degree `1`, `G` passes DR-001's checks exactly when `G = 0`;
4. the verifier accepts a leaf when its witness is in `StackAccRel` with bound `γ_max`, and a node
   when, on every branch of the grids, the stacked front end accepts, `G = 0` and the child is
   accepted;
5. the extractor returns `w̄_0 = W(c) − c w̄_1` with `w̄_1 = (c − c')⁻¹(W(c) − W(c'))`;
6. the collision at `y` is `(c − c')(W(y) − w̄_0 − c_y w̄_1)`, and `AllZero`, `CollOK β` and `FreshOK`
   at the node are: every collision is `0` and the children's are; if the children's are all `0`,
   every collision is `0` or a nonzero kernel vector of `A` of norm at most `β L`, and the
   children's `CollOK β` hold; `w̄_1` is in `CCSFreshRelCoeff` with bound `b − 1` and the children's
   `FreshOK` hold. -/
def StackChainNodes : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t L : ℕ)
    (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (h : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)) (inst : StackAccInst R E κ ℓ₁ s D ν t)
    (cm1 : Fin κ → R) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R)
    (G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R)
    (next : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L)
    (w : Fin m → R) (β : ℕ → ℕ),
    let nx : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → StackAccInst R E κ ℓ₁ s D ν t :=
      stackNext C inst cm1 fe F G
    let W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R := fun y =>
      stackExt C st (y :: h) (nx y) (next y)
    let p := st h
    let w1 : Fin m → R :=
      Ring.inverse (p.c - p.c') • (W (p.τ, p.δ, p.α, p.c) - W (p.τ, p.δ, p.α, p.c'))
    let w0 : Fin m → R := W (p.τ, p.δ, p.α, p.c) - p.c • w1
    let coll : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R := fun y =>
      (p.c - p.c') • (W y - (w0 + y.2.2.2 • w1))
    let tr : StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t (L + 1) := .fold cm1 x fe F G next
    (∀ y, C.Leaf y ↔ (∀ i, y.1.1.1.1 i ∈ C.S) ∧ (∀ i, y.1.1.1.2.1 i ∈ C.S) ∧
      y.1.1.1.2.2.1 ∈ C.S ∧ (∀ i, y.1.1.1.2.2.2 i ∈ C.S) ∧ (∀ i, y.1.1.2 i ∈ C.S) ∧
      y.1.2 ∈ C.grid ∧ y.2.1 ∈ C.grid ∧ y.2.2.1 ∈ C.grid ∧ y.2.2.2 ∈ C.grid) ∧
    (∀ y, nx y = ⟨inst.cm + y.2.2.2 • cm1, fun j => y.1.1.1.2.2.2 (Fin.natAdd ℓ₀ j),
      stackMult C.cr C.ctw C.idx C.bE C.bits (inst.toLin C.bE C.rt) y.1.1.1.2.1 y.1.1.1.2.2.2
        y.1.1.2,
      fe.Y0 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2 +
        y.2.2.2 • fe.Y1 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2,
      fun l => y.1.2 ^ 2 ^ (l : ℕ) + y.2.2.1 * y.2.1 ^ 2 ^ (l : ℕ),
      ∑ i : Fin t, F y.1 y.2.1 i * y.2.2.1 ^ ((i : ℕ) + 1) +
        eval (fun _ => y.2.2.2) (G y.1 y.2.1 y.2.2.1),
      inst.u + y.2.2.2⟩) ∧
    (∀ g : MvPolynomial (Fin 1) R, hfoldChecks 1 g ↔ g = 0) ∧
    (C.Accepts inst (.leaf w : StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t 0) ↔
      StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) C.γmax inst w) ∧
    (C.Accepts inst tr ↔ ∀ y, C.Leaf y →
      fe.Accepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x inst y.1.1 ∧
        G y.1 y.2.1 y.2.2.1 = 0 ∧ C.Accepts (nx y) (next y)) ∧
    stackExt C st h inst tr = w0 ∧
    (C.AllZero st h inst tr ↔ ∀ y, C.Leaf y → coll y = 0 ∧ C.AllZero st (y :: h) (nx y) (next y)) ∧
    (C.CollOK st β h inst tr ↔
      ((∀ y, C.Leaf y → C.AllZero st (y :: h) (nx y) (next y)) → ∀ y, C.Leaf y →
        coll y = 0 ∨ (coll y ≠ 0 ∧ C.A *ᵥ coll y = 0 ∧ C.N.vecNorm (coll y) ≤ β L)) ∧
      ∀ y, C.Leaf y → C.CollOK st β (y :: h) (nx y) (next y)) ∧
    (C.FreshOK st h inst tr ↔ CCSFreshRelCoeff C.cr C.pos C.N C.A C.cs C.P x (C.b - 1) cm1 w1 ∧
      ∀ y, C.Leaf y → C.FreshOK st (y :: h) (nx y) (next y))

theorem stackChainNodes : StackChainNodes.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t L C st h inst cm1 x fe F G next w β nx W p w1 w0
    coll tr
  have hW1 := bindExtract_stackNodeProver_one fe F G W p.τ p.δ p.α p.c p.c'
  have hW0 := bindExtract_stackNodeProver_zero fe F G W p.τ p.δ p.α p.c p.c'
  have hcoll : ∀ y, bindCollision (stackNodeProver fe F G W) p.τ p.δ p.α p.c p.c' y = coll y :=
    fun y => by rw [bindCollision_stackNodeProver, hW0, hW1]
  refine ⟨fun y => ?_, fun y => stackNext_eq C inst cm1 fe F G y, hfoldChecks_one_iff, Iff.rfl, ?_,
    hW0, ?_, ?_, ?_⟩
  · simp only [StackChain.Leaf, mergedPaths, mem_product, Fintype.mem_piFinset, and_assoc]
  · simp only [tr, StackChain.Accepts, hfoldChecks_one_iff]
    exact Iff.rfl
  · show (∀ y, C.Leaf y → bindCollision (stackNodeProver fe F G W) p.τ p.δ p.α p.c p.c' y = 0 ∧
      C.AllZero st (y :: h) (nx y) (next y)) ↔ _
    simp only [hcoll]
  · show ((∀ y, C.Leaf y → C.AllZero st (y :: h) (nx y) (next y)) → ∀ y, C.Leaf y →
        bindCollision (stackNodeProver fe F G W) p.τ p.δ p.α p.c p.c' y = 0 ∨
          IsMSISSolution C.N C.A (β L)
            (bindCollision (stackNodeProver fe F G W) p.τ p.δ p.α p.c p.c' y)) ∧
      (∀ y, C.Leaf y → C.CollOK st β (y :: h) (nx y) (next y)) ↔ _
    simp only [hcoll, IsMSISSolution]
  · show CCSFreshRelCoeff C.cr C.pos C.N C.A C.cs C.P x (C.b - 1) cm1
        (bindExtract (stackNodeProver fe F G W) p.τ p.δ p.α p.c p.c' 1) ∧
      (∀ y, C.Leaf y → C.FreshOK st (y :: h) (nx y) (next y)) ↔ _
    rw [hW1]

/-! ## Completeness of the run (DR-027 section 8, "Completeness") -/

/-- The honest prover's tree is accepted (the premise of `StackChainExtraction` about the
transcripts), over any ring with a coefficient representation and a norm that is the largest
centred coefficient. The honest tree over the fresh inputs `(x, w_1)`, each with the commitment
`A w_1`, from the accumulator `inst` with witness `w_0`: a leaf `w_0` for no input, and otherwise a
node with DR-027's honest prover (`stackStepHonest`: the stacked front end's honest prover and
DR-001's honest fold) whose child at `y` is the honest tree from the output accumulator with the
witness `w_0 + c w_1`. With `1 ≤ b`, `D ≤ M` and the grid inside `C`: from an accumulator witness
in `StackAccRel` with bound `γ` and fresh inputs in `CCSFreshRelCoeff` with bound `b − 1`, under
the budget `γ + L T (b − 1) ≤ γ_max` for `L` inputs, the verifier accepts the honest tree. -/
def StackHonestChainAccepts : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t : ℕ)
    (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ) (Ch : ChallengeSet C.N),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    C.grid ⊆ Ch.C →
    (∀ (inst : StackAccInst R E κ ℓ₁ s D ν t) (w0 : Fin m → R),
      C.honestTree [] inst w0 = .leaf w0) ∧
    (∀ (f : ((Fin ℓ₁ → Bool) → ZMod q) × (Fin m → R))
        (fr : List (((Fin ℓ₁ → Bool) → ZMod q) × (Fin m → R)))
        (inst : StackAccInst R E κ ℓ₁ s D ν t) (w0 : Fin m → R),
      let pr := stackStepHonest C.cr C.ctw C.idx C.bE C.rt C.pos C.bits C.b C.cs C.P f.1 inst
        (C.A *ᵥ f.2) w0 f.2
      C.honestTree (f :: fr) inst w0 = .fold (C.A *ᵥ f.2) f.1 (pr.rp 0)
        (fun τ => (pr.fold fun _ => τ).F) (fun τ => (pr.fold fun _ => τ).G) fun y =>
          C.honestTree fr (stackStepOut C.cr C.ctw C.idx C.bE C.rt C.bits inst (C.A *ᵥ f.2) pr y)
            (w0 + y.2.2.2 • f.2)) ∧
    ∀ (fr : List (((Fin ℓ₁ → Bool) → ZMod q) × (Fin m → R)))
      (inst : StackAccInst R E κ ℓ₁ s D ν t) (w0 : Fin m → R) (γ : ℕ),
      StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) γ inst w0 →
      γ + fr.length * Ch.T * (C.b - 1) ≤ C.γmax →
      (∀ f ∈ fr, CCSFreshRelCoeff C.cr C.pos C.N C.A C.cs C.P f.1 (C.b - 1) (C.A *ᵥ f.2) f.2) →
      C.Accepts inst (C.honestTree fr inst w0)

theorem stackHonestChainAccepts : StackHonestChainAccepts.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t C Ch hN hb hDM hgrid
  exact ⟨fun _ _ => rfl, fun _ _ _ _ => rfl, C.honestTree_accepts hN hb hDM Ch hgrid⟩

/-- Completeness of the run (DR-027 section 8, "Completeness"), over any ring with a coefficient
representation and a norm that is the largest centred coefficient. An honest step from the state
`(inst, w_0, γ)` folds the fresh input `(x, w_1)` at its challenges `y` with DR-027's honest prover:
the state becomes the stacked output accumulator, the witness `w_0 + c w_1` and the bound
`γ + T(b − 1)`. The honest run is the list of states, before and after each step, and it is
accepted when every step's verifier accepts with the output bound of its state. With `1 ≤ b` and
`D ≤ M`: start from a state whose witness is in `StackAccRel` with its tracked bound `γ_0`, and
fold `L` fresh inputs in `CCSFreshRelCoeff` with bound `b − 1` at challenges with `c ∈ C`, under
the budget `γ_0 + L T (b − 1) ≤ γ_max`. Then every state of the run is in `StackAccRel` with its
tracked bound, at most `γ_max`; every output has `e* = 0`; and every step is accepted. The last
conjunct is the run v1 starts from, the all-zero accumulator `(0, r, G, 0, 0, 0, 0)` with the
witness `0` at bound `0`, at any carried point `r` and multipliers `G`, whose budget is
`L T (b − 1) ≤ γ_max`. -/
def StackScheduleComplete : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t : ℕ)
    (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ) (Ch : ChallengeSet C.N),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    (∀ (a : StackState R E κ ℓ₁ m s D ν t) (f : StackFresh q R E ℓ₀ ℓ₁ ℓ₂ m),
      C.honestStep Ch.T a f =
        ⟨stackStepOut C.cr C.ctw C.idx C.bE C.rt C.bits a.inst (C.A *ᵥ f.w)
            (stackStepHonest C.cr C.ctw C.idx C.bE C.rt C.pos C.bits C.b C.cs C.P f.x a.inst
              (C.A *ᵥ f.w) a.w f.w) f.y,
          a.w + f.y.2.2.2 • f.w, a.bound + Ch.T * (C.b - 1)⟩) ∧
    (∀ (a₀ : StackState R E κ ℓ₁ m s D ν t) (l : List (StackFresh q R E ℓ₀ ℓ₁ ℓ₂ m)),
      C.honestRun Ch.T a₀ l = l.scanl (C.honestStep Ch.T) a₀) ∧
    (∀ a : StackState R E κ ℓ₁ m s D ν t, C.HonestRunAccepts Ch.T a [] ↔ True) ∧
    (∀ (a : StackState R E κ ℓ₁ m s D ν t) (f : StackFresh q R E ℓ₀ ℓ₁ ℓ₂ m)
        (l : List (StackFresh q R E ℓ₀ ℓ₁ ℓ₂ m)),
      C.HonestRunAccepts Ch.T a (f :: l) ↔
        StackStepAccepts C.cr C.ctw C.idx C.bE C.rt C.pos C.bits C.N C.A C.b
            (a.bound + Ch.T * (C.b - 1)) C.cs C.P f.x a.inst (C.A *ᵥ f.w)
            (stackStepHonest C.cr C.ctw C.idx C.bE C.rt C.pos C.bits C.b C.cs C.P f.x a.inst
              (C.A *ᵥ f.w) a.w f.w) f.y ∧
          C.HonestRunAccepts Ch.T (C.honestStep Ch.T a f) l) ∧
    (∀ (l : List (StackFresh q R E ℓ₀ ℓ₁ ℓ₂ m)) (a₀ : StackState R E κ ℓ₁ m s D ν t),
      StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) a₀.bound a₀.inst a₀.w →
      a₀.bound + l.length * Ch.T * (C.b - 1) ≤ C.γmax →
      (∀ f ∈ l, CCSFreshRelCoeff C.cr C.pos C.N C.A C.cs C.P f.x (C.b - 1) (C.A *ᵥ f.w) f.w ∧
        f.y.2.2.2 ∈ Ch.C) →
      (∀ a ∈ C.honestRun Ch.T a₀ l, a.bound ≤ C.γmax ∧
          StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) a.bound a.inst a.w) ∧
        (∀ a ∈ (C.honestRun Ch.T a₀ l).tail, a.inst.e = 0) ∧ C.HonestRunAccepts Ch.T a₀ l) ∧
    ∀ (r : Fin ℓ₁ → E) (G : Fin (s + 1) → Fin D → E) (l : List (StackFresh q R E ℓ₀ ℓ₁ ℓ₂ m)),
      let a₀ : StackState R E κ ℓ₁ m s D ν t := ⟨⟨0, r, G, 0, 0, 0, 0⟩, 0, 0⟩
      l.length * Ch.T * (C.b - 1) ≤ C.γmax →
      (∀ f ∈ l, CCSFreshRelCoeff C.cr C.pos C.N C.A C.cs C.P f.x (C.b - 1) (C.A *ᵥ f.w) f.w ∧
        f.y.2.2.2 ∈ Ch.C) →
      (∀ a ∈ C.honestRun Ch.T a₀ l, a.bound ≤ C.γmax ∧
          StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) a.bound a.inst a.w) ∧
        (∀ a ∈ (C.honestRun Ch.T a₀ l).tail, a.inst.e = 0) ∧ C.HonestRunAccepts Ch.T a₀ l

theorem stackScheduleComplete : StackScheduleComplete.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t C Ch hN hb hDM
  exact ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ => Iff.rfl, fun _ _ _ => Iff.rfl,
    C.run_complete hN hb hDM Ch, C.run_complete_zero hN hb hDM Ch⟩

/-! ## v1's instance -/

local instance : Fact (Exec.NonSquare v1Modulus 2) := ⟨Exec.nonSquare_v1⟩

/-- v1's `E = F_q[u]/(u² − 2)`. -/
local notation "E₂" => Exec.Fq2 v1Modulus 2

/-- v1's ring `F_q[X]/(X^64 + 1)`. -/
local notation "Rq" => NegaQ v1Modulus 64

/-- The elements `a + b u` of `E` numbered by `Fin (q · q)`. -/
def coordE : Fin (v1Modulus * v1Modulus) ≃ E₂ :=
  finProdFinEquiv.symm.trans ⟨fun p => ⟨p.1, p.2⟩, fun x => (x.re, x.im), fun _ => rfl, fun _ => rfl⟩

/-- All of `E`, its `q²` elements. It is irreducible, and its elements are numbered by one
`Fin (q · q)`: otherwise the elaborator, comparing two statements about it, unfolds it into the
list of its `q²` elements. -/
irreducible_def univE : Finset E₂ :=
  (univ : Finset (Fin (v1Modulus * v1Modulus))).map coordE.toEmbedding

theorem card_univE : #univE = (2 ^ 64 - 59) ^ 2 := by
  rw [univE_def, card_map, card_univ, Fintype.card_fin, ← sq, v1Modulus_eq]

theorem mem_univE (x : E₂) : x ∈ univE :=
  univE_def ▸ mem_map.mpr ⟨coordE.symm x, mem_univ _, coordE.apply_symm_apply x⟩

/-- The coefficient slots `{0,1}^6 ≃ Fin 64`. -/
noncomputable def idx₆ : (Fin 6 → Bool) ≃ Fin 64 :=
  Fintype.equivFinOfCardEq (by simp)

/-- The positions `{0,1}^20 ≃ Fin 2^20`. -/
noncomputable def pos₂₀ : (Fin 20 → Bool) ≃ Fin (2 ^ 20) :=
  Fintype.equivFinOfCardEq (by simp)

/-- The `s + 2 = 6` readings at the points `bits(k)` of `{0,1}^3` (DR-027 section 2). -/
def bits₆ : Fin (4 + 2) ↪ (Fin 3 → Bool) :=
  binBits (by norm_num)

/-- A CCS with `2^20` rows and columns at v1's shape: four matrices and DR-032's row
`a · b + s⁷ = c` with `a = b = c = z_x` and `s = 0` for every `x`, so `z_x² = z_x`, which
every bit satisfies. -/
def boolCCS : FieldCCS (ZMod v1Modulus) 20 20 4 :=
  ⟨fun l x b => if l = 3 then 0 else if b = x then 1 else 0,
    [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]⟩

theorem boolCCS_degree : boolCCS.degree = 7 :=
  rfl

theorem boolCCS_sat : boolCCS.Sat fun _ => 1 := fun x => by
  simp [boolCCS, FieldCCS.rowVal, FieldCCS.mulVec]

/-- For every key, `boolCCS` has a fresh witness with bound `1`, without public columns. -/
theorem exists_boolFresh (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 20)) Rq) :
    ∃ w, CCSFreshRelCoeff (negaCoeffRep v1Modulus 64) pos₂₀ (negaNorm v1Modulus 64)
      A boolCCS ∅ 0 1 (A *ᵥ w) w := by
  obtain ⟨w, -, hw⟩ := exists_ccsFreshCoeff (negaCoeffRep v1Modulus 64) pos₂₀
    negaNorm_norm_le_iff (by norm_num [v1Modulus, sum_range_succ]) A boolCCS ∅ 0 rfl
    (fun _ h => by simp at h) boolCCS_sat
  exact ⟨w, hw⟩

/-- The stacked path whose every coordinate, `λ⃗` included, is `0`. -/
def zeroPath : StackPath E₂ 6 (6 + 20) 3 :=
  ((fun _ => 0, fun _ => 0, 0, fun _ => 0), fun _ => 0)

theorem zeroPath_mem :
    zeroPath ∈ mergedPaths univE 6 (6 + 20) ×ˢ Fintype.piFinset fun _ : Fin 3 => univE := by
  simp only [zeroPath, mergedPaths, mem_product, Fintype.mem_piFinset]
  exact ⟨⟨fun _ => mem_univE _, fun _ => mem_univE _, mem_univE _, fun _ => mem_univE _⟩,
    fun _ => mem_univE _⟩

/-- The all-zero stacked accumulator, at the point `0` with the multipliers `0`, is in
`StackAccRel` with bound `0` at `w = 0`. -/
theorem acc₀ (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 20)) Rq) :
    StackAccRel (Exec.Fq2.basis (q := v1Modulus) (r := 2)) (negaRingTwist v1Modulus 64) pos₂₀
      (negaNorm v1Modulus 64) A (boolCCS.priv ∅) 0
      (⟨0, 0, 0, 0, 0, 0, 0⟩ : StackAccInst Rq E₂ κ 20 4 64 2 1) 0 :=
  stackAccRel_zero _ _ pos₂₀ _ A _ 0 0 0

theorem card_nega64ChallengeSet : #nega64ChallengeSet.C = 5 ^ 64 := by
  rw [nega64ChallengeSet_C, card_nega64Challenges]

/-! ## Non-vacuity of the run's extraction -/

/-- `StackChainExtraction`'s hypotheses hold together on a run of `64` stacked folds at v1's
instance, for every key `A` of `κ` rows and `2^20` columns and every challenge set with `T = 128`
and `5^64` elements, which `[−2, 2]^64` is: the ring `F_q[X]/(X^64 + 1)` over `q = 2^64 − 59` with
its coefficients, its norm and the ring twist `negaRingTwist`, `E = F_q[u]/(u² − 2)` with its basis
and all `q²` of its elements as the front end's grid, which is also the grid of `λ⃗`, `64`
coefficient slots, the twist `negaCtTwist E 64`, the `s + 2 = 6` readings at `bits₆`, `b = 2`,
`γ_max = v1.foldOut`, the challenge set as the grid of `σ`, `δ`, `α_f` and `c`, `ν = 2` stacked
rows with `t = 1`, a CCS of degree `7` with `2^20` rows and columns and `4` matrices, a valid
strategy, and a tree of `64` folds that the verifier accepts. The witness is the honest prover's
tree on a fresh input of bit entries, from the all-zero accumulator. The `example` after it feeds
the hypotheses to `stackChainExtraction` for every such challenge set. -/
def StackChainNonVacuous : Prop :=
  nega64ChallengeSet.T = 128 ∧ #nega64ChallengeSet.C = 5 ^ 64 ∧
  ∀ (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 20)) Rq)
    (Ch : ChallengeSet (negaNorm v1Modulus 64)), Ch.T = 128 → #Ch.C = 5 ^ 64 →
    let C : StackChain v1Modulus Rq E₂ 64 6 64 2 20 3 (2 ^ 20) 4 κ :=
      ⟨negaCoeffRep v1Modulus 64, negaCtTwist E₂ 64, idx₆, Exec.Fq2.basis,
        negaRingTwist v1Modulus 64, pos₂₀, bits₆, negaNorm v1Modulus 64, A, boolCCS, ∅, 2, univE,
        Ch.C, Params.v1.foldOut⟩
    ∃ (st : List (StackTuple Rq E₂ 6 (6 + 20) 3) → StackPick Rq E₂ 6 (6 + 20) 3) (L : ℕ)
      (tr : StackTree v1Modulus Rq E₂ κ 6 20 3 (2 ^ 20) (4 + 2) 2 1 L)
      (inst : StackAccInst Rq E₂ κ 20 4 64 2 1),
      L = Params.v1.L ∧ C.cs.degree = 7 ∧ #C.S = (2 ^ 64 - 59) ^ 2 ∧
      (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin 64, cabs ((C.cr.rep x).coeff i) ≤ B) ∧ 1 ≤ C.b ∧
      64 ≤ 64 ∧ 2 ≤ 2 ^ 1 ∧ C.grid ⊆ Ch.C ∧ 2 ≤ #C.grid ∧ 1 + 1 ≤ #C.grid ∧ 3 ≤ #C.S ∧
      max (2 * C.b) (C.cs.degree + 1) < #C.S ∧
      (∀ h, (st h).τ.1 ∈ mergedPaths C.S 6 (6 + 20) ×ˢ Fintype.piFinset (fun _ : Fin 3 => C.S) ∧
        (st h).τ.2 ∈ C.grid ∧ (st h).δ ∈ C.grid ∧ (st h).α ∈ C.grid ∧ (st h).c ∈ C.grid ∧
        (st h).c' ∈ C.grid ∧ (st h).c ≠ (st h).c') ∧
      C.Accepts inst tr

theorem stackChainNonVacuous : StackChainNonVacuous := by
  refine ⟨nega64ChallengeSet_T, card_nega64ChallengeSet, ?_⟩
  intro κ A Ch hT hC C
  obtain ⟨w1, hw1⟩ := exists_boolFresh κ A
  obtain ⟨c₀, hc₀, c₁, hc₁, hne⟩ := one_lt_card.mp (show 1 < #Ch.C by rw [hC]; norm_num)
  have hcardS : #univE = (2 ^ 64 - 59) ^ 2 := card_univE
  have hacc := C.honestTree_accepts negaNorm_norm_le_iff (by norm_num) (by norm_num)
    Ch (subset_refl _) (List.replicate 64 (0, w1)) _ 0 0 (acc₀ κ A)
    (by
      show 0 + (List.replicate 64 _).length * Ch.T * (2 - 1) ≤ Params.v1.foldOut
      rw [List.length_replicate, hT]
      decide)
    (fun f hf => by
      rw [List.eq_of_mem_replicate hf]
      exact hw1)
  refine ⟨fun _ => ⟨(zeroPath, c₀), c₀, c₀, c₀, c₁⟩, _, _, _, List.length_replicate ..,
    boolCCS_degree, hcardS, negaNorm_norm_le_iff, by norm_num, by norm_num, by norm_num,
    subset_refl _, by show 2 ≤ #Ch.C; rw [hC]; norm_num,
    by show 1 + 1 ≤ #Ch.C; rw [hC]; norm_num, by show 3 ≤ #univE; rw [hcardS]; norm_num, ?_,
    fun _ => ⟨zeroPath_mem, hc₀, hc₀, hc₀, hc₀, hc₁, hne⟩, hacc⟩
  show max (2 * 2) (boolCCS.degree + 1) < #univE
  rw [boolCCS_degree, hcardS]
  norm_num

example (h : StackChainNonVacuous) (Ch : ChallengeSet (negaNorm v1Modulus 64))
    (hT : Ch.T = 128) (hC : #Ch.C = 5 ^ 64) : True := by
  rcases h.2.2 16 0 Ch hT hC with ⟨st, L, tr, inst, -, -, -, hN, hb, hDM, hn, hgrid, hσ, hα, hS3,
    hSd, hst, hA⟩
  exact (fun _ => trivial) (ProtogaLattice.Tests.StackChain.stackChainExtraction.{0} v1Modulus Rq
    E₂ 64 6 64 2 20 3 (2 ^ 20) 4 16 1 _ Ch st hN hb hDM hn hgrid hσ hα hS3 hSd hst L tr [] inst hA)

/-! ## Axiom audit: the targets and their helpers at v1's instance -/

#audit_axioms ProtogaLattice.Tests.StackRun.stackChainNodes
#audit_axioms ProtogaLattice.Tests.StackRun.stackHonestChainAccepts
#audit_axioms ProtogaLattice.Tests.StackRun.stackScheduleComplete
#audit_axioms ProtogaLattice.Tests.StackRun.card_univE
#audit_axioms ProtogaLattice.Tests.StackRun.mem_univE
#audit_axioms ProtogaLattice.Tests.StackRun.boolCCS_degree
#audit_axioms ProtogaLattice.Tests.StackRun.boolCCS_sat
#audit_axioms ProtogaLattice.Tests.StackRun.exists_boolFresh
#audit_axioms ProtogaLattice.Tests.StackRun.card_nega64ChallengeSet
#audit_axioms ProtogaLattice.Tests.StackRun.zeroPath_mem
#audit_axioms ProtogaLattice.Tests.StackRun.acc₀
#audit_axioms ProtogaLattice.Tests.StackRun.stackChainNonVacuous

end ProtogaLattice.Tests.StackRun
