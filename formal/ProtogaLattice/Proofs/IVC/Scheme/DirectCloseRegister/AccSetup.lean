import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccLane
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedLaneForm
import ProtogaLattice.Proofs.Compression.Game.CoordinateClaim

/-!
# The register of the direct close with a hash accumulator: the setup

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12. A setup
`VariantR.DirectCloseCoin` of the game with drawn positions on Poseidon2, for the variant
`rVariant` and challenges in `F_{q^2}`, whose first message holds the hash accumulators of the
kinds that the register hosts: the kinds of index below `a`, so the light kind for `a = 1` and
both for `a = 2`. It is the register of a run past its first refresh.

**The messages.** The first message is the step count, `z_0`, `z_n`, for each hosted kind its
accumulator's instance, message and coefficients when it has one, and the word declared under
each root. The main message is both slots' depths, sent in the clear, and the packed table of
`2^wVars` cells of `ℤ_q`. The argument opens the table `accTable`: the first message's cells
from `fbase` and the main message's cells elsewhere.

**The bundled sums.** A kind's bundled sum ends, at the sum-check's point, in the extension of
`eq(τ, ·)` times the CCS's combination of its matrices' extensions on the accumulator's
`(1, x, w)`. Each matrix's extension is a linear form of the first table's cells with
coefficients in `F_{q^2}`, so its two coordinates over `F_{q^2}` are two named values. They are
the lanes `4` to `7`: lane `4 + 2 k + e` holds coordinate `e` for the kind of index `k`, one
value a matrix.

* `entry_embed`, `mle_linPoly`: a matrix's extension on an assignment over `K` at a point of
  `E`, as a sum over the columns.
* `towerSum_formWeight`: the two coordinates of a form's value give the value back.
* `hostedFirst`: the first message's accumulators of the hosted kinds.
* `bundleAddr`, `bundleCoef`, `bundleForm`, `bundleLane`, `bundleCell`: a matrix's form.
* `accForms`, `accForms_run`, `accForms_bundle`: **the forms.**
* `AccNamed`, `accNamed`: the named values that the message holds.
* `accBundle_exists`, `accBundleEnd`, `accBundleEnd_eq`: **each kind's bundled sum**, with its
  true rounds, its start and its end in the named values.
* `accSetup`: **the setup.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## A matrix's extension on an assignment over the extension field -/

section Extension

variable {q : ℕ} [NeZero q] {E K : Type} [Field E] [Field K] [Algebra (ZMod q) E]
  [Algebra (ZMod q) K] [Algebra E K] [IsScalarTower (ZMod q) E K] {n M s : ℕ}

omit [NeZero q] in
/-- A matrix's entry in `K` is its entry in `E`. -/
theorem entry_embed (C : FqCCS q (2 ^ n) M s) (l : Fin s) (i : ℕ) (c : Fin M) :
    entry (E := K) C l i c = algebraMap E K (entry (E := E) C l i c) := by
  unfold entry
  rw [map_list_sum, List.map_map]
  exact congrArg List.sum (List.map_congr_left fun a _ =>
    IsScalarTower.algebraMap_apply (ZMod q) E K _)

omit [NeZero q] in
/-- **A matrix's extension on `(1, x, w)` at a point of `E`**: the sum over the columns of the
matrix's row extension times what the column holds. -/
theorem mle_linPoly (C : FqCCS q (2 ^ n) M s) (x : Fin (C.w + C.w) → K) (w : Fin M → K)
    (l : Fin s) (pt : List E) (full : pt.length = n) :
    mle (embed (K := K) pt) (onIndex fun i =>
        MvPolynomial.aeval (Sum.elim x w) (C.linPoly l (binEquiv n i))) =
      ∑ c : Fin M, algebraMap E K (rowExt C l pt c) *
        MvPolynomial.aeval (Sum.elim x w) (C.colVar c) := by
  have table : mle (embed (K := K) pt) (onIndex fun i =>
        MvPolynomial.aeval (Sum.elim x w) (C.linPoly l (binEquiv n i))) =
      mle (embed (K := K) pt) fun i => ∑ c : Fin M, algebraMap E K (entry C l i c) *
        MvPolynomial.aeval (Sum.elim x w) (C.colVar c) :=
    mle_congr _ fun i small => by
      rw [embed_length, full] at small
      unfold onIndex
      rw [dite_eq_left small]
      beta_reduce
      rw [Equiv.apply_symm_apply, aeval_linPoly]
      exact Finset.sum_congr rfl fun c _ => by rw [entry_embed (E := E)]
  rw [table, mle_finset_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  have swap : (fun i => algebraMap E K (entry C l i c) *
        MvPolynomial.aeval (Sum.elim x w) (C.colVar c)) =
      fun i => MvPolynomial.aeval (Sum.elim x w) (C.colVar c) *
        algebraMap E K (entry C l i c) := funext fun _ => mul_comm _ _
  rw [swap, mle_mul_left, mul_comm]
  exact congrArg (· * _) (mle_map (algebraMap E K) pt _)

omit [NeZero q] [Field E] [Algebra (ZMod q) E] [Algebra E K] [IsScalarTower (ZMod q) E K] in
/-- **What a column reads on `(1, x, w)`**: `1` at the constant column, an element of `x` at a
public column and the element of `w` at any other. -/
theorem aeval_colVar_claim {n : ℕ} (C : FqCCS q n M s) (x : Fin (C.w + C.w) → K)
    (w : Fin M → K) (c : Fin M) :
    MvPolynomial.aeval (Sum.elim x w) (C.colVar c) =
      if c.val = 0 then 1
      else if h : 0 < c.val ∧ c.val ≤ C.w + C.w then x ⟨c.val - 1, by omega⟩ else w c := by
  unfold FqCCS.colVar
  by_cases zero : c.val = 0
  · rw [ite_eq_left zero, ite_eq_left zero, map_one]
  · rw [ite_eq_right zero, ite_eq_right zero]
    by_cases pub : 0 < c.val ∧ c.val ≤ C.w + C.w
    · rw [dite_eq_left pub, dite_eq_left pub, MvPolynomial.aeval_X, Sum.elim_inl]
    · rw [dite_eq_right pub, dite_eq_right pub, MvPolynomial.aeval_X, Sum.elim_inr]

end Extension

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]

/-- **The two coordinates of a form's value over `F_{q^2}` give the value back**: the table
against each coordinate's weights, on the basis of `F_{q^4}` over `F_{q^2}`. -/
theorem towerSum_formWeight {J : Type} [Fintype J] (addr : J → Fin 4 → ℕ) (coef : J → Fq4 Q r)
    (w : ℕ) (W : ℕ → ZMod Q) (inside : ∀ j b, addr j b < 2 ^ w) :
    ∑ e : Fin 2, algebraMap (Fq2 Q r) (Fq4 Q r)
        (cubeSum w fun x => algebraMap (ZMod Q) (Fq2 Q r) (W x) *
          formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e) addr coef x) *
        (Fq4.towerBasis (q := Q) (r := r)) e =
      ∑ j, cellK W (addr j) * coef j := by
  simp only [cubeSum_formWeight _ _ _ _ _ inside]
  conv_rhs => rw [← (Fq4.towerBasis (q := Q) (r := r)).sum_repr (∑ j, cellK W (addr j) * coef j)]
  exact Finset.sum_congr rfl fun e _ => by rw [Module.Basis.coord_apply, Algebra.smul_def]

variable {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r

/-! ## The hosted kinds -/

/-- **The first message's accumulators of the kinds that the register hosts**: those of index
below `a`. -/
def hostedFirst {D m : ℕ} (a : ℕ) (first : CircuitKind → Option (AccEntry r D m ν ℓz))
    (kind : CircuitKind) : Option (AccEntry r D m ν ℓz) :=
  if kindIndex kind < a then first kind else none

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem hostedFirst_hosted {D m : ℕ} (a : ℕ)
    (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (kind : CircuitKind)
    (present : (hostedFirst a first kind).isSome) : kindIndex kind < a := by
  unfold hostedFirst at present
  split_ifs at present with hosted
  · exact hosted
  · cases present

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- With both kinds hosted the first message's accumulators are all there. -/
theorem hostedFirst_two {D m : ℕ} (first : CircuitKind → Option (AccEntry r D m ν ℓz)) :
    hostedFirst 2 first = first :=
  funext fun kind => ite_eq_left (kindIndex_lt_two kind)

/-! ## A matrix's form on the first table -/

/-- **The four cells of column `c` of a kind's accumulator**: the cells of `x` for a public
column and the cells of the message for any other. -/
def bundleAddr (a fbase : ℕ) (kind : CircuitKind) (c : Fin (2 ^ ℓz)) : Fin 4 → ℕ :=
  if 0 < c.val ∧ c.val ≤ 4 + 4 then headCell ℓz a fbase kind c.val
  else vecCell ℓz fbase 0 kind c.val

/-- **The coefficient of column `c` in matrix `l` at the row point `pt`**: the matrix's row
extension, and zero at the constant column. -/
noncomputable def bundleCoef (kind : CircuitKind) (l : Fin 4) (pt : List 𝐄)
    (c : Fin (2 ^ ℓz)) : Fq4 Q r :=
  if c.val = 0 then 0 else algebraMap 𝐄 (Fq4 Q r) (rowExt ((𝐗).cs kind) l pt c)

/-- **The weight of a cell in coordinate `e` of matrix `l` of a kind's bundled sum**, at the
first `ℓ₀ + ℓ₁` coordinates of the point. It is zero for a kind that the register does not host
and for a kind with no accumulator in the view. -/
noncomputable def bundleForm (a fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (kind : CircuitKind) (e : Fin 2) (l : Fin 4) (point : List 𝐄) (x : ℕ) : 𝐄 :=
  if kindIndex kind < a then
    (V.accs kind).elim 0 fun _ =>
      formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e) (bundleAddr a fbase kind)
        (bundleCoef G Ms lays words Z kind l (point.take (ℓ₀ + ℓ₁))) x
  else 0

/-- The lane of coordinate `e` of a kind's bundled sum. -/
def bundleLane : CircuitKind → Fin 2 → Fin 8
  | .light => ![4, 5]
  | .refresh => ![6, 7]

/-- **The cells of a column hold what the column reads**: an element of `x` at a public column
and the message's element at any other. -/
theorem bundleCell {a fbase : ℕ}
    {first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)}
    {kind : CircuitKind} {entry : AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz} (W : ℕ → ZMod Q)
    (hosted : kindIndex kind < a) (held : first kind = some entry) (c : Fin (2 ^ ℓz))
    (nonzero : c.val ≠ 0) :
    cellK (accTable a fbase first W) (bundleAddr a fbase kind c) =
      MvPolynomial.aeval (Sum.elim entry.1.claim.x entry.2.1) (((𝐗).cs kind).colVar c) := by
  refine Eq.trans ?_
    (aeval_colVar_claim (C := (𝐗).cs kind) entry.1.claim.x entry.2.1 c).symm
  unfold bundleAddr
  rw [ite_eq_right nonzero]
  by_cases pub : 0 < c.val ∧ c.val ≤ 4 + 4
  · have value := cellK_x (fbase := fbase) W hosted held (⟨c.val - 1, by omega⟩ : Fin (4 + 4))
    have back : c.val - 1 + 1 = c.val := by omega
    simp only [back] at value
    rw [ite_eq_left pub, dite_eq_left (show 0 < c.val ∧
      c.val ≤ ((𝐗).cs kind).w + ((𝐗).cs kind).w from pub)]
    exact value
  · rw [ite_eq_right pub, dite_eq_right (show ¬(0 < c.val ∧
      c.val ≤ ((𝐗).cs kind).w + ((𝐗).cs kind).w) from pub)]
    exact (cellK_vec W hosted held (by norm_num : 0 < 2) c).trans (by rw [ite_eq_left rfl])

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem bundleAddr_lt {a fbase wVars : ℕ} {kind : CircuitKind} (hosted : kindIndex kind < a)
    (first : fbase + firstWidth ℓz a ≤ 2 ^ wVars) (c : Fin (2 ^ ℓz)) (b : Fin 4) :
    bundleAddr a fbase kind c b < 2 ^ wVars := by
  unfold bundleAddr
  split_ifs with pub
  · exact Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz) (fbase := fbase) hosted
      (o := 4 * c.val + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2 first
  · exact Nat.lt_of_lt_of_le (vecCell_lt hosted (by norm_num) c b) first

/-! ## The forms and the named values -/

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The forms of a view at a point**: for the lanes of the batch's members the extension of
the lane's weights, and for the lanes `4` to `7` the coordinates of each kind's matrices. -/
noncomputable def accForms [mode : CloseMode Z.acc] (a fbase pbase base : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (point : List 𝐄) : Fin 8 → Fin 4 → ℕ → 𝐄 :=
  ![fun e x => mle point fun i =>
      accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V 0 e i x,
    fun e x => mle point fun i =>
      accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V 1 e i x,
    fun e x => mle point fun i =>
      accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V 2 e i x,
    fun e x => mle point fun i =>
      accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V 3 e i x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .light 0 l point x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .light 1 l point x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .refresh 0 l point x,
    fun l x => bundleForm G Ms lays words Z S hold Ds a fbase V .refresh 1 l point x]

theorem accForms_run [CloseMode Z.acc] (a fbase pbase base index : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (point : List 𝐄)
    (j : Fin (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
      V).members) (e : Fin 4) (x : ℕ) :
    accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V point
        ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).run j)
        e x =
      mle point fun i =>
        accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).run
            j) e i x := by
  change Fin 4 at j
  fin_cases j <;> rfl

theorem accForms_bundle [CloseMode Z.acc] (a fbase pbase base : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (point : List 𝐄) (kind : CircuitKind) (e : Fin 2)
    (l : Fin 4) (x : ℕ) :
    accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V point
        (bundleLane kind e) l x =
      bundleForm G Ms lays words Z S hold Ds a fbase V kind e l point x := by
  cases kind <;> fin_cases e <;> rfl

/-- **The named values that a message holds**: four of each of the two step lanes and of the
closing lane, the two coordinates of the linear claims, and for each hosted kind the two
coordinates of each of its four matrices. -/
abbrev AccNamed (r a : ℕ) : Type :=
  (Fin 3 → Fin 4 → Fq2 Q r) × (Fin 2 → Fq2 Q r) × (Fin a → Fin 2 → Fin 4 → Fq2 Q r)

/-- A hosted kind's values in the message, zero for a kind that is not hosted. -/
def hostedNamed {a : ℕ} (msg : AccNamed r a) (kind : CircuitKind) (e : Fin 2) (l : Fin 4) : 𝐄 :=
  if hosted : kindIndex kind < a then msg.2.2 ⟨kindIndex kind, hosted⟩ e l else 0

/-- **The named values of a message**, lane by lane. -/
def accNamed {a : ℕ} (msg : AccNamed r a) : Fin 8 → Fin 4 → 𝐄 :=
  ![msg.1 0, msg.1 1, msg.1 2, ![msg.2.1 0, msg.2.1 1, 0, 0],
    hostedNamed msg .light 0, hostedNamed msg .light 1,
    hostedNamed msg .refresh 0, hostedNamed msg .refresh 1]

/-! ## The bundled sums -/

/-- **Each kind's bundled sum has true rounds of degree 8.** For a transcript with the kind's
accumulator it starts at the bundled sum on the accumulator's message, and after the last
challenge it is the extension of `eq(τ, ·)` times the CCS's combination of the matrices'
extensions on the accumulator's `x` and message. -/
theorem accBundle_exists (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (T : (𝐑).CloseTranscript Ds 𝐄)
    (kind : CircuitKind) :
    ∃ (truth : List (Fq4 Q r) → Fq4 Q r) (round : List (Fq4 Q r) → Polynomial (Fq4 Q r)),
      RoundTruth 8 (ℓ₀ + ℓ₁) truth round ∧
      ∀ a w c, T.opening.first kind = some (a, w, c) →
        truth [] = ((𝐑).steps kind).step.system.bundle a.claim.τ a.claim.x w ∧
        ∀ point : List (Fq4 Q r), point.length = ℓ₀ + ℓ₁ → truth point =
          mle point (onIndex fun i => eqVal (cube i) a.claim.τ) *
            MvPolynomial.eval (fun l => mle point (onIndex fun i =>
              MvPolynomial.aeval (Sum.elim a.claim.x w)
                (((𝐗).cs kind).linPoly l (binEquiv (ℓ₀ + ℓ₁) i))))
              (((𝐗).cs kind).termComb (K := Fq4 Q r)) := by
  rcases held : T.opening.first kind with _ | ⟨a, w, c⟩
  · exact ⟨_, _, RoundTruth.zero 8 _, fun _ _ _ h => by cases h⟩
  · obtain ⟨truth, round, rounds, start, final⟩ :=
      ((𝐗).cs kind).bundle_roundTruth (K := Fq4 Q r) a.claim.τ a.claim.x w
    refine ⟨truth, round, rounds.mono (Nat.succ_le_succ (long kind)), fun a' w' c' h => ?_⟩
    obtain ⟨rfl, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by
      simpa using Option.some.inj h
    refine ⟨?_, final⟩
    rw [start]
    exact congrArg (fun system => system.bundle a.claim.τ a.claim.x w) (hS kind).symm

/-- **What a kind's bundled sum ends in**, of the named values: the extension of `eq(τ, ·)` at
the first `ℓ₀ + ℓ₁` coordinates of the point, times the CCS's combination of, for each matrix,
its row extension at the constant column plus the value that the matrix's two named
coordinates give. -/
noncomputable def accBundleEnd (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (kind : CircuitKind)
    (at' : List 𝐄) (named : Fin 8 → Fin 4 → 𝐄) : Fq4 Q r :=
  (V.accs kind).elim 0 fun acc =>
    mle (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁))) (onIndex fun i => eqVal (cube i) acc.τ) *
      MvPolynomial.eval (fun l =>
          algebraMap 𝐄 (Fq4 Q r)
              (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) ⟨0, Nat.two_pow_pos ℓz⟩) +
            ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (bundleLane kind e) l) *
              (Fq4.towerBasis (q := Q) (r := r)) e)
        (((𝐗).cs kind).termComb (K := Fq4 Q r))

variable {cap pq Ds hq} {hT hT2}

/-- **The bundled sum's end is `accBundleEnd` of the table's named values**, for a hosted kind
whose accumulator is the first table's. -/
theorem accBundleEnd_eq [CloseMode Z.acc] {a wVars fbase pbase base : ℕ}
    (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (W : ℕ → ZMod Q) (kind : CircuitKind) (hosted : kindIndex kind < a)
    (entry : AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz) (held : first kind = some entry)
    (at' : List 𝐄) (long : ℓ₀ + ℓ₁ ≤ at'.length) :
    mle (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁)))
          (onIndex fun i => eqVal (cube i) entry.1.claim.τ) *
        MvPolynomial.eval (fun l => mle (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁)))
          (onIndex fun i => MvPolynomial.aeval (Sum.elim entry.1.claim.x entry.2.1)
            (((𝐗).cs kind).linPoly l (binEquiv (ℓ₀ + ℓ₁) i))))
          (((𝐗).cs kind).termComb (K := Fq4 Q r)) =
      accBundleEnd G Ms lays words Z S hold Ds V kind at' fun c e =>
        cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
          accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V at' c e
            x := by
  unfold accBundleEnd
  rw [accs kind, held]
  simp only [Option.map_some, Option.elim_some]
  refine congrArg (fun v => mle (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁)))
      (onIndex fun i => eqVal (cube i) entry.1.claim.τ) *
    MvPolynomial.eval v (((𝐗).cs kind).termComb (K := Fq4 Q r))) (funext fun l => ?_)
  have forms : ∀ (e : Fin 2) (x : ℕ),
      accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V at'
          (bundleLane kind e) l x =
        formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e) (bundleAddr a fbase kind)
          (bundleCoef G Ms lays words Z kind l (at'.take (ℓ₀ + ℓ₁))) x := fun e x => by
    rw [accForms_bundle]
    unfold bundleForm
    rw [ite_eq_left hosted, accs kind, held]
    rfl
  simp only [forms]
  rw [towerSum_formWeight _ _ wVars _ (bundleAddr_lt hosted inFirst)]
  refine (mle_linPoly (C := (𝐗).cs kind) entry.1.claim.x entry.2.1 l (at'.take (ℓ₀ + ℓ₁))
    (by rw [List.length_take]; exact Nat.min_eq_left long)).trans ?_
  have each : ∀ c : Fin (2 ^ ℓz),
      algebraMap 𝐄 (Fq4 Q r) (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) c) *
          MvPolynomial.aeval (Sum.elim entry.1.claim.x entry.2.1) (((𝐗).cs kind).colVar c) =
        (if c = ⟨0, Nat.two_pow_pos ℓz⟩ then
          algebraMap 𝐄 (Fq4 Q r) (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) c) else 0) +
        cellK (accTable a fbase first W) (bundleAddr a fbase kind c) *
          bundleCoef G Ms lays words Z kind l (at'.take (ℓ₀ + ℓ₁)) c := fun c => by
    unfold bundleCoef
    by_cases zero : c.val = 0
    · have same : c = ⟨0, Nat.two_pow_pos ℓz⟩ := Fin.ext zero
      have one : MvPolynomial.aeval (Sum.elim entry.1.claim.x entry.2.1)
          (((𝐗).cs kind).colVar c) = 1 :=
        (aeval_colVar_claim (C := (𝐗).cs kind) entry.1.claim.x entry.2.1 c).trans
          (ite_eq_left zero)
      rw [ite_eq_left same, ite_eq_left zero, mul_zero, add_zero]
      exact (congrArg (_ * ·) one).trans (mul_one _)
    · have other : c ≠ ⟨0, Nat.two_pow_pos ℓz⟩ := fun same => zero (congrArg Fin.val same)
      rw [ite_eq_right other, ite_eq_right zero, zero_add]
      exact (mul_comm _ _).trans
        (congrArg (· * _) (bundleCell G Ms lays words Z W hosted held c zero).symm)
  refine (Finset.sum_congr rfl fun c _ => each c).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ _)]

/-! ## The setup -/

/-- **The setup of the game with drawn positions for a run past its first refresh**, on
Poseidon2, hosting the hash accumulators of the kinds of index below `a`.

The first message is the statement, the hosted kinds' accumulators with their messages and
coefficients, and the word declared under each root. No cell of the table and no row of the
batch reads the declared word. The main message is both depths and the packed table. The batch of a view is `accBatch`. A round's message is the round polynomial
without its linear coefficient, 8 elements. The named values are the lanes' columns at the
sum-check's point, the two coordinates of the linear claims, and for each hosted kind the two
coordinates of each matrix of its bundled sum. `bundle_end` is `accBundleEnd_eq` and `binds`
is `acc_binds`.

The closing lane's rows check each accumulator's paths on Poseidon2, so the setup is on that
permutation alone. In the ideal mode the lane has no such row, the register binds the paths'
shape alone (`AccPathsBound`), and the permutation is read by no field: `accSetupIdeal`. -/
noncomputable def accSetup [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (𝐑).DirectCloseCoin Ds (Slots ℕ) (Duplex.poseidonZ Q) 𝐄
      (AccPathsBound G Ms lays words Z S hold Ds) where
  First := ℕ × (𝐑).types.State × (𝐑).types.State ×
    (CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) ×
    (CircuitKind → (Fin ν → Bool) → Fq4 Q r)
  Main := Slots ℕ × (ℕ → ZMod Q)
  opening f := ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩
  word f := f.2.2.2.2
  body f m := accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase m.1
    (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) m.2))
    (accTable a fbase (hostedFirst a f.2.2.2.1) m.2)
  shown _ m := m.1
  table f m x := algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1) m.2 x)
  generator := g
  evaluates := evaluates
  coords := 2
  coord i := (Fq4.towerBasis (q := Q) (r := r)).coord i
  coord_faithful _ zero := (Module.Basis.forall_coord_eq_zero_iff _).mp zero
  two := two
  degree := 8
  positive := by norm_num
  bundleTruth T kind := (accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose
  bundleRound T kind :=
    (accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose_spec.choose
  bundle_rounds T kind :=
    (accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose_spec.choose_spec.1
  bundle_start T kind acc w c held :=
    ((accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose_spec.choose_spec.2
      acc w c held).1
  wVars := wVars
  lanes := 8
  values := 4
  batch := accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
  weights := accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
  codec _ _ := RoundCodec.derived 7
  degrees _ := AccRegister.degree _ _ _ _ _ _ long
  fits _ := le_rfl
  rounds _ := Nat.le_add_right _ _
  forms := accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
  forms_lanes V point j e x :=
    accForms_run G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index g V point
      j e x
  Named := AccNamed r a
  named_nonempty := ⟨0⟩
  named _ msg := accNamed msg
  bundleEnd := accBundleEnd G Ms lays words Z S hold Ds
  bundle_end pl f point m batch' kind at' length present := by
    obtain ⟨entry, held⟩ := Option.isSome_iff_exists.mp present
    have hosted := hostedFirst_hosted a f.2.2.2.1 kind present
    have long' : ℓ₀ + ℓ₁ ≤ at'.length := length ▸ Nat.le_add_right _ _
    refine (((accBundle_exists G Ms lays words Z S hold Ds hS long _
      kind).choose_spec.choose_spec.2 entry.1 entry.2.1 entry.2.2 held).2
        (embed (at'.take (ℓ₀ + ℓ₁))) ?_).trans ?_
    · rw [embed_length, List.length_take]
      exact Nat.min_eq_left long'
    · exact accBundleEnd_eq G Ms lays words Z S hold sizes.first g _
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) m.2 kind hosted entry held at' long'
  binds pl f point m batch' rows _ :=
    acc_binds G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS g
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
      (hostedFirst a f.2.2.2.1) (fun _ => rfl) (hostedFirst_hosted a f.2.2.2.1) m.2 rows

/-- **The setup of the ideal closing lane** (`paper/decisions/DR-048-ideal-closing-lane.md`):
`accSetup` with the lane that holds no hash of a tree. Its batch, weights, forms, messages and
tables are `accSetup`'s at that lane, and its register binds `LaneChecked`, the paths' shape
and `JointAcceptedAt`. The final verifier of this game checks `PathsHashOn` on its permutation
in the clear, so the permutation in the type is read by no field. -/
noncomputable def accSetupIdeal {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes (mode := .ideal) G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase
      base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (𝐑).DirectCloseCoin Ds (Slots ℕ) (Duplex.poseidonZ Q) 𝐄 fun pl T => PathsShapedAt pl T :=
  accSetup (mode := .ideal) (hq := hq) G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS
    long g evaluates two

end ProtogaLattice.Exec.Circuit.TwoSlotStep
