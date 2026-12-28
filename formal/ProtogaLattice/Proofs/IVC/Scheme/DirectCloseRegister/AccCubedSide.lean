import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccCubedSetup

/-!
# The bundled sums past the first refresh, of degree 4

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 8. Each hash
accumulator's bundled sum reads the cubes `Y` of the tower member in place of the cube of
matrix `3`'s table (`FqCCS.cubedTruth`). Its rounds have degree 4 for every table. For a table
that clears the batch with cube members it starts at the bundled sum of the accumulator's
message, and it ends in the named values: the coordinates of each matrix and of the cube.

* `mle_periodic`: the extension of a table that repeats with period `2^m` reads the first `m`
  coordinates of the point.
* `cubeTable`, `mle_cubeTable`: **the table of cubes that the weights `ycube` read**, and its
  extension at a point as the table against the extensions of the weights.
* `towerD_eq`: **the two coordinates of a tower member's `D` are matrix `3`'s form** on the
  accumulator's `(x, w)`.
* `accMatrix_named`: a matrix's extension at the point, of the named values.
* `accCubedTruth`, `accCubedRound`, `accCubed_rounds`: **the sums and their true rounds.**
* `accCubedEnd`, `accCubed_ends`: **what a sum ends in.**
* `accCubed_starts`: **a table whose tower rows vanish starts the sum at the bundled sum.**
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

/-- **The extension of a table that repeats with period `2^m`** reads the first `m`
coordinates of the point. -/
theorem mle_periodic {K : Type} [Field K] (m : ℕ) (at' : List K) (long : m ≤ at'.length)
    (t : ℕ → K) : mle at' (fun i => t (i % 2 ^ m)) = mle (at'.take m) t := by
  have split := mle_append_split (at'.take m) (at'.drop m) fun i => t (i % 2 ^ m)
  rw [List.take_append_drop] at split
  rw [split]
  have length : (at'.take m).length = m := by
    rw [List.length_take]
    exact Nat.min_eq_left long
  have inner : (fun j => mle (at'.take m) fun y =>
      t ((y + 2 ^ (at'.take m).length * j) % 2 ^ m)) = fun _ => mle (at'.take m) t :=
    funext fun j => mle_congr _ fun y small => by
      rw [length] at small ⊢
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt small]
  rw [inner, mle_const]

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]

local notation "𝐄" => Fq2 Q r

/-- **The table of cubes that the weights `yc` read** from the table `T`: at row `i` the value
of `F_{q^4}` whose two coordinates are the table against `yc 0 i` and `yc 1 i`. -/
noncomputable def cubeTable (m wVars : ℕ) (T : ℕ → 𝐄) (yc : Fin 2 → ℕ → ℕ → 𝐄)
    (i : Fin m → Bool) : Fq4 Q r :=
  ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (cubeSum wVars fun x => T x * yc e (binEquiv m i).val x) *
    (Fq4.towerBasis (q := Q) (r := r)) e

/-- **The extension of the table of cubes at a point** is, in each coordinate, the table
against the extension of the weights. -/
theorem mle_cubeTable (m wVars : ℕ) (T : ℕ → 𝐄) (yc : Fin 2 → ℕ → ℕ → 𝐄) (pt : List 𝐄)
    (full : pt.length = m) :
    mle (embed (K := Fq4 Q r) pt) (onIndex (cubeTable m wVars T yc)) =
      ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r)
          (cubeSum wVars fun x => T x * mle pt fun i => yc e i x) *
        (Fq4.towerBasis (q := Q) (r := r)) e := by
  have rows : mle (embed (K := Fq4 Q r) pt) (onIndex (cubeTable m wVars T yc)) =
      mle (embed (K := Fq4 Q r) pt) fun i => ∑ e : Fin 2,
        algebraMap 𝐄 (Fq4 Q r) (cubeSum wVars fun x => T x * yc e i x) *
          (Fq4.towerBasis (q := Q) (r := r)) e :=
    mle_congr _ fun i small => by
      rw [embed_length, full] at small
      unfold onIndex cubeTable
      rw [dite_eq_left small, Equiv.apply_symm_apply]
  rw [rows, mle_finset_sum]
  refine Finset.sum_congr rfl fun e _ => ?_
  have swap : (fun i => algebraMap 𝐄 (Fq4 Q r) (cubeSum wVars fun x => T x * yc e i x) *
      (Fq4.towerBasis (q := Q) (r := r)) e) =
        fun i => (Fq4.towerBasis (q := Q) (r := r)) e *
          algebraMap 𝐄 (Fq4 Q r) (cubeSum wVars fun x => T x * yc e i x) :=
    funext fun _ => mul_comm _ _
  rw [swap, mle_mul_left, mul_comm]
  refine congrArg (· * _) ?_
  refine (mle_map (algebraMap 𝐄 (Fq4 Q r)) pt _).trans (congrArg _ ?_)
  simp only [cubeSum_eq_sum_range]
  rw [mle_finset_sum]
  exact Finset.sum_congr rfl fun x _ => mle_mul_left pt (T x) _

variable {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words

/-- **The two coordinates of a tower member's `D` are matrix `3`'s form** on the accumulator's
`(x, w)` at the row: the known entry of the constant column and the first table against the
weights of the two coordinates. -/
theorem towerD_eq {a fbase wVars : ℕ} (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) (hosted : kindIndex kind < a)
    (entry' : AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz) (held : first kind = some entry')
    (i : Fin (2 ^ (ℓ₀ + ℓ₁))) :
    algebraMap 𝐄 (Fq4 Q r)
          (entry (E := 𝐄) ((𝐗).cs kind) 3 i.val ⟨0, Nat.two_pow_pos ℓz⟩ +
            cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
              formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord 0) (bundleAddr a fbase kind)
                (cubeRowCoef G Ms lays words Z kind i.val) x) +
        algebraMap 𝐄 (Fq4 Q r)
          (0 + cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
            formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord 1) (bundleAddr a fbase kind)
              (cubeRowCoef G Ms lays words Z kind i.val) x) * Fq4.gen =
      MvPolynomial.aeval (Sum.elim entry'.1.claim.x entry'.2.1) (((𝐗).cs kind).linPoly 3 i) := by
  have coords := towerSum_formWeight (bundleAddr a fbase kind)
    (cubeRowCoef G Ms lays words Z kind i.val) wVars (accTable a fbase first W)
    (bundleAddr_lt hosted inFirst)
  rw [Fin.sum_univ_two, Fq4.towerBasis_zero, Fq4.towerBasis_one, mul_one] at coords
  rw [zero_add, map_add, add_assoc, coords]
  refine Eq.trans ?_ (aeval_linPoly (E := Fq4 Q r) ((𝐗).cs kind)
    (Sum.elim entry'.1.claim.x entry'.2.1) 3 i).symm
  have each : ∀ c : Fin (2 ^ ℓz),
      entry (E := Fq4 Q r) ((𝐗).cs kind) 3 i.val c *
          MvPolynomial.aeval (Sum.elim entry'.1.claim.x entry'.2.1) (((𝐗).cs kind).colVar c) =
        (if c = ⟨0, Nat.two_pow_pos ℓz⟩ then
          algebraMap 𝐄 (Fq4 Q r) (entry (E := 𝐄) ((𝐗).cs kind) 3 i.val c) else 0) +
        cellK (accTable a fbase first W) (bundleAddr a fbase kind c) *
          cubeRowCoef G Ms lays words Z kind i.val c := fun c => by
    rw [entry_embed (E := 𝐄)]
    unfold cubeRowCoef
    by_cases zero : c.val = 0
    · have same : c = ⟨0, Nat.two_pow_pos ℓz⟩ := Fin.ext zero
      have one : MvPolynomial.aeval (Sum.elim entry'.1.claim.x entry'.2.1)
          (((𝐗).cs kind).colVar c) = 1 :=
        (aeval_colVar_claim (C := (𝐗).cs kind) entry'.1.claim.x entry'.2.1 c).trans
          (ite_eq_left zero)
      rw [ite_eq_left same, ite_eq_left zero, mul_zero, add_zero]
      exact (congrArg (_ * ·) one).trans (mul_one _)
    · have other : c ≠ ⟨0, Nat.two_pow_pos ℓz⟩ := fun same => zero (congrArg Fin.val same)
      rw [ite_eq_right other, ite_eq_right zero, zero_add]
      exact (mul_comm _ _).trans
        (congrArg (· * _) (bundleCell G Ms lays words Z W hosted held c zero).symm)
  refine Eq.symm ((Finset.sum_congr rfl fun c _ => each c).trans ?_)
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ _)]

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **A matrix's extension at the point is its entry at the constant column and the value that
its two named coordinates give**, for a hosted kind whose accumulator is the first table's. -/
theorem accMatrix_named [CloseMode Z.acc] {a wVars fbase pbase base : ℕ}
    (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (W : ℕ → ZMod Q) (kind : CircuitKind) (hosted : kindIndex kind < a)
    (entry' : AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz) (held : first kind = some entry')
    (at' : List 𝐄) (long : ℓ₀ + ℓ₁ ≤ at'.length) (l : Fin 4) :
    mle (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁)))
        (onIndex fun i => MvPolynomial.aeval (Sum.elim entry'.1.claim.x entry'.2.1)
          (((𝐗).cs kind).linPoly l (binEquiv (ℓ₀ + ℓ₁) i))) =
      algebraMap 𝐄 (Fq4 Q r)
          (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) ⟨0, Nat.two_pow_pos ℓz⟩) +
        ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r)
            (cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
              accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V at'
                (bundleLane kind e) l x) *
          (Fq4.towerBasis (q := Q) (r := r)) e := by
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
  refine (mle_linPoly (C := (𝐗).cs kind) entry'.1.claim.x entry'.2.1 l (at'.take (ℓ₀ + ℓ₁))
    (by rw [List.length_take]; exact Nat.min_eq_left long)).trans ?_
  have each : ∀ c : Fin (2 ^ ℓz),
      algebraMap 𝐄 (Fq4 Q r) (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) c) *
          MvPolynomial.aeval (Sum.elim entry'.1.claim.x entry'.2.1) (((𝐗).cs kind).colVar c) =
        (if c = ⟨0, Nat.two_pow_pos ℓz⟩ then
          algebraMap 𝐄 (Fq4 Q r) (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) c) else 0) +
        cellK (accTable a fbase first W) (bundleAddr a fbase kind c) *
          bundleCoef G Ms lays words Z kind l (at'.take (ℓ₀ + ℓ₁)) c := fun c => by
    unfold bundleCoef
    by_cases zero : c.val = 0
    · have same : c = ⟨0, Nat.two_pow_pos ℓz⟩ := Fin.ext zero
      have one : MvPolynomial.aeval (Sum.elim entry'.1.claim.x entry'.2.1)
          (((𝐗).cs kind).colVar c) = 1 :=
        (aeval_colVar_claim (C := (𝐗).cs kind) entry'.1.claim.x entry'.2.1 c).trans
          (ite_eq_left zero)
      rw [ite_eq_left same, ite_eq_left zero, mul_zero, add_zero]
      exact (congrArg (_ * ·) one).trans (mul_one _)
    · have other : c ≠ ⟨0, Nat.two_pow_pos ℓz⟩ := fun same => zero (congrArg Fin.val same)
      rw [ite_eq_right other, ite_eq_right zero, zero_add]
      exact (mul_comm _ _).trans
        (congrArg (· * _) (bundleCell G Ms lays words Z W hosted held c zero).symm)
  refine (Finset.sum_congr rfl fun c _ => each c).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ _)]

/-! ## The sums -/

/-- **A kind's sum with cubes**: for a kind with an accumulator in the first table, the
bundled sum of its message that reads the table of cubes of the weights `ycube`. -/
noncomputable def accCubedTruth (a wVars fbase : ℕ) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) : List (Fq4 Q r) → Fq4 Q r :=
  (first kind).elim (fun _ => 0) fun entry' =>
    ((𝐗).cs kind).cubedTruth 3 entry'.1.claim.τ entry'.1.claim.x entry'.2.1
      (cubeTable (ℓ₀ + ℓ₁) wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
        (ycube kind))

/-- **The true round polynomials of a kind's sum with cubes.** -/
noncomputable def accCubedRound (a wVars fbase : ℕ) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) : List (Fq4 Q r) → Polynomial (Fq4 Q r) :=
  (first kind).elim (fun _ => 0) fun entry' =>
    ((𝐗).cs kind).cubedRound 3 entry'.1.claim.τ entry'.1.claim.x entry'.2.1
      (cubeTable (ℓ₀ + ℓ₁) wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
        (ycube kind))

/-- **Each kind's sum with cubes has true rounds of degree 4**, for every table and every
weights of the cubes. -/
theorem accCubed_rounds (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (a wVars fbase : ℕ)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) :
    RoundTruth (3 + 1) (ℓ₀ + ℓ₁) (accCubedTruth G Ms lays words Z a wVars fbase ycube first W kind)
      (accCubedRound G Ms lays words Z a wVars fbase ycube first W kind) := by
  unfold accCubedTruth accCubedRound
  rcases first kind with _ | entry'
  · exact RoundTruth.zero _ _
  · exact (((𝐗).cs kind).cubedBundle_rounds 3 _ _ _ _).mono (Nat.succ_le_succ (short kind))

/-- **The weights of the cube's coordinate `e`** in a hosted kind's tower member. -/
theorem towerWeights_cube (a fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (kind : CircuitKind) (hosted : kindIndex kind < a)
    (present : (V.accs kind).isSome) (e : Fin 2) (i x : ℕ) :
    towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind (Fin.natAdd 2 e) i x =
      ycube kind e (i % 2 ^ (ℓ₀ + ℓ₁)) x := by
  obtain ⟨shown, held⟩ := Option.isSome_iff_exists.mp present
  unfold towerWeights
  rw [ite_eq_left hosted, held]
  fin_cases e <;> rfl

/-- **The weights of `D`'s coordinate `e`** in a hosted kind's tower member. -/
theorem towerWeights_form (a fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (kind : CircuitKind) (hosted : kindIndex kind < a)
    (present : (V.accs kind).isSome) (e : Fin 2) (i x : ℕ) :
    towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind (Fin.castAdd 2 e) i x =
      formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e) (bundleAddr a fbase kind)
        (cubeRowCoef G Ms lays words Z kind (i % 2 ^ (ℓ₀ + ℓ₁))) x := by
  obtain ⟨shown, held⟩ := Option.isSome_iff_exists.mp present
  unfold towerWeights
  rw [ite_eq_left hosted, held]
  fin_cases e <;> rfl

/-- **What a kind's sum with cubes ends in**, of the named values: the extension of
`eq(τ, ·)` at the first `ℓ₀ + ℓ₁` coordinates of the point, times the CCS's combination with
cubes of, for each matrix, its row extension at the constant column plus the value of its two
named coordinates, and for the cube the value of the tower lane's two named coordinates. -/
noncomputable def accCubedEnd (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (kind : CircuitKind)
    (at' : List 𝐄) (named : Fin (8 + (3 + 2)) → Fin 4 → 𝐄) : Fq4 Q r :=
  (V.accs kind).elim 0 fun acc =>
    mle (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁))) (onIndex fun i => eqVal (cube i) acc.τ) *
      MvPolynomial.eval (fun o : Option (Fin 4) => o.elim
          (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r)
              (named (Fin.natAdd 8 (Fin.natAdd 3 ⟨kindIndex kind, kindIndex_lt_two kind⟩))
                (Fin.natAdd 2 e)) *
            (Fq4.towerBasis (q := Q) (r := r)) e)
          fun l => algebraMap 𝐄 (Fq4 Q r)
              (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) ⟨0, Nat.two_pow_pos ℓz⟩) +
            ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r)
                (named (Fin.castAdd (3 + 2) (bundleLane kind e)) l) *
              (Fq4.towerBasis (q := Q) (r := r)) e)
        (((𝐗).cs kind).cubedComb (K := Fq4 Q r) 3)

/-- **A kind's sum with cubes ends in `accCubedEnd` of the table's named values**, for a
hosted kind whose accumulator is the first table's. -/
theorem accCubed_ends [CloseMode Z.acc] {a wVars fbase pbase base : ℕ}
    (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (W : ℕ → ZMod Q) (kind : CircuitKind) (hosted : kindIndex kind < a)
    (entry' : AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz) (held : first kind = some entry')
    (at' : List 𝐄) (long : ℓ₀ + ℓ₁ ≤ at'.length) (cubeW : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    accCubedTruth G Ms lays words Z a wVars fbase ycube first W kind
        (embed (at'.take (ℓ₀ + ℓ₁))) =
      accCubedEnd G Ms lays words Z S hold V kind at' fun c e =>
        cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
          Fin.append
            (accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V at')
            (fun t e x => mle at' fun i => Fin.append (cubeCells cubeW)
              (fun k : Fin 2 => towerWeights G Ms lays words Z S hold Ds a fbase V ycube
                (kindAt k.val)) t e i x) c e x := by
  have shown : V.accs kind = some ⟨entry'.1.claim.α, entry'.1.claim.τ, entry'.1.claim.η⟩ := by
    rw [accs kind, held]
    rfl
  have present : (V.accs kind).isSome := by rw [shown]; rfl
  have length : (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁))).length = ℓ₀ + ℓ₁ := by
    rw [embed_length, List.length_take]
    exact Nat.min_eq_left long
  unfold accCubedTruth accCubedEnd
  rw [held, shown]
  simp only [Option.elim_some]
  refine (((𝐗).cs kind).cubedBundle_final 3 _ _ _ _ _ length).trans ?_
  refine congrArg (fun v => mle (embed (K := Fq4 Q r) (at'.take (ℓ₀ + ℓ₁)))
      (onIndex fun i => eqVal (cube i) entry'.1.claim.τ) *
    MvPolynomial.eval v (((𝐗).cs kind).cubedComb (K := Fq4 Q r) 3)) (funext fun o => ?_)
  cases o with
  | none =>
    simp only [Option.elim_none, Fin.append_right]
    refine (mle_cubeTable (ℓ₀ + ℓ₁) wVars _ (ycube kind) (at'.take (ℓ₀ + ℓ₁))
      (by rw [List.length_take]; exact Nat.min_eq_left long)).trans ?_
    refine Finset.sum_congr rfl fun e _ => ?_
    have weights : ∀ x, (mle at' fun i => towerWeights G Ms lays words Z S hold Ds a fbase V ycube
        (kindAt (kindIndex kind)) (Fin.natAdd 2 e) i x) =
          mle (at'.take (ℓ₀ + ℓ₁)) fun i => ycube kind e i x := fun x => by
      rw [kindAt_kindIndex]
      simp only [towerWeights_cube G Ms lays words Z S hold a fbase V ycube kind hosted present]
      exact mle_periodic (ℓ₀ + ℓ₁) at' long fun i => ycube kind e i x
    simp only [weights]
  | some l =>
    simp only [Option.elim_some, Fin.append_left]
    exact accMatrix_named G Ms lays words Z S hold inFirst g V first accs W kind hosted entry'
      held at' long l

/-- **A table whose tower rows vanish starts the sum at the bundled sum.** For a hosted kind
whose accumulator is the first table's, suppose that at every row of the kind's system the
two rows of the cube vanish on the tower member's four columns. Then the sum with cubes starts
at the bundled sum of the accumulator's message. -/
theorem accCubed_starts {a wVars fbase : ℕ} (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (W : ℕ → ZMod Q) (kind : CircuitKind) (hosted : kindIndex kind < a)
    (entry' : AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz) (held : first kind = some entry')
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (col : Fin 4 → ℕ → 𝐄)
    (column : ∀ e i, col e i = towerKnown G Ms lays words Z S hold Ds a V kind (some e) i +
      cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
        towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind e i x)
    (lo : ∀ i < 2 ^ (ℓ₀ + ℓ₁),
      col 2 i - (col 0 i ^ 3 + 3 * Fq2.root * (col 0 i * col 1 i ^ 2)) = 0)
    (hi : ∀ i < 2 ^ (ℓ₀ + ℓ₁),
      col 3 i - (3 * (col 0 i ^ 2 * col 1 i) + Fq2.root * col 1 i ^ 3) = 0) :
    accCubedTruth G Ms lays words Z a wVars fbase ycube first W kind [] =
      ((𝐗).cs kind).toSystem.bundle entry'.1.claim.τ entry'.1.claim.x entry'.2.1 := by
  have shown : V.accs kind = some ⟨entry'.1.claim.α, entry'.1.claim.τ, entry'.1.claim.η⟩ := by
    rw [accs kind, held]
    rfl
  have present : (V.accs kind).isSome := by rw [shown]; rfl
  unfold accCubedTruth
  rw [held]
  simp only [Option.elim_some]
  refine ((𝐗).cs kind).cubedBundle_start 3 _ _ _ _ fun i => ?_
  have small := (binEquiv (ℓ₀ + ℓ₁) i).isLt
  have known : towerKnown G Ms lays words Z S hold Ds a V kind (some 0)
      (binEquiv (ℓ₀ + ℓ₁) i).val =
        entry (E := 𝐄) ((𝐗).cs kind) 3 (binEquiv (ℓ₀ + ℓ₁) i).val ⟨0, Nat.two_pow_pos ℓz⟩ := by
    unfold towerKnown
    rw [ite_eq_left hosted, shown, Nat.mod_eq_of_lt small]
    simp only [Option.elim_some, ite_eq_left]
  have other : ∀ e : Fin 4, e ≠ 0 → towerKnown G Ms lays words Z S hold Ds a V kind (some e)
      (binEquiv (ℓ₀ + ℓ₁) i).val = 0 := fun e later => by
    unfold towerKnown
    rw [ite_eq_left hosted, shown]
    simp only [Option.elim_some, Option.some.injEq, ite_eq_right later]
  have form := fun e : Fin 2 => funext fun x =>
    congrArg (algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) * ·)
      (towerWeights_form G Ms lays words Z S hold a fbase V ycube kind hosted present e
        (binEquiv (ℓ₀ + ℓ₁) i).val x)
  have cubes := fun e : Fin 2 => funext fun x =>
    congrArg (algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) * ·)
      (towerWeights_cube G Ms lays words Z S hold a fbase V ycube kind hosted present e
        (binEquiv (ℓ₀ + ℓ₁) i).val x)
  simp only [Nat.mod_eq_of_lt small] at form cubes
  have d0 : (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
      towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind 0
        (binEquiv (ℓ₀ + ℓ₁) i).val x) = _ := form 0
  have d1 : (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
      towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind 1
        (binEquiv (ℓ₀ + ℓ₁) i).val x) = _ := form 1
  have y0 : (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
      towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind 2
        (binEquiv (ℓ₀ + ℓ₁) i).val x) = _ := cubes 0
  have y1 : (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
      towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind 3
        (binEquiv (ℓ₀ + ℓ₁) i).val x) = _ := cubes 1
  have sq : (Fq4.gen * Fq4.gen : Fq4 Q r) = algebraMap 𝐄 (Fq4 Q r) Fq2.root :=
    Fq4.gen_mul_gen.trans (Fq4.algebraMap_E_eq _).symm
  have cubed := tower_cube_of_rows (K := Fq4 Q r) Fq4.gen Fq2.root sq _ _ _ _
    (lo _ small) (hi _ small)
  rw [column 0, column 1, column 2, column 3, known, other 1 (by decide), other 2 (by decide),
    other 3 (by decide), d0, d1, y0, y1] at cubed
  refine Eq.trans ?_ (cubed.trans (congrArg (· ^ 3)
    (towerD_eq G Ms lays words Z inFirst first W kind hosted entry' held (binEquiv (ℓ₀ + ℓ₁) i))))
  unfold cubeTable
  rw [Fin.sum_univ_two, Fq4.towerBasis_zero, Fq4.towerBasis_one, mul_one, zero_add, zero_add]

end ProtogaLattice.Exec.Circuit.TwoSlotStep
