import ProtogaLattice.Proofs.Compression.Game.SubfieldSumCheck
import ProtogaLattice.Proofs.Compression.Lib.Combination
import ProtogaLattice.Foundations.Field.Fq4.Tower
import ProtogaLattice.Spec.Compression.Accumulator
import Mathlib.LinearAlgebra.Basis.Defs

/-!
# An evaluation claim over an extension field on the coordinate tables over the base field

Decision records: `paper/decisions/DR-028-akita-compression.md` and
`paper/decisions/DR-034-direct-fresh-compression.md`, whose openings are of tables over `F_q` at
points of `E = F_{q^2}`; `paper/decisions/DR-041-refresh-certificate.md`, section 2, whose
accumulators are over `K = F_{q^4}`.

`F ⊆ E ⊆ K` are fields, `b` a basis of `K` over `F`, and `t` a table over `K`. Its coordinate
table `i` is the table over `F` of coordinate `i` of each cell (`coordTable`).

## The coordinates of a claim

* `mle_map`: a multilinear extension commutes with a ring homomorphism.
* `mle_eq_sum_coords`, `mle_claim_iff_coords`: at any point of `K`, `t̃(α) = ∑_i b_i · t̃_i(α)`,
  so the claim `t̃(α) = µ` is one claim on the coordinate tables' extensions at `α`.
* `repr_mle_embed`, `mle_embed_claim_iff_coords`: at a point of the base field the claim splits:
  coordinate `i` of `t̃(ρ)` is `t̃_i(ρ)`, so the claim holds exactly when each coordinate table
  has coordinate `i` of the target.
* `mle_embed_eq_sum_coords`: at a point `ρ` of `E`, `t̃(ρ) = ∑_i b_i · t̃_i(ρ)` with each
  `t̃_i(ρ)` in `E`: the opening that DR-028's argument gives.
* `bitPoint`, `mle_bitPoint`, `packedCoords`, `mle_packedCoords`, `mle_packedCoords_map`: the
  `m = 2^c` coordinate tables as one table over `F`, with cell `2^c · x + i` holding coordinate `i`
  of cell `x`, the order of `CompiledStep.encVec`. Coordinate table `i` at `ρ` is the packed
  table at the bits of `i`, then `ρ`.

## The reduction

`coordinateClaimGame b n t α µ` reduces the claim `t̃(α) = µ` at a point `α` of `K^n` to an
opening of the coordinate tables at a point of `E^n`. It runs `n` rounds of the sum-check with
challenges in `E` (`Proofs.Compression.Game.SubfieldSumCheck`) on
`∑_x eq(α, x) · t(x) = µ`, whose round polynomials have degree 2 and coefficients in `K`, and
then compares the final claim with `eq(α, ρ) · ∑_i b_i · t̃_i(ρ)`. The verifier computes
`eq(α, ρ)`, and the values `t̃_i(ρ)` in `E` are the coordinate tables' openings, read here from
the tables as `DirectFresh.scalarMainGame` reads its opening.

* `coordinateClaimGame_avoids`: on a path that avoids the bad sets, an accepted claim is true.
* `coordinateClaimGame_costLe`, `coordinateClaimGame_sound`: a false claim is accepted with
  probability at most `n · 2 / |E|`.
* `coordinateClaimGame_complete`, `coordinateClaimGame_complete_prob`: a true claim is accepted
  with probability 1.
* `coordinateClaimGame_v1_sound`, `coordinateClaim_v1_error_lt`, `mle_packedCoords_v1`: at v1,
  with `K = Fq4 Q 2`, `E = Fq2 Q 2` and the basis `1, u, v, u v`, the error is `n · 2 / q^2`,
  below `2^(−122)` at `n = 21`, and the four coordinate tables are one table of `F_q` cells.
-/

namespace ProtogaLattice.Compression.Lib

section Map

variable {A B : Type} [CommRing A] [CommRing B] (φ : A →+* B)

theorem fold_map (p : List A) (t : ℕ → A) :
    fold (p.map φ) (fun x => φ (t x)) = fun i => φ (fold p t i) := by
  induction p generalizing t with
  | nil => rfl
  | cons c rest ih =>
      simp only [List.map_cons, fold]
      rw [← ih (bindLow c t)]
      congr 1
      funext i
      simp only [bindLow, map_add, map_mul, map_sub, map_one]

/-- A multilinear extension commutes with a ring homomorphism. -/
theorem mle_map (p : List A) (t : ℕ → A) : mle (p.map φ) (fun x => φ (t x)) = φ (mle p t) :=
  congrFun (fold_map φ p t) 0

end Map

section Coordinates

variable {F K : Type} [Field F] [Field K] [Algebra F K] {ι : Type} [Fintype ι]
  (b : Module.Basis ι F K)

/-- Coordinate table `i` of a table over `K`: coordinate `i` of each cell. -/
def coordTable (t : ℕ → K) (i : ι) : ℕ → F :=
  fun x => b.repr (t x) i

theorem table_eq_sum_coords (t : ℕ → K) (x : ℕ) :
    t x = ∑ i, b i * algebraMap F K (coordTable b t i x) := by
  conv_lhs => rw [← b.sum_repr (t x)]
  exact Finset.sum_congr rfl fun i _ => by rw [Algebra.smul_def, mul_comm, coordTable]

/-- **The extension of a table is the combination of its coordinate tables' extensions**, at any
point of `K`. -/
theorem mle_eq_sum_coords (p : List K) (t : ℕ → K) :
    mle p t = ∑ i, b i * mle p fun x => algebraMap F K (coordTable b t i x) := by
  calc mle p t = mle p fun x => ∑ i ∈ Finset.univ, b i * algebraMap F K (coordTable b t i x) :=
        congrArg (mle p) (funext (table_eq_sum_coords b t))
    _ = ∑ i, mle p fun x => b i * algebraMap F K (coordTable b t i x) := mle_finset_sum p _ _
    _ = _ := Finset.sum_congr rfl fun i _ => mle_mul_left p (b i) _

/-- **A claim at a point of `K` is one claim on the coordinate tables' extensions.** -/
theorem mle_claim_iff_coords (α : List K) (t : ℕ → K) (μ : K) :
    mle α t = μ ↔ ∑ i, b i * mle α (fun x => algebraMap F K (coordTable b t i x)) = μ := by
  rw [← mle_eq_sum_coords]

/-- **At a point of the base field the coordinates split**: coordinate `i` of the extension is
the extension of coordinate table `i`. -/
theorem repr_mle_embed (ρ : List F) (t : ℕ → K) (i : ι) :
    b.repr (mle (ρ.map (algebraMap F K)) t) i = mle ρ (coordTable b t i) := by
  rw [mle_eq_sum_coords b]
  simp only [mle_map]
  rw [show (∑ j, b j * algebraMap F K (mle ρ (coordTable b t j))) =
      ∑ j, mle ρ (coordTable b t j) • b j from
    Finset.sum_congr rfl fun j _ => by rw [Algebra.smul_def, mul_comm], b.repr_sum_self]

/-- **A claim at a point of the base field is the claims on the coordinate tables.** -/
theorem mle_embed_claim_iff_coords (ρ : List F) (t : ℕ → K) (μ : K) :
    mle (ρ.map (algebraMap F K)) t = μ ↔ ∀ i, mle ρ (coordTable b t i) = b.repr μ i := by
  constructor
  · rintro rfl i
    exact (repr_mle_embed b ρ t i).symm
  · intro h
    refine b.repr.injective (Finsupp.ext fun i => ?_)
    rw [repr_mle_embed, h i]

variable {E : Type} [Field E] [Algebra F E] [Algebra E K] [IsScalarTower F E K]

/-- **At a point of a middle field `E` the extension is the combination of the coordinate
tables' extensions at that point**, each a value in `E`. -/
theorem mle_embed_eq_sum_coords (ρ : List E) (t : ℕ → K) :
    mle (ρ.map (algebraMap E K)) t =
      ∑ i, b i * algebraMap E K (mle ρ fun x => algebraMap F E (coordTable b t i x)) := by
  rw [mle_eq_sum_coords b]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← mle_map]
  congr 2
  funext x
  exact IsScalarTower.algebraMap_apply F E K _

end Coordinates

section Packed

variable {A : Type} [CommRing A]

/-- The point of `{0,1}^c` with the bits of `i`, the lowest first. -/
def bitPoint : ℕ → ℕ → List A
  | 0, _ => []
  | c + 1, i => (if i % 2 = 1 then 1 else 0) :: bitPoint c (i / 2)

theorem bitPoint_length (c i : ℕ) : (bitPoint (A := A) c i).length = c := by
  induction c generalizing i with
  | zero => rfl
  | succ c ih => rw [bitPoint, List.length_cons, ih]

/-- At the bits of `i` the extension is the table's cell `i`. -/
theorem mle_bitPoint (c i : ℕ) (hi : i < 2 ^ c) (f : ℕ → A) : mle (bitPoint c i) f = f i := by
  induction c generalizing i f with
  | zero =>
      obtain rfl : i = 0 := by simpa using hi
      rfl
  | succ c ih =>
      rw [bitPoint, mle_cons, ih (i / 2) (by rw [pow_succ] at hi; omega)]
      simp only [bindLow]
      rcases Nat.mod_two_eq_zero_or_one i with h | h
      · rw [h, ite_eq_right (by omega), sub_zero, one_mul, zero_mul, add_zero,
          show 2 * (i / 2) = i by omega]
      · rw [h, ite_eq_left rfl, sub_self, zero_mul, zero_add, one_mul,
          show 2 * (i / 2) + 1 = i by omega]

/-- `2^c` tables as one: cell `2^c · x + i` holds cell `x` of table `i`. -/
def packTable (c : ℕ) (T : ℕ → ℕ → A) : ℕ → A :=
  fun j => T (j % 2 ^ c) (j / 2 ^ c)

/-- The packed table at a selector and then a point is the selector's combination of the
tables' extensions at the point. -/
theorem mle_packTable (sel ρ : List A) (T : ℕ → ℕ → A) :
    mle (sel ++ ρ) (packTable sel.length T) = mle sel fun i => mle ρ (T i) := by
  rw [mle_append_split, mle_swap]
  refine mle_congr sel fun y hy => ?_
  refine congrArg (mle ρ) (funext fun j => ?_)
  have hpos : 0 < 2 ^ sel.length := Nat.pow_pos (by norm_num)
  rw [packTable, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hy,
    Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt hy, Nat.zero_add]

/-- The packed table at the bits of `i` and then a point is table `i` at the point. -/
theorem mle_packTable_bitPoint (c i : ℕ) (hi : i < 2 ^ c) (ρ : List A) (T : ℕ → ℕ → A) :
    mle (bitPoint c i ++ ρ) (packTable c T) = mle ρ (T i) := by
  have h := mle_packTable (bitPoint c i) ρ T
  rw [bitPoint_length] at h
  rw [h, mle_bitPoint c i hi]

variable {F K : Type} [Field F] [Field K] [Algebra F K]

/-- **The coordinate tables of a table over `K` as one table over `F`**, for `m = 2^c`
coordinates: cell `2^c · x + i` holds coordinate `i` of cell `x`. -/
def packedCoords {m : ℕ} (b : Module.Basis (Fin m) F K) (c : ℕ) (hm : m = 2 ^ c) (t : ℕ → K) :
    ℕ → F :=
  fun j => b.repr (t (j / 2 ^ c)) ⟨j % 2 ^ c, lt_of_lt_of_eq (Nat.mod_lt j (Nat.pow_pos (Nat.zero_lt_two))) hm.symm⟩

/-- **A coordinate table's opening is an opening of the packed table**, with the cells read in
a ring `A` over `F`: at the bits of `i`, then the point. -/
theorem mle_packedCoords_map {m : ℕ} {A : Type} [CommRing A] (φ : F →+* A)
    (b : Module.Basis (Fin m) F K) (c : ℕ) (hm : m = 2 ^ c) (t : ℕ → K) (i : Fin m)
    (ρ : List A) :
    mle (bitPoint c i ++ ρ) (fun j => φ (packedCoords b c hm t j)) =
      mle ρ fun x => φ (coordTable b t i x) := by
  subst hm
  have h := mle_packTable_bitPoint c i i.isLt ρ fun j x =>
    if hj : j < 2 ^ c then φ (coordTable b t ⟨j, hj⟩ x) else 0
  have hT : (fun x => if hj : (i : ℕ) < 2 ^ c then φ (coordTable b t ⟨i, hj⟩ x) else 0) =
      fun x => φ (coordTable b t i x) := funext fun x => dite_eq_left i.isLt
  rw [hT] at h
  rw [← h]
  refine congrArg (mle _) (funext fun j => ?_)
  rw [packTable, dite_eq_left (Nat.mod_lt _ (Nat.pow_pos (by norm_num)))]
  rfl

/-- A coordinate table's opening at a point of `F` is an opening of the packed table. -/
theorem mle_packedCoords {m : ℕ} (b : Module.Basis (Fin m) F K) (c : ℕ) (hm : m = 2 ^ c)
    (t : ℕ → K) (i : Fin m) (ρ : List F) :
    mle (bitPoint c i ++ ρ) (packedCoords b c hm t) = mle ρ (coordTable b t i) :=
  mle_packedCoords_map (RingHom.id F) b c hm t i ρ

end Packed

end ProtogaLattice.Compression.Lib

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression.Lib Polynomial

variable {F E K : Type} [Field F] [Field E] [Fintype E] [Field K] [DecidableEq K] [Algebra F E]
  [Algebra E K] [Algebra F K] [IsScalarTower F E K] {ι : Type} [Fintype ι]
  (b : Module.Basis ι F K)

/-- The value in `K` with the coordinates' values `y` in `E`: `∑_i b_i · y_i`. -/
noncomputable def coordValue (y : ι → E) : K :=
  ∑ i, b i * algebraMap E K (y i)

omit [Fintype E] [DecidableEq K] in
theorem mle_embed_eq_coordValue (ρ : List E) (t : ℕ → K) :
    mle (embed ρ) t = coordValue b fun i => mle ρ fun x => algebraMap F E (coordTable b t i x) :=
  mle_embed_eq_sum_coords b ρ t

/-- The two tables of the claim's sum: `eq(α, ·)` and the table. -/
def claimTables (α : List K) (t : ℕ → K) : Fin 2 → ℕ → K :=
  Fin.cases (eqAt α) fun _ => t

/-- **The reduction of an evaluation claim over `K` to an opening of the coordinate tables at a
point of `E`**: `n` rounds of the degree-2 sum-check on `∑_x eq(α, x) · t(x) = µ` with challenges
in `E`, and the final claim against `eq(α, ρ) · ∑_i b_i · t̃_i(ρ)`. It ends in the point `ρ`, or
in `none` when a check fails. -/
noncomputable def coordinateClaimGame (n : ℕ) (t : ℕ → K) (α : List K) (μ : K) :
    Game (Option (List E)) :=
  Game.bind (subfieldSumcheck 2 (combRound n (claimTables α t) productComb) n [] μ) fun
    | none => .pure none
    | some (ρ, value) =>
        .pure (if value = eqEval α (embed ρ) *
            coordValue b (fun i => mle ρ fun x => algebraMap F E (coordTable b t i x))
          then some ρ else none)

variable {b} {n : ℕ} {t : ℕ → K} {α : List K} {μ : K}

omit [Fintype E] [DecidableEq K] [Field F] [Field E] [Algebra F E] [Algebra E K] [Algebra F K]
  [IsScalarTower F E K] [Fintype ι] in
theorem claimTruth_nil (hα : α.length = n) :
    combTruth n (claimTables α t) productComb [] = mle α t := by
  rw [product_truth_nil, mle_eq_cubeSum, hα]
  rfl

omit [Fintype E] [DecidableEq K] in
theorem claimTruth_final {ρ : List E} (hρ : ρ.length = n) (hα : α.length = n) :
    combTruth n (claimTables α t) productComb (embed ρ) = eqEval α (embed ρ) *
      coordValue b fun i => mle ρ fun x => algebraMap F E (coordTable b t i x) := by
  have hlen : (embed (K := K) ρ).length = n := by rw [embed_length, hρ]
  have h := product_truth_final (embed (K := K) ρ) (claimTables α t)
  rw [hlen] at h
  rw [h, ← mle_embed_eq_coordValue]
  exact congrArg (· * _) (mle_eqAt α (embed ρ) (by rw [hlen, hα]))

/-- **Soundness on the good paths.** On a path that avoids the bad sets, an accepted claim is
true. -/
theorem coordinateClaimGame_avoids (hα : α.length = n) :
    (coordinateClaimGame (E := E) b n t α μ).Avoids fun res => ∀ ρ, res = some ρ →
      mle α t = μ := by
  rw [coordinateClaimGame, avoids_bind]
  have hAv := subfieldSumcheck_avoids (E := E) 2 n (combTruth n (claimTables α t) productComb)
    (combRound n (claimTables α t) productComb)
    (combRound_truth n 2 (claimTables α t) productComb productComb_degree) n [] μ (by simp)
  have hEnds := subfieldSumcheck_ends (E := E) 2 (combRound n (claimTables α t) productComb) n []
    μ
  refine (Avoids.and_ends hAv hEnds).mono fun res ⟨transfer, ends⟩ => ?_
  rcases res with _ | ⟨ρ, value⟩
  · intro ρ' h
    cases h
  · intro ρ' h
    split_ifs at h with hOpen
    by_contra bad
    obtain ⟨cs, hρ, hlen⟩ := ends ρ value rfl
    have hρlen : ρ.length = n := by rw [hρ, List.nil_append, hlen]
    refine transfer ρ value rfl ?_ ?_
    · rw [show embed (K := K) ([] : List E) = [] from rfl, claimTruth_nil hα]
      exact fun h => bad h.symm
    · rw [claimTruth_final (b := b) hρlen hα]
      exact hOpen

omit [IsScalarTower F E K] in
/-- The cost: `n` draws of density at most `2 / |E|`. -/
theorem coordinateClaimGame_costLe :
    (coordinateClaimGame (E := E) b n t α μ).CostLe (n * (2 / Fintype.card E)) := by
  unfold coordinateClaimGame
  refine (costLe_bind (δ := 0)
    (subfieldSumcheck_costLe (E := E) 2 n (combRound n (claimTables α t) productComb)
      (combRound_truth n 2 (claimTables α t) productComb productComb_degree).degree n [] μ
      (by simp)) fun a => ?_).mono (by simp)
  rcases a with _ | ⟨ρ, value⟩ <;> exact le_refl (0 : ℝ)

/-- **The soundness error.** Against any prover, a false claim is accepted with probability at
most `n · 2 / |E|`: the degree times the rounds over the size of the challenge field. -/
theorem coordinateClaimGame_sound (hα : α.length = n) (false_claim : mle α t ≠ μ)
    (s : Strategy (Option (List E))) :
    prob s (coordinateClaimGame (E := E) b n t α μ) (fun res => res.isSome) ≤
      n * (2 / Fintype.card E) :=
  (prob_mono s _ fun res some => by
    intro all
    obtain ⟨ρ, rfl⟩ := Option.isSome_iff_exists.mp some
    exact false_claim (all ρ rfl)).trans
    (prob_not_le s _ _ _ (coordinateClaimGame_avoids hα) coordinateClaimGame_costLe)

/-- **Perfect completeness.** The prover of a true claim can make the verifier accept at every
challenge, at a point of `n` coordinates. -/
theorem coordinateClaimGame_complete (hα : α.length = n) (true_claim : mle α t = μ) :
    CanEnsure (coordinateClaimGame (E := E) b n t α μ) fun res =>
      ∃ ρ : List E, res = some ρ ∧ ρ.length = n := by
  have model := combRound_truth n 2 (claimTables α t) productComb productComb_degree
  have h := subfieldSumcheck_complete (E := E) model n [] (by simp)
  rw [show embed (K := K) ([] : List E) = [] from rfl, claimTruth_nil hα, true_claim] at h
  refine h.bind _ fun out ⟨ρ, hout, hρ⟩ => ?_
  subst hout
  exact ⟨ρ, ite_eq_left (claimTruth_final hρ hα), hρ⟩

/-- A true claim is accepted with probability 1. -/
theorem coordinateClaimGame_complete_prob (hα : α.length = n) (true_claim : mle α t = μ) :
    prob (ensuring fun res => ∃ ρ : List E, res = some ρ ∧ ρ.length = n)
      (coordinateClaimGame (E := E) b n t α μ)
      (fun res => ∃ ρ : List E, res = some ρ ∧ ρ.length = n) = 1 :=
  (coordinateClaimGame_complete hα true_claim).prob_one

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression.Lib ProtogaLattice.Exec

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_towerNonSquare_v1

local instance factNonSquareV1 : Fact (NonSquare Q 2) :=
  ⟨nonSquare_v1⟩

/-- **The reduction at v1.** A false evaluation claim of a table over `K = F_q[v]/(v^4 − 2)` at a
point of `K^n` is accepted with probability at most `n · 2 / q^2`, and what is left is an opening
of the four coordinate tables over `F_q` at a point of `E^n`, `E = F_q[u]/(u^2 − 2)`. -/
theorem coordinateClaimGame_v1_sound {n : ℕ}
    {t : ℕ → Fq4 Q 2} {α : List (Fq4 Q 2)} {μ : Fq4 Q 2} (hα : α.length = n)
    (false_claim : mle α t ≠ μ) (s : Strategy (Option (List (Fq2 Q 2)))) :
    prob s (coordinateClaimGame (E := Fq2 Q 2) (Fq4.basis (q := Q) (r := 2)) n t α μ)
        (fun res => res.isSome) ≤ n * (2 / (Q : ℝ) ^ 2) := by
  have h := coordinateClaimGame_sound (E := Fq2 Q 2) (b := Fq4.basis (q := Q) (r := 2)) hα
    false_claim s
  rwa [Fq2.card, Nat.cast_pow] at h

/-- At v1 the error of the reduction for a table of `2^21` cells is below `2^(−122)`. -/
theorem coordinateClaim_v1_error_lt :
    ((21 : ℕ) : ℝ) * (2 / (Q : ℝ) ^ 2) < (2 : ℝ) ^ (-122 : ℤ) := by
  have hQ : (Q : ℝ) = 2 ^ 64 - 59 := by
    norm_num [Params.v1Modulus]
  rw [hQ]
  norm_num

/-- **The four coordinate tables at v1 are one table of `F_q` cells**: the opening at a point of
`E` of coordinate table `i` of a table over `K` is the opening of the packed table at the two
bits of `i`, then the point. A table of `2^21` cells of `K` is packed as `2^23` cells. -/
theorem mle_packedCoords_v1 (t : ℕ → Fq4 Q 2) (i : Fin 4) (ρ : List (Fq2 Q 2)) :
    mle (bitPoint 2 i ++ ρ) (fun j => algebraMap (ZMod Q) (Fq2 Q 2)
        (packedCoords (Fq4.basis (q := Q) (r := 2)) 2 (by norm_num) t j)) =
      mle ρ fun x => algebraMap (ZMod Q) (Fq2 Q 2)
        (coordTable (Fq4.basis (q := Q) (r := 2)) t i x) := by
  have h := mle_packedCoords_map (algebraMap (ZMod Q) (Fq2 Q 2)) (Fq4.basis (q := Q) (r := 2)) 2
    (by norm_num) t i ρ
  exact h

end ProtogaLattice.Compression.Game
