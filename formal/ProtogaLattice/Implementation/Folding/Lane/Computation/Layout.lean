import ProtogaLattice.Implementation.CCS.Computation.Prover
import ProtogaLattice.Implementation.Folding.Stack.Computation.Twist
import ProtogaLattice.Proofs.Folding.Lane.Layout

/-!
# DR-030: the layout, its decoding and encoding, and the ring entries, executable

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, sections 1 and 2, and
`paper/decisions/DR-033-superneo-configuration.md`, item 4. The spec is
`Proofs.Folding.Lane.Layout` (`SpanLayout`, `decodeLane`, `laneEntry`, `laneRowVal`) at v1's ring
`RqC q N` through `RqC.toRq`, its twist `negaRingTwist`, and the columns `{0,1}^{ℓz}` read
through `binEquiv`.

* `LaneLayoutC` is a span layout with its owner table: `owner k t` names the column and digit
  that lane `(k, t)` holds, and every span's lane names its own (`owner_lane`).
* `weightC` is the layout's weight `G(c, k, t)` in `Fin q` (`toZ_weightC`), and `decodeLaneC` the
  decoding, `1` at the constant column and the digits' balanced-ternary value elsewhere
  (`toZ_decodeLaneC`).
* `encodeLaneC z` is the honest witness: lane `(k, t)` holds digit `i` of the centred `z_c` when it
  is digit `i` of column `c`, and `0` when no column owns it. It decodes to `z` on every column of
  positive width (`decodeLaneC_encodeLaneC`), and its coefficients are in `{−1, 0, 1}` when every
  column of positive width fits its span (`infNorm_encodeLaneC_le`).
* `entryC` is the ring entry `tw(∑_{c ≠ 0} M_l(y, c) G(c, k, ·))` (`toRq_entryC`), and `rowValC`
  is row `y`'s ring value `M_l(y, 0) u + ∑_k entry(l, y, k) w_k` (`toRq_rowValC`).
* `colValC` is column `c`'s ring value `∑_k tw(G(c, k, ·)) w_k`, and a row's ring value is its cells
  applied to these values (`rowValC_eq_mulVecRing`). `colDigC` computes it from the column's own
  digits, `∑_i 3^i tw(e_{t_i}) w_{k_i}` (`colDigC_eq`), which is how the prover and the final check
  compute the rows.
* `bitLayoutC` puts each column but the constant on its own lane; `FqCCS.padRows` pads a CCS's
  rows to the lanes.
* `Span`, `spanLayoutC`: DR-033's per-circuit layout (item 4), SuperNeo's packing. Each
  column takes its digits' lanes in column order, after the columns before it (`spanPlace`):
  columns `1` to `head − 1` take `w` lanes each, then column `head + j` takes span `j`, a `field`
  span `w` lanes and a `lane` span one. Lane `λ` is coefficient `λ mod N` of element `λ / N`, so a
  field value may straddle two elements. `spanWords` are its words in `pp`, `spanElements` the
  elements it takes, and `spanLayoutC_width_pos`: when they fit, every column before
  `head + |spans|` but the constant has a digit. A column of width `0` decodes to `0`
  (`decodeLaneC_of_width_zero`).

The span layout adapts SuperNeo's at `2e4818e`: `LowNormSlot.Kind` and its widths, one
coordinate a bit or a centred value and 41 a field value
(`formal/nightstream-fprime/NightstreamFPrime/Layout/LowNormSlot.lean`), and `SlotLayout.layout`,
which starts each column where the widths before it end and packs the coordinates 64 to a ring
element (`crates/nightstream-fprime/src/bounded_depth/layout.rs`).
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Protocols

/-- A span layout with its owner table: `owner k t = some (c, i)` when lane `(k, t)` holds digit
`i` of column `c`. -/
structure LaneLayoutC (ℓz m N : ℕ) where
  span : SpanLayout ℓz m N
  owner : Fin m → Fin N → Option ((Fin ℓz → Bool) × ℕ)
  owner_lane : ∀ x, owner (span.lane x).1 (span.lane x).2 = some (x.1, (x.2 : ℕ))

variable {q N : ℕ} [Fact q.Prime] [NeZero N] {ℓz m : ℕ}

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

namespace LaneLayoutC

variable (L : LaneLayoutC ℓz m N)

/-- The layout's weight `G(c, k, t)` at a column of the spec: `3^i` when lane `(k, t)` holds digit
`i` of column `c`. -/
def weightAt (c : Fin ℓz → Bool) (k : Fin m) (t : Fin N) : Fin q :=
  sumFin fun i : Fin (L.span.width c) =>
    if L.span.lane ⟨c, i⟩ = (k, t) then Fin.ofNat q (3 ^ (i : ℕ)) else 0

/-- The layout's weight at the column `c` of `Fin (2^ℓz)`. -/
def weightC (c : Fin (2 ^ ℓz)) (k : Fin m) (t : Fin N) : Fin q :=
  L.weightAt ((binEquiv ℓz).symm c) k t

omit [NeZero N] in
theorem toZ_weightC (c : Fin ℓz → Bool) (k : Fin m) (t : Fin N) :
    toZ (L.weightC (q := q) (binEquiv ℓz c) k t) = L.span.toLayout q c k t := by
  rw [weightC, Equiv.symm_apply_apply, weightAt, toZ_sumFin, SpanLayout.toLayout]
  refine sum_congr rfl fun i _ => ?_
  split_ifs
  · rw [toZ_ofNat]
    push_cast
    rfl
  · rw [toZ_zero]

/-- The decoding at a column of the spec: `1` at the constant column, and at column `c` its
digits' value `∑_i 3^i cf(lane ⟨c, i⟩)`. -/
def decodeAt (w : Fin m → RqC q N) (c : Fin ℓz → Bool) : Fin q :=
  if c = (fun _ => false) then 1 else
    sumFin fun i : Fin (L.span.width c) =>
      Fin.ofNat q (3 ^ (i : ℕ)) * (w (L.span.lane ⟨c, i⟩).1).coeff (L.span.lane ⟨c, i⟩).2

/-- The decoding at the column `c` of `Fin (2^ℓz)`. -/
def decodeLaneC (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)) : Fin q :=
  L.decodeAt w ((binEquiv ℓz).symm c)

theorem toZ_decodeLaneC (w : Fin m → RqC q N) (c : Fin ℓz → Bool) :
    toZ (L.decodeLaneC w (binEquiv ℓz c)) =
      decodeLane crT (L.span.toLayout q) (fun k => RqC.toRq (w k)) c := by
  rw [decodeLaneC, Equiv.symm_apply_apply, decodeAt]
  by_cases hc : c = fun _ => false
  · rw [ite_eq_left hc, toZ_one, hc, decodeLane_zero]
  · rw [ite_eq_right hc, L.span.decodeLane_span crT _ hc, toZ_sumFin]
    refine sum_congr rfl fun i _ => ?_
    rw [toZ_mul, toZ_ofNat, coeff_rep_toRq]
    push_cast
    rfl

/-- The honest witness of `z`: lane `(k, t)` holds digit `i` of the centred `z_c` when it holds
digit `i` of column `c`, and `0` when no column owns it. -/
def encodeLaneC (z : Fin (2 ^ ℓz) → Fin q) (k : Fin m) : RqC q N :=
  RqC.ofFn fun t => match L.owner k t with
    | some (c, i) => ofInt (balDigit 3 1 (L.span.width c) (centre (z (binEquiv ℓz c))) i)
    | none => 0

omit [NeZero N] in
theorem coeff_encodeLaneC_lane (z : Fin (2 ^ ℓz) → Fin q)
    (x : Σ c : Fin ℓz → Bool, Fin (L.span.width c)) :
    (L.encodeLaneC z (L.span.lane x).1).coeff (L.span.lane x).2 =
      ofInt (balDigit 3 1 (L.span.width x.1) (centre (z (binEquiv ℓz x.1))) x.2) := by
  rw [encodeLaneC, RqC.coeff_ofFn, L.owner_lane]

omit [NeZero N] in
/-- The honest witness decodes to `z` on every column of positive width. -/
theorem decodeLaneC_encodeLaneC (z : Fin (2 ^ ℓz) → Fin q) (c : Fin ℓz → Bool)
    (hc : c ≠ fun _ => false) (hw : 1 ≤ L.span.width c) :
    L.decodeLaneC (L.encodeLaneC z) (binEquiv ℓz c) = z (binEquiv ℓz c) := by
  apply toZ_injective
  rw [decodeLaneC, Equiv.symm_apply_apply, decodeAt, ite_eq_right hc, toZ_sumFin]
  simp only [toZ_mul, toZ_ofNat, L.coeff_encodeLaneC_lane z ⟨c, _⟩, toZ_ofInt]
  obtain ⟨s, hs⟩ : ∃ s, L.span.width c = s + 1 := ⟨L.span.width c - 1, by omega⟩
  have key : ∀ n (hn : n = s + 1), ∑ i : Fin n, ((3 ^ (i : ℕ) : ℕ) : ZMod q) *
      ((balDigit 3 1 n (centre (z (binEquiv ℓz c))) i : ℤ) : ZMod q) =
      ((centre (z (binEquiv ℓz c)) : ℤ) : ZMod q) := fun n hn => by
    subst hn
    conv_rhs => rw [← sum_balDigit 3 1 s (centre (z (binEquiv ℓz c)))]
    push_cast
    rfl
  rw [key _ hs, centre_eq_valMinAbs, ZMod.coe_valMinAbs]

omit [NeZero N] in
/-- A column of width `0` but the constant decodes to `0` from every witness. -/
theorem decodeLaneC_of_width_zero (w : Fin m → RqC q N) (c : Fin ℓz → Bool)
    (hc : c ≠ fun _ => false) (h0 : L.span.width c = 0) :
    L.decodeLaneC w (binEquiv ℓz c) = 0 := by
  rw [decodeLaneC, Equiv.symm_apply_apply, decodeAt, ite_eq_right hc]
  have key : ∀ {n : ℕ} (f : Fin n → Fin q), n = 0 → sumFin f = 0 := by
    rintro n f rfl
    rfl
  exact key _ h0

omit [NeZero N] in
/-- Every coefficient of the honest witness is in `{−1, 0, 1}` when every column of positive
width fits its span, `|z_c| ≤ ∑_{i < width c} 3^i`. A column of width `0` has no digit. -/
theorem infNorm_encodeLaneC_le (z : Fin (2 ^ ℓz) → Fin q)
    (hfit : ∀ c, 1 ≤ L.span.width c →
      |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (L.span.width c)) (k : Fin m) :
    RqC.infNorm (L.encodeLaneC z k) ≤ 1 := by
  rw [RqC.infNorm_eq]
  refine Finset.sup_le fun t _ => ?_
  rw [encodeLaneC, RqC.zcoeff_ofFn]
  beta_reduce
  split
  · rename_i c i _
    rw [toZ_ofInt]
    refine (cabs_intCast_le _).trans ?_
    have h : |balDigit 3 1 (L.span.width c) (centre (z (binEquiv ℓz c))) i| ≤ 1 := by
      rcases Nat.eq_zero_or_pos (L.span.width c) with h0 | hpos
      · rw [h0]
        simp [balDigit, balDigits]
      · exact_mod_cast abs_balDigit_le (by norm_num) (by norm_num) (hfit c hpos) i
    rw [← Int.natCast_natAbs] at h
    exact_mod_cast h
  · rw [toZ_zero, cabs_zero]
    exact Nat.zero_le _

/-! ## The ring entries -/

variable {ℓn s : ℕ}

/-- The ring entry of matrix `l` at row `y` on element `k`: `tw(∑_{c ≠ 0} M_l(y, c) G(c, k, ·))`. -/
def entryC (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (y : Fin (2 ^ ℓn)) (k : Fin m) :
    RqC q N :=
  negaTwRC fun t => cs.mulVecC l (fun c => if c.val = 0 then 0 else L.weightC c k t) y

theorem toRq_entryC (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (y : Fin ℓn → Bool)
    (k : Fin m) :
    RqC.toRq (L.entryC cs l (binEquiv ℓn y) k) =
      laneEntry rtT (L.span.toLayout q) cs.toSpec l y k := by
  rw [entryC, negaTwRC_eq, laneEntry, show (negaRingTwist q N).tw = negaTwR from rfl]
  congr 1
  funext t
  rw [FqCCS.toZ_mulVecC, FieldCCS.mulVec]
  refine sum_congr rfl fun c _ => ?_
  by_cases hc : c = fun _ => false
  · rw [ite_eq_left ((binEquiv_eq_zero_iff ℓz c).mpr hc), ite_eq_left hc, toZ_zero, mul_zero,
      zero_mul]
  · rw [ite_eq_right (fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)), ite_eq_right hc,
      L.toZ_weightC]

/-- Row `y`'s ring value for matrix `l` with the slack `u`: `M_l(y, 0) u + ∑_k entry(l, y, k) w_k`. -/
def rowValC (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N) (w : Fin m → RqC q N)
    (y : Fin (2 ^ ℓn)) : RqC q N :=
  RqC.scale (cs.mulVecC l (fun c => if c.val = 0 then 1 else 0) y) u +
    ∑ k, L.entryC cs l y k * w k

theorem toRq_rowValC (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N)
    (w : Fin m → RqC q N) (y : Fin ℓn → Bool) :
    RqC.toRq (L.rowValC cs l u w (binEquiv ℓn y)) =
      laneRowVal rtT (L.span.toLayout q) cs.toSpec l (RqC.toRq u) (fun k => RqC.toRq (w k)) y := by
  have h0 : toZ (cs.mulVecC l (fun c => if c.val = 0 then 1 else 0) (binEquiv ℓn y)) =
      cs.toSpec.M l y fun _ => false := by
    rw [FqCCS.toZ_mulVecC, FieldCCS.mulVec, sum_eq_single (fun _ => false)
      (fun c _ hc => by rw [ite_eq_right (fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)),
        toZ_zero, mul_zero]) (fun h => absurd (mem_univ _) h),
      ite_eq_left ((binEquiv_eq_zero_iff ℓz _).mpr rfl), toZ_one, mul_one]
  rw [rowValC, RqC.toRq_add, RqC.toRq_scale, h0, laneRowVal]
  congr 1
  rw [← RqC.equivRq_apply, map_sum]
  refine sum_congr rfl fun k _ => ?_
  rw [map_mul, RqC.equivRq_apply, RqC.equivRq_apply, toRq_entryC]

end LaneLayoutC

/-! ## A row from its cells -/

omit [NeZero N] in
theorem zcoeff_negaTwRC (c : Fin N → Fin q) (i : Fin N) :
    RqC.zcoeff (negaTwRC c) i =
      if h : i.val = 0 then toZ (c i) else -toZ (c ⟨N - i.val, by have := i.isLt; omega⟩) := by
  rw [negaTwRC, RqC.zcoeff_ofFn]
  beta_reduce
  by_cases h : i.val = 0
  · rw [dite_eq_left h, dite_eq_left h]
  · rw [dite_eq_right h, dite_eq_right h, toZ_neg]

omit [NeZero N] in
theorem negaTwRC_add (c d : Fin N → Fin q) :
    negaTwRC (fun t => c t + d t) = negaTwRC c + negaTwRC d := by
  refine RqC.zcoeff_injective (funext fun i => ?_)
  rw [RqC.zcoeff_add, Pi.add_apply, zcoeff_negaTwRC, zcoeff_negaTwRC, zcoeff_negaTwRC]
  by_cases h : i.val = 0
  · simp only [dite_eq_left h, toZ_add]
  · simp only [dite_eq_right h, toZ_add, neg_add]

omit [NeZero N] in
theorem negaTwRC_mul (v : Fin q) (c : Fin N → Fin q) :
    negaTwRC (fun t => v * c t) = RqC.scale v (negaTwRC c) := by
  refine RqC.zcoeff_injective (funext fun i => ?_)
  have hs : RqC.zcoeff (RqC.scale v (negaTwRC c)) i = toZ v * RqC.zcoeff (negaTwRC c) i := by
    rw [RqC.scale, RqC.zcoeff_ofFn]
    exact toZ_mul _ _
  rw [hs, zcoeff_negaTwRC, zcoeff_negaTwRC]
  by_cases h : i.val = 0
  · simp only [dite_eq_left h, toZ_mul]
  · simp only [dite_eq_right h, toZ_mul, mul_neg]

omit [NeZero N] in
theorem negaTwRC_zero : negaTwRC (fun _ : Fin N => (0 : Fin q)) = 0 := by
  refine RqC.zcoeff_injective (funext fun i => ?_)
  rw [zcoeff_negaTwRC, RqC.zcoeff_zero, Pi.zero_apply]
  split_ifs <;> simp only [toZ_zero, neg_zero]

theorem RqC.scale_zero_left (x : RqC q N) : RqC.scale 0 x = 0 :=
  RqC.toRq_injective (by rw [RqC.toRq_scale, toZ_zero, map_zero, zero_mul, RqC.toRq_zero])

theorem RqC.scale_add_left (a b : Fin q) (x : RqC q N) :
    RqC.scale (a + b) x = RqC.scale a x + RqC.scale b x :=
  RqC.toRq_injective (by
    rw [RqC.toRq_add, RqC.toRq_scale, RqC.toRq_scale, RqC.toRq_scale, toZ_add, map_add, add_mul])

theorem RqC.scale_mul_left (a : Fin q) (x y : RqC q N) :
    RqC.scale a x * y = RqC.scale a (x * y) :=
  RqC.toRq_injective (by
    rw [RqC.toRq_mul, RqC.toRq_scale, RqC.toRq_scale, RqC.toRq_mul, mul_assoc])

theorem RqC.scale_sum {ι : Type*} (s : Finset ι) (a : Fin q) (f : ι → RqC q N) :
    RqC.scale a (∑ k ∈ s, f k) = ∑ k ∈ s, RqC.scale a (f k) :=
  RqC.toRq_injective (by
    rw [RqC.toRq_scale, ← RqC.equivRq_apply, map_sum, ← RqC.equivRq_apply, map_sum,
      Finset.mul_sum]
    simp only [RqC.equivRq_apply, RqC.toRq_scale])

theorem RqC.zcoeff_sum {ι : Type*} (s : Finset ι) (f : ι → RqC q N) :
    RqC.zcoeff (∑ k ∈ s, f k) = ∑ k ∈ s, RqC.zcoeff (f k) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp only [Finset.sum_empty, RqC.zcoeff_zero]
  | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, RqC.zcoeff_add, ih]

theorem negaTwRC_sumFin {n : ℕ} (f : Fin n → Fin N → Fin q) :
    negaTwRC (fun t => sumFin fun i => f i t) = ∑ i, negaTwRC (f i) := by
  refine RqC.zcoeff_injective (funext fun j => ?_)
  rw [RqC.zcoeff_sum, Finset.sum_apply, zcoeff_negaTwRC]
  simp only [zcoeff_negaTwRC]
  by_cases h : j.val = 0
  · simp only [dite_eq_left h, toZ_sumFin]
  · simp only [dite_eq_right h, toZ_sumFin, Finset.sum_neg_distrib]

namespace LaneLayoutC

variable (L : LaneLayoutC ℓz m N)

/-- Column `c`'s ring value: `u` at the constant column, and `∑_k tw(G(c, k, ·)) w_k` elsewhere.
A row's ring value is its cells applied to these values (`rowValC_eq_mulVecRing`), so the rows
are computed from the cells and one value a column. -/
def colValC (u : RqC q N) (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)) : RqC q N :=
  if c.val = 0 then u else ∑ k, negaTwRC (fun t => L.weightC c k t) * w k

/-- Column `c`'s ring value from its own digits: `∑_i 3^i tw(e_{t_i}) w_{k_i}` over the lanes
`(k_i, t_i)` of its digits, and `u` at the constant column. It is `colValC` (`colDigC_eq`) and
reads one witness element a digit. -/
def colDigC (u : RqC q N) (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)) : RqC q N :=
  if c.val = 0 then u else
    ∑ i : Fin (L.span.width ((binEquiv ℓz).symm c)),
      RqC.scale (Fin.ofNat q (3 ^ (i : ℕ)))
        (negaTwRC (fun t => if t = (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2 then 1 else 0) *
          w (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1)

theorem colDigC_eq (u : RqC q N) (w : Fin m → RqC q N) : L.colDigC u w = L.colValC u w := by
  funext c
  by_cases hc : c.val = 0
  · rw [colDigC, colValC, ite_eq_left hc, ite_eq_left hc]
  rw [colDigC, colValC, ite_eq_right hc, ite_eq_right hc]
  simp only [weightC, weightAt]
  have h1 : ∀ k, negaTwRC (fun t => sumFin fun i : Fin (L.span.width ((binEquiv ℓz).symm c)) =>
      if L.span.lane ⟨(binEquiv ℓz).symm c, i⟩ = (k, t) then Fin.ofNat q (3 ^ (i : ℕ)) else 0) =
      ∑ i : Fin (L.span.width ((binEquiv ℓz).symm c)),
        if (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1 = k then
          RqC.scale (Fin.ofNat q (3 ^ (i : ℕ))) (negaTwRC fun t =>
            if t = (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2 then 1 else 0)
        else 0 := by
    intro k
    rw [negaTwRC_sumFin]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hk : (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1 = k
    · rw [ite_eq_left hk, ← negaTwRC_mul]
      congr 1
      funext t
      by_cases ht : t = (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2
      · rw [ite_eq_left (Prod.ext hk ht.symm), ite_eq_left ht, mul_one]
      · rw [ite_eq_right (fun h => ht (congrArg Prod.snd h).symm), ite_eq_right ht, mul_zero]
    · rw [ite_eq_right hk, show (fun t => if L.span.lane ⟨(binEquiv ℓz).symm c, i⟩ = (k, t) then
          Fin.ofNat q (3 ^ (i : ℕ)) else 0) = fun _ => 0 from
          funext fun t => ite_eq_right fun h => hk (congrArg Prod.fst h)]
      exact negaTwRC_zero
  simp only [h1, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, RqC.scale_mul_left]

/-- Over a list of cells, the slack's part and the ring entries' part of a row are the cells
applied to the columns' values. -/
theorem rowVal_foldr {n : ℕ} (S : List (FqCell q n (2 ^ ℓz))) (u : RqC q N)
    (w : Fin m → RqC q N) :
    RqC.scale (S.foldr (fun c acc =>
        c.val * (fun c : Fin (2 ^ ℓz) => if c.val = 0 then (1 : Fin q) else 0) c.col + acc) 0) u +
      ∑ k, negaTwRC (fun t => S.foldr (fun c acc =>
        c.val * (fun c : Fin (2 ^ ℓz) => if c.val = 0 then (0 : Fin q) else L.weightC c k t) c.col
          + acc) 0) * w k =
      S.foldr (fun c acc => RqC.scale c.val (L.colValC u w c.col) + acc) 0 := by
  induction S with
  | nil =>
    simp only [List.foldr_nil, RqC.scale_zero_left, negaTwRC_zero, zero_mul, Finset.sum_const_zero,
      add_zero]
  | cons c S ih =>
    simp only [List.foldr_cons]
    rw [← ih]
    simp only [negaTwRC_add, negaTwRC_mul, add_mul, Finset.sum_add_distrib, RqC.scale_add_left]
    have hhead : RqC.scale (c.val * if c.col.val = 0 then (1 : Fin q) else 0) u +
        ∑ k, RqC.scale c.val (negaTwRC fun t =>
          if c.col.val = 0 then (0 : Fin q) else L.weightC c.col k t) * w k =
        RqC.scale c.val (L.colValC u w c.col) := by
      by_cases h : c.col.val = 0
      · have h0 : RqC.scale c.val (0 : RqC q N) = 0 :=
          RqC.toRq_injective (by rw [RqC.toRq_scale, RqC.toRq_zero, mul_zero])
        simp only [ite_eq_left h, mul_one, negaTwRC_zero, zero_mul, h0,
          Finset.sum_const_zero, add_zero, colValC]
      · simp only [ite_eq_right h, mul_zero, RqC.scale_zero_left, zero_add, colValC,
          RqC.scale_mul_left, RqC.scale_sum]
    rw [← hhead]
    abel

/-- A row's ring value is its cells applied to the columns' values `colValC`. -/
theorem rowValC_eq_mulVecRing {ℓn s : ℕ} (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s)
    (u : RqC q N) (w : Fin m → RqC q N) (y : Fin (2 ^ ℓn)) :
    L.rowValC cs l u w y = mulVecRing cs l (L.colValC u w) y := by
  rw [rowValC, mulVecRing, FqCCS.mulVecC]
  simp only [entryC, FqCCS.mulVecC]
  exact L.rowVal_foldr _ u w

end LaneLayoutC

/-! ## Two layouts -/

/-- Every column but the constant one is one bit on its own lane: column `c` of `{0,1}^{ℓ₀+ℓ₁}` on
coefficient `c_lo` of element `c_hi`, so the `2^{ℓ₀+ℓ₁} − 1` bits fill the lanes. -/
def bitLayoutC (ℓ₀ ℓ₁ : ℕ) : LaneLayoutC (ℓ₀ + ℓ₁) (2 ^ ℓ₁) (2 ^ ℓ₀) where
  span :=
    { width := fun c => if c = (fun _ => false) then 0 else 1
      lane := fun x => (binEquiv ℓ₁ fun j => x.1 (Fin.natAdd ℓ₀ j),
        binEquiv ℓ₀ fun j => x.1 (Fin.castAdd ℓ₁ j))
      lane_injective := by
        rintro ⟨c, i⟩ ⟨c', i'⟩ h
        simp only [Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
        have hc : c = c' := by
          funext k
          refine Fin.addCases (fun j => ?_) (fun j => ?_) k
          · exact congrFun h.2 j
          · exact congrFun h.1 j
        subst hc
        have : Subsingleton (Fin (if c = (fun _ => false) then 0 else 1)) := by
          split_ifs <;> infer_instance
        rw [Subsingleton.elim i i'] }
  owner k t :=
    let c : Fin (ℓ₀ + ℓ₁) → Bool := Fin.append ((binEquiv ℓ₀).symm t) ((binEquiv ℓ₁).symm k)
    if c = (fun _ => false) then none else some (c, 0)
  owner_lane := by
    rintro ⟨c, i⟩
    have hw : (i : ℕ) < if c = (fun _ => false) then 0 else 1 := i.isLt
    have hc : c ≠ fun _ => false := fun hc => by
      rw [ite_eq_left hc] at hw
      exact absurd hw (Nat.not_lt_zero _)
    have hi : (i : ℕ) = 0 := by
      rw [ite_eq_right hc] at hw
      omega
    simp only [Equiv.symm_apply_apply, Fin.append_castAdd_natAdd, ite_eq_right hc, hi]

/-! ## The span layout -/

/-- A column's span on a per-circuit layout (DR-033, item 4; SuperNeo's `LowNormSlot.Kind`): a
`lane`, one coefficient, for a column whose honest values are `−1`, `0` or `1`, or a `field` value
on `w` lanes, its balanced ternary digits. -/
inductive Span
  | lane
  | field
  deriving DecidableEq, Repr

/-- A span's word in `pp`: `0` for a lane, `1` for a field value. -/
def Span.word : Span → ℕ
  | .lane => 0
  | .field => 1

/-- A span's lanes: one for a lane, `w` for a field value (SuperNeo's `Kind.width`). -/
def Span.width (w : ℕ) : Span → ℕ
  | .lane => 1
  | .field => w

/-- A span layout's words in `pp` (`pp/layout`): `head`, then each span's word. -/
def spanWords (head : ℕ) (spans : List Span) : List ℕ :=
  head :: spans.map Span.word

theorem spanWords_injective {head head' : ℕ} {spans spans' : List Span}
    (h : spanWords head spans = spanWords head' spans') : head = head' ∧ spans = spans' := by
  simp only [spanWords, List.cons.injEq] at h
  refine ⟨h.1, List.map_injective_iff.mpr (fun a b hab => ?_) h.2⟩
  cases a <;> cases b <;> first | rfl | exact absurd hab (by decide)

/-- The lanes that spans take: one a `lane` and `w` a `field`. -/
def spanLanes (w : ℕ) (spans : List Span) : ℕ :=
  spans.count .lane + w * spans.count .field

theorem spanLanes_cons (w : ℕ) (s : Span) (spans : List Span) :
    spanLanes w (s :: spans) = s.width w + spanLanes w spans := by
  cases s <;> simp only [spanLanes, Span.width, List.count_cons, beq_self_eq_true, ite_true] <;>
    simp only [show (Span.lane == Span.field) = false from rfl,
      show (Span.field == Span.lane) = false from rfl, Bool.false_eq_true, ite_false] <;> ring

theorem spanLanes_append (w : ℕ) (a b : List Span) :
    spanLanes w (a ++ b) = spanLanes w a + spanLanes w b := by
  simp only [spanLanes, List.count_append]
  ring

/-- The spans up to span `j` take span `j`'s lanes more than the spans before it. -/
theorem spanLanes_take_succ {w : ℕ} {spans : List Span} {j : ℕ} {s : Span}
    (hs : spans[j]? = some s) :
    spanLanes w (spans.take (j + 1)) = spanLanes w (spans.take j) + s.width w := by
  rw [List.take_add_one, hs, Option.toList_some, spanLanes_append, spanLanes_cons]
  simp [spanLanes]

theorem spanLanes_take_le {w : ℕ} {spans : List Span} {j j' : ℕ} (h : j ≤ j') :
    spanLanes w (spans.take j) ≤ spanLanes w (spans.take j') := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [List.take_add, spanLanes_append]
  omega

theorem spanLanes_take_le_self {w : ℕ} {spans : List Span} (j : ℕ) :
    spanLanes w (spans.take j) ≤ spanLanes w spans := by
  conv_rhs => rw [← List.take_append_drop j spans]
  rw [spanLanes_append]
  omega

/-- The ring elements a span layout takes: its lanes, `w` for each column `1` to `head − 1` and
then its spans', `N` to an element. -/
def spanElements (N w head : ℕ) (spans : List Span) : ℕ :=
  (w * (head - 1) + spanLanes w spans + N - 1) / N

/-- Where column `n` of a span layout goes, before the lanes are cut at `m` elements: its first
lane and its width, the lanes in column order as SuperNeo's `SlotLayout.layout` packs them.
Columns `1` to `head − 1` take `w` lanes each, column `n` from lane `w (n − 1)`; then column
`head + j` takes span `j`'s lanes after them and the spans before it. Column `0` and the columns
past the spans have width `0`. -/
def spanPlace (w head : ℕ) (spans : List Span) (n : ℕ) : ℕ × ℕ :=
  if n = 0 then (0, 0) else
  if n < head then (w * (n - 1), w) else
  match spans[n - head]? with
  | some s => (w * (head - 1) + spanLanes w (spans.take (n - head)), s.width w)
  | none => (0, 0)

section SpanPlace

variable {w head : ℕ} {spans : List Span} {n : ℕ}

/-- A column of positive width is a head column or a span's. -/
theorem spanPlace_cases (h : 0 < (spanPlace w head spans n).2) :
    (n ≠ 0 ∧ n < head ∧ spanPlace w head spans n = (w * (n - 1), w)) ∨
    (head ≤ n ∧ ∃ s, spans[n - head]? = some s ∧
      spanPlace w head spans n = (w * (head - 1) + spanLanes w (spans.take (n - head)), s.width w)) := by
  unfold spanPlace at h ⊢
  by_cases h0 : n = 0
  · simp [h0] at h
  by_cases hh : n < head
  · exact Or.inl ⟨h0, hh, by simp [h0, hh]⟩
  rw [ite_eq_right h0, ite_eq_right hh] at h ⊢
  revert h
  rcases hs : spans[n - head]? with _ | s <;> intro h
  · simp at h
  · exact Or.inr ⟨by omega, s, rfl, rfl⟩

/-- `w` lanes from lane `w (n − 1)` end within the head's `w (head − 1)` for `n < head`. -/
theorem head_end_le {n' : ℕ} (h0 : n ≠ 0) (hn : n < n') : w * (n - 1) + w ≤ w * (n' - 1) := by
  have := Nat.mul_le_mul_left w (show n - 1 + 1 ≤ n' - 1 by omega)
  rw [Nat.mul_add, Nat.mul_one] at this
  exact this

/-- A column of positive width ends within the layout's lanes. -/
theorem spanPlace_end_le (h : 0 < (spanPlace w head spans n).2) :
    (spanPlace w head spans n).1 + (spanPlace w head spans n).2 ≤
      w * (head - 1) + spanLanes w spans := by
  rcases spanPlace_cases h with ⟨h0, hh, hp⟩ | ⟨hh, s, hs, hp⟩ <;> rw [hp]
  · have := head_end_le (w := w) h0 hh
    simp only
    omega
  · have e := spanLanes_take_succ (w := w) hs
    have := spanLanes_take_le_self (w := w) (spans := spans) (n - head + 1)
    simp only
    omega

/-- Columns of positive width come in order: each ends where a later one may start. -/
theorem spanPlace_lt {n' : ℕ} (hn : n < n') (h : 0 < (spanPlace w head spans n).2)
    (h' : 0 < (spanPlace w head spans n').2) :
    (spanPlace w head spans n).1 + (spanPlace w head spans n).2 ≤ (spanPlace w head spans n').1 := by
  rcases spanPlace_cases h with ⟨h0, hh, hp⟩ | ⟨hh, s, hs, hp⟩ <;>
  rcases spanPlace_cases h' with ⟨h0', hh', hp'⟩ | ⟨hh', s', hs', hp'⟩ <;>
  rw [hp, hp'] <;> simp only
  · exact head_end_le h0 hn
  · have := head_end_le (w := w) h0 (show n < head by omega)
    omega
  · omega
  · have e := spanLanes_take_succ (w := w) hs
    have := spanLanes_take_le (w := w) (spans := spans) (show n - head + 1 ≤ n' - head by omega)
    omega

end SpanPlace

/-- Column `c`'s width on the span layout: its place's, or `0` when its lanes end past the `m`
elements' `m N`. -/
def spanWidth (ℓz m N w head : ℕ) (spans : List Span) (c : Fin ℓz → Bool) : ℕ :=
  if (spanPlace w head spans (binEquiv ℓz c)).1 + (spanPlace w head spans (binEquiv ℓz c)).2 ≤
      m * N then (spanPlace w head spans (binEquiv ℓz c)).2 else 0

section SpanWidth

variable {ℓz m N w head : ℕ} {spans : List Span} {c : Fin ℓz → Bool}

theorem spanWidth_le :
    spanWidth ℓz m N w head spans c ≤ (spanPlace w head spans (binEquiv ℓz c)).2 := by
  unfold spanWidth
  split_ifs <;> omega

/-- A column of positive width ends within the `m` elements. -/
theorem spanWidth_cut {i : ℕ} (h : i < spanWidth ℓz m N w head spans c) :
    (spanPlace w head spans (binEquiv ℓz c)).1 + (spanPlace w head spans (binEquiv ℓz c)).2 ≤
      m * N := by
  unfold spanWidth at h
  split_ifs at h with hm
  · exact hm
  · omega

theorem spanWidth_eq {i : ℕ} (h : i < spanWidth ℓz m N w head spans c) :
    spanWidth ℓz m N w head spans c = (spanPlace w head spans (binEquiv ℓz c)).2 := by
  unfold spanWidth at h ⊢
  split_ifs at h ⊢ <;> omega

end SpanWidth

/-- The lane of digit `i` of column `c` on the span layout: lane `λ₀ + i` for its place's first
lane `λ₀`, coefficient `(λ₀ + i) mod N` of element `(λ₀ + i) / N`. -/
def spanLane (ℓz m N w head : ℕ) [NeZero N] (spans : List Span)
    (x : Σ c : Fin ℓz → Bool, Fin (spanWidth ℓz m N w head spans c)) : Fin m × Fin N :=
  (⟨((spanPlace w head spans (binEquiv ℓz x.1)).1 + x.2) / N, Nat.div_lt_of_lt_mul (by
      have h1 := spanWidth_cut x.2.isLt
      have h2 := lt_of_lt_of_le x.2.isLt spanWidth_le
      rw [Nat.mul_comm] at h1
      omega)⟩,
    ⟨((spanPlace w head spans (binEquiv ℓz x.1)).1 + x.2) % N, Nat.mod_lt _ (Nat.pos_of_neZero N)⟩)

theorem spanLane_injective (ℓz m N w head : ℕ) [NeZero N] (spans : List Span) :
    Function.Injective (spanLane ℓz m N w head spans) := by
  rintro ⟨c, i⟩ ⟨c', i'⟩ h
  simp only [spanLane, Prod.mk.injEq, Fin.mk.injEq] at h
  have hl : (spanPlace w head spans (binEquiv ℓz c)).1 + i =
      (spanPlace w head spans (binEquiv ℓz c')).1 + i' :=
    calc (spanPlace w head spans (binEquiv ℓz c)).1 + i
        = N * (((spanPlace w head spans (binEquiv ℓz c)).1 + i) / N) +
            ((spanPlace w head spans (binEquiv ℓz c)).1 + i) % N := (Nat.div_add_mod _ _).symm
      _ = N * (((spanPlace w head spans (binEquiv ℓz c')).1 + i') / N) +
            ((spanPlace w head spans (binEquiv ℓz c')).1 + i') % N := by rw [h.1, h.2]
      _ = (spanPlace w head spans (binEquiv ℓz c')).1 + i' := Nat.div_add_mod _ _
  have hi : (i : ℕ) < (spanPlace w head spans (binEquiv ℓz c)).2 :=
    lt_of_lt_of_le i.isLt spanWidth_le
  have hi' : (i' : ℕ) < (spanPlace w head spans (binEquiv ℓz c')).2 :=
    lt_of_lt_of_le i'.isLt spanWidth_le
  have hn : (binEquiv ℓz c : ℕ) = binEquiv ℓz c' := by
    rcases Nat.lt_trichotomy (binEquiv ℓz c : ℕ) (binEquiv ℓz c') with hlt | heq | hgt
    · have := spanPlace_lt hlt (Nat.zero_lt_of_lt hi) (Nat.zero_lt_of_lt hi')
      omega
    · exact heq
    · have := spanPlace_lt hgt (Nat.zero_lt_of_lt hi') (Nat.zero_lt_of_lt hi)
      omega
  have hc : c = c' := (binEquiv ℓz).injective (Fin.ext hn)
  subst hc
  have hii : i = i' := Fin.ext (by omega)
  subst hii
  rfl

/-- The span of `spans` that covers lane `l` of their lanes, and its digit there: `(j, l − λ_j)`
for span `j` from lane `λ_j`. -/
def spanAt (w : ℕ) : List Span → ℕ → Option (ℕ × ℕ)
  | [], _ => none
  | s :: ss, l =>
    if l < s.width w then some (0, l) else (spanAt w ss (l - s.width w)).map fun p => (p.1 + 1, p.2)

theorem spanAt_lanes {w : ℕ} : ∀ {spans : List Span} {j : ℕ} {s : Span} {i : ℕ},
    spans[j]? = some s → i < s.width w →
      spanAt w spans (spanLanes w (spans.take j) + i) = some (j, i)
  | [], _, _, _, h, _ => by simp at h
  | x :: xs, 0, s, i, h, hi => by
    have hx : x = s := by simpa using h
    subst hx
    simp [spanAt, spanLanes, hi]
  | x :: xs, j + 1, s, i, h, hi => by
    have h' : xs[j]? = some s := by simpa using h
    rw [List.take_succ_cons, spanLanes_cons]
    simp only [spanAt]
    rw [ite_eq_right (by omega), Nat.add_assoc, Nat.add_sub_cancel_left, spanAt_lanes h' hi]
    rfl

/-- The column and digit that lane `l` would hold on the span layout, `(n, i)`: digit `l mod w`
of column `1 + l / w` before the head's `w (head − 1)` lanes, and after them the span that covers
it (`spanAt`). -/
def spanFind (w head : ℕ) (spans : List Span) (l : ℕ) : Option (ℕ × ℕ) :=
  if l < w * (head - 1) then some (1 + l / w, l % w)
  else (spanAt w spans (l - w * (head - 1))).map fun p => (head + p.1, p.2)

theorem spanFind_place {w head : ℕ} {spans : List Span} {n i : ℕ}
    (hi : i < (spanPlace w head spans n).2) :
    spanFind w head spans ((spanPlace w head spans n).1 + i) = some (n, i) := by
  rcases spanPlace_cases (by omega : 0 < (spanPlace w head spans n).2) with
    ⟨h0, hh, hp⟩ | ⟨hh, s, hs, hp⟩ <;> rw [hp] at hi ⊢ <;> simp only at hi ⊢
  · have hlt : w * (n - 1) + i < w * (head - 1) := by
      have := head_end_le (w := w) h0 hh
      omega
    have hw : 0 < w := by omega
    have hd : (w * (n - 1) + i) / w = n - 1 := by
      rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_right _ _ hw, Nat.div_eq_of_lt hi, Nat.zero_add]
    have hm : (w * (n - 1) + i) % w = i := by
      rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
    rw [spanFind, ite_eq_left hlt, hd, hm, show 1 + (n - 1) = n by omega]
  · rw [spanFind, ite_eq_right (by omega), Nat.add_assoc, Nat.add_sub_cancel_left, spanAt_lanes hs hi]
    show some (head + (n - head), i) = some (n, i)
    rw [Nat.add_sub_cancel' hh]

/-- The span layout's owner table: lane `(k, t)` holds digit `i` of column `n` when `spanFind`
finds `(n, i)` there and column `n`'s place covers it within the `m` elements. -/
def spanOwner (ℓz N w head : ℕ) (spans : List Span) {m : ℕ} (k : Fin m) (t : Fin N) :
    Option ((Fin ℓz → Bool) × ℕ) :=
  match spanFind w head spans (k * N + t) with
  | none => none
  | some (n, i) =>
    if h : n < 2 ^ ℓz then
      if (spanPlace w head spans n).1 + i = k * N + t ∧ i < (spanPlace w head spans n).2 ∧
          (spanPlace w head spans n).1 + (spanPlace w head spans n).2 ≤ m * N then
        some ((binEquiv ℓz).symm ⟨n, h⟩, i)
      else none
    else none

theorem spanOwner_lane (ℓz m N w head : ℕ) [NeZero N] (spans : List Span)
    (x : Σ c : Fin ℓz → Bool, Fin (spanWidth ℓz m N w head spans c)) :
    spanOwner ℓz N w head spans (spanLane ℓz m N w head spans x).1
      (spanLane ℓz m N w head spans x).2 = some (x.1, (x.2 : ℕ)) := by
  obtain ⟨c, i⟩ := x
  have hi : (i : ℕ) < (spanPlace w head spans (binEquiv ℓz c)).2 :=
    lt_of_lt_of_le i.isLt spanWidth_le
  have hcut := spanWidth_cut i.isLt
  unfold spanOwner spanLane
  simp only
  rw [Nat.div_add_mod', spanFind_place hi]
  simp only
  rw [dite_eq_left (binEquiv ℓz c).isLt, ite_eq_left (by exact ⟨by trivial, hi, hcut⟩), Fin.eta, Equiv.symm_apply_apply]

/-- DR-033's span layout of `2^{ℓz}` columns on `m` elements of `N` coefficients (item 4), the
lanes packed in column order: columns `1` to `head − 1` on `w` balanced ternary digits each, then
column `head + j` by span `j`, a `field` span on `w` digits and a `lane` span on one coefficient
(`spanPlace`). Lane `λ` is coefficient `λ mod N` of element `λ / N`, so a field value may straddle
two elements. Every other column, and a column whose lanes end past the `m` elements, has no lane.
A field value of v1 fits `w = 41` digits. -/
def spanLayoutC (ℓz m N w head : ℕ) [NeZero N] (spans : List Span) : LaneLayoutC ℓz m N where
  span := ⟨spanWidth ℓz m N w head spans, spanLane ℓz m N w head spans,
    spanLane_injective ℓz m N w head spans⟩
  owner := spanOwner ℓz N w head spans
  owner_lane := spanOwner_lane ℓz m N w head spans

section SpanLayoutC

variable {ℓz m N w head : ℕ} [NeZero N] {spans : List Span} {c : Fin ℓz → Bool}

theorem spanLayoutC_width_apply (c : Fin ℓz → Bool) :
    (spanLayoutC ℓz m N w head spans).span.width c = spanWidth ℓz m N w head spans c :=
  rfl

/-- Digit `i` of column `c` lies on lane `λ₀ + i` for its place's first lane `λ₀`: coefficient
`(λ₀ + i) mod N` of element `(λ₀ + i) / N`. -/
theorem spanLayoutC_lane
    (x : Σ c : Fin ℓz → Bool, Fin ((spanLayoutC ℓz m N w head spans).span.width c)) :
    (((spanLayoutC ℓz m N w head spans).span.lane x).1 : ℕ) =
        ((spanPlace w head spans (binEquiv ℓz x.1)).1 + x.2) / N ∧
      (((spanLayoutC ℓz m N w head spans).span.lane x).2 : ℕ) =
        ((spanPlace w head spans (binEquiv ℓz x.1)).1 + x.2) % N :=
  ⟨rfl, rfl⟩

/-- A span layout's column of positive width has `w` digits, or is a `lane` span's with one. -/
theorem spanLayoutC_width (h : 1 ≤ (spanLayoutC ℓz m N w head spans).span.width c) :
    (spanLayoutC ℓz m N w head spans).span.width c = w ∨
      (head ≤ binEquiv ℓz c ∧ spans[(binEquiv ℓz c : ℕ) - head]? = some .lane ∧
        (spanLayoutC ℓz m N w head spans).span.width c = 1) := by
  change 1 ≤ spanWidth ℓz m N w head spans c at h
  show spanWidth ℓz m N w head spans c = w ∨ (_ ∧ _ ∧ spanWidth ℓz m N w head spans c = 1)
  rw [spanWidth_eq (i := 0) (by omega)]
  have h' := lt_of_lt_of_le h spanWidth_le
  rcases spanPlace_cases (by omega : 0 < (spanPlace w head spans (binEquiv ℓz c)).2) with
    ⟨_, _, hp⟩ | ⟨hh, s, hs, hp⟩ <;> rw [hp]
  · exact Or.inl rfl
  · cases s
    · exact Or.inr ⟨hh, hs, rfl⟩
    · exact Or.inl rfl

/-- On a span layout whose elements fit in `m`, every column but the constant one before
`head + |spans|` has a digit. -/
theorem spanLayoutC_width_pos (hc : c ≠ fun _ => false) (h1 : 1 ≤ w)
    (hcol : (binEquiv ℓz c : ℕ) < head + spans.length) (hm : spanElements N w head spans ≤ m) :
    1 ≤ (spanLayoutC ℓz m N w head spans).span.width c := by
  have h0 : (binEquiv ℓz c : ℕ) ≠ 0 := fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)
  change 1 ≤ spanWidth ℓz m N w head spans c
  have hpos : 1 ≤ (spanPlace w head spans (binEquiv ℓz c)).2 := by
    unfold spanPlace
    rw [ite_eq_right h0]
    by_cases hh : (binEquiv ℓz c : ℕ) < head
    · rw [ite_eq_left hh]
      exact h1
    rw [ite_eq_right hh]
    rcases hs : spans[(binEquiv ℓz c : ℕ) - head]? with _ | s
    · rw [List.getElem?_eq_none_iff] at hs
      omega
    · cases s
      · exact le_rfl
      · exact h1
  have hend := spanPlace_end_le (by omega : 0 < (spanPlace w head spans (binEquiv ℓz c)).2)
  have hN : 0 < N := Nat.pos_of_neZero N
  have hT : w * (head - 1) + spanLanes w spans ≤ m * N := by
    unfold spanElements at hm
    have e := Nat.div_add_mod (w * (head - 1) + spanLanes w spans + N - 1) N
    have r := Nat.mod_lt (w * (head - 1) + spanLanes w spans + N - 1) hN
    have q := Nat.mul_le_mul_left N hm
    rw [Nat.mul_comm N m] at q
    omega
  unfold spanWidth
  rw [ite_eq_left (by omega)]
  exact hpos

end SpanLayoutC

/-- A CCS with its rows padded to `n' ≥ n` by empty rows. -/
def FqCCS.padRows {q n M s : ℕ} (cs : FqCCS q n M s) {n' : ℕ} (h : n ≤ n') : FqCCS q n' M s :=
  { cs with mats := fun l => (cs.mats l).map fun c => ⟨Fin.castLE h c.row, c.col, c.val⟩ }

end ProtogaLattice.Exec
