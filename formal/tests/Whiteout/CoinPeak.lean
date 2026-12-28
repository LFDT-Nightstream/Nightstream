import tests.Whiteout.CoinRayTail

/-! # Fixed-point Newton inversion and integer peak selection for create -/

namespace Whiteout.CoinPeak
noncomputable section

-- akita-zk-prover/src/gaussian/transport/steps.rs:42–94 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private def scale : ℤ := 2^89

private theorem shift : (25256^2 : ℕ).log2 = 29 := by decide +kernel

private def rounded (h y : ℤ) := (h*y + 2^29 - 1) >>> 29
private def tentative (h y : ℤ) := y * (2*2^60 - rounded h y)
private def update (h y : ℤ) := tentative h y >>> 60
private def iterate (h : ℤ) : ℕ → ℤ :=
  Nat.rec (motive := fun _ => ℤ) (2^58) fun _ y => update h y
private def reciprocal (h : ℤ) := iterate h 8
private def lower (h n : ℤ) := (-n * reciprocal h) >>> (29+60)
private def peak (h n : ℤ) :=
  lower h n + if 2 * (lower h n * h + n) ≤ -h then 1 else 0

private def residual (h y : ℤ) := scale - h*y

private def envelope : ℕ → ℤ :=
  Nat.rec (motive := fun _ => ℤ) (3 * 2^87)
    (fun _ e => (e^2 + 5 * 2^29 * scale) / scale)

private theorem final_error : envelope 8 < 2^40 := by decide +kernel

variable {h y n : ℤ}

private theorem rounding (h y : ℤ) :
    0 ≤ 2^29 * rounded h y - h*y ∧ 2^29 * rounded h y - h*y < 2^29 := by
  rw [rounded,Int.shiftRight_eq_div_pow]
  omega

private theorem down (h y : ℤ) :
    0 ≤ tentative h y - 2^60 * update h y ∧ tentative h y - 2^60 * update h y < 2^60 := by
  rw [update,Int.shiftRight_eq_div_pow]
  omega

private theorem exact_update (h y : ℤ) :
    scale * residual h (update h y) = residual h y ^ 2 +
      h*y * (2^29 * rounded h y - h*y) +
      h * 2^29 * (tentative h y - 2^60 * update h y) := by
  rw [residual,residual,tentative,scale]
  ring

private theorem newton_step (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2)
    (safe : 0 ≤ h*y) (bounded : h*y ≤ scale) :
    0 ≤ residual h (update h y) ∧
    scale * residual h (update h y) ≤ residual h y ^ 2 + 5 * 2^29 * scale := by
  have u := rounding h y
  have v := down h y
  have hp : 0 ≤ h := by omega
  have hh : h ≤ 4*2^29 := by omega
  have ps : 0 < scale := by decide
  have ratio : 0 ≤ h*2^29 := by positivity
  constructor
  · apply nonneg_of_mul_nonneg_right _ ps
    rw [exact_update]
    exact add_nonneg (add_nonneg (sq_nonneg _) (mul_nonneg safe u.1)) (mul_nonneg ratio v.1)
  · rw [exact_update]
    have a := mul_le_mul bounded u.2.le u.1 ps.le
    have b := mul_le_mul (mul_le_mul_of_nonneg_right hh (by positivity : (0:ℤ) ≤ 2^29))
      v.2.le v.1 (by positivity)
    unfold scale at a ⊢
    linarith

private theorem y_bound (lo : 25256^2 ≤ h) (bounded : h*y ≤ scale) (safe : 0 ≤ h*y) :
    0 ≤ y ∧ y < 2^60 := by
  have hp : 0 < h := by omega
  have pos : 0 ≤ y := nonneg_of_mul_nonneg_right safe hp
  have prod := mul_le_mul_of_nonneg_right lo pos
  unfold scale at bounded
  constructor <;> omega

private theorem fits_step (lo : 25256^2 ≤ h) (bounded : h*y ≤ scale) (safe : 0 ≤ h*y) :
    0 ≤ y ∧ y < 2^60 ∧ 0 ≤ h*y + 2^29 - 1 ∧ h*y + 2^29 - 1 < 2^127 ∧
    0 ≤ rounded h y ∧ rounded h y ≤ 2^60 ∧
    0 ≤ tentative h y ∧ tentative h y < 2^127 := by
  obtain ⟨pos,small⟩ := y_bound lo bounded safe
  have u := rounding h y
  unfold scale at bounded
  have hy : 0 ≤ 2*2^60 - rounded h y := by omega
  have z : 2*2^60 - rounded h y ≤ 2^61 := by omega
  have t := mul_le_mul small.le z hy (by positivity)
  rw [tentative]
  exact ⟨pos,small,by omega,by omega,by omega,by omega,mul_nonneg pos hy,by omega⟩

private theorem valid (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (i : ℕ) :
    0 ≤ h*iterate h i ∧ 0 ≤ residual h (iterate h i) ∧
    residual h (iterate h i) ≤ envelope i := by
  induction i with
  | zero =>
    change 0 ≤ h * 2^58 ∧ 0 ≤ residual h (2^58) ∧ residual h (2^58) ≤ 3 * 2^87
    rw [residual,scale]
    omega
  | succ i ih =>
    let y := iterate h i
    have safe : 0 ≤ h*y := ih.1
    have bounded : h*y ≤ scale := sub_nonneg.mp ih.2.1
    have fit := fits_step lo bounded safe
    have q : 0 ≤ update h y := by
      rw [update,Int.shiftRight_eq_div_pow]
      exact Int.ediv_nonneg fit.2.2.2.2.2.2.1 (by positivity)
    obtain ⟨nonneg,err⟩ := newton_step lo hi safe bounded
    refine ⟨mul_nonneg (by omega) q,nonneg,?_⟩
    change residual h (update h y) ≤ (envelope i ^ 2 + 5 * 2^29 * scale) / scale
    rw [Int.le_ediv_iff_mul_le (by decide),mul_comm]
    exact err.trans (add_le_add_left (pow_le_pow_left₀ ih.2.1 ih.2.2 2) _)

private theorem all_steps_fit (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (i : ℕ) :
    let y := iterate h i
    0 ≤ y ∧ y < 2^60 ∧ 0 ≤ h*y + 2^29 - 1 ∧ h*y + 2^29 - 1 < 2^127 ∧
    0 ≤ rounded h y ∧ rounded h y ≤ 2^60 ∧
    0 ≤ tentative h y ∧ tentative h y < 2^127 := by
  have u := valid lo hi i
  exact fits_step lo (sub_nonneg.mp u.2.1) u.1

private theorem reciprocal_error (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) :
    0 ≤ residual h (reciprocal h) ∧ residual h (reciprocal h) < 2^40 := by
  have u := valid lo hi 8
  exact ⟨u.2.1,lt_of_le_of_lt u.2.2 final_error⟩

private theorem multiplier_fit (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67) :
    |(-n)*reciprocal h| < 2^127 := by
  have r := all_steps_fit lo hi 8
  rw [abs_mul,abs_neg,abs_of_nonneg (show 0 ≤ reciprocal h from r.1)]
  exact lt_of_lt_of_eq (mul_lt_mul_of_le_of_lt_of_nonneg_of_pos hn.le r.2.1 r.1
    (by positivity)) (by norm_num)

private theorem error_product (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67) :
    |4 * (n * residual h (reciprocal h))| < h * scale := by
  have u := reciprocal_error lo hi
  rw [abs_mul,abs_mul,abs_of_pos (show (0:ℤ) < 4 by decide),abs_of_nonneg u.1]
  have bound := mul_le_mul hn.le u.2.le u.1 (by positivity)
  rw [scale]
  omega

private theorem floor_error (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67) :
    -5*h < 4*(lower h n * h + n) ∧ 4*(lower h n * h + n) < h := by
  let rem := -n * reciprocal h - lower h n * scale
  have range : 0 ≤ rem ∧ rem < scale := by
    rw [show rem = -n * reciprocal h - lower h n * scale from rfl,
      lower,Int.shiftRight_eq_div_pow,scale]
    omega
  have hp : 0 < h := by omega
  have a := mul_nonneg range.1 hp.le
  have b := mul_lt_mul_of_pos_right range.2 hp
  have e := abs_lt.mp (error_product lo hi hn)
  have eq : scale * (lower h n * h + n) = n * residual h (reciprocal h) - rem*h := by
    rw [residual]
    dsimp only [rem]
    ring
  have pos : 0 < scale := by decide
  constructor <;> apply lt_of_mul_lt_mul_left _ pos.le <;> linarith only [a,b,e,eq]

private theorem nearest_int (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67) :
    -h < 2*(peak h n * h+n) ∧ 2*(peak h n * h+n) ≤ h := by
  have e := floor_error lo hi hn
  rw [peak,add_mul]
  split
  · rw [one_mul]
    omega
  · rw [zero_mul]
    omega

private theorem nearest (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67) :
    |(peak h n : ℝ) * h + n| ≤ (h:ℝ)/2 := by
  have u := nearest_int lo hi hn
  have a : -(h : ℝ) < 2*((peak h n : ℝ)*h+n) := by exact_mod_cast u.1
  have b : 2*((peak h n : ℝ)*h+n) ≤ (h:ℝ) := by exact_mod_cast u.2
  rw [abs_le]
  constructor <;> linarith

private theorem ties_up (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67) :
    peak h n = (-2*n+h)/(2*h) := by
  have u := nearest_int lo hi hn
  have pos : 0 < 2*h := by omega
  refine le_antisymm ((Int.le_ediv_iff_mul_le pos).mpr ?_) ?_
  · linarith
  · apply Int.lt_add_one_iff.mp
    rw [Int.ediv_lt_iff_lt_mul pos]
    linarith

private theorem selection_fit (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67) :
    |lower h n| ≤ 2^38 ∧ |lower h n * h| < 2^70 ∧
    |lower h n * h + n| < 2^32 ∧ |2*(lower h n * h + n)| < 2^33 ∧
    |peak h n| ≤ 2^38 := by
  have bound : -(2^38) ≤ lower h n ∧ lower h n < 2^38 := by
    have eq := abs_lt.mp (multiplier_fit lo hi hn)
    rw [lower,Int.shiftRight_eq_div_pow]
    omega
  have e := floor_error lo hi hn
  have a : |lower h n| ≤ 2^38 := abs_le.mpr ⟨bound.1,bound.2.le⟩
  have b : |lower h n * h| < 2^70 := by
    rw [abs_mul,abs_of_pos (show 0 < h by omega)]
    exact lt_of_le_of_lt (mul_le_mul a hi (by omega) (by positivity)) (by decide)
  refine ⟨a,b,abs_lt.mpr (by omega),abs_lt.mpr (by omega),?_⟩
  rw [peak,abs_le]
  split <;> omega

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinRayTail `Whiteout.CoinRayTail
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-zk-prover/src/gaussian/transport/steps.rs:119–157 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private def site (h n offset : ℤ) : ℤ :=
  let above := peak h n + (offset - peak h n)%4
  if above*h+n > 2*h then above - 4 else above

private theorem site_eq (h n offset : ℤ) :
    site h n offset = start h n (peak h n) offset := by
  let z := peak h n + (offset-peak h n)%4
  have e : z*h+n > 2*h ↔ (z:ℝ)*h+n > (2:ℝ)*h := by norm_cast
  exact if_congr e rfl rfl

private theorem site_target (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67)
    (offset : ℤ) :
    |(site h n offset : ℝ)*h+n| ≤ 2*(h:ℝ) ∧
    ∃ j : ℤ, site h n offset = offset + 4*j := by
  rw [site_eq]
  exact closest offset (by exact_mod_cast (show 0 < h by omega)) (nearest lo hi hn)

private theorem site_bound (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67)
    (offset : ℤ) :
    |site h n offset| < 2^39 ∧ |site h n offset - peak h n| ≤ 4 := by
  have bound := abs_le.mp (selection_fit lo hi hn).2.2.2.2
  unfold site
  dsimp only
  split <;> rw [abs_lt,abs_le] <;> omega

private theorem numerator_fits (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67)
    (a b : ℤ) (ha : |a| ≤ 4) (hb : |b| ≤ 2^41) :
    |b*h| < 2^72 ∧ |b*h+2*n| < 2^73 ∧ |a*(b*h+2*n)| < 2^75 := by
  have bh : |b*h| < 2^72 := by
    rw [abs_mul,abs_of_pos (by omega : 0 < h)]
    exact lt_of_le_of_lt (mul_le_mul hb hi (by omega) (by positivity)) (by decide)
  have z : |b*h+2*n| < 2^73 := by
    have b1 := abs_lt.mp bh
    have b2 := abs_lt.mp hn
    exact abs_lt.mpr (by omega)
  refine ⟨bh,z,?_⟩
  rw [abs_mul]
  exact lt_of_lt_of_eq (mul_lt_mul_of_le_of_lt_of_nonneg_of_pos ha z (abs_nonneg _)
    (by positivity)) (by norm_num)

private theorem center_numerator (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2)
    (hn : |n| < 2^67) (offset : ℤ) :
    let p := peak h n
    let s := site h n offset
    0 ≤ (s-p)*((s+p)*h + 2*n) ∧ (s-p)*((s+p)*h + 2*n) < 2^75 := by
  have u := site_bound lo hi hn offset
  have v := (selection_fit lo hi hn).2.2.2.2
  have nonneg := center_nonneg (site h n offset)
    (by exact_mod_cast (show 0 < h by omega)) (nearest lo hi hn)
  rw [gap] at nonneg
  have fit := numerator_fits lo hi hn _ (site h n offset + peak h n) u.2
    (by rw [abs_le]; have := abs_lt.mp u.1; have := abs_le.mp v; omega)
  exact ⟨by exact_mod_cast nonneg,(abs_lt.mp fit.2.2).2⟩

private theorem ratio_numerator (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2)
    (hn : |n| < 2^67) (offset step : ℤ) (dir : step = 4 ∨ step = -4) :
    let s := site h n offset
    0 ≤ step*((2*s+step)*h+2*n) ∧ step*((2*s+step)*h+2*n) < 2^75 := by
  have c := (site_target lo hi hn offset).1
  have orient : admissible h n (site h n offset) step := by
    rcases dir with e | e
    · rw [e,Int.cast_ofNat]
      exact full_right c
    · rw [e,Int.cast_neg,Int.cast_ofNat]
      exact full_left c
  have u := abs_lt.mp (site_bound lo hi hn offset).1
  have st : |step| ≤ 4 := by rw [abs_le]; omega
  have fit := numerator_fits lo hi hn step (2*site h n offset + step) st (by rw [abs_le]; omega)
  exact ⟨by exact_mod_cast ratio_nonneg orient,(abs_lt.mp fit.2.2).2⟩

private theorem low_bits (z : ℤ) :
    ((BitVec.ofInt 128 z &&& BitVec.ofNat 128 3).toNat : ℤ) = z%4 := by
  rw [BitVec.toNat_and,BitVec.toNat_ofInt,BitVec.toNat_ofNat,
    show 3 % 2^128 = (2^2 - 1 : ℕ) by decide,Nat.and_two_pow_sub_one_eq_mod]
  omega

private theorem class_shift_fit (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2) (hn : |n| < 2^67)
    (offset : ℤ) (range : 0 ≤ offset ∧ offset < 4) :
    let p := peak h n
    let above := p + (offset - p)%4
    |offset - p| < 2^39 ∧ |above| < 2^39 ∧ |above*h| < 2^72 ∧ |above*h+n| < 2^73 := by
  have u := abs_le.mp (selection_fit lo hi hn).2.2.2.2
  let a := peak h n + (offset-peak h n)%4
  have b : |a| < 2^39 := by rw [abs_lt]; dsimp only [a]; omega
  have v := (numerator_fits lo hi hn 0 a (by decide) (b.le.trans (by decide))).1
  exact ⟨abs_lt.mpr (by omega),b,v,abs_lt.mpr (by
    have f := abs_lt.mp v
    have g := abs_lt.mp hn
    dsimp only [a] at f
    omega)⟩

private def origin (n offset : ℤ) := if 0 < n then offset else offset-4
private def direction (n : ℤ) := if 0 < n then 4 else -4

private theorem side_selection (n offset : ℤ) (hn : |n| < 2^67) :
    let positive := (((BitVec.ofInt 128 ((-n) >>> 127)) &&& BitVec.ofNat 128 1).toNat : ℤ)
    origin n offset = offset - 4*(1-positive) ∧ direction n = 8*positive-4 := by
  have lim := abs_lt.mp hn
  dsimp only
  rw [BitVec.toNat_and,BitVec.toNat_ofInt,BitVec.toNat_ofNat,
    show 1 % 2^128 = (2^1 - 1 : ℕ) by decide,Nat.and_two_pow_sub_one_eq_mod,
    Int.shiftRight_eq_div_pow,origin,direction]
  split <;> omega

private theorem side_bounds (lo : 25256^2 ≤ h) (offset : ℤ) (range : 0 ≤ offset ∧ offset < 4)
    (n : ℤ) :
    |origin n offset| ≤ 4 ∧ (direction n = 4 ∨ direction n = -4) ∧
    0 ≤ direction n * (origin n offset * h+n) ∧
    0 ≤ origin n offset * (origin n offset * h + 2*n) := by
  rw [direction,origin]
  split
  · have z := mul_nonneg range.1 (show 0 ≤ h by omega)
    exact ⟨abs_le.mpr (by omega),Or.inl rfl,by omega,mul_nonneg range.1 (by omega)⟩
  · have v : offset-4 ≤ 0 := by omega
    have z := mul_nonpos_of_nonpos_of_nonneg v (show 0 ≤ h by omega)
    exact ⟨abs_le.mpr (by omega),Or.inr rfl,by omega,mul_nonneg_of_nonpos_of_nonpos v (by omega)⟩

private theorem side_numerators (lo : 25256^2 ≤ h) (hi : h ≤ 2*25256^2)
    (hn : |n| < 2^67) (offset : ℤ) (range : 0 ≤ offset ∧ offset < 4) :
    let s := origin n offset
    let dir := direction n
    0 ≤ s*(s*h+2*n) ∧ s*(s*h+2*n) < 2^75 ∧
    0 ≤ dir*((2*s+dir)*h+2*n) ∧ dir*((2*s+dir)*h+2*n) < 2^75 := by
  obtain ⟨small,e,away,pos⟩ := side_bounds lo offset range n
  have ds : |direction n| ≤ 4 := abs_le.mpr (by omega)
  have u := numerator_fits lo hi hn _ _ small (small.trans (by decide))
  have w := numerator_fits lo hi hn _ (2*origin n offset + direction n) ds
    (abs_le.mpr (by have := abs_le.mp small; omega))
  refine ⟨pos,(abs_lt.mp u.2.2).2,?_,(abs_lt.mp w.2.2).2⟩
  rcases e with e | e <;> rw [e] at away ⊢ <;> linarith

end
end Whiteout.CoinPeak
