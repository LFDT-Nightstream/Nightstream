import tests.Whiteout.LinearResponse

/-! # The signed lift and the fixed-point Whiteout challenge check -/

namespace Whiteout.BindingLift

open Whiteout.FiatShamir Whiteout.OracleLabel Finset

-- akita-params/src/zk/transport/tables.rs, LIFT_COSINES.
private def cosines : Vector ℤ 128 := #v[
    4611686018427387904, 4606131040650197959, 4589479489746651964, 4561771480761380163,
    4523073764714963030, 4473479567794875989, 4413108366765438139, 4342105601137822079,
    4260642322793532497, 4168914783905441250, 4067143964149113252, 3955575038343412514,
    3834476785802888710, 3704140942824866152, 3564881499871150442, 3417033945137503676,
    3260954456333195553, 3097019042617704261, 2925622638761716784, 2747178153714674114,
    2562115475870945497, 2370880437431032621, 2173933740352748318, 1971749846479847467,
    1764815834521887442, 1553630226638953726, 1338701787458110889, 1120548298414853464,
    899695310372275547, 676674877523008785, 452024275624069880, 226284707652502141,
    0, -226284707652502141, -452024275624069880, -676674877523008785,
    -899695310372275547, -1120548298414853464, -1338701787458110889, -1553630226638953726,
    -1764815834521887442, -1971749846479847467, -2173933740352748318, -2370880437431032621,
    -2562115475870945497, -2747178153714674114, -2925622638761716784, -3097019042617704261,
    -3260954456333195553, -3417033945137503676, -3564881499871150442, -3704140942824866152,
    -3834476785802888710, -3955575038343412514, -4067143964149113252, -4168914783905441250,
    -4260642322793532497, -4342105601137822079, -4413108366765438139, -4473479567794875989,
    -4523073764714963030, -4561771480761380163, -4589479489746651964, -4606131040650197959,
    -4611686018427387904, -4606131040650197959, -4589479489746651964, -4561771480761380163,
    -4523073764714963030, -4473479567794875989, -4413108366765438139, -4342105601137822079,
    -4260642322793532497, -4168914783905441250, -4067143964149113252, -3955575038343412514,
    -3834476785802888710, -3704140942824866152, -3564881499871150442, -3417033945137503676,
    -3260954456333195553, -3097019042617704261, -2925622638761716784, -2747178153714674114,
    -2562115475870945497, -2370880437431032621, -2173933740352748318, -1971749846479847467,
    -1764815834521887442, -1553630226638953726, -1338701787458110889, -1120548298414853464,
    -899695310372275547, -676674877523008785, -452024275624069880, -226284707652502141,
    0, 226284707652502141, 452024275624069880, 676674877523008785,
    899695310372275547, 1120548298414853464, 1338701787458110889, 1553630226638953726,
    1764815834521887442, 1971749846479847467, 2173933740352748318, 2370880437431032621,
    2562115475870945497, 2747178153714674114, 2925622638761716784, 3097019042617704261,
    3260954456333195553, 3417033945137503676, 3564881499871150442, 3704140942824866152,
    3834476785802888710, 3955575038343412514, 4067143964149113252, 4168914783905441250,
    4260642322793532497, 4342105601137822079, 4413108366765438139, 4473479567794875989,
    4523073764714963030, 4561771480761380163, 4589479489746651964, 4606131040650197959]

private def cosine (i : ℕ) : ℤ :=
  cosines[i &&& 127]'(by rw [Nat.and_two_pow_sub_one_eq_mod i 7]; exact Nat.mod_lt _ (by decide))

private theorem cosine_le (i : ℕ) : |cosine i| ≤ 2^62 := by
  have h : cosines.toList.all (fun x => decide (x.natAbs ≤ 2^62)) = true := by decide
  have hi : i &&& 127 < 128 := by
    rw [Nat.and_two_pow_sub_one_eq_mod i 7]
    exact Nat.mod_lt _ (by decide)
  have hm := List.getElem_mem (l := cosines.toList) (n := i &&& 127) (by simpa using hi)
  rw [Vector.getElem_toList] at hm
  have small : (cosine i).natAbs ≤ 2^62 := of_decide_eq_true (List.all_eq_true.mp h _ hm)
  rw [Int.abs_eq_natAbs]
  omega

private abbrev Coeffs := Fin 64 → ℤ

-- akita-zk-common/src/sigma/challenge_lift.rs, ChallengeLift::is_admissible.
private def pair (c : Coeffs) (m : Fin 64) (j : Fin (64-m.val)) : ℤ :=
  c ⟨j.val,by omega⟩ * c ⟨j.val+m.val,by omega⟩

private def autocorrelation (c : Coeffs) (m : Fin 64) : ℤ := ∑ j, pair c m j

private def term (a : Coeffs) (e : Fin 32) (m : Fin 63) : ℤ :=
  2 * (a m.succ * cosine (m.succ.val * (2*e.val+1)))

private def value (a : Coeffs) (e : Fin 32) : ℤ := a 0 * 2^62 + ∑ m, term a e m

private def limit : ℤ := 192^2 * 2^62 - 2^23

private def margins (c : Coeffs) : List ℤ :=
  let a := Vector.ofFn (autocorrelation c)
  ((List.finRange 64).map fun i => 31 - |c i|) ++
    (List.finRange 32).map fun e => limit - value (fun j => a[j.val]) e

private def combine (acc : BitVec 128) (d : ℤ) : BitVec 128 := acc ||| BitVec.ofInt 128 d

private def liftCheck (reply : Reply) (lift : Opening.Octets 32) : Bool :=
  let c := lifted (raw reply).2.2 lift
  !((margins c).foldl combine 0).msb

private theorem correlation_bound (c : Coeffs) (hc : ∀ i, |c i| ≤ 32) (m : Fin 64)
    (s : Finset (Fin (64-m.val))) :
    |∑ j ∈ s, pair c m j| ≤ 65536 := by
  have single (j : Fin (64-m.val)) : |pair c m j| ≤ 32 * 32 := by
    rw [pair,abs_mul]
    exact mul_le_mul (hc _) (hc _) (abs_nonneg _) (by decide)
  have card : s.card ≤ 64 := (card_le_univ s).trans (by rw [Fintype.card_fin]; omega)
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul s _ _ fun j _ => single j).trans ?_)
  rw [nsmul_eq_mul]
  omega

private theorem value_bound (c : Coeffs) (hc : ∀ i, |c i| ≤ 32) (e : Fin 32)
    (s : Finset (Fin 63)) :
    |autocorrelation c 0 * 2^62 + ∑ m ∈ s, term (autocorrelation c) e m| ≤ 2^85 := by
  have ha (m : Fin 64) : |autocorrelation c m| ≤ 65536 := correlation_bound c hc m univ
  have single (m : Fin 63) : |term (autocorrelation c) e m| ≤ 2 * (65536 * 2^62) := by
    rw [term,abs_mul,abs_mul,abs_of_nonneg (show (0 : ℤ) ≤ 2 by decide)]
    exact Int.mul_le_mul_of_nonneg_left
      (mul_le_mul (ha _) (cosine_le _) (abs_nonneg _) (by decide)) (by decide)
  have card : s.card ≤ 63 := by simpa using card_le_univ s
  have hs := sum_le_card_nsmul s (fun m => |term (autocorrelation c) e m|) _ (fun m _ => single m)
  rw [nsmul_eq_mul] at hs
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul,abs_of_nonneg (show (0 : ℤ) ≤ 2^62 by decide)]
  have hsum := (abs_sum_le_sum_abs (term (autocorrelation c) e) s).trans hs
  have := ha 0
  omega

private theorem decoded_le (reply : Reply) (lift : Opening.Octets 32) (i : Fin 64) :
    |lifted (raw reply).2.2 lift i| ≤ 32 := by
  have h := lifted_range (raw reply).2.2 lift i
  rw [abs_le]
  omega

private theorem margins_iff (c : Coeffs) (P : ℤ → Prop) :
    (∀ d ∈ margins c, P d) ↔
      (∀ i, P (31 - |c i|)) ∧ ∀ e, P (limit - value (autocorrelation c) e) := by
  simp only [margins,List.forall_mem_append,List.forall_mem_map,List.mem_finRange,
    true_implies,Vector.getElem_ofFn]

private theorem margins_fit (c : Coeffs) (hc : ∀ i, |c i| ≤ 32) :
    ∀ d ∈ margins c, -2^127 ≤ d ∧ d < 2^127 := by
  refine (margins_iff c (fun d => -2^127 ≤ d ∧ d < 2^127)).mpr ?_
  constructor
  · intro i
    have h := hc i
    have := abs_nonneg (c i)
    omega
  · intro e
    have h : |value (autocorrelation c) e| ≤ 2^85 := value_bound c hc e univ
    rw [abs_le] at h
    unfold limit
    omega

private theorem sign_iff (ds : List ℤ) (a : BitVec 128)
    (fits : ∀ d ∈ ds, -2^127 ≤ d ∧ d < 2^127) :
    (ds.foldl combine a).msb = false ↔ a.msb = false ∧ ∀ d ∈ ds, 0 ≤ d := by
  induction ds generalizing a with
  | nil => simp
  | cons d ds ih =>
    obtain ⟨lo,hi⟩ := fits d List.mem_cons_self
    have sign : (BitVec.ofInt 128 d).msb = false ↔ 0 ≤ d := by
      rw [BitVec.msb_eq_toInt,BitVec.toInt_ofInt_eq_self (by decide) lo hi,
        decide_eq_false_iff_not,not_lt]
    rw [List.foldl_cons,ih _ (fun x hx => fits x (List.mem_cons_of_mem _ hx)),combine,
      BitVec.msb_or,Bool.or_eq_false_iff,sign,List.forall_mem_cons,and_assoc]

private theorem liftCheck_iff (reply : Reply) (lift : Opening.Octets 32) :
    liftCheck reply lift = true ↔
      let c := lifted (raw reply).2.2 lift
      (∀ i, |c i| ≤ 31) ∧ ∀ e, value (autocorrelation c) e ≤ 192^2 * 2^62 - 2^23 := by
  let c := lifted (raw reply).2.2 lift
  rw [liftCheck,Bool.not_eq_true',sign_iff _ _ (margins_fit c (decoded_le reply lift)),
    and_iff_right (show (0 : BitVec 128).msb = false by decide),margins_iff c (fun d => 0 ≤ d)]
  simp only [sub_nonneg,limit,c]

end Whiteout.BindingLift
