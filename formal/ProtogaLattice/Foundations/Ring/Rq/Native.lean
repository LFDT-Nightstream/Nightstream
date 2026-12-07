/-!
# Arithmetic modulo `2^64 − 59` on 64-bit words

v1's modulus `q = 2^64 − 59` (DR-022) fits a 64-bit word, but `Fin q` stores residues as `Nat`,
which Lean keeps as a big integer from `2^63` on, so every product allocates. This module computes
on `UInt64` and proves each operation equal to its `Nat` meaning. Core Lean only.

* `mulWide`: the 128-bit product as two words, from four 32-bit limb products (`mulWide_spec`).
* `mulmod`: `a b mod q`. With `2^64 ≡ 59`, the high word `h` of `ab = h 2^64 + ℓ` folds in as
  `h · 59 = v_1 2^64 + v_0` with `v_1 < 59`. Then `ℓ + v_0` carries `c`, the small
  `(v_1 + c) · 59 ≤ 3481` is added with one more carry worth `59`, and one subtraction of `q`
  finishes (`mulmod_toNat`, for every pair of words).
* `addmod`, `submod`: `a + b` and `a − b mod q`, for words below `q` (`addmod_toNat`,
  `submod_toNat`).
* `negaCoeffW`: coefficient `k` of the product of two coefficient vectors modulo `X^N + 1`,
  `∑_{i ≤ k} x_i y_{k−i} − ∑_{i > k} x_i y_{k+N−i}` (`Foundations.Ring.Rq.Basic`).

The proofs reduce to linear arithmetic. `omega` proves the ones with symbolic moduli (`carry'`,
`addmod_nat`); its certificates for equalities with 64-bit constants are slow for the kernel to
check, so those steps are stated with the moduli as variables where they can be.

The approach, 32-bit limbs and a wide product reduced by the modulus's special form, follows
SuperNeo's native field arithmetic in `NightstreamFPrime/Export` (Apache-2.0).
-/

namespace ProtogaLattice.Exec.Native

/-- v1's modulus, `2^64 − 59`. -/
def P : Nat := 18446744073709551557

theorem expand (x1 x0 y1 y0 : Nat) :
    (x1 * 4294967296 + x0) * (y1 * 4294967296 + y0) =
      x1 * y1 * 18446744073709551616 + x1 * y0 * 4294967296 + x0 * y1 * 4294967296 + x0 * y0 := by
  rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_mul_mul_comm, Nat.mul_right_comm x1 4294967296 y0,
    ← Nat.mul_assoc x0 y1]
  omega

theorem limb_mul_le {x y : Nat} (hx : x < 4294967296) (hy : y < 4294967296) :
    x * y ≤ 18446744065119617025 := by
  have := Nat.mul_le_mul (Nat.le_of_lt_succ hx) (Nat.le_of_lt_succ hy)
  omega

@[inline] def mulWide (a b : UInt64) : UInt64 × UInt64 :=
  let a0 := a % 4294967296; let a1 := a / 4294967296
  let b0 := b % 4294967296; let b1 := b / 4294967296
  let p00 := a0 * b0; let p01 := a0 * b1; let p10 := a1 * b0; let p11 := a1 * b1
  let t := p10 + p00 / 4294967296
  let u := p01 + t % 4294967296
  (p11 + t / 4294967296 + u / 4294967296, (u % 4294967296) * 4294967296 + p00 % 4294967296)

theorem mulWide_spec (a b : UInt64) :
    (mulWide a b).1.toNat * 18446744073709551616 + (mulWide a b).2.toNat = a.toNat * b.toNat := by
  have ha := a.toNat_lt
  have hb := b.toNat_lt
  simp only [mulWide, UInt64.toNat_add, UInt64.toNat_mul, UInt64.toNat_div, UInt64.toNat_mod,
    UInt64.reduceToNat]
  generalize a.toNat = x at *
  generalize b.toNat = y at *
  have hxy := expand (x / 4294967296) (x % 4294967296) (y / 4294967296) (y % 4294967296)
  rw [show x / 4294967296 * 4294967296 + x % 4294967296 = x by omega,
    show y / 4294967296 * 4294967296 + y % 4294967296 = y by omega] at hxy
  have h00 := limb_mul_le (x := x % 4294967296) (y := y % 4294967296) (by omega) (by omega)
  have h01 := limb_mul_le (x := x % 4294967296) (y := y / 4294967296) (by omega) (by omega)
  have h10 := limb_mul_le (x := x / 4294967296) (y := y % 4294967296) (by omega) (by omega)
  have h11 := limb_mul_le (x := x / 4294967296) (y := y / 4294967296) (by omega) (by omega)
  omega

/-- `r = ab mod P` from an explicit quotient. -/
theorem eq_mod_of' {P ab r k : Nat} (h : ab = r + P * k) (hr : r < P) : r = ab % P := by
  rw [h, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]

/-- `a b mod q`, for every pair of words: the high word `h` folds in as `h · 59`, since
`2^64 ≡ 59`. -/
@[inline, irreducible] def mulmod (a b : UInt64) : UInt64 :=
  let w := mulWide a b
  let v := mulWide w.1 59
  let s := w.2 + v.2
  let t := (v.1 + if s < v.2 then 1 else 0) * 59
  let u := s + t
  let u := if u < t then u + 59 else u
  if u < 18446744073709551557 then u else u - 18446744073709551557

/-- A 64-bit addition either does not overflow, or overflows once and wraps below both summands. -/
theorem carry {x y z : Nat} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) (hz : z = (x + y) % 2 ^ 64) :
    (z < x ∧ z < y ∧ x + y = z + 2 ^ 64) ∨ (x ≤ z ∧ y ≤ z ∧ x + y = z) := by
  by_cases h : x + y < 2 ^ 64
  · right
    rw [Nat.mod_eq_of_lt h] at hz
    omega
  · left
    rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)] at hz
    omega

/-- The arithmetic of `mulmod`: with `h · 59 = v_1 2^64 + v_0`, the carries `c` and `c'` and
`2^64 = q + 59`, the result `u + 59 c'` is `ab` up to a multiple of `q`. -/
theorem mulmod_key {ab hi lo v1 v0 s c t u c' : Nat}
    (hw : hi * 18446744073709551616 + lo = ab) (hv : v1 * 18446744073709551616 + v0 = hi * 59)
    (hs : lo + v0 = s + 18446744073709551616 * c) (ht : t = (v1 + c) * 59)
    (hu : s + t = u + 18446744073709551616 * c') :
    ab = (u + 59 * c') + 18446744073709551557 * (hi + v1 + c + c') := by
  omega

/-- From `ab = t + q K` with `t < 2^64 < 2q`, one conditional subtraction of `q` gives
`ab mod q`. -/
theorem mod_of_key {ab t K : Nat} (hk : ab = t + 18446744073709551557 * K) (ht : t < 2 ^ 64) :
    (if t < 18446744073709551557 then t else t - 18446744073709551557) =
      ab % 18446744073709551557 := by
  split
  · exact eq_mod_of' (k := K) hk (by assumption)
  · exact eq_mod_of' (k := K + 1) (by rw [Nat.mul_add]; omega) (by omega)

/-- A conditional subtraction of `q` on words. -/
theorem canon_toNat (t : UInt64) :
    (if t < 18446744073709551557 then t else t - 18446744073709551557).toNat =
      if t.toNat < 18446744073709551557 then t.toNat else t.toNat - 18446744073709551557 := by
  by_cases h : t < 18446744073709551557
  · rw [ite_eq_left h, ite_eq_left (by simpa using UInt64.lt_iff_toNat_lt.mp h)]
  · have h' : ¬ t.toNat < 18446744073709551557 :=
      fun hh => h (UInt64.lt_iff_toNat_lt.mpr (by simpa using hh))
    rw [ite_eq_right h, ite_eq_right h', UInt64.toNat_sub_of_le _ _ (UInt64.le_iff_toNat_le.mpr
      (by simp only [UInt64.reduceToNat]; exact Nat.le_of_not_lt h'))]
    rfl

/-- A word addition `x + y` carries exactly when the sum wraps below `y`. -/
theorem toNat_add_carry (x y : UInt64) : ∃ c : Nat, c ≤ 1 ∧ (x + y < y ↔ c = 1) ∧
    x.toNat + y.toNat = (x + y).toNat + 2 ^ 64 * c := by
  rcases carry x.toNat_lt y.toNat_lt (UInt64.toNat_add x y) with ⟨-, hlt, e⟩ | ⟨-, hle, e⟩
  · exact ⟨1, Nat.le_refl 1, ⟨fun _ => rfl, fun _ => UInt64.lt_iff_toNat_lt.mpr hlt⟩, by omega⟩
  · exact ⟨0, Nat.zero_le 1, ⟨fun h => absurd (UInt64.lt_iff_toNat_lt.mp h) (by omega),
      fun h => absurd h Nat.zero_ne_one⟩, by omega⟩

/-- The carry bit as a word. -/
theorem toNat_carryBit {x y : UInt64} {c : Nat} (hc : c ≤ 1) (h : x < y ↔ c = 1) :
    (if x < y then (1 : UInt64) else 0).toNat = c := by
  by_cases hx : x < y
  · rw [ite_eq_left hx, h.mp hx]; rfl
  · rw [ite_eq_right hx]
    have : c ≠ 1 := fun h' => hx (h.mpr h')
    show 0 = c
    omega

theorem mulmod_toNat (a b : UInt64) :
    (mulmod a b).toNat = a.toNat * b.toNat % P := by
  have hw := mulWide_spec a b
  simp only [mulmod, P]
  generalize mulWide a b = w at *
  obtain ⟨hi, lo⟩ := w
  simp only at hw ⊢
  have hv := mulWide_spec hi 59
  generalize mulWide hi 59 = v at *
  obtain ⟨v1, v0⟩ := v
  simp only [UInt64.reduceToNat] at hv ⊢
  have hhi := hi.toNat_lt
  have hv1 : v1.toNat < 59 := by
    have := v0.toNat_lt
    omega
  obtain ⟨c, hc1, hc, Es⟩ := toNat_add_carry lo v0
  generalize lo + v0 = s at *
  have Ec := toNat_carryBit hc1 hc
  generalize (if s < v0 then (1 : UInt64) else 0) = cw at *
  have Et : ((v1 + cw) * 59).toNat = (v1.toNat + c) * 59 := by
    rw [UInt64.toNat_mul, UInt64.toNat_add, Ec]
    simp only [UInt64.reduceToNat]
    rw [Nat.mod_eq_of_lt (a := v1.toNat + c) (by omega)]
    exact Nat.mod_eq_of_lt (by omega)
  generalize (v1 + cw) * 59 = t at *
  have htb : t.toNat ≤ 3481 := by rw [Et]; omega
  obtain ⟨c', hc1', hc', Eu⟩ := toNat_add_carry s t
  generalize s + t = u at *
  obtain ⟨u2, Eu2, hu2⟩ : ∃ u2 : UInt64,
      (if u < t then u + 59 else u) = u2 ∧ u2.toNat = u.toNat + 59 * c' := by
    by_cases h : u < t
    · refine ⟨_, rfl, ?_⟩
      have hlt := UInt64.lt_iff_toNat_lt.mp h
      rw [ite_eq_left h, hc'.mp h, UInt64.toNat_add]
      simp only [UInt64.reduceToNat]
      exact Nat.mod_eq_of_lt (by omega)
    · refine ⟨_, rfl, ?_⟩
      have : c' = 0 := by
        have hne : c' ≠ 1 := fun h' => h (hc'.mpr h')
        omega
      rw [ite_eq_right h, this, Nat.mul_zero, Nat.add_zero]
  rw [Eu2, canon_toNat]
  exact mod_of_key (K := hi.toNat + v1.toNat + c + c') (by
    rw [hu2]
    exact mulmod_key hw hv (by omega) Et (by omega)) u2.toNat_lt

/-- An addition modulo `M` either does not wrap, or wraps once below both summands. -/
theorem carry' {M x y z : Nat} (hx : x < M) (hy : y < M) (hz : z = (x + y) % M) :
    (z < x ∧ z < y ∧ x + y = z + M) ∨ (x ≤ z ∧ y ≤ z ∧ x + y = z) := by
  by_cases h : x + y < M
  · right
    rw [Nat.mod_eq_of_lt h] at hz
    omega
  · left
    rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)] at hz
    omega

/-- `addmod` on numbers, with `M = 2^64`, `P = M − ε` and `ε` as variables. -/
theorem addmod_nat {M P E a b s : Nat} (hPM : P + E = M) (ha : a < P) (hb : b < P)
    (hs : s = (a + b) % M) :
    (if s < a then (s + E) % M else if s < P then s else s - P) = (a + b) % P := by
  rcases carry' (by omega : a < M) (by omega : b < M) hs with ⟨h₁, -, e⟩ | ⟨h₁, -, e⟩
  · rw [ite_eq_left h₁, Nat.mod_eq_of_lt (by omega)]
    exact eq_mod_of' (k := 1) (by omega) (by omega)
  · rw [ite_eq_right (by omega)]
    by_cases h₂ : s < P
    · rw [ite_eq_left h₂]
      exact eq_mod_of' (k := 0) (by omega) h₂
    · rw [ite_eq_right h₂]
      exact eq_mod_of' (k := 1) (by omega) (by omega)

/-- `submod` on numbers. -/
theorem submod_nat {P a b : Nat} (ha : a < P) (hb : b < P) :
    (if b ≤ a then a - b else a + (P - b)) = (a + (P - b)) % P := by
  by_cases h : b ≤ a
  · rw [ite_eq_left h]
    exact eq_mod_of' (k := 1) (by omega) (by omega)
  · rw [ite_eq_right h]
    exact eq_mod_of' (k := 0) (by omega) (by omega)


/-- `a + b mod q`, for `a, b < q`: a wrap past `2^64` adds `ε = 2^64 − q`. -/
@[inline] def addmod (a b : UInt64) : UInt64 :=
  let s := a + b
  if s < a then s + 59 else if s < 18446744073709551557 then s
  else s - 18446744073709551557

theorem addmod_toNat (a b : UInt64) (ha : a.toNat < P) (hb : b.toNat < P) :
    (addmod a b).toNat = (a.toNat + b.toNat) % P := by
  rw [← addmod_nat (M := 2 ^ 64) (E := 59) (s := (a + b).toNat) rfl ha hb
    (UInt64.toNat_add a b)]
  simp only [addmod]
  by_cases h₁ : a + b < a
  · rw [ite_eq_left h₁, ite_eq_left (UInt64.lt_iff_toNat_lt.mp h₁), UInt64.toNat_add]
    simp only [UInt64.reduceToNat]
  · rw [ite_eq_right h₁, ite_eq_right (fun h => h₁ (UInt64.lt_iff_toNat_lt.mpr h))]
    by_cases h₂ : a + b < 18446744073709551557
    · rw [ite_eq_left h₂, ite_eq_left (by simpa [P] using UInt64.lt_iff_toNat_lt.mp h₂)]
    · have h₂' : ¬ (a + b).toNat < P := fun h => h₂ (UInt64.lt_iff_toNat_lt.mpr (by simpa [P] using h))
      rw [ite_eq_right h₂, ite_eq_right h₂', UInt64.toNat_sub_of_le _ _ (UInt64.le_iff_toNat_le.mpr
        (by simp only [UInt64.reduceToNat]; exact Nat.le_of_not_lt h₂'))]
      rfl

/-- `a − b mod q`, for `a, b < q`. -/
@[inline] def submod (a b : UInt64) : UInt64 :=
  if b ≤ a then a - b else a + (18446744073709551557 - b)

theorem submod_toNat (a b : UInt64) (ha : a.toNat < P) (hb : b.toNat < P) :
    (submod a b).toNat = (a.toNat + (P - b.toNat)) % P := by
  rw [← submod_nat ha hb]
  simp only [submod]
  have hb' : b ≤ 18446744073709551557 :=
    UInt64.le_iff_toNat_le.mpr (by simp only [UInt64.reduceToNat]; exact Nat.le_of_lt hb)
  by_cases h : b ≤ a
  · rw [ite_eq_left h, ite_eq_left (UInt64.le_iff_toNat_le.mp h), UInt64.toNat_sub_of_le _ _ h]
  · rw [ite_eq_right h, ite_eq_right (fun h' => h (UInt64.le_iff_toNat_le.mpr h')), UInt64.toNat_add,
      UInt64.toNat_sub_of_le _ _ hb']
    simp only [UInt64.reduceToNat]
    have hlt : a.toNat < b.toNat := Nat.lt_of_not_le fun h' => h (UInt64.le_iff_toNat_le.mpr h')
    have hsum : a.toNat + (P - b.toNat) < P := by omega
    exact Nat.mod_eq_of_lt (Nat.lt_trans hsum (by decide))

theorem addmod_lt (a b : UInt64) (ha : a.toNat < P) (hb : b.toNat < P) : (addmod a b).toNat < P := by
  rw [addmod_toNat a b ha hb]
  exact Nat.mod_lt _ (by decide)

theorem submod_lt (a b : UInt64) (ha : a.toNat < P) (hb : b.toNat < P) : (submod a b).toNat < P := by
  rw [submod_toNat a b ha hb]
  exact Nat.mod_lt _ (by decide)

theorem mulmod_lt (a b : UInt64) : (mulmod a b).toNat < P := by
  rw [mulmod_toNat]
  exact Nat.mod_lt _ (by decide)

/-- Two folds over `Fin n` keep a relation that each step keeps. -/
theorem foldl_rel {α β : Type} : ∀ {n : Nat} (f : α → Fin n → α) (g : β → Fin n → β)
    (R : α → β → Prop), (∀ a b i, R a b → R (f a i) (g b i)) →
      ∀ a b, R a b → R (Fin.foldl n f a) (Fin.foldl n g b)
  | 0, _, _, _, _, a, b, h => by rw [Fin.foldl_zero, Fin.foldl_zero]; exact h
  | n + 1, f, g, R, hs, a, b, h => by
    rw [Fin.foldl_succ, Fin.foldl_succ]
    exact foldl_rel (fun a i => f a i.succ) (fun b i => g b i.succ) R (fun a b i => hs a b i.succ)
      _ _ (hs a b 0 h)

/-- One step of coefficient `k` of the product modulo `X^N + 1`, on words: to the running sum `s`,
add `x_i y_{k−i}` if `i ≤ k`, and subtract `x_i y_{k+N−i}` otherwise, since `X^N = −1`. -/
@[inline] def negaStepW {N : Nat} (x y : Vector UInt64 N) (k : Fin N) (s : UInt64) (i : Fin N) :
    UInt64 :=
  if h : i.val ≤ k.val then addmod s (mulmod x[i] (y[k.val - i.val]'(by omega)))
  else submod s (mulmod x[i] (y[k.val + N - i.val]'(by omega)))

/-- Coefficient `k` of the product of the coefficient words `x` and `y` modulo `X^N + 1`. -/
def negaCoeffW {N : Nat} (x y : Vector UInt64 N) (k : Fin N) : UInt64 :=
  Fin.foldl N (negaStepW x y k) 0

theorem negaStepW_lt {N : Nat} (x y : Vector UInt64 N) (k : Fin N) {s : UInt64}
    (hs : s.toNat < P) (i : Fin N) : (negaStepW x y k s i).toNat < P := by
  unfold negaStepW
  split
  · exact addmod_lt _ _ hs (mulmod_lt _ _)
  · exact submod_lt _ _ hs (mulmod_lt _ _)

theorem negaCoeffW_lt {N : Nat} (x y : Vector UInt64 N) (k : Fin N) :
    (negaCoeffW x y k).toNat < P := by
  unfold negaCoeffW
  refine foldl_rel (R := fun (u : UInt64) (_ : Unit) => u.toNat < P) _ (fun _ _ => ()) ?_ 0 ()
    (by decide)
  intro u _ i hu
  exact negaStepW_lt x y k hu i

end ProtogaLattice.Exec.Native
