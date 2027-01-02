import ProtogaLattice.Proofs.Accumulation.Hash.SystematicConsistency

/-!
# The verifier's cost of the weight tables, in multiplications

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 2.

A verifier that checks a linear form in the coefficients `c` in the clear evaluates the form's
weights as a table of `k` entries. This file gives a program for each table and counts its
multiplications.

## The count

`Counted α` is a value with the number of field multiplications that produced it. The only
operation with a cost is `Counted.mul`, one multiplication. Additions, subtractions and the
constants `0` and `1` are free. A program is written with `Counted.mul` for each product, so its
`muls` is its number of multiplications. The programs are over any commutative ring: with `g`
and the point in a subfield, every product is in the subfield.

## The programs

* `zipMulC`, `prodC`, `sqChainC`, `powersC`: the entrywise product of two lists, the product of
  a list, the squarings `g, g^2, g^4, …`, and the powers `a, a γ, a γ^2, …`.
* `weightTableC g ρ k`: the table `m ↦ powerWeight g ρ m` for `m < k`
  (`weightTableC_val`). It keeps `z_a = ρ_a · g^(m · 2^a)`, multiplies each `z_a` by `g^(2^a)`
  to step `m`, and multiplies the `κ` factors `1 − ρ_a + z_a`. For `κ ≥ 1` factors it takes
  `(κ − 1) + (k − 1) · (2 κ − 1)` multiplications (`weightTableC_muls`).
* `spotTableC γ xs k`: the table `m ↦ ∑_i γ^i · x_i^m` for `m < k` (`spotTableC_val`). It keeps
  `u_i = γ^i · x_i^m` and multiplies each by `x_i` to step `m`. For `t` points it takes
  `(t − 1) + (k − 1) · t` multiplications (`spotTableC_muls`).
* `pointC`: the point `g^p` of a position from the squarings of `g`, one multiplication for each
  set bit of `p` (`pointC_val`, `pointC_muls_le`).

## The counts at `k = 2^21`

* `weightTable_muls_21`: the consistency table at a point of `21` coordinates takes `85 983 211`
  multiplications.
* `weightTable_muls_25`: the evaluation claim's table at a point of `25` coordinates takes
  `102 760 423`.
* `spotTable_muls_132`, `spotTable_muls_140`: the spot check's table takes `276 824 063`
  multiplications at `t = 132` and `293 601 279` at `t = 140`.
-/

universe u

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset

/-- A value with the number of multiplications that produced it. -/
structure Counted (α : Type u) where
  val : α
  muls : ℕ

namespace Counted

variable {α β : Type u}

instance : Monad Counted where
  pure a := ⟨a, 0⟩
  bind x f := ⟨(f x.val).val, x.muls + (f x.val).muls⟩

@[simp] theorem pure_val (a : α) : (pure a : Counted α).val = a := rfl

@[simp] theorem pure_muls (a : α) : (pure a : Counted α).muls = 0 := rfl

@[simp] theorem bind_val (x : Counted α) (f : α → Counted β) :
    (x >>= f).val = (f x.val).val := rfl

@[simp] theorem bind_muls (x : Counted α) (f : α → Counted β) :
    (x >>= f).muls = x.muls + (f x.val).muls := rfl

/-- One multiplication. -/
def mul {K : Type u} [Mul K] (x y : K) : Counted K := ⟨x * y, 1⟩

@[simp] theorem mul_val {K : Type u} [Mul K] (x y : K) : (mul x y).val = x * y := rfl

@[simp] theorem mul_muls {K : Type u} [Mul K] (x y : K) : (mul x y).muls = 1 := rfl

end Counted

variable {K : Type u} [CommRing K]

/-! ## The building blocks -/

theorem map_range_succ {α : Type*} (f : ℕ → α) (n : ℕ) :
    (List.range (n + 1)).map f = f 0 :: (List.range n).map fun i => f (i + 1) := by
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]
  rfl

/-- The entrywise product of two lists. -/
def zipMulC : List K → List K → Counted (List K)
  | x :: xs, y :: ys => do
      let h ← Counted.mul x y
      let r ← zipMulC xs ys
      pure (h :: r)
  | [], _ => pure []
  | _ :: _, [] => pure []

theorem zipMulC_val (xs ys : List K) : (zipMulC xs ys).val = List.zipWith (· * ·) xs ys := by
  induction xs generalizing ys with
  | nil => rfl
  | cons x xs ih => cases ys with
    | nil => rfl
    | cons y ys => simp [zipMulC, ih]

theorem zipMulC_muls (xs ys : List K) :
    (zipMulC xs ys).muls = min xs.length ys.length := by
  induction xs generalizing ys with
  | nil => simp [zipMulC]
  | cons x xs ih => cases ys with
    | nil => simp [zipMulC]
    | cons y ys =>
        simp only [zipMulC, Counted.bind_muls, Counted.mul_muls, Counted.pure_muls, ih,
          List.length_cons]
        omega

/-- The product of a list, with one multiplication fewer than its entries. -/
def prodC : List K → Counted K
  | [] => pure 1
  | [x] => pure x
  | x :: y :: r => do
      let p ← prodC (y :: r)
      Counted.mul x p

theorem prodC_val : ∀ l : List K, (prodC l).val = l.prod
  | [] => rfl
  | [x] => by simp [prodC]
  | x :: y :: r => by
      simp only [prodC, Counted.bind_val, Counted.mul_val, prodC_val (y :: r), List.prod_cons]

theorem prodC_muls : ∀ l : List K, (prodC l).muls = l.length - 1
  | [] => rfl
  | [x] => rfl
  | x :: y :: r => by
      simp only [prodC, Counted.bind_muls, Counted.mul_muls, prodC_muls (y :: r),
        List.length_cons]
      omega

/-- The squarings `g, g^2, g^4, …`: `n` entries with `n − 1` multiplications. -/
def sqChainC : ℕ → K → Counted (List K)
  | 0, _ => pure []
  | 1, g => pure [g]
  | n + 2, g => do
      let s ← Counted.mul g g
      let r ← sqChainC (n + 1) s
      pure (g :: r)

/-- The squarings of `g` as a list. -/
def sqChain (g : K) (n : ℕ) : List K :=
  (List.range n).map fun a => g ^ 2 ^ a

theorem sqChain_succ (g : K) (n : ℕ) : sqChain g (n + 1) = g :: sqChain (g * g) n := by
  rw [sqChain, map_range_succ]
  refine congrArg₂ List.cons (by rw [pow_zero, pow_one]) (List.map_congr_left fun a _ => ?_)
  rw [pow_succ', pow_mul, pow_two]

theorem sqChain_length (g : K) (n : ℕ) : (sqChain g n).length = n := by
  simp [sqChain]

theorem sqChainC_val : ∀ (n : ℕ) (g : K), (sqChainC n g).val = sqChain g n
  | 0, _ => rfl
  | 1, g => by simp [sqChainC, sqChain]
  | n + 2, g => by
      simp only [sqChainC, Counted.bind_val, Counted.mul_val, Counted.pure_val,
        sqChainC_val (n + 1), sqChain_succ g (n + 1)]

theorem sqChainC_muls : ∀ (n : ℕ) (g : K), (sqChainC n g).muls = n - 1
  | 0, _ => rfl
  | 1, _ => rfl
  | n + 2, g => by
      simp only [sqChainC, Counted.bind_muls, Counted.mul_muls, Counted.pure_muls,
        sqChainC_muls (n + 1)]
      omega

/-- The powers `a, a γ, a γ^2, …`: `n` entries with `n − 1` multiplications. -/
def powersC (γ : K) : ℕ → K → Counted (List K)
  | 0, _ => pure []
  | 1, a => pure [a]
  | n + 2, a => do
      let b ← Counted.mul a γ
      let r ← powersC γ (n + 1) b
      pure (a :: r)

theorem powersC_val (γ : K) : ∀ (n : ℕ) (a : K),
    (powersC γ n a).val = (List.range n).map fun i => a * γ ^ i
  | 0, _ => rfl
  | 1, a => by simp [powersC]
  | n + 2, a => by
      simp only [powersC, Counted.bind_val, Counted.mul_val, Counted.pure_val,
        powersC_val γ (n + 1)]
      rw [map_range_succ (fun i => a * γ ^ i) (n + 1)]
      refine congrArg₂ List.cons (by rw [pow_zero, mul_one]) (List.map_congr_left fun i _ => ?_)
      rw [pow_succ']
      ring

theorem powersC_muls (γ : K) : ∀ (n : ℕ) (a : K), (powersC γ n a).muls = n - 1
  | 0, _ => rfl
  | 1, _ => rfl
  | n + 2, a => by
      simp only [powersC, Counted.bind_muls, Counted.mul_muls, Counted.pure_muls,
        powersC_muls γ (n + 1)]
      omega

/-! ## The product weights as a table -/

/-- The product weight of the exponent `m`, from the point `ρ` and the bases `G`:
`∏_a (1 − ρ_a + ρ_a · G_a^m)`. -/
def weightEntry (ρ G : List K) (m : ℕ) : K :=
  (List.zipWith (fun r y => 1 - r + r * y ^ m) ρ G).prod

theorem zipWith_mul_step (ρ G : List K) (m : ℕ) :
    List.zipWith (· * ·) (List.zipWith (fun r y => r * y ^ m) ρ G) G =
      List.zipWith (fun r y => r * y ^ (m + 1)) ρ G := by
  induction ρ generalizing G with
  | nil => rfl
  | cons r ρ ih => cases G with
    | nil => rfl
    | cons y G => simp [ih, pow_succ, mul_assoc]

theorem zipWith_affine_step (ρ G : List K) (m : ℕ) :
    List.zipWith (fun r x => 1 - r + x) ρ (List.zipWith (fun r y => r * y ^ m) ρ G) =
      List.zipWith (fun r y => 1 - r + r * y ^ m) ρ G := by
  induction ρ generalizing G with
  | nil => rfl
  | cons r ρ ih => cases G with
    | nil => rfl
    | cons y G => simp [ih]

theorem zipWith_left {α β : Type*} {ρ : List α} {G : List β} (h : ρ.length ≤ G.length) :
    List.zipWith (fun r _ => r) ρ G = ρ := by
  induction ρ generalizing G with
  | nil => rfl
  | cons r ρ ih => cases G with
    | nil => simp at h
    | cons y G => simp [ih (Nat.le_of_succ_le_succ h)]

theorem zipWith_pow_zero {ρ G : List K} (h : ρ.length ≤ G.length) :
    List.zipWith (fun r y => r * y ^ 0) ρ G = ρ := by
  simp only [pow_zero, mul_one]
  exact zipWith_left h

theorem prod_zipWith_one (ρ G : List K) : (List.zipWith (fun _ _ => (1 : K)) ρ G).prod = 1 := by
  induction ρ generalizing G with
  | nil => rfl
  | cons r ρ ih => cases G with
    | nil => rfl
    | cons y G => simp [ih]

theorem weightEntry_zero (ρ G : List K) : weightEntry ρ G 0 = 1 := by
  simp only [weightEntry, pow_zero, mul_one, sub_add_cancel]
  exact prod_zipWith_one ρ G

/-- The entries after `m` of the table: `z` holds `ρ_a · G_a^m`. -/
def weightLoopC (ρ G : List K) : ℕ → List K → Counted (List K)
  | 0, _ => pure []
  | n + 1, z => do
      let z' ← zipMulC z G
      let e ← prodC (List.zipWith (fun r x => 1 - r + x) ρ z')
      let rest ← weightLoopC ρ G n z'
      pure (e :: rest)

theorem weightLoopC_val (ρ G : List K) : ∀ (n m : ℕ),
    (weightLoopC ρ G n (List.zipWith (fun r y => r * y ^ m) ρ G)).val =
      (List.range n).map fun i => weightEntry ρ G (m + 1 + i)
  | 0, _ => rfl
  | n + 1, m => by
      simp only [weightLoopC, Counted.bind_val, Counted.pure_val, zipMulC_val, prodC_val,
        zipWith_mul_step, zipWith_affine_step, weightLoopC_val ρ G n (m + 1)]
      rw [map_range_succ (fun i => weightEntry ρ G (m + 1 + i)) n]
      exact congrArg₂ List.cons rfl (List.map_congr_left fun i _ =>
        congrArg (weightEntry ρ G) (Nat.add_right_comm (m + 1) 1 i))

theorem weightLoopC_muls {ρ G : List K} {κ : ℕ} (hρ : ρ.length = κ) (hG : G.length = κ) :
    ∀ (n : ℕ) (z : List K), z.length = κ → (weightLoopC ρ G n z).muls = n * (κ + (κ - 1))
  | 0, _, _ => by simp [weightLoopC]
  | n + 1, z, hz => by
      have hz' : (List.zipWith (· * ·) z G).length = κ := by simp [hz, hG]
      simp only [weightLoopC, Counted.bind_muls, Counted.pure_muls, zipMulC_val, zipMulC_muls,
        prodC_muls, weightLoopC_muls hρ hG n _ hz', List.length_zipWith, hρ, hG, hz, min_self,
        add_zero]
      ring

/-- **The table of the product weights**: the entries `powerWeight g ρ m` for `m < k`. -/
def weightTableC (g : K) (ρ : List K) : ℕ → Counted (List K)
  | 0 => pure []
  | n + 1 => do
      let G ← sqChainC ρ.length g
      let rest ← weightLoopC ρ G n ρ
      pure (1 :: rest)

theorem weightTableC_val_list (g : K) (ρ : List K) (k : ℕ) :
    (weightTableC g ρ k).val = (List.range k).map (weightEntry ρ (sqChain g ρ.length)) := by
  cases k with
  | zero => rfl
  | succ n =>
      have h := weightLoopC_val ρ (sqChain g ρ.length) n 0
      rw [zipWith_pow_zero (sqChain_length g ρ.length).ge] at h
      simp only [weightTableC, Counted.bind_val, Counted.pure_val, sqChainC_val, h]
      rw [map_range_succ (weightEntry ρ (sqChain g ρ.length)) n, weightEntry_zero]
      exact congrArg₂ List.cons rfl (List.map_congr_left fun i _ =>
        congrArg (weightEntry ρ _) (Nat.add_comm (0 + 1) i))

/-- **The count for the table of the product weights**: `κ − 1` squarings, then for each entry
after the first `κ` multiplications to step the exponent and `κ − 1` for the product. -/
theorem weightTableC_muls (g : K) (ρ : List K) (k : ℕ) :
    (weightTableC g ρ k).muls =
      (if k = 0 then 0 else ρ.length - 1) + (k - 1) * (ρ.length + (ρ.length - 1)) := by
  cases k with
  | zero => simp [weightTableC]
  | succ n =>
      simp only [weightTableC, Counted.bind_muls, Counted.pure_muls, sqChainC_val,
        sqChainC_muls, weightLoopC_muls rfl (sqChain_length g ρ.length) n ρ rfl, add_zero,
        Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]

theorem weightEntry_ofFn {K : Type u} [Field K] {κ : ℕ} (g : K) (ρ : Fin κ → K) (m : ℕ) :
    weightEntry (List.ofFn ρ) (sqChain g κ) m = powerWeight g ρ m := by
  rw [weightEntry, sqChain, ← List.map_coe_finRange_eq_range, List.map_map, List.ofFn_eq_map,
    List.zipWith_map, List.zipWith_self, powerWeight, Fin.prod_univ_def]
  refine congrArg List.prod (List.map_congr_left fun a _ => ?_)
  simp only [Function.comp, ← pow_mul, mul_comm m]

/-- The program computes the table `m ↦ powerWeight g ρ m`. -/
theorem weightTableC_val {K : Type u} [Field K] {κ : ℕ} (g : K) (ρ : Fin κ → K) (k : ℕ) :
    (weightTableC g (List.ofFn ρ) k).val = (List.range k).map (powerWeight g ρ) := by
  rw [weightTableC_val_list, List.length_ofFn]
  exact List.map_congr_left fun m _ => weightEntry_ofFn g ρ m

/-- The count at a point of `κ ≥ 1` coordinates and `k ≥ 1` entries. -/
theorem weightTableC_muls_ofFn {κ : ℕ} (g : K) (ρ : Fin κ → K) {k : ℕ} (hκ : 0 < κ)
    (hk : 0 < k) :
    (weightTableC g (List.ofFn ρ) k).muls = (κ - 1) + (k - 1) * (2 * κ - 1) := by
  rw [weightTableC_muls, List.length_ofFn, ite_eq_right hk.ne',
    show κ + (κ - 1) = 2 * κ - 1 by omega]

/-! ## The spot check's weights as a table -/

/-- The spot check's weight of the exponent `m`: `∑_i cs_i · xs_i^m`. -/
def spotEntry (cs xs : List K) (m : ℕ) : K :=
  (List.zipWith (fun c x => c * x ^ m) cs xs).sum

/-- The entries after `m` of the table: `u` holds `cs_i · xs_i^m`. -/
def spotLoopC (xs : List K) : ℕ → List K → Counted (List K)
  | 0, _ => pure []
  | n + 1, u => do
      let u' ← zipMulC u xs
      let rest ← spotLoopC xs n u'
      pure (u'.sum :: rest)

theorem spotLoopC_val (cs xs : List K) : ∀ (n m : ℕ),
    (spotLoopC xs n (List.zipWith (fun c x => c * x ^ m) cs xs)).val =
      (List.range n).map fun i => spotEntry cs xs (m + 1 + i)
  | 0, _ => rfl
  | n + 1, m => by
      simp only [spotLoopC, Counted.bind_val, Counted.pure_val, zipMulC_val, zipWith_mul_step,
        spotLoopC_val cs xs n (m + 1)]
      rw [map_range_succ (fun i => spotEntry cs xs (m + 1 + i)) n]
      exact congrArg₂ List.cons rfl (List.map_congr_left fun i _ =>
        congrArg (spotEntry cs xs) (Nat.add_right_comm (m + 1) 1 i))

theorem spotLoopC_muls {xs : List K} {t : ℕ} (hx : xs.length = t) :
    ∀ (n : ℕ) (u : List K), u.length = t → (spotLoopC xs n u).muls = n * t
  | 0, _, _ => by simp [spotLoopC]
  | n + 1, u, hu => by
      have hu' : (List.zipWith (· * ·) u xs).length = t := by simp [hu, hx]
      simp only [spotLoopC, Counted.bind_muls, Counted.pure_muls, zipMulC_val, zipMulC_muls,
        spotLoopC_muls hx n _ hu', hx, hu, min_self, add_zero]
      ring

/-- **The table of the spot check's weights**: the entries `∑_i γ^i · x_i^m` for `m < k`. -/
def spotTableC (γ : K) (xs : List K) : ℕ → Counted (List K)
  | 0 => pure []
  | n + 1 => do
      let u ← powersC γ xs.length 1
      let rest ← spotLoopC xs n u
      pure (u.sum :: rest)

/-- The powers of `γ` as a list. -/
def powerList (γ : K) (t : ℕ) : List K :=
  (List.range t).map fun i => γ ^ i

theorem spotTableC_val_list (γ : K) (xs : List K) (k : ℕ) :
    (spotTableC γ xs k).val = (List.range k).map (spotEntry (powerList γ xs.length) xs) := by
  have hp : (powersC γ xs.length 1).val = powerList γ xs.length := by
    rw [powersC_val, powerList]
    exact List.map_congr_left fun i _ => one_mul _
  cases k with
  | zero => rfl
  | succ n =>
      have hlen : (powerList γ xs.length).length ≤ xs.length := by simp [powerList]
      have h := spotLoopC_val (powerList γ xs.length) xs n 0
      rw [zipWith_pow_zero hlen] at h
      simp only [spotTableC, Counted.bind_val, Counted.pure_val, hp, h]
      rw [map_range_succ (spotEntry (powerList γ xs.length) xs) n]
      exact congrArg₂ List.cons (by rw [spotEntry, zipWith_pow_zero hlen])
        (List.map_congr_left fun i _ => congrArg (spotEntry _ xs) (Nat.add_comm (0 + 1) i))

/-- **The count for the table of the spot check's weights**: `t − 1` multiplications for the
powers of `γ`, then `t` for each entry after the first. -/
theorem spotTableC_muls (γ : K) (xs : List K) (k : ℕ) :
    (spotTableC γ xs k).muls = (if k = 0 then 0 else xs.length - 1) + (k - 1) * xs.length := by
  cases k with
  | zero => simp [spotTableC]
  | succ n =>
      have hlen : (powersC γ xs.length 1).val.length = xs.length := by simp [powersC_val]
      simp only [spotTableC, Counted.bind_muls, Counted.pure_muls, powersC_muls,
        spotLoopC_muls rfl n _ hlen, add_zero, Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]

theorem spotEntry_ofFn {t : ℕ} (γ : K) (x : Fin t → K) (m : ℕ) :
    spotEntry (powerList γ t) (List.ofFn x) m = ∑ i : Fin t, γ ^ (i : ℕ) * x i ^ m := by
  rw [spotEntry, powerList, ← List.map_coe_finRange_eq_range, List.map_map, List.ofFn_eq_map,
    List.zipWith_map, List.zipWith_self, Fin.sum_univ_def]
  rfl

/-- The program computes the table `m ↦ ∑_i γ^i · x_i^m`, the weights of
`spot_coeffs_eq_sum` with `x_i = g^(pos i)`. -/
theorem spotTableC_val {t : ℕ} (γ : K) (x : Fin t → K) (k : ℕ) :
    (spotTableC γ (List.ofFn x) k).val =
      (List.range k).map fun m => ∑ i : Fin t, γ ^ (i : ℕ) * x i ^ m := by
  rw [spotTableC_val_list, List.length_ofFn]
  exact List.map_congr_left fun m _ => spotEntry_ofFn γ x m

/-- The count at `t ≥ 1` points and `k ≥ 1` entries. -/
theorem spotTableC_muls_ofFn {t : ℕ} (γ : K) (x : Fin t → K) {k : ℕ} (hk : 0 < k) :
    (spotTableC γ (List.ofFn x) k).muls = (t - 1) + (k - 1) * t := by
  rw [spotTableC_muls, List.length_ofFn, ite_eq_right hk.ne']

/-! ## The point of a position -/

/-- The product of the bases whose bit is set, one multiplication for each. -/
def selectProdC : List Bool → List K → K → Counted K
  | true :: bs, y :: ys, acc => do
      let a ← Counted.mul acc y
      selectProdC bs ys a
  | false :: bs, _ :: ys, acc => selectProdC bs ys acc
  | [], _, acc => pure acc
  | _ :: _, [], acc => pure acc

theorem selectProdC_val : ∀ (bs : List Bool) (ys : List K) (acc : K),
    (selectProdC bs ys acc).val =
      acc * (List.zipWith (fun b y => if b then y else 1) bs ys).prod
  | [], _, acc => by simp [selectProdC]
  | _ :: _, [], acc => by simp [selectProdC]
  | true :: bs, y :: ys, acc => by
      simp [selectProdC, selectProdC_val bs ys, mul_assoc]
  | false :: bs, y :: ys, acc => by
      simp [selectProdC, selectProdC_val bs ys]

theorem selectProdC_muls_le : ∀ (bs : List Bool) (ys : List K) (acc : K),
    (selectProdC bs ys acc).muls ≤ bs.length
  | [], _, acc => by simp [selectProdC]
  | _ :: _, [], acc => by simp [selectProdC]
  | true :: bs, y :: ys, acc => by
      have h := selectProdC_muls_le bs ys (acc * y)
      simp only [selectProdC, Counted.bind_muls, Counted.mul_muls, Counted.mul_val,
        List.length_cons]
      omega
  | false :: bs, y :: ys, acc => by
      have h := selectProdC_muls_le bs ys acc
      simp only [selectProdC, List.length_cons]
      omega

/-- **The point of a position** from the squarings of `g`. -/
def pointC (bits : List Bool) (G : List K) : Counted K :=
  selectProdC bits G 1

theorem pointC_val {ν : ℕ} (g : K) (b : Fin ν → Bool) :
    (pointC (List.ofFn b) (sqChain g ν)).val = g ^ (Exec.binEquiv ν b : ℕ) := by
  rw [pointC, selectProdC_val, one_mul, sqChain, ← List.map_coe_finRange_eq_range,
    List.map_map, List.ofFn_eq_map, List.zipWith_map, List.zipWith_self, Exec.val_binEquiv,
    ← Finset.prod_pow_eq_pow_sum, Fin.prod_univ_def]
  refine congrArg List.prod (List.map_congr_left fun a _ => ?_)
  cases b a <;> simp

theorem pointC_muls_le {ν : ℕ} (b : Fin ν → Bool) (G : List K) :
    (pointC (List.ofFn b) G).muls ≤ ν :=
  (selectProdC_muls_le _ _ _).trans_eq (List.length_ofFn)

/-! ## The counts at `k = 2^21` -/

/-- The consistency table at a point of 21 coordinates. -/
theorem weightTable_muls_21 (g : K) (ρ : Fin 21 → K) :
    (weightTableC g (List.ofFn ρ) (2 ^ 21)).muls = 85983211 := by
  rw [weightTableC_muls_ofFn g ρ (by norm_num) (by norm_num)]
  norm_num

/-- The evaluation claim's table at a point of 25 coordinates. -/
theorem weightTable_muls_25 (g : K) (α : Fin 25 → K) :
    (weightTableC g (List.ofFn α) (2 ^ 21)).muls = 102760423 := by
  rw [weightTableC_muls_ofFn g α (by norm_num) (by norm_num)]
  norm_num

/-- The spot check's table at 132 positions. -/
theorem spotTable_muls_132 (γ : K) (x : Fin 132 → K) :
    (spotTableC γ (List.ofFn x) (2 ^ 21)).muls = 276824063 := by
  rw [spotTableC_muls_ofFn γ x (by norm_num)]
  norm_num

/-- The spot check's table at 140 positions. -/
theorem spotTable_muls_140 (γ : K) (x : Fin 140 → K) :
    (spotTableC γ (List.ofFn x) (2 ^ 21)).muls = 293601279 := by
  rw [spotTableC_muls_ofFn γ x (by norm_num)]
  norm_num

end ProtogaLattice.Protocols.HashAccumulation
