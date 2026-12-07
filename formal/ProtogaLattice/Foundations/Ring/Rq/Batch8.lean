import ProtogaLattice.Foundations.Ring.Rq.Orbit63

/-!
# Eight-column prepared evaluation batches

A batch accumulates eight consecutive pointwise products, then merges its low word and carry
into the running slot. The last batch contains the remaining columns. The result connects to
`Orbit63.masked_commit`; the accumulator bounds apply to canonical field-word products.
-/

namespace ProtogaLattice.Exec.Batch8

open Orbit63
open Prepared (wordDot)

/-- Reading one key column for both masked operands gives the two independent dot accumulators. -/
theorem paired_products (cols : List (ℕ × ℕ × ℕ)) (l r : ℕ × ℕ) :
    cols.foldl (fun (s : (ℕ × ℕ) × (ℕ × ℕ)) c =>
      (lazyStep s.1 (c.1 * c.2.1), lazyStep s.2 (c.1 * c.2.2))) (l, r) =
    (cols.foldl (fun s c => lazyStep s (c.1 * c.2.1)) l,
     cols.foldl (fun s c => lazyStep s (c.1 * c.2.2)) r) := by
  induction cols generalizing l r with
  | nil => rfl
  | cons c cols ih => exact ih _ _

def chunks : ℕ → List ℕ → List (List ℕ)
  | 0, xs => [xs]
  | n + 1, xs => xs.take 8 :: chunks n (xs.drop 8)

def merge (s : ℕ × ℕ) (xs : List ℕ) : ℕ × ℕ :=
  let t := xs.foldl lazyStep (0, 0)
  ((s.1 + t.1) % 2 ^ 128, s.2 + t.2 + (s.1 + t.1) / 2 ^ 128)

def batch (xs : List ℕ) : ℕ × ℕ :=
  (chunks (xs.length / 8) xs).foldl merge (0, 0)

theorem chunks_flatten (n : ℕ) (xs : List ℕ) : (chunks n xs).flatten = xs := by
  induction n generalizing xs with
  | zero => simp [chunks]
  | succ n ih => simp [chunks, ih, List.take_append_drop]

theorem merge_eq (s : ℕ × ℕ) (hs : s.1 < 2 ^ 128) (xs : List ℕ) :
    merge s xs = xs.foldl lazyStep s := lazy_tile s hs xs

theorem merge_chunks (xss : List (List ℕ)) (s : ℕ × ℕ) (hs : s.1 < 2 ^ 128) :
    xss.foldl merge s = xss.flatten.foldl lazyStep s := by
  induction xss generalizing s with
  | nil => rfl
  | cons xs xss ih =>
    simp only [List.foldl_cons, List.flatten_cons, List.foldl_append]
    rw [merge_eq s hs xs]
    exact ih _ (lazy_fst_lt xs hs)

theorem batch_eq (xs : List ℕ) : batch xs = xs.foldl lazyStep (0, 0) := by
  rw [batch, merge_chunks _ _ (by decide), chunks_flatten]

theorem fold_high_le (xs : List ℕ) (s : ℕ × ℕ) (hs : s.1 < 2 ^ 128)
    (hx : ∀ x ∈ xs, x < 2 ^ 128) : (xs.foldl lazyStep s).2 ≤ s.2 + xs.length := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih =>
    have hc := lazyStep_wrap hs (hx x (by simp))
    have hl : (lazyStep s x).1 < 2 ^ 128 := Nat.mod_lt _ (by positivity)
    have ht : ∀ y ∈ xs, y < 2 ^ 128 := fun y hy => hx y (by simp [hy])
    have h := ih (lazyStep s x) hl ht
    simp only [List.foldl_cons, List.length_cons, lazyStep] at h ⊢
    omega

theorem merge_bounds (s : ℕ × ℕ) (hs : s.1 < 2 ^ 128) (hhi : s.2 ≤ 2 ^ 49)
    (xs : List ℕ) (hlen : xs.length ≤ 8) (hx : ∀ x ∈ xs, x < 2 ^ 128) :
    let t := xs.foldl lazyStep (0, 0)
    t.1 < 2 ^ 128 ∧ t.2 ≤ 8 ∧ (s.1 + t.1) / 2 ^ 128 ≤ 1 ∧
    t.2 + (s.1 + t.1) / 2 ^ 128 < 2 ^ 64 ∧
    (merge s xs).2 < 2 ^ 64 := by
  dsimp only
  have hl := lazy_fst_lt xs (s := (0, 0)) (by decide)
  have hh := fold_high_le xs (0, 0) (by decide) hx
  have hc := lazyStep_wrap hs hl
  simp only [merge]
  constructor
  · exact hl
  constructor
  · omega
  constructor
  · exact hc
  constructor <;> omega


theorem chunks_bounded (n : ℕ) (xs : List ℕ) (h : xs.length < 8 * (n + 1)) :
    ∀ ys ∈ chunks n xs, ys.length ≤ 8 := by
  induction n generalizing xs with
  | zero => simpa [chunks] using Nat.le_of_lt h
  | succ n ih =>
    intro ys hy
    simp only [chunks, List.mem_cons] at hy
    rcases hy with rfl | hy
    · simp only [List.length_take]; omega
    · apply ih (xs.drop 8) _ ys hy
      simp only [List.length_drop]
      omega



theorem full_chunks (n : ℕ) (xs : List ℕ) (h : 8 * n ≤ xs.length) :
    ∀ ys ∈ (chunks n xs).take n, ys.length = 8 := by
  induction n generalizing xs with
  | zero => simp
  | succ n ih =>
    intro ys hy
    simp only [chunks, List.take_succ_cons, List.mem_cons] at hy
    rcases hy with rfl | hy
    · simp only [List.length_take]; omega
    · apply ih (xs.drop 8) _ ys hy
      simp only [List.length_drop]
      omega

theorem scheduled_full_chunks (xs : List ℕ) :
    ∀ ys ∈ (chunks (xs.length / 8) xs).take (xs.length / 8), ys.length = 8 := by
  apply full_chunks
  have h := Nat.mod_add_div xs.length 8
  omega

theorem chunks_last (n : ℕ) (xs : List ℕ) :
    (chunks n xs).getLast? = some (xs.drop (8 * n)) := by
  induction n generalizing xs with
  | zero => simp [chunks]
  | succ n ih =>
    simp only [chunks, List.getLast?_cons, ih, Option.getD_some, List.drop_drop]
    congr 2; omega

theorem scheduled_tail (xs : List ℕ) :
    (chunks (xs.length / 8) xs).getLast? = some (xs.drop (8 * (xs.length / 8))) ∧
      (xs.drop (8 * (xs.length / 8))).length < 8 := by
  refine ⟨chunks_last _ _, ?_⟩
  simp only [List.length_drop]
  have h := Nat.mod_lt xs.length (by decide : 0 < 8)
  have he := Nat.mod_add_div xs.length 8
  omega

theorem scheduled_chunks_bounded (xs : List ℕ) :
    ∀ ys ∈ chunks (xs.length / 8) xs, ys.length ≤ 8 := by
  apply chunks_bounded
  have h := Nat.mod_lt xs.length (by decide : 0 < 8)
  have he := Nat.mod_add_div xs.length 8
  omega


theorem word_product_lt (a b : F) : a.val * b.val < 2 ^ 128 := by
  have ha := ZMod.val_lt a
  have hb := ZMod.val_lt b
  exact lt_of_le_of_lt (Nat.mul_le_mul ha.le hb.le) (by decide)

theorem point_products_lt {n : ℕ} (a b : Fin n → F) :
    ∀ x ∈ List.ofFn (fun i => (a i).val * (b i).val), x < 2 ^ 128 := by
  intro x hx
  simp only [List.mem_ofFn] at hx
  obtain ⟨i, rfl⟩ := hx
  exact word_product_lt (a i) (b i)

theorem prefix_bounds {n : ℕ} (a b : Fin n → F) (hn : n ≤ 2 ^ 49) (p : ℕ) :
    let xs := (List.ofFn fun i => (a i).val * (b i).val).take p
    (xs.foldl lazyStep (0, 0)).1 < 2 ^ 128 ∧ (xs.foldl lazyStep (0, 0)).2 ≤ 2 ^ 49 := by
  dsimp only
  refine ⟨lazy_fst_lt _ (by decide), ?_⟩
  have hx := point_products_lt a b
  have h := fold_high_le ((List.ofFn fun i => (a i).val * (b i).val).take p) (0, 0) (by decide)
    (fun x hm => hx x (List.mem_of_mem_take hm))
  simp only [List.length_take, List.length_ofFn] at h
  omega

def batchWordDot {n : ℕ} (a b : Fin n → F) : F :=
  let xs := List.ofFn fun i => (a i).val * (b i).val
  let (lo, hi) := batch xs
  toZ (Fin.ofNat Params.v1Modulus (lo % 2 ^ 64 + 59 * (lo / 2 ^ 64) + 59 ^ 2 * hi))

theorem batchWordDot_eq {n : ℕ} (a b : Fin n → F) : batchWordDot a b = wordDot a b := by
  simp only [batchWordDot, wordDot, batch_eq]

noncomputable def batchSlot {n : ℕ} (x y : Fin n → ℕ → F) (k : ℕ) : F :=
  if k < 63 then
    wordDot (fun j : Fin 63 => batchWordDot (fun c => sample (x c) j) (fun c => sample (y c) j))
      (fun j => orbitDescending j (63 - k) * (orbitDenominator j * scale j ^ 2) ^ (Params.v1Modulus - 2))
  else 0

theorem batchSlot_eq {n : ℕ} (x y : Fin n → ℕ → F) (k : ℕ) : batchSlot x y k = slot x y k := by
  simp only [batchSlot, slot, batchWordDot_eq]

noncomputable def batchRow {n : ℕ} (a b : Fin n → RqC Params.v1Modulus 64) (k : Fin 64) : F :=
  let half σ := batchSlot (fun c => halveN 32 σ (zseq (a c))) (fun c => halveN 32 σ (zseq (b c)))
  crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
    (foldBack 32 (toZ crtR) (half (toZ crtR))) (foldBack 32 (-toZ crtR) (half (-toZ crtR))) k

theorem batchRow_eq {n : ℕ} (a b : Fin n → RqC Params.v1Modulus 64) (k : Fin 64) :
    batchRow a b k = row a b k := by
  have hs (x y : Fin n → ℕ → F) : batchSlot x y = slot x y := funext (batchSlot_eq x y)
  simp only [batchRow, row, hs]

theorem batch_masked_commit {κ n : ℕ} (A : Matrix (Fin κ) (Fin n) (RqC Params.v1Modulus 64))
    (w r : Fin n → RqC Params.v1Modulus 64) (i : Fin κ) (k : Fin 64) :
    batchRow (A i) (fun j => w j + r j) k - batchRow (A i) r k = (RqC.commit A w i).zcoeff k := by
  rw [batchRow_eq, batchRow_eq, masked_commit]

theorem batch_masked_prefix {κ p n : ℕ} (A : Matrix (Fin κ) (Fin (p + n)) (RqC Params.v1Modulus 64))
    (w r : Fin (p + n) → RqC Params.v1Modulus 64) (i : Fin κ) (k : Fin 64) :
    let part (v : Fin (p + n) → RqC Params.v1Modulus 64) :=
      batchRow (fun j : Fin p => A i (Fin.castAdd n j)) (fun j => v (Fin.castAdd n j)) k +
        (∑ j : Fin n, A i (Fin.natAdd p j) * v (Fin.natAdd p j)).zcoeff k
    part (w + r) - part r = (RqC.commit A w i).zcoeff k := by
  simpa only [batchRow_eq] using masked_prefix A w r i k

end ProtogaLattice.Exec.Batch8
