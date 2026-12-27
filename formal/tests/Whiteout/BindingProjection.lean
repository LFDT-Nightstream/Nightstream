import tests.Whiteout.LinearResponse

/-! # The Akita projection transpose at the registered create's fused point -/

namespace Whiteout.BindingProjection

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
open Finset
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus

private structure CoreStream where
  shake128 : Bytes → Fin 32 → UInt8
  chacha12 : (Fin 32 → UInt8) → ℕ → UInt8

-- akita-projection/src/kernels/chacha.rs, initial, permute and scalar.
private abbrev State := Vector UInt32 16

private def rotateLeft (x n : UInt32) : UInt32 := (x <<< n) ||| (x >>> (32 - n))

private def quarter (state : State) (a b c d : Fin 16) : State :=
  let u := state[a] + state[b]
  let z := rotateLeft (state[d] ^^^ u) 16
  let w := state[c] + z
  let v := rotateLeft (state[b] ^^^ w) 12
  let u := u + v
  let z := rotateLeft (z ^^^ u) 8
  let w := w + z
  let v := rotateLeft (v ^^^ w) 7
  (((state.set a.val u).set b.val v).set c.val w).set d.val z

private def doubleRound (s : State) : State :=
  let s := quarter s 0 4 8 12
  let s := quarter s 1 5 9 13
  let s := quarter s 2 6 10 14
  let s := quarter s 3 7 11 15
  let s := quarter s 0 5 10 15
  let s := quarter s 1 6 11 12
  let s := quarter s 2 7 8 13
  quarter s 3 4 9 14

private def keyWords (key : Fin 32 → UInt8) : Vector UInt32 8 :=
  Vector.ofFn fun i =>
    let j := 4 * i.val
    (key ⟨j,by omega⟩).toUInt32 ||| ((key ⟨j+1,by omega⟩).toUInt32 <<< 8) |||
      ((key ⟨j+2,by omega⟩).toUInt32 <<< 16) ||| ((key ⟨j+3,by omega⟩).toUInt32 <<< 24)

private def chachaByte (key : Fin 32 → UInt8) (offset : ℕ) : UInt8 :=
  let counter := offset / 64
  let initial : State := (#v[0x61707865,0x3320646e,0x79622d32,0x6b206574] : Vector UInt32 4) ++
    keyWords key ++
    #v[counter.toUInt32,(counter >>> 32).toUInt32,0,0]
  let state := (List.range 6).foldl (fun s _ => doubleRound s) initial
  let i : Fin 16 := ⟨offset%64/4,by omega⟩
  ((state[i] + initial[i]) >>> (8*(offset%4)).toUInt32).toUInt8

private def createStream : CoreStream where
  shake128 data :=
    let key := ProtogaLattice.Exec.shake128 data 32
    fun i => key.getD i.val 0
  chacha12 := chachaByte

private abbrev Tape := ℕ → UInt8

-- akita-zk-common/src/completion/mod.rs, seed_from_challenge_pair.
private def seedBytes (seed : Chunk 2) : Bytes :=
  (List.ofFn seed).flatMap fun x => wordBytes 8 x.re.val ++ wordBytes 8 x.im.val

-- akita-projection/src/core.rs, TernaryCore::layer_key.
private def tape (stream : CoreStream) (seed : Chunk 2) (layer out inp radix : ℕ) : Tape :=
  stream.chacha12 (stream.shake128 ("akita.projection.core.v2".toUTF8.toList ++
    seedBytes seed ++ [layer, 4, out, inp, radix].flatMap (wordBytes 8)))

noncomputable section

-- akita-projection/src/core.rs, selector_coefficient and SELECTOR_BASE3_INDEX.
private def bit (b : UInt8) (i : ℕ) : ℕ := if b.toNat.testBit i then 1 else 0

private def coefficient (b : UInt8) (i : ℕ) : ℤ :=
  (bit b (2*i) : ℤ) - bit b (2*i+1)

private theorem coefficient_cases (b : UInt8) (i : ℕ) :
    coefficient b i = -1 ∨ coefficient b i = 0 ∨ coefficient b i = 1 := by
  unfold coefficient bit
  split <;> split <;> norm_num

private def base3 (b : UInt8) : ℕ → ℕ :=
  Nat.rec (motive := fun _ => ℕ) 0 fun i acc =>
    acc + 3^i * (coefficient b i + 1).toNat

private theorem base3_lt (b : UInt8) (n : ℕ) : base3 b n < 3^n := by
  induction n with
  | zero => simp [base3]
  | succ n ih =>
    rw [show base3 b (n+1) = base3 b n + 3^n * (coefficient b n + 1).toNat from rfl,pow_succ]
    rcases coefficient_cases b n with h | h | h <;> rw [h] <;> norm_num <;> omega

-- akita-projection/src/transpose/selectors.rs, build_selector_lut.
private def selectorStep (w : ℕ → E) (i : ℕ) (prev : ℕ → E) (j : ℕ) : E :=
  let stride := 3^i
  if j < stride then prev j - w i
  else if j < 2 * stride then prev (j - stride)
  else prev (j - 2 * stride) + w i

private def lookup (w : ℕ → E) : ℕ → ℕ → E :=
  Nat.rec (motive := fun _ => ℕ → E) (fun _ => 0) (selectorStep w)

private theorem lookup_eq (w : ℕ → E) (b : UInt8) (n : ℕ) :
    lookup w n (base3 b n) = ∑ i ∈ range n, w i * (coefficient b i : E) := by
  induction n with
  | zero => simp [lookup]
  | succ n ih =>
    have h := base3_lt b n
    change selectorStep w n (lookup w n) (base3 b (n+1)) = _
    rw [show base3 b (n+1) = base3 b n + 3^n * (coefficient b n + 1).toNat from rfl,
      selectorStep,sum_range_succ]
    rcases coefficient_cases b n with hc | hc | hc <;> rw [hc] <;> norm_num
    · rw [ite_eq_left h,ih,sub_eq_add_neg]
    · rw [ite_eq_left (by omega),ih]
    · rw [ite_eq_right (by omega),ite_eq_right (by omega),show base3 b n + 3^n * 2 - 2 * 3^n = base3 b n by omega,ih]

private theorem chunks {R : Type} [AddCommMonoid R] (n m : ℕ) (f : ℕ → R) :
    ∑ i ∈ range (n*m), f i = ∑ r ∈ range n, ∑ j ∈ range m, f (r*m+j) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Nat.succ_mul,sum_range_add,ih,sum_range_succ]

private theorem padded_sum {R : Type} [AddCommMonoid R] {n m : ℕ} (h : n ≤ m) (f : ℕ → R) :
    ∑ i ∈ range m, (if i < n then f i else 0) = ∑ i ∈ range n, f i := by
  rw [← sum_range_add_sum_Ico _ h]
  rw [sum_eq_zero (s := Ico n m) (fun i hi => ite_eq_right (not_lt.mpr (mem_Ico.mp hi).1)),add_zero]
  exact sum_congr rfl fun i hi => ite_eq_left (mem_range.mp hi)

-- akita-projection/src/transpose/point.rs, stream_with_tail.
private def batches (rows : ℕ) (f : ℕ → ℕ) : ℕ :=
  ∑ b ∈ range ((rows+15)/16), ∑ r ∈ range 16, if b*16+r < rows then f (b*16+r) else 0

private theorem batches_eq (rows : ℕ) (f : ℕ → ℕ) :
    batches rows f = ∑ r ∈ range rows, f r := by
  rw [← padded_sum (m := (rows+15)/16*16) (by omega) f,chunks]
  rfl

-- akita-projection/src/transpose/selectors.rs, encode_q64 and reduce_limbs.
private def limbSum (n : ℕ) (f : ℕ → ℕ) := batches n f % 2^64

private def pairSum (n : ℕ) (f : ℕ → ZMod Q) : ZMod Q :=
  ((limbSum n (fun r => (f r).val % 2^32) +
    limbSum n (fun r => (f r).val / 2^32) * 2^32) % 2^128 : ℕ)

private def reduceLimbs (n : ℕ) (f : ℕ → E) : E :=
  (Fq2.coordEquiv (q := Q) (r := 2)).symm fun i =>
    pairSum n fun r => Fq2.coordEquiv (f r) i

private theorem limbSum_eq {n : ℕ} (hn : n ≤ 44) (f : ℕ → ℕ) (hf : ∀ r, f r < 2^32) :
    limbSum n f = ∑ r ∈ range n, f r := by
  rw [limbSum,batches_eq,Nat.mod_eq_of_lt]
  have bound := sum_le_card_nsmul (range n) (fun i => f i) (2^32) (fun r _ => (hf r).le)
  rw [card_range,smul_eq_mul] at bound
  omega

private theorem pairSum_eq {n : ℕ} (hn : n ≤ 44) (f : ℕ → ZMod Q) :
    pairSum n f = ∑ r ∈ range n, f r := by
  have small (r : ℕ) : (f r).val < 2^64 := (ZMod.val_lt _).trans (by decide)
  rw [pairSum,limbSum_eq hn _ (fun _ => Nat.mod_lt _ (by decide)),
    limbSum_eq hn _ (fun r => by have := small r; omega),
    sum_mul,← sum_add_distrib]
  simp only [Nat.mul_comm _ (2^32),Nat.mod_add_div]
  have bound := sum_le_card_nsmul (range n) (fun r => (f r).val) (2^64) (fun r _ => (small r).le)
  rw [card_range,smul_eq_mul] at bound
  rw [Nat.mod_eq_of_lt (by omega),Nat.cast_sum]
  simp only [ZMod.natCast_zmod_val]

private theorem reduceLimbs_eq {n : ℕ} (hn : n ≤ 44) (f : ℕ → E) :
    reduceLimbs n f = ∑ r ∈ range n, f r := by
  apply Fq2.coordEquiv.injective
  funext i
  rw [reduceLimbs,LinearEquiv.apply_symm_apply,pairSum_eq hn,map_sum,Finset.sum_apply]

private def blocks (n : ℕ) := (n+3)/4

private def pad {n : ℕ} (w : Chunk n) (i : ℕ) := if h : i < n then w ⟨i,h⟩ else 0

private def select {n : ℕ} (w : Chunk n) (r : ℕ) (b : UInt8) :=
  lookup (fun i => pad w (r*4+i)) 4 (base3 b 4)

private theorem select_eq {n : ℕ} (w : Chunk n) (bytes : Tape) :
    ∑ r ∈ range (blocks n), select w r (bytes r) =
      ∑ o, w o * (coefficient (bytes (o.val/4)) (o.val%4) : E) := by
  let f (i : ℕ) := pad w i * (coefficient (bytes (i/4)) (i%4) : E)
  have hpad : ∑ i ∈ range (blocks n * 4), f i =
      ∑ o, w o * (coefficient (bytes (o.val/4)) (o.val%4) : E) := by
    rw [← sum_range_add_sum_Ico f (show n ≤ blocks n * 4 by unfold blocks; omega)]
    have last : ∑ i ∈ Ico n (blocks n * 4), f i = 0 := by
      refine sum_eq_zero fun i hi => ?_
      simp [f,pad,not_lt.mpr (mem_Ico.mp hi).1]
    rw [last,add_zero,sum_fin_eq_sum_range]
    refine sum_congr rfl fun i hi => ?_
    simp [f,pad,mem_range.mp hi]
  rw [← hpad,chunks]
  refine sum_congr rfl fun r _ => ?_
  rw [select,lookup_eq]
  refine sum_congr rfl fun j hj => ?_
  have h := mem_range.mp hj
  dsimp only [f]
  rw [show (r*4+j)/4 = r by omega,show (r*4+j)%4 = j by omega]

private abbrev Column (n : ℕ) := ℕ → Fin 4 → Fin n → ℤ
private abbrev Boundary (n : ℕ) := Fin 4 → Chunk n

-- akita-projection/src/core.rs, TernaryCore::at and Projection::column_i128.
private def entry {n : ℕ} (t : Tape) (g : Fin 4) (o : Fin n) (inp radix i a : ℕ) : ℤ :=
  coefficient (t (((g.val * blocks n + o.val/4) * inp + i) * radix + a)) (o.val%4)

private def column0 (t : Tape) : Column 43 :=
  fun j g o => entry t g o 1 2048 0 (j%2048)

private def columnStep {n : ℕ} (t : Tape) (k : ℕ) (prev : Column 43) : Column n :=
  fun j g o => ∑ i, entry t g o 43 32 i.val (j / 2^k % 32) * prev (j % 2^k) g i

private def weighted {n : ℕ} (w : Boundary n) (col : Column n) (j : ℕ) : E :=
  ∑ g, ∑ o, w g o * (col j g o : E)

private def byGroup (w : Chunk 160) : Boundary 40 :=
  fun g o => w (finProdFinEquiv (g,o))

private def flatten (col : Column 40) : Completion.Projection := fun i j =>
  let go := (finProdFinEquiv (m := 4) (n := 40)).symm i
  col j go.1 go.2

private theorem flatten_eq (col : Column 40) (w : Chunk 160) (j : ℕ) :
    ∑ i, w i * flatten col i j = weighted (byGroup w) col j := by
  let e : Fin 4 × Fin 40 ≃ Fin 160 := finProdFinEquiv
  rw [← Equiv.sum_comp e (fun i => w i * flatten col i j),Fintype.sum_prod_type]
  simp only [e,flatten,Equiv.symm_apply_apply,weighted,byGroup]

-- akita-projection/src/transpose/point.rs, stream_batches at a column in a 256-entry tile.
private def streamed (t : Tape) (base width row col : ℕ) : UInt8 :=
  t (base + row * width + col / 256 * 256 + col % 256)

private theorem streamed_eq (t : Tape) (base width row col : ℕ) :
    streamed t base width row col = t (base + row * width + col) := by
  unfold streamed
  congr 1
  omega

private def upper {n : ℕ} (t : Tape) (w : Boundary n) (g : Fin 4) (i : Fin 43) (a : ℕ) : E :=
  let width := 43 * 32
  let groupBytes := blocks n * width
  reduceLimbs (blocks n) fun r =>
    select (w g) r (streamed t (g.val * groupBytes) width r (i.val * 32 + a))

private theorem upper_eq {n : ℕ} (hn : blocks n ≤ 44) (t : Tape) (w : Boundary n)
    (g : Fin 4) (i : Fin 43) (a : ℕ) :
    upper t w g i a = ∑ o, w g o * (entry t g o 43 32 i.val a : E) := by
  let bytes := fun r => streamed t (g.val * (blocks n * (43*32))) (43*32) r (i.val*32+a)
  rw [upper,reduceLimbs_eq hn,select_eq (w g) bytes]
  refine sum_congr rfl fun o _ => ?_
  dsimp only [bytes,entry]
  rw [streamed_eq]
  have eq : g.val * (blocks n * (43 * 32)) + o.val / 4 * (43 * 32) + (i.val * 32 + a) =
      ((g.val * blocks n + o.val / 4) * 43 + i.val) * 32 + a := by ring
  rw [eq]

private theorem weighted_step {n : ℕ} (hn : blocks n ≤ 44) (t : Tape) (w : Boundary n)
    (k : ℕ) (prev : Column 43) {a j : ℕ} (ha : a < 32) (hj : j < 2^k) :
    weighted w (columnStep t k prev) (a * 2^k + j) =
      ∑ g, ∑ i, upper t w g i a * (prev j g i : E) := by
  have index : (a * 2^k + j) / 2^k % 32 = a := by
    rw [Nat.mul_comm a,Nat.mul_add_div (by positivity),Nat.div_eq_of_lt hj,Nat.add_zero,
      Nat.mod_eq_of_lt ha]
  have low : (a * 2^k + j) % 2^k = j := by
    rw [Nat.mul_comm a,Nat.mul_add_mod,Nat.mod_eq_of_lt hj]
  unfold weighted
  refine sum_congr rfl fun g _ => ?_
  simp only [columnStep,index,low,Int.cast_sum,Int.cast_mul,mul_sum,upper_eq hn,sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun o _ => (mul_assoc _ _ _).symm

private theorem mle_digit (p : List E) (k s : ℕ) (len : p.length = k+s) (f : ℕ → E) :
    mle p f = mle (p.take k)
      (fun j => ∑ a ∈ range (2^s), f (a * 2^k + j) * eqAt (p.drop k) a) := by
  have take : (p.take k).length = k := by rw [List.length_take,len,min_eq_left (by omega)]
  rw [mle_eq_cubeSum,mle_eq_cubeSum,take,len,cubeSum_eq_sum_range,cubeSum_eq_sum_range,
    Nat.add_comm k s,pow_add,chunks,sum_comm]
  refine sum_congr rfl fun j hj => ?_
  have small := mem_range.mp hj
  rw [mul_sum]
  refine sum_congr rfl fun a _ => ?_
  rw [← ProtogaLattice.Compression.Verifier.eqAt_split k p, Nat.mul_comm a,
    Nat.mul_add_div (by positivity), Nat.mul_add_mod, Nat.mod_eq_of_lt small,
    Nat.div_eq_of_lt small,Nat.add_zero]
  ring

-- jolt-algebra/src/solinas/word.rs, ext2_product_sums for Ext2NonResidueKind::Two.
private def productCoord (x y : E) (i : Fin 2) : ℕ :=
  let a (j : Fin 2) := (Fq2.coordEquiv x j).val
  let b (j : Fin 2) := (Fq2.coordEquiv y j).val
  if i = 0 then a 0 * b 0 + 2 * (a 1 * b 1) else a 0 * b 1 + a 1 * b 0

private theorem productCoord_lt (x y : E) (i : Fin 2) : productCoord x y i < 3*2^128 := by
  have small (z : E) (j : Fin 2) : (Fq2.coordEquiv z j).val < 2^64 :=
    (ZMod.val_lt _).trans (by decide)
  have h (j k : Fin 2) := Nat.mul_lt_mul_of_lt_of_lt (small x j) (small y k)
  have h₀₀ := h 0 0
  have h₀₁ := h 0 1
  have h₁₀ := h 1 0
  have h₁₁ := h 1 1
  dsimp only [productCoord]
  split <;> omega

private theorem productCoord_eq (x y : E) (i : Fin 2) :
    (productCoord x y i : ZMod Q) = Fq2.coordEquiv (x*y) i := by
  fin_cases i
  · change (productCoord x y 0 : ZMod Q) = toZ (x*y).re
    simp only [productCoord,ite_true,Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat,
      ZMod.natCast_zmod_val,Fq2.mul_def,toZ_add,toZ_mul,toZ_ofNat]
    rfl
  · change (productCoord x y 1 : ZMod Q) = toZ (x*y).im
    simp only [productCoord,one_ne_zero,ite_false,Nat.cast_add,Nat.cast_mul,
      ZMod.natCast_zmod_val,Fq2.mul_def,toZ_add,toZ_mul]
    rfl

-- jolt-algebra/src/solinas/unreduced.rs, fp64_accum_limbs and reduce_product.
private def slotSum (n : ℕ) (f : ℕ → ℕ) : ℕ := (∑ j ∈ range n, f j) % 2^128

private theorem slotSum_eq {n : ℕ} (hn : n ≤ 256) (f : ℕ → ℕ) (hf : ∀ j, f j < 3*2^64) :
    slotSum n f = ∑ j ∈ range n, f j := by
  rw [slotSum,Nat.mod_eq_of_lt]
  have bound := sum_le_card_nsmul (range n) (fun i => f i) (3*2^64) (fun j _ => (hf j).le)
  rw [card_range,smul_eq_mul] at bound
  omega

private def reduceProducts (n : ℕ) (f : ℕ → ℕ) : ZMod Q :=
  (slotSum n fun j => f j % 2^64 : ℕ) + (slotSum n fun j => f j / 2^64 : ℕ) * (2^64 : ZMod Q)

private theorem reduceProducts_eq {n : ℕ} (hn : n ≤ 256) (f : ℕ → ℕ)
    (hf : ∀ j, f j < 3*2^128) :
    reduceProducts n f = ∑ j ∈ range n, (f j : ZMod Q) := by
  have lo (j : ℕ) : f j % 2^64 < 3*2^64 := (Nat.mod_lt _ (by decide)).trans (by decide)
  have hi (j : ℕ) : f j / 2^64 < 3*2^64 := by have := hf j; omega
  rw [reduceProducts,slotSum_eq hn _ lo,slotSum_eq hn _ hi,Nat.cast_sum,Nat.cast_sum,
    sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  have pow : ((2^64 : ℕ) : ZMod Q) = 2^64 := by rw [Nat.cast_pow,Nat.cast_ofNat]
  rw [← pow,mul_comm _ ((2^64 : ℕ) : ZMod Q),← Nat.cast_mul,← Nat.cast_add,Nat.mod_add_div]

-- akita-projection/src/transpose/point.rs, dot_product.
private def dotProduct (n : ℕ) (x y : ℕ → E) : E :=
  (Fq2.coordEquiv (q := Q) (r := 2)).symm fun i =>
    reduceProducts n fun j => productCoord (x j) (y j) i

private theorem dotProduct_eq {n : ℕ} (hn : n ≤ 256) (x y : ℕ → E) :
    dotProduct n x y = ∑ j ∈ range n, x j * y j := by
  apply Fq2.coordEquiv.injective
  funext i
  rw [dotProduct,LinearEquiv.apply_symm_apply,reduceProducts_eq hn _ (fun _ => productCoord_lt _ _ _),
    map_sum,Finset.sum_apply]
  exact sum_congr rfl fun j _ => productCoord_eq _ _ _

private def contract {n : ℕ} (t : Tape) (w : Boundary n) (digit : List E) : Boundary 43 :=
  fun g i => dotProduct 32 (upper t w g i) (eqAt digit)

private theorem mle_step {n : ℕ} (hn : blocks n ≤ 44) (t : Tape) (w : Boundary n)
    (k : ℕ) (prev : Column 43) (p : List E) (len : p.length = k+5) :
    mle p (weighted w (columnStep t k prev)) =
    mle (p.take k) (weighted (contract t w (p.drop k)) prev) := by
  rw [mle_digit p k 5 len]
  refine mle_congr _ fun j hj => ?_
  have small : j < 2^k := by rwa [List.length_take,len,min_eq_left (by omega)] at hj
  rw [show 2^5 = 32 by decide,
    sum_congr rfl fun a ha => congrArg (· * eqAt (p.drop k) a)
      (weighted_step hn t w k prev (mem_range.mp ha) small)]
  unfold weighted contract
  simp only [dotProduct_eq (show 32 ≤ 256 by decide),sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun g _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun a _ => mul_right_comm _ _ _

-- akita-projection/src/transpose/point.rs, stream_dot over all 44 adjacent rows.
private def bottom (t : Tape) (w : Boundary 43) (tile slot : ℕ) : E :=
  reduceLimbs 44 fun row =>
    let g : Fin 4 := ⟨row/11%4, Nat.mod_lt _ (by decide)⟩
    select (w g) (row%11) (t (row * 2048 + tile * 256 + slot))

private theorem bottom_eq (t : Tape) (w : Boundary 43) {tile slot : ℕ} (ht : tile < 8)
    (hs : slot < 256) :
    bottom t w tile slot = weighted w (column0 t) (tile*256+slot) := by
  rw [bottom,reduceLimbs_eq (by decide),show 44 = 4*11 by decide,chunks,
    ← Fin.sum_univ_eq_sum_range _ 4]
  unfold weighted
  refine sum_congr rfl fun g _ => ?_
  let bytes := fun r => t ((g.val*11+r)*2048 + tile*256 + slot)
  refine Eq.trans ?_ ((select_eq (w g) bytes).trans ?_)
  · change ∑ r ∈ range 11, _ = ∑ r ∈ range 11, _
    refine sum_congr rfl fun r hr => ?_
    have h : r < 11 := mem_range.mp hr
    have idx : (g.val * 11 + r) / 11 % 4 = g.val := by omega
    have rem : (g.val * 11 + r) % 11 = r := by omega
    simp only [idx,rem,bytes]
  · refine sum_congr rfl fun o _ => ?_
    rw [column0,entry,Nat.mod_eq_of_lt (show tile*256+slot < 2048 by omega)]
    simp only [bytes,show blocks 43 = 11 by decide,mul_one,Nat.add_zero,Nat.add_assoc]

private def streamDot (t : Tape) (w : Boundary 43) (p : List E) : E :=
  ∑ tile ∈ range 8, dotProduct 256 (bottom t w tile) (eqAt (p.take 8)) *
    eqAt (p.drop 8) tile

private theorem streamDot_eq (t : Tape) (w : Boundary 43) (p : List E) (len : p.length = 11) :
    mle p (weighted w (column0 t)) = streamDot t w p := by
  rw [mle_digit p 8 3 len,mle_eq_cubeSum,List.length_take,len,cubeSum_eq_sum_range,
    show min 8 11 = 8 by decide,show 2^8 = 256 by decide,show 2^3 = 8 by decide,streamDot]
  simp only [dotProduct_eq (le_refl 256),mul_sum,sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun tile ht => sum_congr rfl fun slot hs => ?_
  rw [bottom_eq t w (mem_range.mp ht) (mem_range.mp hs)]
  ring

-- akita-projection/src/plan.rs, balanced_radices for Q64 at nu_z = 21.
private def projection (stream : CoreStream) (seed : Chunk 2) : Completion.Projection :=
  flatten (columnStep (tape stream seed 2 40 43 32) 16
    (columnStep (tape stream seed 1 43 43 32) 11
      (column0 (tape stream seed 0 43 1 2048))))

-- akita-projection/src/transpose/point.rs, eval_point on CoreSource::Seed.
private def evalPoint (stream : CoreStream) (seed : Chunk 2) (w : Chunk 160) (p : Chunk 21) : E :=
  let full := List.ofFn p
  let middle := full.take 16
  let last := contract (tape stream seed 2 40 43 32) (byGroup w) (full.drop 16)
  let first := contract (tape stream seed 1 43 43 32) last (middle.drop 11)
  streamDot (tape stream seed 0 43 1 2048) first (middle.take 11)

private theorem projection_eq (stream : CoreStream) (seed : Chunk 2) (w : Chunk 160) (p : Chunk 21) :
    mle (List.ofFn p) (fun j => ∑ i, w i * projection stream seed i j) =
      evalPoint stream seed w p := by
  simp only [projection,flatten_eq]
  rw [mle_step (by decide) _ _ 16 _ _ (by simp),
    mle_step (by decide) _ _ 11 _ _ (by simp),streamDot_eq _ _ _ (by simp)]
  rfl

end
end Whiteout.BindingProjection
