import NightstreamFPrime.Spec.Compression.Akita.Replay.Seed30

/-! The executable check of the seed and of the setup rows of a verification key for `key30.aks`
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Lemma 9.1 with the honest
commitment algorithm of Section 4.5, and Section 4.3 with (35) and (36)).

- `mulWords` is the words of `M·v` for a prefix view `M` of the setup (35) and a vector `v` with
  small coefficients, by the packed products of `Replay/TerminalKron.lean` (`mulWords_eq`).
- `shifted` and `fieldDigit_shifted`: the balanced digits of Akita Section 3.3 are the digits of
  one natural number minus `b/2`.
- `commitWords` is the words of the payload of the commitment algorithm `commit`, and
  `commitWords_eq` is this equality for each shape with `Shape.Honest` and `Shape.Packed`.
- `setupRowsFast seed` is the 32 setup rows of the expansion of the seed, and `setupRowsFast_eq`
  states that they are `setupRows30` for each row of `key30.aks`.
- `keyCheck30 seed rows` compares them with the rows of the key. `keyCheck30_iff` states that it
  is true exactly when the seed expands to `2^23` elements, the rows satisfy `Registered30`, and
  they are 32 canonical words. `KeyFacts30` has the premises of the claims for `key30.aks` on the
  key, and `registered30_of_check` gives them from the check. `keyCheck30_guard` is the guard.

`tests/AkitaKey30Run.lean` executes `keyCheck30` on `crates/ns-compress/artifacts/key30.vk`. An
executed run is a test, not a theorem. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open Kron

section Product

theorem getD_ofFn {α : Type} {n : ℕ} (f : Fin n → α) (fallback : α) {i : ℕ} (small : i < n) :
    (Array.ofFn f).getD i fallback = f ⟨i, small⟩ := by
  simp [Array.getD, small]

theorem get_extract (data : Array Fq) (a : ℕ) {n p : ℕ} (small : p < n) :
    Poly.get (data.extract a (a + n)) p = Poly.get data (a + p) := by
  unfold Poly.get
  rw [Array.getD_eq_getD_getElem?, Array.getD_eq_getD_getElem?, Array.getElem?_extract]
  split
  · rfl
  · rw [Array.getElem?_eq_none (by omega)]

theorem factor_pos {a b p : ℕ} (inside : p < a * b) : 0 < b :=
  Nat.pos_of_ne_zero fun zero => by
    rw [zero, Nat.mul_zero] at inside
    exact absurd inside (Nat.not_lt_zero _)

theorem packFast_congr {f g : ℕ → ℕ} {n : ℕ} (same : ∀ i < n, f i = g i) :
    packFast f n 0 = packFast g n 0 := by
  rw [packFast_eq, packFast_eq]
  exact congrArg (· + _) (Finset.sum_congr rfl fun i member => by
    rw [same i (Finset.mem_range.mp member)])

/-- The packed words of `count` ring elements of degree `d`. -/
def packs (d count : ℕ) (data : Array Fq) : Array ℕ :=
  Array.ofFn fun j : Fin count =>
    packFast (fun l => (Poly.get data (j * d + l)).word.toNat) d 0

/-- The words of `M·v`, for the packed entries `matrix` of `n` rows of `width` ring elements, and
the packed coefficients `digits` of `v + offset·(1 + X + ⋯ + X^{d−1})`. -/
def mulWords (d n width offset : ℕ) (matrix digits : Array ℕ) : Array Fq :=
  let unit := packFast (fun _ => offset) d 0
  let plus := Array.ofFn fun i : Fin n =>
    sumNat (fun c => matrix.getD (i * width + c) 0 * digits.getD c 0) width
  let minus := Array.ofFn fun i : Fin n =>
    sumNat (fun c => matrix.getD (i * width + c) 0) width * unit
  Poly.ofFn (n * d) fun p => Poly.wrap d (plus.getD (p / d) 0) (minus.getD (p / d) 0) (p % d)

theorem wrap_canonical (d plus minus k : ℕ) :
    (Poly.wrap d plus minus k).word.toNat < fieldModulus := by
  unfold Poly.wrap Fq.ofInt
  split <;> exact Fq.ofNat_canonical _

theorem word_wordsOf {d count : ℕ} [NeZero d] (rows : Fin count → Rq d) (p : ℕ) :
    Poly.get (wordsOf rows) p = Fq.ofNat (sequence rows p).val := by
  unfold Poly.get wordsOf
  by_cases inside : p < count * d
  · rw [Array.getD_eq_getD_getElem?,
      Array.getElem?_eq_getElem (by rw [Array.size_ofFn]; exact inside), Option.getD_some,
      Array.getElem_ofFn]
    rfl
  · have outside : ¬ p / d < count := fun row =>
      inside ((Nat.div_lt_iff_lt_mul (NeZero.pos d)).mp row)
    rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_none (by rw [Array.size_ofFn]; omega),
      Option.getD_none, sequence, dite_eq_right outside, ZMod.val_zero]
    rfl

theorem get_wordsOf {d count : ℕ} [NeZero d] (rows : Fin count → Rq d) (p : ℕ) :
    (Poly.get (wordsOf rows) p).toZq = sequence rows p := by
  rw [word_wordsOf, Fq.toZq_ofNat, ZMod.natCast_zmod_val]

variable {d n width : ℕ} [NeZero d] {cols : Type} [Fintype cols]

/-- `mulWords` is the words of the product of the prefix view (35) of the setup with `v`, when
coefficient `j` of column `c` of `v` is `P c j − offset`. -/
theorem mulWords_eq (setup : Array Fq) (code : cols ≃ Fin width) (v : cols → Rq d)
    (P : ℕ → ℕ → ℕ) {offset Z : ℕ} (bound : width * d * Z ≤ 2 ^ 31) (le : offset ≤ Z)
    (small : ∀ c j, P c j ≤ Z) {digits : Array ℕ}
    (packed : ∀ c < width, digits.getD c 0 = packFast (P c) d 0)
    (reads : ∀ c : Fin width, ∀ j < d,
      coeff (v (code.symm c)) j = ((P c j - offset : ℤ) : Zq)) :
    mulWords d n width offset (packs d (n * width) setup) digits =
      wordsOf ((Akita.Setup.shared (flatOf setup) d n width code).mulVec v) := by
  unfold mulWords wordsOf Poly.ofFn
  refine congrArg Array.ofFn (funext fun p => ?_)
  dsimp only
  have row : (p : ℕ) / d < n := (Nat.div_lt_iff_lt_mul (NeZero.pos d)).mpr p.isLt
  have lane : (p : ℕ) % d < d := Nat.mod_lt _ (NeZero.pos d)
  have entry : ∀ c < width, (packs d (n * width) setup).getD ((p : ℕ) / d * width + c) 0 =
      packFast (fun i => (Poly.get (viewEntry setup d width ((p : ℕ) / d) c) i).word.toNat)
        d 0 := by
    intro c inside
    have index : (p : ℕ) / d * width + c < n * width :=
      calc (p : ℕ) / d * width + c < ((p : ℕ) / d + 1) * width := by
            rw [Nat.add_mul, Nat.one_mul]
            omega
        _ ≤ n * width := Nat.mul_le_mul_right _ row
    unfold packs
    rw [getD_ofFn _ _ index]
    refine packFast_congr fun l lower => ?_
    rw [viewEntry, Poly.ring, Poly.get_ofFn _ lower]
  have plus : sumNat (fun c => (packs d (n * width) setup).getD ((p : ℕ) / d * width + c) 0 *
      digits.getD c 0) width = kron d width (viewEntry setup d width ((p : ℕ) / d)) P := by
    rw [kron_packed, sumNat_eq]
    exact Finset.sum_congr rfl fun c member => by
      rw [entry c (Finset.mem_range.mp member), packed c (Finset.mem_range.mp member)]
  have minus : sumNat (fun c => (packs d (n * width) setup).getD ((p : ℕ) / d * width + c) 0)
      width * packFast (fun _ => offset) d 0 =
        kron d width (viewEntry setup d width ((p : ℕ) / d)) fun _ _ => offset := by
    rw [kron_packed, sumNat_eq, Finset.sum_mul]
    exact Finset.sum_congr rfl fun c member => by rw [entry c (Finset.mem_range.mp member)]
  rw [getD_ofFn _ _ row, getD_ofFn _ _ row, plus, minus]
  refine (ofNat_toZq (wrap_canonical _ _ _ _)).symm.trans
    (congrArg (fun x : Zq => Fq.ofNat x.val) ?_)
  rw [Poly.toZq_wrap bound _ P _ small (fun _ _ => le)
    (fun c => if inside : c < width then v (code.symm ⟨c, inside⟩) else 0)
    (fun c inside j lower => by rw [dite_eq_left inside]; exact reads ⟨c, inside⟩ j lower) lane,
    wordAt, dite_eq_left row]
  refine congrArg (coeff · _) ?_
  rw [Finset.sum_range, Matrix.mulVec, dotProduct, ← Equiv.sum_comp code.symm]
  exact Finset.sum_congr rfl fun c _ => by
    rw [dite_eq_left c.isLt, shared_flatOf, Equiv.apply_symm_apply]

end Product

section Digits

/-- `b/2·(1 + b + ⋯ + b^{δ−1})`. -/
def digitOffset (b δ : ℕ) : ℕ := b / 2 * sumNat (b ^ ·) δ

/-- The largest residue that `lift b δ` keeps. -/
def digitTop (b δ : ℕ) : ℕ := min ((b / 2 - 1) * sumNat (b ^ ·) δ) (fieldModulus / 2)

/-- The lift of the residue of `a` plus `offset`, for `top = digitTop b δ` and
`offset = digitOffset b δ`. -/
def shifted (top offset : ℕ) (a : Fq) : ℕ :=
  let w := a.word.toNat % fieldModulus
  if w ≤ top then w + offset else w + offset - fieldModulus

theorem shifted_eq {b δ : ℕ} (base : Base b δ) (a : Fq) :
    ((shifted (digitTop b δ) (digitOffset b δ) a : ℕ) : ℤ) =
      lift b δ a.toZq + ((b / 2 : ℕ) : ℤ) * ∑ u ∈ Finset.range δ, (b : ℤ) ^ u := by
  have two := base.two
  have range := (lift_range base a.toZq).1
  have value : a.toZq.val = a.word.toNat % fieldModulus := by rw [Fq.toZq, ZMod.val_natCast]
  have geometric : ((sumNat (b ^ ·) δ : ℕ) : ℤ) = ∑ u ∈ Finset.range δ, (b : ℤ) ^ u := by
    rw [sumNat_eq]
    push_cast
    rfl
  have top : ((digitTop b δ : ℕ) : ℤ) = min ((((b / 2 : ℕ) : ℤ) - 1) *
      ∑ u ∈ Finset.range δ, (b : ℤ) ^ u) (fieldModulus / 2 : ℕ) := by
    unfold digitTop
    rw [Nat.cast_min, Nat.cast_mul, geometric, Nat.cast_sub (by omega), Nat.cast_one]
  have offset : ((digitOffset b δ : ℕ) : ℤ) =
      ((b / 2 : ℕ) : ℤ) * ∑ u ∈ Finset.range δ, (b : ℤ) ^ u := by
    unfold digitOffset
    rw [Nat.cast_mul, geometric]
  rw [neg_mul] at range
  rw [← offset] at range ⊢
  unfold lift at range ⊢
  unfold shifted
  rw [← top, value] at range ⊢
  dsimp only
  by_cases low : a.word.toNat % fieldModulus ≤ digitTop b δ
  · rw [ite_eq_left low, ite_eq_left (by exact_mod_cast low)]
    push_cast
    rfl
  · rw [ite_eq_right low, ite_eq_right (by exact_mod_cast low)]
    rw [ite_eq_right (by exact_mod_cast low)] at range
    omega

theorem balancedDigit_shift {b : ℕ} (positive : 0 < b) : ∀ (u k : ℕ) (y : ℤ), u < k →
    balancedDigit b y u = (y + ((b / 2 : ℕ) : ℤ) * ∑ v ∈ Finset.range k, (b : ℤ) ^ v) /
      (b : ℤ) ^ u % b - ((b / 2 : ℕ) : ℤ)
  | u, 0, _, inside => absurd inside (Nat.not_lt_zero u)
  | u, k + 1, y, inside => by
      have nonzero : (b : ℤ) ≠ 0 := by exact_mod_cast positive.ne'
      have split : y + ((b / 2 : ℕ) : ℤ) * ∑ v ∈ Finset.range (k + 1), (b : ℤ) ^ v =
          y + ((b / 2 : ℕ) : ℤ) +
            b * (((b / 2 : ℕ) : ℤ) * ∑ v ∈ Finset.range k, (b : ℤ) ^ v) := by
        rw [Finset.sum_range_succ', pow_zero]
        simp only [pow_succ']
        rw [← Finset.mul_sum]
        ring
      rw [split]
      cases u with
      | zero => rw [pow_zero, Int.ediv_one, Int.add_mul_emod_self_left, balancedDigit]
      | succ u =>
          rw [pow_succ', ← Int.ediv_ediv_of_nonneg (by positivity),
            Int.add_mul_ediv_left _ _ nonzero, balancedDigit]
          exact balancedDigit_shift positive u k _ (Nat.lt_of_succ_lt_succ inside)

/-- Digit `u` of a residue is digit `u` of the number `shifted` minus `b/2`. -/
theorem fieldDigit_shifted {b δ : ℕ} (base : Base b δ) (a : Fq) {u : ℕ} (inside : u < δ) :
    fieldDigit b δ a.toZq u =
      (((shifted (digitTop b δ) (digitOffset b δ) a / b ^ u % b : ℕ) - (b / 2 : ℕ) : ℤ) : Zq) := by
  have two := base.two
  unfold fieldDigit
  rw [balancedDigit_shift (by omega) u δ _ inside, ← shifted_eq base]
  congr 1

end Digits

section Commit

variable (S : Shape)

/-- Coefficient `j` of column `c` of the source block `i`, plus `b/2`. -/
def sourceDigit (table : Array Fq) (i c j : ℕ) : ℕ :=
  shifted (digitTop S.sourceBase S.sourceDigits) (digitOffset S.sourceBase S.sourceDigits)
      (Poly.get table ((i * S.blockLength + c / S.sourceDigits) * S.innerDegree + j)) /
    S.sourceBase ^ (c % S.sourceDigits) % S.sourceBase

/-- The packed columns of the source block `i`. -/
def sourcePacks (table : Array Fq) (i : ℕ) : Array ℕ :=
  let d := S.innerDegree
  let base := S.sourceBase
  let top := digitTop base S.sourceDigits
  let offset := digitOffset base S.sourceDigits
  let first := i * S.blockLength * d
  let block := table.extract first (first + S.blockLength * d)
  let cells := Array.ofFn fun p : Fin (S.blockLength * d) => shifted top offset (Poly.get block p)
  Array.ofFn fun c : Fin (S.blockLength * S.sourceDigits) =>
    let start := c / S.sourceDigits * d
    let scale := base ^ (c % S.sourceDigits)
    packFast (fun j => cells.getD (start + j) 0 / scale % base) d 0

/-- Coefficient `j` of column `c` of the input of `B` of the slice `s`, plus `b_1/2`, for the
words `inner i` of the inner image of the block `i`. -/
def outerDigit (inner : ℕ → Array Fq) (s c j : ℕ) : ℕ :=
  let group := S.innerRank * (S.ratio * S.openingDigits)
  let rest := c % group
  let place := rest % (S.ratio * S.openingDigits)
  if S.sliceStart s + c / group < S.sliceStart (s + 1) then
    shifted (digitTop S.openingBase S.openingDigits) (digitOffset S.openingBase S.openingDigits)
        (Poly.get (inner (S.sliceStart s + c / group))
          (rest / (S.ratio * S.openingDigits) * S.innerDegree +
            (place / S.openingDigits * S.outerDegree + j))) /
      S.openingBase ^ (place % S.openingDigits) % S.openingBase
  else S.openingBase / 2

/-- The packed columns of the input of `B` of the slice `s`. -/
def outerPacks (inner : ℕ → Array Fq) (s : ℕ) : Array ℕ :=
  let top := digitTop S.openingBase S.openingDigits
  let offset := digitOffset S.openingBase S.openingDigits
  let group := S.innerRank * (S.ratio * S.openingDigits)
  Array.ofFn fun c : Fin (S.sliceLength * group) =>
    let rest := c % group
    let place := rest % (S.ratio * S.openingDigits)
    let block := S.sliceStart s + c / group
    if block < S.sliceStart (s + 1) then
      let words := inner block
      let start := rest / (S.ratio * S.openingDigits) * S.innerDegree
      let lane := place / S.openingDigits * S.outerDegree
      let scale := S.openingBase ^ (place % S.openingDigits)
      packFast (fun j => shifted top offset (Poly.get words (start + (lane + j))) / scale %
        S.openingBase) S.outerDegree 0
    else packFast (fun _ => S.openingBase / 2) S.outerDegree 0

/-- The packed columns of the binary digits of an image of `count` words (Akita Appendix L.1),
plus 1. -/
def binaryPacks (width degree count : ℕ) (image : Array Fq) : Array ℕ :=
  let bits := binaryDigits
  Array.ofFn fun c : Fin width => packFast (fun j =>
    if (c * degree + j) / count < bits ∧
        (Poly.get image ((c * degree + j) % count)).neg.word.toNat /
          2 ^ ((c * degree + j) / count) % 2 = 1 then 0 else 1) degree 0

/-- The words of the payload of an image of `count` words. -/
def pathWords (setup : Array Fq) : Option ChainShape → ℕ → Array Fq → Array Fq
  | none, _, image => image
  | some c, count, image =>
      let first := mulWords c.firstDegree c.firstRank c.firstWidth 1
        (packs c.firstDegree (c.firstRank * c.firstWidth) setup)
        (binaryPacks c.firstWidth c.firstDegree count image)
      mulWords c.secondDegree c.secondRank c.secondWidth 1
        (packs c.secondDegree (c.secondRank * c.secondWidth) setup)
        (binaryPacks c.secondWidth c.secondDegree (c.firstRank * c.firstDegree) first)

/-- The words of the payload of `commit` for the prefix views of the words `setup` and the table
of the words `table`, with one task for each block. -/
def commitWords (setup table : Array Fq) : Array Fq :=
  let width := S.blockLength * S.sourceDigits
  let matrixA := packs S.innerDegree (S.innerRank * width) setup
  let tasks := Array.ofFn fun i : Fin S.blocks => Task.spawn fun _ =>
    mulWords S.innerDegree S.innerRank width (S.sourceBase / 2) matrixA (sourcePacks S table i)
  let inner := fun i : ℕ => (tasks.getD i (Task.pure #[])).get
  let columns := S.sliceLength * (S.innerRank * (S.ratio * S.openingDigits))
  let matrixB := packs S.outerDegree (S.outerRank * columns) setup
  let slices := Array.ofFn fun s : Fin S.slices =>
    mulWords S.outerDegree S.outerRank columns (S.openingBase / 2) matrixB (outerPacks S inner s)
  let size := S.outerRank * S.outerDegree
  let image := Poly.ofFn (S.slices * S.outerRank * S.outerDegree) fun p =>
    Poly.get (slices.getD (p / size) #[]) (p % size)
  pathWords setup S.chain (S.slices * S.outerRank * S.outerDegree) image

end Commit

section Meaning

variable {S : Shape}

theorem sourcePacks_get (table : Array Fq) (i : ℕ) {c : ℕ}
    (inside : c < S.blockLength * S.sourceDigits) :
    (sourcePacks S table i).getD c 0 = packFast (sourceDigit S table i c) S.innerDegree 0 := by
  unfold sourcePacks
  dsimp only
  rw [getD_ofFn _ _ inside]
  refine packFast_congr fun j small => ?_
  have row : c / S.sourceDigits < S.blockLength :=
    Nat.div_lt_of_lt_mul (inside.trans_eq (Nat.mul_comm _ _))
  have cell : c / S.sourceDigits * S.innerDegree + j < S.blockLength * S.innerDegree :=
    calc c / S.sourceDigits * S.innerDegree + j < (c / S.sourceDigits + 1) * S.innerDegree := by
          rw [Nat.add_mul, Nat.one_mul]
          omega
      _ ≤ S.blockLength * S.innerDegree := Nat.mul_le_mul_right _ row
  rw [getD_ofFn _ _ cell, get_extract _ _ cell, sourceDigit,
    show i * S.blockLength * S.innerDegree + (c / S.sourceDigits * S.innerDegree + j) =
      (i * S.blockLength + c / S.sourceDigits) * S.innerDegree + j by ring]

theorem outerPacks_get (inner : ℕ → Array Fq) (s : ℕ) {c : ℕ}
    (inside : c < S.sliceLength * (S.innerRank * (S.ratio * S.openingDigits))) :
    (outerPacks S inner s).getD c 0 = packFast (outerDigit S inner s c) S.outerDegree 0 := by
  unfold outerPacks
  dsimp only
  rw [getD_ofFn _ _ inside]
  unfold outerDigit
  dsimp only
  split <;> rfl

theorem binaryPacks_get (width degree count : ℕ) (image : Array Fq) {c : ℕ} (inside : c < width) :
    (binaryPacks width degree count image).getD c 0 = packFast (fun j =>
      if (c * degree + j) / count < binaryDigits ∧
          (Poly.get image ((c * degree + j) % count)).neg.word.toNat /
            2 ^ ((c * degree + j) / count) % 2 = 1 then 0 else 1) degree 0 := by
  unfold binaryPacks
  dsimp only
  rw [getD_ofFn _ _ inside]

/-- The words of the inner image `A·s_i` of a block. -/
theorem innerWords_eq (honest : S.Honest)
    (bound : S.blockLength * S.sourceDigits * S.innerDegree * S.sourceBase ≤ 2 ^ 31)
    (setup table : Array Fq) (i : Fin S.blocks) :
    mulWords S.innerDegree S.innerRank (S.blockLength * S.sourceDigits) (S.sourceBase / 2)
        (packs S.innerDegree (S.innerRank * (S.blockLength * S.sourceDigits)) setup)
        (sourcePacks S table i) =
      wordsOf ((Key.ofSetup (flatOf setup) S).inner.mulVec
        (decompose S.sourceBase (S.pack (fun p => (Poly.get table p).toZq) i))) := by
  have two := honest.source.two
  refine mulWords_eq setup S.innerSetupCode _ (sourceDigit S table i) bound (Nat.div_le_self _ _)
    (fun c j => (Nat.mod_lt _ (by omega)).le) (fun c inside => sourcePacks_get table i inside)
    fun c j small => ?_
  have digits := factor_pos c.isLt
  show coeff (decompose S.sourceBase (S.pack _ i) (c.divNat, c.modNat)) j = _
  rw [decompose, coeff_ofCoeffs _ small, Shape.pack, coeff_ofCoeffs _ small]
  exact fieldDigit_shifted honest.source _ (Nat.mod_lt _ digits)

/-- The words of the image `B·x_{B,s}` of a slice, for the words `inner i` of the inner images. -/
theorem outerWords_eq (honest : S.Honest)
    (bound : S.sliceLength * (S.innerRank * (S.ratio * S.openingDigits)) * S.outerDegree *
      S.openingBase ≤ 2 ^ 31) (setup : Array Fq)
    (image : Fin S.blocks → Fin S.innerRank → Rq S.innerDegree) {inner : ℕ → Array Fq}
    (words : ∀ i : Fin S.blocks, inner i = wordsOf (image i)) (s : Fin S.slices) :
    mulWords S.outerDegree S.outerRank
        (S.sliceLength * (S.innerRank * (S.ratio * S.openingDigits))) (S.openingBase / 2)
        (packs S.outerDegree
          (S.outerRank * (S.sliceLength * (S.innerRank * (S.ratio * S.openingDigits)))) setup)
        (outerPacks S inner s) =
      wordsOf ((Key.ofSetup (flatOf setup) S).outer.mulVec
        (S.sliceInput (fun i => decompose S.openingBase (image i)) s)) := by
  have two := honest.opening.two
  refine mulWords_eq setup S.outerSetupCode _ (outerDigit S inner s) bound (Nat.div_le_self _ _)
    (fun c j => ?_) (fun c inside => outerPacks_get inner s inside) fun c j small => ?_
  · unfold outerDigit
    dsimp only
    split
    · exact (Nat.mod_lt _ (by omega)).le
    · exact Nat.div_le_self _ _
  · have group := factor_pos c.isLt
    have lanes := factor_pos group
    have digits := factor_pos lanes
    have rest := Nat.mod_lt (c : ℕ) group
    have row : (c : ℕ) % (S.innerRank * (S.ratio * S.openingDigits)) /
        (S.ratio * S.openingDigits) < S.innerRank :=
      Nat.div_lt_of_lt_mul (rest.trans_eq (Nat.mul_comm _ _))
    show coeff (S.sliceInput _ s (c.divNat, (c.modNat.divNat,
      (c.modNat.modNat.divNat, c.modNat.modNat.modNat)))) j = _
    unfold Shape.sliceInput outerDigit
    dsimp only
    by_cases inside : S.sliceStart s + (c : ℕ) / (S.innerRank * (S.ratio * S.openingDigits)) <
        S.sliceStart ((s : ℕ) + 1)
    · rw [ite_eq_left inside, dite_eq_left (show S.sliceStart s + (c.divNat : ℕ) < _ from inside)]
      have block : S.sliceStart s + (c : ℕ) / (S.innerRank * (S.ratio * S.openingDigits)) <
          S.blocks := inside.trans_le (S.sliceStart_le (Nat.succ_le_of_lt s.isLt))
      have lane : (c : ℕ) % (S.innerRank * (S.ratio * S.openingDigits)) %
          (S.ratio * S.openingDigits) / S.openingDigits * S.outerDegree + j < S.innerDegree :=
        S.address_lt c.modNat.modNat.divNat small
      have value := (get_wordsOf (image ⟨_, block⟩) _).trans
        (sequence_apply (image ⟨_, block⟩) ⟨_, row⟩ lane)
      rw [← words ⟨_, block⟩] at value
      rw [Shape.outerView, coeff_ofCoeffs _ small, decompose]
      refine ((coeff_ofCoeffs _ lane).trans ?_).trans
        (fieldDigit_shifted honest.opening _ (Nat.mod_lt _ digits))
      exact congrArg (fun x => fieldDigit S.openingBase S.openingDigits x _) value.symm
    · rw [ite_eq_right inside,
        dite_eq_right (show ¬ S.sliceStart s + (c.divNat : ℕ) < _ from inside)]
      simp

/-- The words of the image of a compression map on the binary digits of an image (Akita
Appendix L.1). -/
theorem binaryWords_eq {d count rank width degree : ℕ} [NeZero d] [NeZero degree]
    (bound : width * degree ≤ 2 ^ 31) (setup : Array Fq) (image : Fin count → Rq d) :
    mulWords degree rank width 1 (packs degree (rank * width) setup)
        (binaryPacks width degree (count * d) (wordsOf image)) =
      wordsOf ((Akita.Setup.view ⟨degree, rank, width, false, 1⟩ (flatOf setup)).mulVec
        (binaryDecompose width degree image)) := by
  refine mulWords_eq (Z := 1) setup (Equiv.refl _) (binaryDecompose width degree image) (fun c j =>
      if (c * degree + j) / (count * d) < binaryDigits ∧
          (Poly.get (wordsOf image) ((c * degree + j) % (count * d))).neg.word.toNat /
            2 ^ ((c * degree + j) / (count * d)) % 2 = 1 then 0 else 1) (by omega) le_rfl
    (fun c j => ?_) (fun c inside => binaryPacks_get _ _ _ _ inside) fun c j small => ?_
  · split <;> omega
  · show coeff (binaryDecompose width degree image c) j = _
    have word : ∀ p : ℕ, (-sequence image p).val =
        (Poly.get (wordsOf image) p).neg.word.toNat := by
      intro p
      rw [← get_wordsOf, ← Fq.toZq_neg, Fq.toZq, ZMod.val_natCast]
      exact Nat.mod_eq_of_lt (Fq.ofNat_canonical _)
    rw [binaryDecompose, coeff_ofCoeffs _ small]
    unfold binaryDigit
    rw [word]
    by_cases digit : ((c : ℕ) * degree + j) / (count * d) < binaryDigits
    · by_cases one : (Poly.get (wordsOf image)
          (((c : ℕ) * degree + j) % (count * d))).neg.word.toNat /
            2 ^ (((c : ℕ) * degree + j) / (count * d)) % 2 = 1
      · rw [ite_eq_left digit, ite_eq_left one, ite_eq_left ⟨digit, one⟩]
        simp
      · rw [ite_eq_left digit, ite_eq_right one, ite_eq_right fun both => one both.2]
        simp
    · rw [ite_eq_right digit, ite_eq_right fun both => digit both.1]
      simp

/-- The packed products of the compression maps are below `2^31` before the words of the setup. -/
def PathPacked : Option ChainShape → Prop
  | none => True
  | some c => c.firstWidth * c.firstDegree ≤ 2 ^ 31 ∧ c.secondWidth * c.secondDegree ≤ 2 ^ 31

/-- The packed products of the commitment are below `2^31` before the words of the setup. -/
structure _root_.NightstreamFPrime.Spec.Compression.Akita.Shape.Packed (S : Shape) : Prop where
  inner : S.blockLength * S.sourceDigits * S.innerDegree * S.sourceBase ≤ 2 ^ 31
  outer : S.sliceLength * (S.innerRank * (S.ratio * S.openingDigits)) * S.outerDegree *
    S.openingBase ≤ 2 ^ 31
  path : PathPacked S.chain

theorem pathWords_eq {d count : ℕ} [NeZero d] {chain : Option ChainShape}
    (packed : PathPacked chain) (setup : Array Fq) (image : Fin count → Rq d) :
    pathWords setup chain (count * d) (wordsOf image) =
      payloadWords chain d count
        (pathCommit chain (PathKey.ofSetup (flatOf setup) chain) image).2 := by
  cases chain with
  | none => rfl
  | some c =>
      obtain ⟨first, second⟩ : _ ∧ _ := packed
      unfold pathWords
      dsimp only
      rw [binaryWords_eq first, binaryWords_eq second]
      rfl

/-- The words of a stacked image (Akita (45)) from the words of the image of each slice. -/
theorem stackWords_eq {d n slices : ℕ} [NeZero d] {cols : Type} [Fintype cols]
    (M : Matrix (Fin n) cols (Rq d)) (x : Fin slices → cols → Rq d) {words : Array (Array Fq)}
    (each : ∀ s : Fin slices, words.getD s #[] = wordsOf (M.mulVec (x s))) :
    (Poly.ofFn (slices * n * d) fun p =>
        Poly.get (words.getD (p / (n * d)) #[]) (p % (n * d))) = wordsOf (stack M x) := by
  unfold Poly.ofFn
  refine congrArg Array.ofFn (funext fun p => ?_)
  have inside := p.isLt
  have positive := NeZero.pos d
  have entry : (p : ℕ) / d < slices * n := (Nat.div_lt_iff_lt_mul positive).mpr inside
  have rows : 0 < n := factor_pos entry
  have slice : (p : ℕ) / (n * d) < slices := (Nat.div_lt_iff_lt_mul (Nat.mul_pos rows positive)).mpr
    (inside.trans_eq (Nat.mul_assoc _ _ _))
  have row : (p : ℕ) % (n * d) / d < n := (Nat.div_lt_iff_lt_mul positive).mpr
    (Nat.mod_lt _ (Nat.mul_pos rows positive))
  have selected := each ⟨_, slice⟩
  dsimp only at selected ⊢
  rw [selected, word_wordsOf]
  refine congrArg (fun x : Zq => Fq.ofNat x.val) ?_
  rw [sequence, dite_eq_left row, wordAt, dite_eq_left entry, Nat.mod_mul_left_mod]
  have place : stack M x ⟨(p : ℕ) / d, entry⟩ =
      M.mulVec (x ⟨(p : ℕ) / (n * d), slice⟩) ⟨(p : ℕ) % (n * d) / d, row⟩ := by
    show M.mulVec (x (Fin.divNat _)) (Fin.modNat _) = _
    have first : (⟨(p : ℕ) / d, entry⟩ : Fin (slices * n)).divNat = ⟨(p : ℕ) / (n * d), slice⟩ :=
      Fin.ext ((Nat.div_div_eq_div_mul _ _ _).trans (congrArg _ (Nat.mul_comm _ _)))
    have second : (⟨(p : ℕ) / d, entry⟩ : Fin (slices * n)).modNat =
        ⟨(p : ℕ) % (n * d) / d, row⟩ := Fin.ext (Nat.mod_mul_left_div_self _ _ _).symm
    rw [first, second]
  rw [place]

/-- `commitWords` is the words of the payload of `commit`, for a shape with `Shape.Honest` and
`Shape.Packed`. -/
theorem commitWords_eq (honest : S.Honest) (packed : S.Packed) (setup table : Array Fq) :
    commitWords S setup table = payloadWords S.chain _ _
      (commit (Key.ofSetup (flatOf setup) S) fun p => (Poly.get table p).toZq).1 := by
  have inner : ∀ i : Fin S.blocks, ((Array.ofFn fun i : Fin S.blocks => Task.spawn fun _ =>
      mulWords S.innerDegree S.innerRank (S.blockLength * S.sourceDigits) (S.sourceBase / 2)
        (packs S.innerDegree (S.innerRank * (S.blockLength * S.sourceDigits)) setup)
        (sourcePacks S table i)).getD i (Task.pure #[])).get =
      wordsOf ((Key.ofSetup (flatOf setup) S).inner.mulVec
        (decompose S.sourceBase (S.pack (fun p => (Poly.get table p).toZq) i))) := by
    intro i
    rw [getD_ofFn _ _ i.isLt]
    exact innerWords_eq honest packed.inner setup table i
  unfold commitWords
  dsimp only
  rw [stackWords_eq (Key.ofSetup (flatOf setup) S).outer
    (S.sliceInput fun i => decompose S.openingBase ((Key.ofSetup (flatOf setup) S).inner.mulVec
      (decompose S.sourceBase (S.pack (fun p => (Poly.get table p).toZq) i)))) fun s => ?_]
  · exact pathWords_eq packed.path setup _
  · rw [getD_ofFn _ _ s.isLt]
    exact outerWords_eq honest packed.outer setup _ inner s

end Meaning

section Check

/-- The setup rows of the expansion of the seed: the words of the commitment algorithm for the
group 0 of level 1 of `key30.aks`, with the setup prefix of `2^21` elements of this level and the
table of the `2^23` elements. -/
def setupRowsFast (seed : ByteArray) : Option (Array Fq) :=
  (Setup.expandTasks seed (2 ^ Key30.setupVars)).map fun wide =>
    commitWords Key30.shapeS (wide.extract 0 (reach30 1)) wide

/-- The check of the seed and of the setup rows of a verification key for `key30.aks`. -/
def keyCheck30 (seed : ByteArray) (rows : Array Fq) : Bool := setupRowsFast seed == some rows

theorem keyCheck30_true (seed : ByteArray) (rows : Array Fq) :
    keyCheck30 seed rows = true ↔ setupRowsFast seed = some rows :=
  beq_iff_eq

theorem shapeS_packed : Key30.shapeS.Packed :=
  ⟨by decide, by decide, show _ ∧ _ from by decide⟩

/-- The expansion of a seed to `2^23` elements is the expansion to 2048 whole pages. -/
theorem expand_whole {seed : ByteArray} {wide : Array Fq}
    (found : Setup.expand seed (2 ^ Key30.setupVars) = some wide) :
    wide.size = 2 ^ Key30.setupVars ∧ Setup.expand seed (2048 * Setup.pageSize) = some wide := by
  have pages : 2 ^ Key30.setupVars = 2048 * Setup.pageSize := by decide
  rw [pages] at found ⊢
  exact ⟨(expand_paged seed 2048 found).1, found⟩

variable {r : Key30.Row} (member : r ∈ Key30.rows) (pub : Public)

include member in
/-- The setup rows of the expansion of the seed are the setup rows of the Lean commitment
algorithm for the seed, for each row of `key30.aks`. -/
theorem setupRowsFast_eq {wide : Array Fq}
    (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide) :
    setupRowsFast pub.seed = some (setupRows30 r pub.sealed) := by
  obtain ⟨size, expanded⟩ := expand_whole found
  obtain ⟨one, flat⟩ := setup30_expanded member pub expanded
  have prefix_ : wide.extract 0 (reach30 1) = setup30 r pub.sealed 1 := by
    rw [← one]
    unfold setup30
    rw [fold30_reach r member 1, Public.setupFor_of_le (pub.withArray wide)
      ((reach30_le 1).trans size.ge)]
    rfl
  have table : (fun p => (Poly.get wide p).toZq) = flat30 pub.sealed := by
    rw [← flat]
    unfold flat30
    rw [Public.setupFor_of_le (pub.withArray wide) size.ge]
    funext p
    show _ = (Poly.get (wide.extract 0 (2 ^ Key30.setupVars)) p).toZq
    rw [← size, Array.extract_size]
  unfold setupRowsFast
  rw [Setup.expandTasks_eq, found, Option.map_some,
    commitWords_eq Key30.honest.2 shapeS_packed, table, prefix_]
  unfold setupRows30
  rfl

include member in
/-- The check of a verification key is true exactly when the seed expands to `2^23` elements and
the setup rows satisfy `Registered30` for the seed and are 32 canonical words. -/
theorem keyCheck30_iff :
    keyCheck30 pub.seed pub.setupRows = true ↔
      (∃ wide, Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide) ∧
        Registered30 r pub.sealed ∧ pub.setupRows.size = 32 ∧
          ∀ a ∈ pub.setupRows, a.word.toNat < fieldModulus := by
  rw [keyCheck30_true]
  cases found : Setup.expand pub.seed (2 ^ Key30.setupVars) with
  | none =>
      unfold setupRowsFast
      rw [Setup.expandTasks_eq, found]
      simp
  | some wide =>
      rw [setupRowsFast_eq member pub found, Option.some_inj]
      exact ⟨fun same => ⟨⟨wide, rfl⟩, (setupRows_iff30 r pub.sealed).mp same.symm⟩,
        fun facts => ((setupRows_iff30 r pub.sealed).mpr facts.2).symm⟩

/-- The facts of the setup and of the setup rows of a verification key that the claims for
`key30.aks` take as premises on the public input `pub`. -/
structure KeyFacts30 (r : Key30.Row) (pub : Public) : Prop where
  registered : Registered30 r pub
  size : pub.setupRows.size = 32
  canonical : ∀ a ∈ pub.setupRows, a.word.toNat < fieldModulus
  terminalSetup : ∃ full, pub.setupFor pub.layout.terminal.setupCount = some full
  expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome

include member in
/-- The one check of a verification key gives the premises of the claims for `key30.aks` on the
key, for each row: the seed expands to `2^23` elements, and the facts `KeyFacts30` hold for the
public input that reads its setup from the seed and for the public input with the expansion of
the seed as its setup array. -/
theorem registered30_of_check {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (check : keyCheck30 pub.seed pub.setupRows = true) :
    ∃ wide, Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide ∧
      KeyFacts30 r pub.sealed ∧ KeyFacts30 r (pub.withArray wide) := by
  obtain ⟨⟨wide, found⟩, registered, size, canonical⟩ := (keyCheck30_iff member pub).mp check
  obtain ⟨whole, expanded⟩ := expand_whole found
  obtain ⟨-, folds, last⟩ := coherent30_of_expand member pub layout found
  refine ⟨wide, found, ⟨registered, size, canonical, Option.isSome_iff_exists.mp last, folds⟩,
    registered30_expanded member pub expanded registered, size, canonical,
    ⟨_, Public.setupFor_of_le (pub.withArray wide) ?_⟩, fun ℓ => ?_⟩
  · show pub.layout.terminal.setupCount ≤ wide.size
    rw [layout, terminal30_reach]
    exact (reach30_le 6).trans whole.ge
  · rw [Public.setupFor_of_le (pub.withArray wide)
      ((fold30_reach r member ℓ).trans_le ((reach30_le ℓ).trans whole.ge))]
    rfl

include member in
/-- The check is true for a seed that expands and the setup rows of the Lean commitment algorithm
for it. -/
theorem keyCheck30_guard {wide : Array Fq}
    (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide) :
    keyCheck30 pub.seed (setupRows30 r pub.sealed) = true :=
  (keyCheck30_true _ _).mpr (setupRowsFast_eq member pub found)

end Check

end NightstreamFPrime.Spec.Compression.Akita.Replay
