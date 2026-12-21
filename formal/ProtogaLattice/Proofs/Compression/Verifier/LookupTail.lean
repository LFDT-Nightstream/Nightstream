import ProtogaLattice.Implementation.Compression.Verifier.Pass
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition

/-!
# Deferring zero chunks of a lookup slice in the main sum-check

The optimized contribution is a linear polynomial during the rounds inside each chunk.
The reference round is `combRound` on `mainTables` and `mainComb`, including the cells
of the other claims. The weight column can vary arbitrarily while the witness is zero.
-/

namespace ProtogaLattice.Compression.Verifier.LookupTail

open Finset Polynomial ProtogaLattice.Compression.Lib

section Evaluation

variable {K : Type} [CommRing K]

/-- Evaluate the contribution of `count` chunks with `2^remaining` pairs each. -/
def lookupTailEval (pre point : List K) (beta : K) (remaining count : ℕ)
    (checkSum lam inv scaled x : K) : K :=
  checkSum * eqEval pre point * scaled * ((1 - x) * (1 - beta) + x * beta) +
    ((count * 2 ^ remaining : ℕ) : K) * (lam * inv)

/-- The check, sum, inverse and scaled inverse columns after all but one local bit are bound. -/
def restore (pre point : List K) (beta check lam inv scaled : K) (high : Bool) : K × K × K × K :=
  (check * eqEval pre point * (if high then beta else 1 - beta), lam, inv, scaled)

end Evaluation

variable {K : Type} [Field K]

/-- The polynomial whose evaluation is `lookupTailEval`. -/
noncomputable def contribution (pre point : List K) (beta : K) (remaining count : ℕ)
    (checkSum lam inv scaled : K) : K[X] :=
  C (checkSum * eqEval pre point * scaled) * (C (1 - beta) + C (2 * beta - 1) * X) +
    C (((count * 2 ^ remaining : ℕ) : K) * (lam * inv))

theorem contribution_eval (pre point : List K) (beta : K) (remaining count : ℕ)
    (checkSum lam inv scaled x : K) :
    (contribution pre point beta remaining count checkSum lam inv scaled).eval x =
      lookupTailEval pre point beta remaining count checkSum lam inv scaled x := by
  simp only [contribution, eval_add, eval_mul, eval_C, eval_X, lookupTailEval]
  ring

theorem contribution_cubic (pre point : List K) (beta : K) (remaining count : ℕ)
    (checkSum lam inv scaled : K) :
    (contribution pre point beta remaining count checkSum lam inv scaled).coeff 3 = 0 := by
  simp only [contribution, coeff_add, coeff_C_mul, coeff_C, coeff_X]
  norm_num

/-- A chunk of the six main tables. No condition is needed on the weight column. -/
structure Chunk (T : Fin 6 → ℕ → K) (block : ℕ) (localBeta : List K)
    (check lam inv scaled : K) : Prop where
  witness : ∀ j < 2 ^ localBeta.length, T 0 (block * 2 ^ localBeta.length + j) = 0
  equality : ∀ j < 2 ^ localBeta.length,
    T 2 (block * 2 ^ localBeta.length + j) = check * eqAt localBeta j
  inverse : ∀ j < 2 ^ localBeta.length, T 3 (block * 2 ^ localBeta.length + j) = inv
  weighted : ∀ j < 2 ^ localBeta.length, T 4 (block * 2 ^ localBeta.length + j) = scaled
  constant : ∀ j < 2 ^ localBeta.length, T 5 (block * 2 ^ localBeta.length + j) = lam

theorem fold_block (point : List K) (block bits : ℕ) (u f : ℕ → K)
    (agree : ∀ j < 2 ^ (point.length + bits), u (block * 2 ^ (point.length + bits) + j) = f j)
    (j : ℕ) (inside : j < 2 ^ bits) :
    fold point u (block * 2 ^ bits + j) = fold point f j := by
  rw [fold_shift, fold_shift]
  refine mle_congr _ fun i hi => ?_
  have small : i + 2 ^ point.length * j < 2 ^ (point.length + bits) := by
    rw [pow_add]
    have step := Nat.mul_le_mul_left (2 ^ point.length) (show j + 1 ≤ 2 ^ bits from inside)
    rw [Nat.mul_add, Nat.mul_one] at step
    omega
  rw [← agree _ small, pow_add]
  congr 1
  ring

variable {T : Fin 6 → ℕ → K} {block : ℕ} {check lam inv scaled : K}

theorem Chunk.bind {pre rest point : List K}
    (h : Chunk T block (pre ++ rest) check lam inv scaled)
    (len : point.length = pre.length) :
    Chunk (fun j => fold point (T j)) block rest (check * eqEval pre point) lam inv scaled := by
  have const (i : Fin 6) (v : K) (same : ∀ j < 2 ^ (pre ++ rest).length,
      T i (block * 2 ^ (pre ++ rest).length + j) = v) :
      ∀ j < 2 ^ rest.length, fold point (T i) (block * 2 ^ rest.length + j) = v := by
    intro j hj
    rw [fold_block point block rest.length (T i) (fun _ => v) (by
      rw [len, ← List.length_append]; exact same) j hj, Lib.fold_const]
  refine ⟨const _ _ h.witness, ?_, const _ _ h.inverse, const _ _ h.weighted, const _ _ h.constant⟩
  intro j hj
  rw [fold_block point block rest.length (T 2) (fun i => check * eqAt (pre ++ rest) i)
    (by rw [len, ← List.length_append]; exact h.equality) j hj, fold_mul_left]
  dsimp only
  rw [Exec.IVC.DirectFresh.DirectBatch.fold_eqAt_prefix pre rest point len.symm, mul_assoc]

/-- The summands of `combRound` in the order fixed by `mainTables`. -/
noncomputable def pair (T : Fin 6 → ℕ → K) (i : ℕ) : K[X] :=
  MvPolynomial.aeval (fun j => lineAt (T j) i) (mainComb (K := K))

theorem Chunk.pair_eq {beta : K} {rest : List K}
    (h : Chunk T block (beta :: rest) check lam inv scaled) (i : ℕ) (hi : i < 2 ^ rest.length) :
    pair T (block * 2 ^ rest.length + i) =
      C (check * scaled) * (C (1 - beta) + C (2 * beta - 1) * X) * C (eqAt rest i) +
        C (lam * inv) := by
  have even : 2 * (block * 2 ^ rest.length + i) =
      block * 2 ^ (beta :: rest).length + 2 * i := by simp only [List.length_cons, pow_succ]; ring
  have odd : 2 * (block * 2 ^ rest.length + i) + 1 =
      block * 2 ^ (beta :: rest).length + (2 * i + 1) := by rw [even, add_assoc]
  have h₀ : 2 * i < 2 ^ (beta :: rest).length := by rw [List.length_cons, pow_succ]; omega
  have h₁ : 2 * i + 1 < 2 ^ (beta :: rest).length := by rw [List.length_cons, pow_succ]; omega
  simp only [pair, mainComb, map_add, map_sub, map_mul, MvPolynomial.aeval_X, lineAt]
  rw [odd, even, h.witness _ h₀, h.witness _ h₁, h.equality _ h₀, h.equality _ h₁,
    h.inverse _ h₀, h.inverse _ h₁, h.weighted _ h₀, h.weighted _ h₁,
    h.constant _ h₀, h.constant _ h₁]
  simp only [eqAt, show 2 * i % 2 = 0 by omega, show (2 * i + 1) % 2 = 1 by omega,
    show 2 * i / 2 = i by omega, show (2 * i + 1) / 2 = i by omega, Nat.zero_ne_one, ↓reduceIte,
    map_mul, map_sub, map_ofNat, map_one, map_zero, zero_mul, zero_add]
  ring

theorem Chunk.round {pre rest point : List K} {beta : K}
    (h : Chunk T block (pre ++ beta :: rest) check lam inv scaled)
    (len : point.length = pre.length) :
    (∑ i ∈ range (2 ^ rest.length), pair (fun j => fold point (T j)) (block * 2 ^ rest.length + i)) =
      contribution pre point beta rest.length 1 check lam inv scaled := by
  rw [sum_congr rfl (fun i hi => (h.bind len).pair_eq i (mem_range.mp hi)), sum_add_distrib,
    ← mul_sum, ← map_sum, sum_eqAt, map_one, mul_one, sum_const, card_range, nsmul_eq_mul]
  simp only [contribution, Nat.one_mul, map_mul, map_natCast]

theorem Chunk.restore_eq {pre point : List K} {beta : K}
    (h : Chunk T block (pre ++ [beta]) check lam inv scaled)
    (len : point.length = pre.length) (high : Bool) :
    let i := 2 * block + high.toNat
    fold point (T 0) i = 0 ∧
      (fold point (T 2) i, fold point (T 5) i, fold point (T 3) i, fold point (T 4) i) =
        restore pre point beta check lam inv scaled high := by
  have bound : high.toNat < 2 ^ [beta].length := by cases high <;> simp
  have b := h.bind len
  have e : eqAt [beta] high.toNat = if high then beta else 1 - beta := by
    cases high <;> simp [eqAt]
  simp only [restore, show 2 * block = block * 2 ^ [beta].length by simp [mul_comm],
    b.witness _ bound, b.equality _ bound, b.constant _ bound, b.inverse _ bound,
    b.weighted _ bound, e, and_self]

theorem sum_blocks {M : Type} [AddCommMonoid M] (f : ℕ → M) (start count width : ℕ) :
    ∑ i ∈ range ((start + count) * width), f i =
      ∑ i ∈ range (start * width), f i +
        ∑ b ∈ range count, ∑ j ∈ range width, f ((start + b) * width + j) := by
  induction count with
  | zero => simp
  | succ count ih =>
    rw [← add_assoc, Nat.succ_mul, sum_range_add, ih, sum_range_succ, add_assoc]

/-- Replace a contiguous set of chunks, preserving every earlier and later pair. -/
noncomputable def deferred (T : Fin 6 → ℕ → K) (n start count : ℕ) (pre point : List K) (beta : K)
    (remaining : ℕ) (checkSum lam inv scaled : K) : K[X] :=
  let term := pair (fun j => fold point (T j))
  (∑ i ∈ range (start * 2 ^ remaining), term i) +
    contribution pre point beta remaining count checkSum lam inv scaled +
    ∑ i ∈ Ico ((start + count) * 2 ^ remaining) (2 ^ (n - point.length - 1)), term i

theorem deferred_eq (n start count : ℕ) (pre rest point : List K) (beta : K)
    (weights : ℕ → K) (len : point.length = pre.length)
    (fits : (start + count) * 2 ^ rest.length ≤ 2 ^ (n - point.length - 1))
    (chunks : ∀ u < count, Chunk T (start + u) (pre ++ beta :: rest) (weights u) lam inv scaled) :
    deferred T n start count pre point beta rest.length (∑ u ∈ range count, weights u) lam inv scaled =
      combRound n T mainComb point := by
  let term := pair (fun j => fold point (T j))
  have merged : (∑ u ∈ range count, contribution pre point beta rest.length 1 (weights u) lam inv scaled) =
      contribution pre point beta rest.length count (∑ u ∈ range count, weights u) lam inv scaled := by
    simp only [contribution, Nat.one_mul, sum_add_distrib, sum_const, card_range, nsmul_eq_mul,
      map_sum, map_mul, map_natCast, Nat.cast_mul, ← sum_mul]
    ring
  rw [combRound, cubeSum_eq_sum_range]
  change _ = ∑ i ∈ range (2 ^ (n - point.length - 1)), term i
  rw [← sum_range_add_sum_Ico _ fits, sum_blocks, sum_congr (s₁ := range count) rfl
    (fun u hu => (chunks u (mem_range.mp hu)).round len), merged]
  rfl

/-- A proposed interval of complete chunks, measured from the start of a witness slice. -/
structure Window where
  bits : ℕ
  first : ℕ
  count : ℕ

def Window.start (w : Window) (s : Slice) : ℕ := s.offset / 2 ^ w.bits + w.first

def Window.cell (w : Window) (s : Slice) (u j : ℕ) : ℕ :=
  s.offset + ((w.first + u) * 2 ^ w.bits + j)

variable {F : Type} [Field F] [Algebra F K] {P : Params F K}
variable [DecidableEq F]

/-- Both inputs must agree with zero before a chunk can be skipped. The table index of zero
is the bound, since `tableValue bound bound = 0`. -/
def Window.zeroChunk (w : Window) (s : Shape) (W : ℕ → F) (codes : ℕ → ℕ) (u : ℕ) : Bool :=
  (List.range (2 ^ w.bits)).all fun j =>
    let i := w.cell s.witness u j
    decide (W i = 0 ∧ codes i = s.bound)

def Window.checked (w : Window) (s : Shape) (W : ℕ → F) (codes : ℕ → ℕ) : Bool :=
  (List.range w.count).all (w.zeroChunk s W codes)

/-- The prefix through the last chunk that fails the check, or zero if all pass. -/
def activeCount (ok : ℕ → Bool) : ℕ → ℕ
  | 0 => 0
  | n + 1 => if ok n then activeCount ok n else n + 1

theorem activeCount_spec (ok : ℕ → Bool) (n : ℕ) :
    activeCount ok n ≤ n ∧ ∀ i < n, activeCount ok n ≤ i → ok i = true := by
  induction n with
  | zero => simp [activeCount]
  | succ n ih =>
    rw [activeCount]
    split
    · rename_i passed
      refine ⟨ih.1.trans (Nat.le_succ n), fun i hi inside => ?_⟩
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with rfl | lt
      · exact passed
      · exact ih.2 i lt inside
    · exact ⟨le_rfl, fun i hi bad => False.elim (Nat.not_le_of_lt hi bad)⟩

/-- Retain all chunks through the last failure, deferring just the suffix after it. -/
def Window.select (w : Window) (s : Shape) (W : ℕ → F) (codes : ℕ → ℕ) : Window :=
  let active := activeCount (w.zeroChunk s W codes) w.count
  ⟨w.bits, w.first + active, w.count - active⟩

theorem Window.select_checked (w : Window) (s : Shape) (W : ℕ → F) (codes : ℕ → ℕ) :
    (w.select s W codes).checked s W codes = true := by
  let active := activeCount (w.zeroChunk s W codes) w.count
  obtain ⟨bound, pass⟩ := activeCount_spec (w.zeroChunk s W codes) w.count
  apply List.all_eq_true.mpr
  intro i hi
  have lt : i < w.count - active := List.mem_range.mp hi
  have yes := pass (active + i) (by omega) (Nat.le_add_right _ _)
  apply List.all_eq_true.mpr
  intro j hj
  apply decide_eq_true
  have cell := of_decide_eq_true (List.all_eq_true.mp yes j hj)
  simpa only [Window.select, Window.cell, add_assoc, active] using cell

/-- The dictionary lookup that supplies each committed inverse column. -/
def fromCode (tau : F) (bound code : ℕ) : F :=
  if code ≤ 2 * bound then 1 / (tau - tableValue bound code) else 0

/-- No second lookup claim contributes on this slice. -/
def Isolated (P : Params F K) (c : Fin P.claims) : Prop :=
  ∀ d, d ≠ c → (P.shape d).lookup = true →
    (P.shape c).witness.offset + 2 ^ (P.shape c).witness.vars ≤ (P.shape d).witness.offset ∨
    (P.shape d).witness.offset + 2 ^ (P.shape d).witness.vars ≤ (P.shape c).witness.offset

/-- Layout and encoding requirements of a single deferred interval.
`WellFormed` by itself does not require distinct lookup slices to be disjoint. -/
structure Candidate (P : Params F K) (c : Fin P.claims) (w : Window)
    (V : ℕ → F) (τ : Fin P.lookups → F) (codes : ℕ → ℕ) : Prop where
  layout : WellFormed P
  lookup : (P.shape c).lookup = true
  disjoint : Isolated P c
  width : w.bits ≤ (P.shape c).witness.vars
  fits : (w.first + w.count) * 2 ^ w.bits ≤ 2 ^ (P.shape c).witness.vars
  encoded : ∀ k : Fin P.lookups, ∀ y < 2 ^ (P.shape c).witness.vars,
    inverseOf P V c k y = fromCode (τ k) (P.shape c).bound (codes ((P.shape c).witness.offset + y))

structure Ready (P : Params F K) (c : Fin P.claims) (w : Window)
    (W V : ℕ → F) (τ : Fin P.lookups → F) (codes : ℕ → ℕ) : Prop
    extends Candidate P c w V τ codes where
  checked : w.checked (P.shape c) W codes = true

def Window.weight (w : Window) (c : Fin P.claims) (ch : Challenges P) (u : ℕ) : K :=
  ch.xi c * eqAt ((ch.beta.take (P.shape c).witness.vars).drop w.bits) (w.first + u)

def zeroInverse (P : Params F K) (τ : Fin P.lookups → F) (weights : Fin P.lookups → K) : K :=
  ∑ k, weights k * algebraMap F K (1 / τ k)

variable {c : Fin P.claims} {w : Window} {W V : ℕ → F}
  {τ : Fin P.lookups → F} {codes : ℕ → ℕ}

omit [Field K] [Algebra F K] in
theorem Candidate.select (r : Candidate P c w V τ codes) (W : ℕ → F) :
    Ready P c (w.select (P.shape c) W codes) W V τ codes := by
  refine ⟨⟨r.layout, r.lookup, r.disjoint, r.width, ?_, r.encoded⟩, w.select_checked _ _ _⟩
  have count := (activeCount_spec (w.zeroChunk (P.shape c) W codes) w.count).1
  simp only [Window.select, add_assoc, Nat.add_sub_of_le count]
  exact r.fits

omit [Field K] [Algebra F K] in
theorem Ready.aligned (r : Ready P c w W V τ codes) (u j : ℕ) :
    (w.start (P.shape c).witness + u) * 2 ^ w.bits + j = w.cell (P.shape c).witness u j := by
  have dvd := dvd_trans (Nat.pow_dvd_pow 2 r.width) (r.layout.witness_fits c).1
  rw [Window.start, Window.cell, add_assoc, add_mul, Nat.div_mul_cancel dvd, add_assoc]

omit [Field K] [Algebra F K] in
theorem Ready.inside (r : Ready P c w W V τ codes) {u j : ℕ} (hu : u < w.count)
    (hj : j < 2 ^ w.bits) :
    (w.first + u) * 2 ^ w.bits + j < 2 ^ (P.shape c).witness.vars := by
  have step := Nat.mul_le_mul_right (2 ^ w.bits) (show w.first + u + 1 ≤ w.first + w.count by omega)
  rw [add_mul, one_mul] at step
  exact lt_of_lt_of_le (by omega) r.fits

omit [Field K] [Algebra F K] in
theorem Ready.zeros (r : Ready P c w W V τ codes) {u j : ℕ} (hu : u < w.count)
    (hj : j < 2 ^ w.bits) :
    W (w.cell (P.shape c).witness u j) = 0 ∧ codes (w.cell (P.shape c).witness u j) = (P.shape c).bound := by
  have all := r.checked
  simp only [Window.checked, Window.zeroChunk, List.all_eq_true, List.mem_range, decide_eq_true_eq] at all
  exact all u hu j hj

omit [Algebra F K] [Field F] [DecidableEq F] in
theorem lookup_place (P : Params F K) (c : Fin P.claims) (lookup : (P.shape c).lookup = true)
    (disjoint : Isolated P c)
    (f : Fin P.claims → ℕ → K)
    {y : ℕ} (hy : y < 2 ^ (P.shape c).witness.vars) :
    ∑ d, lookupWeight P d * (P.shape d).witness.place (f d) ((P.shape c).witness.offset + y) =
      f c y := by
  rw [sum_eq_single_of_mem c (mem_univ c)]
  · simp [lookupWeight, lookup, Slice.place, hy]
  intro d _ ne
  by_cases lookup : (P.shape d).lookup = true
  · have sep := disjoint d ne lookup
    have out : ¬ ((P.shape d).witness.offset ≤ (P.shape c).witness.offset + y ∧
        (P.shape c).witness.offset + y < (P.shape d).witness.offset + 2 ^ (P.shape d).witness.vars) := by
      omega
    simp [Slice.place, out]
  · simp [lookupWeight, lookup]

theorem Ready.inverse (r : Ready P c w W V τ codes) {u j : ℕ} (hu : u < w.count)
    (hj : j < 2 ^ w.bits) (k : Fin P.lookups) :
    inverseTable P V k (w.cell (P.shape c).witness u j) = algebraMap F K (1 / τ k) := by
  have inside := r.inside hu hj
  have fits := (r.layout.span_fit c r.lookup).1
  have small : w.cell (P.shape c).witness u j < 2 ^ P.spanVars := by
    unfold Window.cell
    omega
  have inv := r.encoded k _ inside
  rw [show codes ((P.shape c).witness.offset + ((w.first + u) * 2 ^ w.bits + j)) =
    (P.shape c).bound from (r.zeros hu hj).2] at inv
  unfold inverseOf at inv
  rw [inverseTable, ite_eq_left small, Window.cell, ← add_assoc, inv,
    fromCode, ite_eq_left (by omega), tableValue, sub_self, sub_zero]

theorem Ready.chunk (r : Ready P c w W V τ codes) (st : Statement P) (ch : Challenges P)
    {u : ℕ} (hu : u < w.count) :
    Chunk (mainTables P st W V τ ch) (w.start (P.shape c).witness + u) (ch.beta.take w.bits)
      (w.weight c ch u) (ch.lam c) (zeroInverse P τ ch.psi)
      (zeroInverse P τ (fun k => ch.psi k * algebraMap F K (τ k))) := by
  have len : (ch.beta.take w.bits).length = w.bits := by
    have span := le_trans r.width (r.layout.span_fit c r.lookup).2
    simp [Challenges.beta, span]
  constructor <;> intro j hj <;> rw [len] at hj <;> rw [len, r.aligned]
  · change algebraMap F K (W _) = 0
    rw [(r.zeros hu hj).1, map_zero]
  · change checkTable P ch _ = _
    rw [checkTable, Window.cell, lookup_place P c r.lookup r.disjoint
      (fun d y => ch.xi d * eqAt (ch.beta.take (P.shape d).witness.vars) y)
      (r.inside hu hj), ← eqAt_split w.bits, List.take_take, min_eq_left r.width,
      Nat.add_comm _ j, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj,
      Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt hj, zero_add, Window.weight]
    ring
  · change aTable P V ch _ = _
    exact sum_congr rfl fun k _ => by rw [r.inverse hu hj]
  · change bTable P V τ ch _ = _
    exact sum_congr rfl fun k _ => by rw [r.inverse hu hj]
  · change sumTable P ch _ = _
    exact lookup_place P c r.lookup r.disjoint (fun d _ => ch.lam d) (r.inside hu hj)

omit [Field K] [Algebra F K] in
theorem Ready.fits_round (r : Ready P c w W V τ codes) {pre rest point : List K} {beta : K}
    (ch : Challenges P) (split : ch.beta.take w.bits = pre ++ beta :: rest)
    (len : point.length = pre.length) :
    (w.start (P.shape c).witness + w.count) * 2 ^ rest.length ≤ 2 ^ (P.witnessVars - point.length - 1) := by
  have span := le_trans r.width (r.layout.span_fit c r.lookup).2
  have size := congrArg List.length split
  simp only [Challenges.beta, List.length_take, List.length_ofFn, min_eq_left span, List.length_append,
    List.length_cons] at size
  have cap := r.layout.witness_fits c
  have bound : (w.start (P.shape c).witness + w.count) * 2 ^ w.bits ≤ 2 ^ P.witnessVars := by
    have endCell := r.aligned w.count 0
    simp only [Window.cell, add_zero] at endCell
    rw [endCell]
    exact le_trans (Nat.add_le_add_left r.fits _) cap.2.1
  have bits := le_trans r.width cap.2.2
  apply Nat.le_of_mul_le_mul_right _ (show 0 < 2 ^ (point.length + 1) by positivity)
  rw [mul_assoc, ← pow_add, ← pow_add, show rest.length + (point.length + 1) = w.bits by omega,
    show P.witnessVars - point.length - 1 + (point.length + 1) = P.witnessVars by omega]
  exact bound

/-- The deferred main sum-check is exactly the same polynomial, including its cubic coefficient. -/
theorem Ready.main_round (r : Ready P c w W V τ codes) (st : Statement P) (ch : Challenges P)
    {pre rest point : List K} {beta : K} (split : ch.beta.take w.bits = pre ++ beta :: rest)
    (len : point.length = pre.length) :
    deferred (mainTables P st W V τ ch) P.witnessVars (w.start (P.shape c).witness) w.count
        pre point beta rest.length (∑ u ∈ range w.count, w.weight c ch u) (ch.lam c)
        (zeroInverse P τ ch.psi) (zeroInverse P τ (fun k => ch.psi k * algebraMap F K (τ k))) =
      combRound P.witnessVars (mainTables P st W V τ ch) mainComb point := by
  apply deferred_eq _ _ _ _ _ _ _ _ len (r.fits_round ch split len)
  intro u hu
  rw [← split]
  exact r.chunk st ch hu

theorem Ready.restore_eq (r : Ready P c w W V τ codes) (st : Statement P) (ch : Challenges P)
    {pre point : List K} {beta : K} (split : ch.beta.take w.bits = pre ++ [beta])
    (len : point.length = pre.length) {u : ℕ} (hu : u < w.count) (high : Bool) :
    let T := mainTables P st W V τ ch
    let i := 2 * (w.start (P.shape c).witness + u) + high.toNat
    fold point (T 0) i = 0 ∧
      (fold point (T 2) i, fold point (T 5) i, fold point (T 3) i, fold point (T 4) i) =
        restore pre point beta (w.weight c ch u) (ch.lam c)
          (zeroInverse P τ ch.psi) (zeroInverse P τ (fun k => ch.psi k * algebraMap F K (τ k))) high := by
  have chunk := r.chunk st ch hu
  rw [split] at chunk
  exact chunk.restore_eq len high

/-- Read just the active pairs at a round challenge. Tables can be supplied by any executable
representation of the six columns in `mainTables` order. -/
def pairEval (T : Fin 6 → ℕ → K) (point : List K) (x : K) (i : ℕ) : K :=
  let v := fun j => bindLow x (fold point (T j)) i
  v 0 * (v 1 - v 2 * v 3) + v 2 * v 4 + v 5 * v 3

theorem pair_eval (T : Fin 6 → ℕ → K) (point : List K) (x : K) (i : ℕ) :
    (pair (fun j => fold point (T j)) i).eval x = pairEval T point x i := by
  rw [pair, eval_aeval]
  simp [mainComb, lineAt_eval, pairEval]

/-- A candidate round evaluator. The interval is replaced by one scalar evaluation after
precomputing `checkSum`, `inv` and `scaled`. -/
def deferredEval (T : Fin 6 → ℕ → K) (n start count : ℕ) (pre point : List K) (beta : K)
    (remaining : ℕ) (checkSum lam inv scaled x : K) : K :=
  let stop := (start + count) * 2 ^ remaining
  let active := pairEval T point x
  ((List.range (start * 2 ^ remaining)).map active).sum +
    lookupTailEval pre point beta remaining count checkSum lam inv scaled x +
    ((List.range (2 ^ (n - point.length - 1) - stop)).map fun i => active (stop + i)).sum

theorem deferred_eval (T : Fin 6 → ℕ → K) (n start count : ℕ) (pre point : List K) (beta : K)
    (remaining : ℕ) (checkSum lam inv scaled x : K) :
    (deferred T n start count pre point beta remaining checkSum lam inv scaled).eval x =
      deferredEval T n start count pre point beta remaining checkSum lam inv scaled x := by
  unfold deferred deferredEval
  dsimp only
  simp only [eval_add, contribution_eval, eval_finsetSum, pair_eval, sum_Ico_eq_sum_range,
    ← List.sum_toFinset _ List.nodup_range, List.toFinset_range]

theorem Ready.main_eval (r : Ready P c w W V τ codes) (st : Statement P) (ch : Challenges P)
    {pre rest point : List K} {beta : K} (split : ch.beta.take w.bits = pre ++ beta :: rest)
    (len : point.length = pre.length) (x : K) :
    deferredEval (mainTables P st W V τ ch) P.witnessVars (w.start (P.shape c).witness) w.count
        pre point beta rest.length (∑ u ∈ range w.count, w.weight c ch u) (ch.lam c)
        (zeroInverse P τ ch.psi) (zeroInverse P τ (fun k => ch.psi k * algebraMap F K (τ k))) x =
      (combRound P.witnessVars (mainTables P st W V τ ch) mainComb point).eval x := by
  rw [← deferred_eval, r.main_round st ch split len]

end ProtogaLattice.Compression.Verifier.LookupTail
