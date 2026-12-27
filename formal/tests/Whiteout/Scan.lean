import tests.Whiteout.NativeExecution

/-! # Negacyclic adjoints for the shared setup matrix scan -/

namespace Whiteout.Scan

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open Finset
open ProtogaLattice.Compression.Algebra (mulX sum_range_mul)
open ProtogaLattice.Compression.Verifier (eqAt_split)

private abbrev B := ZMod Q

-- akita-zk-common/src/pad_commit/adjoint.rs, RingAdjointKernel::convolve.
private def rotate (D shift : ℕ) (row : ℕ → E) (i : ℕ) :=
  if i + shift < D then row (i + shift) else -row (i + shift - D)

private def sweepBit (D : ℕ) (current : ℕ × (ℕ → E)) (r : E) : ℕ × (ℕ → E) :=
  (current.1 * 2, fun i =>
    r * (rotate D current.1 current.2 i - current.2 i) + current.2 i)

private def kernel (D : ℕ) (low : List E) (row : ℕ → E) :=
  (low.foldl (sweepBit D) (1,row)).2

private theorem rotate_sum {D shift i n : ℕ} (row : ℕ → E) (wt : ℕ → E)
    (hi : i < D) (hn : shift + n ≤ D) (hs : shift < D)
    (v : ℕ → E) (hv : ∀ k, k < D → v k = ∑ j ∈ range n, wt j * rotate D j row k) :
    rotate D shift v i = ∑ j ∈ range n, wt j * rotate D (shift + j) row i := by
  unfold rotate
  split_ifs with h
  · rw [hv _ h]
    exact sum_congr rfl fun j _ => by unfold rotate; rw [Nat.add_assoc]
  · rw [hv _ (by omega), ← sum_neg_distrib]
    refine sum_congr rfl fun j hj => ?_
    have := mem_range.mp hj
    rw [rotate, ite_eq_left (by omega), ite_eq_right (by omega),
      show i + shift - D + j = i + (shift + j) - D by omega, mul_neg]

private theorem splitWeight (d : ℕ) (p : List E) (j i : ℕ) (hi : i < 2^d) :
    eqAt p (2^d*j + i) = eqAt (p.take d) i * eqAt (p.drop d) j := by
  rw [← eqAt_split d, Nat.mul_add_mod, Nat.mod_eq_of_lt hi,
    Nat.mul_add_div (pow_pos two_pos _), Nat.div_eq_of_lt hi, Nat.add_zero]

private theorem extraWeight (low : List E) (r : E) (j : ℕ) (hj : j < 2^low.length) :
    eqAt (low ++ [r]) j = eqAt low j * (1-r) ∧
    eqAt (low ++ [r]) (2^low.length + j) = eqAt low j * r := by
  have a := splitWeight low.length (low ++ [r]) 0 j hj
  have b := splitWeight low.length (low ++ [r]) 1 j hj
  simpa [eqAt] using And.intro a b

private theorem kernel_state (D : ℕ) (low : List E) (row : ℕ → E) (fits : 2^low.length ≤ D) :
    (low.foldl (sweepBit D) (1,row)).1 = 2^low.length ∧
    ∀ i, i < D → kernel D low row i =
      ∑ j ∈ range (2^low.length), eqAt low j * rotate D j row i := by
  induction low using List.reverseRecOn with
  | nil =>
    refine ⟨rfl,fun i hi => ?_⟩
    simp [kernel,eqAt,rotate,hi]
  | append_singleton low r ih =>
    simp only [List.length_append, List.length_singleton, pow_succ, Nat.mul_two] at fits ⊢
    have pos : 0 < 2^low.length := pow_pos two_pos _
    obtain ⟨step,prior⟩ := ih (by omega)
    constructor
    · simp only [List.foldl_append,List.foldl_cons,List.foldl_nil,sweepBit,step,Nat.mul_two]
    intro i hi
    rw [kernel,List.foldl_append,List.foldl_cons,List.foldl_nil,sweepBit]
    simp only [step]
    change r * (rotate D (2^low.length) (kernel D low row) i - kernel D low row i) +
      kernel D low row i = _
    rw [rotate_sum row (eqAt low) hi fits (by omega) _ prior, prior i hi,
      sum_range_add, ← sum_sub_distrib, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun j hj => ?_
    obtain ⟨plain,wrapped⟩ := extraWeight low r j (mem_range.mp hj)
    rw [plain,wrapped]
    ring

private theorem rotate_adjoint (row a : ℕ → E) {D j : ℕ} (hj : j < D) :
    ∑ k ∈ range D, rotate D j row k * a k =
      ∑ i ∈ range D, row i * mulX D j a i := by
  refine sum_bij' (fun k _ => if k+j < D then k+j else k+j-D)
    (fun i _ => if j ≤ i then i-j else i+D-j) ?_ ?_ ?_ ?_ ?_
  · intro k hk
    have := mem_range.mp hk
    apply mem_range.mpr
    split <;> omega
  · intro i hi
    have := mem_range.mp hi
    apply mem_range.mpr
    split <;> omega
  · intro k hk
    have := mem_range.mp hk
    split_ifs <;> omega
  · intro i hi
    have := mem_range.mp hi
    split_ifs <;> omega
  · intro k hk
    have := mem_range.mp hk
    by_cases h : k+j < D
    · simp only [rotate,mulX,h,↓reduceIte,Nat.le_add_left,Nat.add_sub_cancel]
    · simp only [rotate,mulX,h,↓reduceIte,ite_eq_right (show ¬j ≤ k+j-D by omega),
        show k+j-D+D-j = k by omega,neg_mul,mul_neg]

private theorem kernel_dot (D : ℕ) (low : List E) (row a : ℕ → E) (size : 2^low.length = D) :
    ∑ k ∈ range D, kernel D low row k * a k =
      ∑ i ∈ range D, row i * ProtogaLattice.Compression.Algebra.mul D a (eqAt low) i := by
  have expansion := (kernel_state D low row size.le).2
  rw [size] at expansion
  rw [sum_congr rfl fun k hk => by rw [expansion k (mem_range.mp hk),sum_mul],sum_comm]
  simp only [ProtogaLattice.Compression.Algebra.mul,mul_sum]
  rw [sum_comm (s := range D) (t := range D) (f := fun i j => row i * (eqAt low j * mulX D j a i))]
  refine sum_congr rfl fun j hj => ?_
  simp only [mul_assoc,← mul_sum,rotate_adjoint row a (mem_range.mp hj),mul_left_comm (row _) (eqAt low j)]

-- akita-zk-verifier/src/completion/matrix_scan.rs, MatrixTerm::new and MatrixTerm::from_tensors.
private def coefficients (D : ℕ) (stream : ℕ → B) (ring k : ℕ) :=
  algebraMap B E (stream (ring*D+k))

private def forward (d cols start : ℕ) (stream : ℕ → B) (x : ℕ → E) (i : ℕ) :=
  ∑ col ∈ range cols, ProtogaLattice.Compression.Algebra.mul (2^d)
    (coefficients (2^d) stream (start + i / 2^d * cols + col))
    (fun j => x (col*2^d+j)) (i % 2^d)

private def entry (d cols start : ℕ) (stream : ℕ → B) (i j : ℕ) :=
  mulX (2^d) (j % 2^d) (coefficients (2^d) stream (start + i / 2^d * cols + j / 2^d))
    (i % 2^d)

private theorem forward_eq (d cols start : ℕ) (stream : ℕ → B) (x : ℕ → E) (i : ℕ) :
    forward d cols start stream x i =
      ∑ j ∈ range (cols*2^d), x j * entry d cols start stream i j := by
  rw [Nat.mul_comm cols,sum_range_mul]
  refine sum_congr rfl fun col _ => sum_congr rfl fun j hj => ?_
  have := mem_range.mp hj
  rw [entry,Nat.mul_add_mod,Nat.mod_eq_of_lt this,Nat.mul_add_div (pow_pos two_pos _),
    Nat.div_eq_of_lt this,Nat.add_zero,Nat.mul_comm col]

private def ringTerm (d cols start : ℕ) (stream : ℕ → B) (row : ℕ → E)
    (low : List E) (columns : ℕ → E) (ring : ℕ) :=
  let weights := kernel (2^d) low (fun i => row (ring / cols * 2^d + i))
  (∑ k ∈ range (2^d), weights k * coefficients (2^d) stream (start + ring) k) *
    columns (ring % cols)

private def fromTensors (d rows cols start : ℕ) (stream : ℕ → B) (row : ℕ → E)
    (low : List E) (columns : ℕ → E) :=
  ∑ ring ∈ range (rows*cols), ringTerm d cols start stream row low columns ring

private def scan (d rows cols start offset : ℕ) (stream : ℕ → B) (row : ℕ → E) (point : List E) :=
  fromTensors d rows cols start stream row (point.take d)
    (fun col => eqAt (point.drop d) (offset / 2^d + col))

private theorem ringTerm_eq (d cols start : ℕ) (stream : ℕ → B) (row : ℕ → E)
    (low : List E) (columns : ℕ → E) (size : low.length = d) (r c : ℕ) (hc : c < cols) :
    ringTerm d cols start stream row low columns (cols*r+c) =
      ∑ i ∈ range (2^d), row (2^d*r+i) * ProtogaLattice.Compression.Algebra.mul (2^d)
        (coefficients (2^d) stream (start + r*cols + c))
        (fun j => eqAt low j * columns c) i := by
  have pos : 0 < cols := by omega
  simp only [ringTerm,Nat.mul_add_div pos,Nat.div_eq_of_lt hc,Nat.add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt hc]
  simp only [Nat.mul_comm cols r,Nat.mul_comm r (2^d),← Nat.add_assoc]
  rw [kernel_dot _ _ _ _ (by rw [size]),sum_mul]
  refine sum_congr rfl fun i _ => ?_
  simp only [ProtogaLattice.Compression.Algebra.mul,mul_sum,sum_mul]
  exact sum_congr rfl fun j _ => by ring

private theorem fromTensors_eq (d rows cols start : ℕ) (stream : ℕ → B) (row x : ℕ → E)
    (low : List E) (columns : ℕ → E) (size : low.length = d)
    (tensor : ∀ c, c < cols → ∀ j, j < 2^d → x (c*2^d+j) = eqAt low j * columns c) :
    fromTensors d rows cols start stream row low columns =
      ∑ i ∈ range (rows*2^d), row i * forward d cols start stream x i := by
  rw [fromTensors,Nat.mul_comm rows cols,Nat.mul_comm rows (2^d),sum_range_mul,sum_range_mul]
  refine sum_congr rfl fun r _ => ?_
  rw [sum_congr rfl fun c hc => ringTerm_eq d cols start stream row low columns size r c
    (mem_range.mp hc),sum_comm]
  refine sum_congr rfl fun i hi => ?_
  have := mem_range.mp hi
  rw [forward,Nat.mul_add_div (pow_pos two_pos _),Nat.div_eq_of_lt this,Nat.add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt this,mul_sum]
  refine sum_congr rfl fun c hc => congrArg (row (2^d*r+i) * ·) ?_
  exact sum_congr rfl fun j hj => by simp only [tensor c (mem_range.mp hc) j (mem_range.mp hj)]

private theorem scan_eq (d rows cols start offset : ℕ) (stream : ℕ → B) (row : ℕ → E)
    (point : List E) (bits : d ≤ point.length) (aligned : offset % (2^d) = 0) :
    scan d rows cols start offset stream row point =
      ∑ i ∈ range (rows*2^d), row i * forward d cols start stream (fun j => eqAt point (offset+j)) i := by
  refine fromTensors_eq _ _ _ _ _ _ _ _ _ (by simp [bits]) ?_
  intro c _ j hj
  have pos := Nat.div_add_mod offset (2^d)
  rw [aligned,Nat.add_zero] at pos
  rw [← splitWeight _ _ _ _ hj,Nat.mul_add,pos,Nat.mul_comm c,Nat.add_assoc]

private theorem scan_entry_eq (d rows cols start offset : ℕ) (stream : ℕ → B) (row : ℕ → E)
    (point : List E) (bits : d ≤ point.length) (aligned : offset % (2^d) = 0) :
    scan d rows cols start offset stream row point =
      ∑ j ∈ range (cols*2^d), eqAt point (offset+j) *
        ∑ i ∈ range (rows*2^d), row i * entry d cols start stream i j := by
  rw [scan_eq _ _ _ _ _ _ _ _ bits aligned]
  simp only [forward_eq,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

-- akita-zk-verifier/src/completion/matrix_scan.rs, MatrixTerm::rings_in_tile and eval_tile.
private def tileSum (width limit start count tile : ℕ) (f : ℕ → E) :=
  ∑ ring ∈ Ico (max (tile*width) start)
      (min (min ((tile+1)*width) limit) (start+count)), f (ring-start)

private theorem tile_prefix (width limit start count tiles : ℕ) (f : ℕ → E)
    (fit : start+count ≤ limit) :
    ∑ tile ∈ range tiles, tileSum width limit start count tile f =
      ∑ ring ∈ Ico start (min (tiles*width) (start+count)), f (ring-start) := by
  induction tiles with
  | zero => simp
  | succ t ih =>
    rw [sum_range_succ,ih,tileSum,Nat.min_assoc,Nat.min_eq_right fit]
    have inc : t*width ≤ (t+1)*width := by rw [Nat.succ_mul]; omega
    by_cases early : t*width ≤ start
    · rw [Nat.max_eq_right early,Ico_eq_empty_of_le (show min (t*width) (start+count) ≤ start
        from (min_le_left _ _).trans early),sum_empty,zero_add]
    rw [Nat.max_eq_left (by omega : start ≤ t*width)]
    by_cases late : start + count ≤ t*width
    · rw [Nat.min_eq_right late,Nat.min_eq_right (late.trans inc),
        Ico_eq_empty_of_le late,sum_empty,add_zero]
    rw [Nat.min_eq_left (by omega : t*width ≤ start+count)]
    exact sum_Ico_consecutive _ (by omega) (by omega)

private theorem tile_total (width limit start count tiles : ℕ) (f : ℕ → E)
    (fit : start+count ≤ limit) (covered : limit ≤ tiles*width) :
    ∑ tile ∈ range tiles, tileSum width limit start count tile f = ∑ ring ∈ range count, f ring := by
  rw [tile_prefix _ _ _ _ _ _ fit,Nat.min_eq_right (fit.trans covered),sum_Ico_eq_sum_range]
  simp

-- akita-zk-verifier/src/completion/matrix_scan.rs, eval_tail_matrix_terms and TILE_ELEMS.
private def tiled (d rows cols start offset limit tiles : ℕ) (stream : ℕ → B)
    (row : ℕ → E) (point : List E) :=
  ∑ tile ∈ range tiles, tileSum (8192 / 2^d) limit start (rows*cols) tile
    (ringTerm d cols start stream row (point.take d)
      (fun col => eqAt (point.drop d) (offset / 2^d + col)))

private theorem tiled_eq (d rows cols start offset limit tiles : ℕ) (stream : ℕ → B)
    (row : ℕ → E) (point : List E) (fit : start + rows*cols ≤ limit)
    (covered : limit ≤ tiles*(8192 / 2^d)) :
    tiled d rows cols start offset limit tiles stream row point =
      scan d rows cols start offset stream row point :=
  tile_total _ _ _ _ _ _ fit covered

private theorem tiled_entry_eq (d rows cols start offset limit tiles : ℕ) (stream : ℕ → B)
    (row : ℕ → E) (point : List E) (fit : start + rows*cols ≤ limit)
    (covered : limit ≤ tiles*(8192 / 2^d)) (bits : d ≤ point.length)
    (aligned : offset % (2^d) = 0) :
    tiled d rows cols start offset limit tiles stream row point =
      ∑ j ∈ range (cols*2^d), eqAt point (offset+j) *
        ∑ i ∈ range (rows*2^d), row i * entry d cols start stream i j := by
  rw [tiled_eq _ _ _ _ _ _ _ _ _ _ fit covered,scan_entry_eq _ _ _ _ _ _ _ _ bits aligned]

end
end Whiteout.Scan
