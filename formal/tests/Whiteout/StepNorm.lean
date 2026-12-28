import tests.Whiteout.StepCap

/-! # Word-sized response norms and the create acceptance test -/

namespace Whiteout.StepNorm
noncomputable section

run_cmd do
  for m in [`StepChart,`StepFactor,`StepPlan,`LawNonce,`BindingLift,`StepCap] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def sign (a b : UInt32) : Int64 :=
  (Int64.ofInt b.toNat - Int64.ofInt a.toNat) >>> 63

private def ctMax (a b : UInt32) : UInt32 :=
  let le := 1 ^^^ ((sign a b).toUInt64.toUInt32 &&& 1)
  a ^^^ ((a ^^^ b) &&& (0 - le))

private theorem sign_eq (a b : UInt32) :
    sign a b = if a.toNat ≤ b.toNat then 0 else -1 := by
  have ha := a.toNat_lt
  have hb := b.toNat_lt
  apply Int64.toInt_inj.mp
  delta sign
  rw [← Int64.toInt_toBitVec, Int64.toBitVec_shiftRight]
  change ((Int64.ofInt b.toNat - Int64.ofInt a.toNat).toBitVec.sshiftRight 63).toInt = _
  rw [BitVec.toInt_sshiftRight, Int64.toInt_toBitVec, Int64.toInt_sub,
    Int64.toInt_ofInt_of_le (by omega) (by omega), Int64.toInt_ofInt_of_le (by omega) (by omega),
    Int.bmod_eq_of_le (by omega) (by omega), Int.shiftRight_eq_div_pow]
  split
  · rw [Int64.toInt_zero]; omega
  · change _ = -1; omega

private theorem ctMax_eq (a b : UInt32) : (ctMax a b).toNat = max a.toNat b.toNat := by
  delta ctMax
  rw [sign_eq]
  split
  · next h =>
    change (a ^^^ ((a ^^^ b) &&& (-1 : UInt32))).toNat = _
    rw [UInt32.and_neg_one, ← UInt32.xor_assoc, UInt32.xor_self, UInt32.zero_xor, max_eq_right h]
  · next h =>
    change (a ^^^ ((a ^^^ b) &&& 0)).toNat = _
    rw [UInt32.and_zero, UInt32.xor_zero, max_eq_left (le_of_not_ge h)]

private abbrev Norms (W : Type) := W × UInt32

private def merge {W : Type} [Add W] (a b : Norms W) : Norms W :=
  (a.1 + b.1, ctMax a.2 b.2)

private def reduce {W : Type} [Zero W] [Add W] {n : ℕ} (f : Fin n → Norms W) : Norms W :=
  (List.ofFn f).foldl merge (0,0)

private theorem reduce_eq {W : Type} [Zero W] [Add W] (val : W → ℕ) (width : ℕ)
    (zero : val 0 = 0) (add : ∀ a b, val (a+b) = (val a + val b) % 2^width)
    {n : ℕ} (f : Fin n → Norms W) (h : ∑ i, val (f i).1 < 2^width) :
    val (reduce f).1 = ∑ i, val (f i).1 ∧
    ∀ k, (reduce f).2.toNat ≤ k ↔ ∀ i, (f i).2.toNat ≤ k := by
  let sq := fun a : Norms W => val a.1
  have loop (l : List (Norms W)) (a : Norms W)
      (fits : val a.1 + (l.map sq).sum < 2^width) :
      val (l.foldl merge a).1 = val a.1 + (l.map sq).sum ∧
      ∀ k, (l.foldl merge a).2.toNat ≤ k ↔ a.2.toNat ≤ k ∧ ∀ b ∈ l, b.2.toNat ≤ k := by
    induction l generalizing a with
    | nil => simp
    | cons b l ih =>
      rw [List.map_cons, List.sum_cons, ← add_assoc] at fits
      have step : val (merge a b).1 = val a.1 + sq b := by
        rw [merge, add, Nat.mod_eq_of_lt (by change val a.1 + sq b < _; omega)]
      rw [List.foldl_cons]
      have e := ih (merge a b) (by rw [step]; exact fits)
      rw [e.1, step, List.map_cons, List.sum_cons, add_assoc]
      refine ⟨rfl, fun k => ?_⟩
      rw [e.2, List.forall_mem_cons]
      change (ctMax a.2 b.2).toNat ≤ k ∧ _ ↔ _
      rw [ctMax_eq, max_le_iff, and_assoc]
  have sum : ((List.ofFn f).map sq).sum = ∑ i, val (f i).1 := by
    rw [List.map_ofFn, List.sum_ofFn]
    rfl
  have e := loop (List.ofFn f) (0,0) (by rw [sum, zero, zero_add]; exact h)
  delta reduce
  rw [e.1, sum, zero, zero_add]
  refine ⟨rfl, fun k => ?_⟩
  rw [e.2]
  simp [List.mem_ofFn]

private def coefficient (z : ℤ) : Norms UInt64 :=
  let x := UInt32.ofNat (Int32.ofInt z).toInt.natAbs
  (x.toUInt64 * x.toUInt64, x)

private theorem coefficient_eq (z : ℤ) (h : |z| < 2^26) :
    (coefficient z).1.toNat = z.natAbs^2 ∧ (coefficient z).2.toNat = z.natAbs := by
  have bound := abs_lt.mp h
  have small : z.natAbs < 2^26 := by omega
  have sqBound := Nat.pow_le_pow_left small.le 2
  delta coefficient
  rw [Int32.toInt_ofInt_of_le (by omega) (by omega)]
  simp only [UInt64.toNat_mul, UInt32.toNat_toUInt64, UInt32.toNat_ofNat_of_lt'
    (show z.natAbs < UInt32.size by change _ < 2^32; omega), ← sq]
  exact ⟨Nat.mod_eq_of_lt (by omega), trivial⟩

private def block (f : Fin 256 → ℤ) := reduce fun i => coefficient (f i)

private theorem block_eq (f : Fin 256 → ℤ) (h : ∀ i, |f i| < 2^26) :
    (block f).1.toNat = ∑ i, (f i).natAbs^2 ∧ (block f).1.toNat < 2^63 ∧
      ∀ k, (block f).2.toNat ≤ k ↔ ∀ i, (f i).natAbs ≤ k := by
  have word i := coefficient_eq (f i) (h i)
  have fits : ∑ i, (f i).natAbs^2 ≤ 256 * (2^26)^2 := by
    refine (Finset.sum_le_card_nsmul _ _ ((2^26)^2) (fun i _ => ?_)).trans_eq ?_
    · have hi := abs_lt.mp (h i)
      exact Nat.pow_le_pow_left (by omega) _
    · rw [Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have e := reduce_eq UInt64.toNat 64 rfl UInt64.toNat_add (fun i => coefficient (f i))
    (by simp only [fun i => (word i).1]; omega)
  delta block
  simp only [fun i => (word i).1, fun i => (word i).2] at e
  exact ⟨e.1, e.1.trans_lt (by omega), e.2⟩

private def offset : Fin 5509 × Fin 256 ≃ Fin 1410304 := finProdFinEquiv

private theorem offset_eq (p : Fin 5509) (j : Fin 256) :
    (offset (p,j)).val = p.val * 256 + j.val := by
  delta offset
  rw [finProdFinEquiv_apply_val, Nat.mul_comm, Nat.add_comm]

private def polynomial (z : Payloads) (p : Fin 5509) : Norms (BitVec 128) :=
  let b := block fun j => z (offset (p,j))
  (BitVec.ofNat 128 b.1.toNat, b.2)

private theorem polynomial_eq (z : Payloads) (h : ∀ i, |z i| < 2^26) (p : Fin 5509) :
    (polynomial z p).1.toNat = ∑ j, (z (offset (p,j))).natAbs^2 ∧
    (polynomial z p).1.toNat < 2^63 ∧
      ∀ k, (polynomial z p).2.toNat ≤ k ↔ ∀ j, (z (offset (p,j))).natAbs ≤ k := by
  have e := block_eq (fun j => z (offset (p,j))) (fun j => h _)
  have fits := e.2.1
  delta polynomial
  dsimp only
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  exact e

private theorem merge_chunks (left right : List (Norms (BitVec 128))) :
    merge (left.foldl merge (0,0)) (right.foldl merge (0,0)) =
    (left ++ right).foldl merge (0,0) := by
  have : Std.Associative (merge (W := BitVec 128)) := by
    refine ⟨fun a b c => Prod.ext (BitVec.add_assoc _ _ _) (UInt32.toNat_inj.mp ?_)⟩
    simp only [merge, ctMax_eq, max_assoc]
  have ident (a : Norms (BitVec 128)) : merge a (0,0) = a := by
    refine Prod.ext (BitVec.add_zero _) (UInt32.toNat_inj.mp ?_)
    simp [merge, ctMax_eq]
  rw [List.foldl_append, ← List.foldl_assoc (op := merge (W := BitVec 128)), ident]

private def norms (z : Payloads) := reduce (polynomial z)

private theorem norms_eq (z : Payloads) (h : ∀ i, |z i| < 2^26) :
    (norms z).1.toNat = ∑ i, (z i).natAbs^2 ∧ (norms z).1.toNat < 2^79 ∧
    ∀ k, (norms z).2.toNat ≤ k ↔ ∀ i, (z i).natAbs ≤ k := by
  have poly := polynomial_eq z h
  have bound : ∑ p, (polynomial z p).1.toNat ≤ 5509 * 2^63 := by
    refine (Finset.sum_le_card_nsmul _ _ (2^63) (fun p _ => (poly p).2.1.le)).trans_eq ?_
    rw [Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have e := reduce_eq BitVec.toNat 128 rfl BitVec.toNat_add (polynomial z) (by omega)
  delta norms
  refine ⟨e.1.trans ?_, e.1.trans_lt (by omega), fun k => (e.2 k).trans ?_⟩
  · rw [← Equiv.sum_comp offset (fun i => (z i).natAbs^2), Fintype.sum_prod_type]
    exact Finset.sum_congr rfl fun p _ => (poly p).1
  · rw [← Equiv.forall_congr_right (q := fun i => (z i).natAbs ≤ k) offset, Prod.forall]
    exact forall_congr' fun p => (poly p).2.2 k

private def passes (t : Ticket) (x : Space) : Prop :=
  let c := actual (axis t) 64 x
  let n := norms x.2
  (∀ i, |c i| ≤ 31) ∧ (∀ e, value (autocorrelation c) e ≤ limit) ∧
  n.2 ≤ 234183 ∧ n.1 ≤ 913991147879040

private theorem acceptance (t : Ticket) (x : Space) (h : ∀ i, |x.2 i| < 2^26) :
    passes t x ↔ admissible t x := by
  have e := norms_eq x.2 h
  delta passes admissible within
  dsimp only
  rw [UInt32.le_iff_toNat_le, BitVec.le_def, e.1, e.2.2]
  rfl

end
end Whiteout.StepNorm
