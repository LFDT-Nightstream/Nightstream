import Fresh24SetupProduct
import Fresh24Registry

/-! Executable W24 setup commitment for Akita §4.5, checked against SuperNeo #296
`Akita.commit`, `Akita.pathCommit` and `Akita.Batch.registered_commit` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
namespace ProtogaLattice.Akita.Fresh24.SeedCommit
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open scoped BigOperators

private def matrixRow (setup : Array Fq) (d pieces width r : ℕ) (z : ℕ → ℕ → ℤ) : Array Fq :=
  row d pieces width (viewEntry setup d (pieces * width) r) z

private theorem matrixRow_eq {d n pieces width : ℕ} [NeZero d] {ι : Type} [Fintype ι]
    (code : ι ≃ Fin (pieces * width)) (setup : Array Fq) (r : Fin n) (z : ℕ → ℕ → ℤ)
    (bound : width * d ≤ 2 ^ 16) (small : ∀ c j, (z c j).natAbs ≤ 2 ^ 15)
    (v : ι → Rq d) (encoded : ∀ x, Poly.toRq d (Poly.ofFn d fun j => Fq.ofInt (z (code x) j)) = v x) :
    Poly.toRq d (matrixRow setup d pieces width r z) =
      (Setup.shared (flatOf setup) d n (pieces * width) code).mulVec v r := by
  unfold matrixRow
  rw [row_eq bound _ _ small, ← Fin.sum_univ_eq_sum_range, Matrix.mulVec, dotProduct]
  exact (Fintype.sum_equiv code _ _ fun x => by rw [shared_flatOf, encoded]).symm

private def digit (b δ : ℕ) (x : Fq) (u : ℕ) : ℤ :=
  balancedDigit b (lift b δ x.toZq) u

private theorem digitBound {b δ : ℕ} (even : b % 2 = 0) (atLeast : 2 ≤ b) (cap : b ≤ 65536)
    (x : Fq) (u : ℕ) : (digit b δ x u).natAbs ≤ 2 ^ 15 := by
  obtain ⟨lo, hi⟩ := balancedDigit_range even atLeast (lift b δ x.toZq) u
  unfold digit
  omega

private def source (whole : Array Fq) (block c j : ℕ) : ℤ :=
  digit 256 8 (Poly.get whole ((block * 64 + c / 8) * 512 + j)) (c % 8)

private def innerImage (setup whole : Array Fq) (block r : ℕ) : Array Fq :=
  matrixRow setup 512 4 128 r (source whole block)

private theorem innerImage_eq (setup whole : Array Fq) (block : Fin prefixShape.blocks)
    (r : Fin prefixShape.innerRank) :
    Poly.toRq 512 (innerImage setup whole block r) =
      (Key.ofSetup (flatOf setup) prefixShape).inner.mulVec
        (decompose prefixShape.sourceBase (prefixShape.pack (prefixTable whole) block)) r := by
  refine matrixRow_eq (d := 512) (n := 2) (pieces := 4) (width := 128)
    prefixShape.innerSetupCode setup r (source whole block) (by decide)
    (fun c j => digitBound (b := 256) (δ := 8) (by decide) (by decide) (by decide) _ _) _ ?_
  intro x
  change Poly.toRq prefixShape.innerDegree _ = _
  refine ext_coeff fun j small => ?_
  have digitCoeff := coeff_ofCoeffs (d := prefixShape.innerDegree)
    (fun i => fieldDigit prefixShape.sourceBase prefixShape.sourceDigits
      (coeff (prefixShape.pack (prefixTable whole) block x.1) i) x.2) small
  refine (Poly.coeff_toRq _ small).trans ((congrArg Fq.toZq (Poly.get_ofFn _ small)).trans ?_)
  rw [Fq.toZq_ofInt]
  refine Eq.trans ?_ digitCoeff.symm
  have tableCoeff := coeff_ofCoeffs (d := prefixShape.innerDegree)
    (fun i => prefixTable whole ((block * prefixShape.blockLength + x.1) * prefixShape.innerDegree + i)) small
  change _ = fieldDigit _ _ (coeff (prefixShape.pack (prefixTable whole) block x.1) j) _
  rw [show coeff (prefixShape.pack (prefixTable whole) block x.1) j = _ from tableCoeff]
  have pos : (prefixShape.innerSetupCode x).val = x.1.val * 8 + x.2.val := by change x.2.val + 8 * x.1.val = _; omega
  have u : x.2.val < 8 := x.2.isLt
  unfold source
  erw [pos, show (x.1.val * 8 + x.2.val) / 8 = x.1.val by omega,
    show (x.1.val * 8 + x.2.val) % 8 = x.2.val by omega]
  rfl

private def innerTable (matrix whole : Array Fq) : Array (Array (Array Fq)) :=
  Array.ofFn (n := 32) fun block =>
    Array.ofFn (n := 2) fun r => innerImage matrix whole block r

private def outerDigit (table : Array (Array (Array Fq))) (c j : ℕ) : ℤ :=
  let x := prefixShape.outerSetupCode.symm (Fin.ofNat 4096 c)
  let image := (table.getD x.1.val #[]).getD x.2.1.val #[]
  digit 16 16 (Poly.get image (x.2.2.1.val * 128 + j)) x.2.2.2.val

private def outerImage (matrix whole : Array Fq) : Array Fq :=
  matrixRow matrix 128 8 512 0 (outerDigit (innerTable matrix whole))

private noncomputable def innerDigits (matrix whole : Array Fq) (i : Fin prefixShape.blocks) :
    prefixShape.InnerDigits :=
  decompose prefixShape.openingBase ((Key.ofSetup (flatOf matrix) prefixShape).inner.mulVec
    (decompose prefixShape.sourceBase (prefixShape.pack (prefixTable whole) i)))

private theorem outerImage_eq (matrix whole : Array Fq) :
    Poly.toRq 128 (outerImage matrix whole) =
      (Key.ofSetup (flatOf matrix) prefixShape).outer.mulVec
        (prefixShape.sliceInput (innerDigits matrix whole) (0 : Fin 1)) (0 : Fin 1) := by
  refine matrixRow_eq (d := 128) (n := 1) (pieces := 8) (width := 512)
    prefixShape.outerSetupCode matrix 0 (outerDigit (innerTable matrix whole)) (by decide)
    (fun c j => digitBound (b := 16) (δ := 16) (by decide) (by decide) (by decide) _ _) _ ?_
  intro x
  let b : Fin prefixShape.blocks := ⟨x.1.val, x.1.isLt⟩
  have beq : prefixShape.sliceStart 0 + x.1 = b := Nat.zero_add _
  have slice := prefixShape.sliceInput_apply (innerDigits matrix whole) (0 : Fin 1) x.1 x.2 b beq x.1.isLt
  change Poly.toRq prefixShape.outerDegree _ = _
  refine ext_coeff fun j small => ?_
  have k := prefixShape.address_lt x.2.2.1 small
  refine (Poly.coeff_toRq _ small).trans ((congrArg Fq.toZq (Poly.get_ofFn _ small)).trans ?_)
  erw [Fq.toZq_ofInt, slice]
  unfold Shape.outerView
  rw [coeff_ofCoeffs _ small]
  unfold innerDigits decompose
  erw [coeff_ofCoeffs _ k, ← innerImage_eq matrix whole b x.2.1]
  erw [Poly.coeff_toRq _ k]
  unfold outerDigit
  have idx : Fin.ofNat 4096 (prefixShape.outerSetupCode x).val = prefixShape.outerSetupCode x := by
    apply Fin.ext
    exact Nat.mod_eq_of_lt (prefixShape.outerSetupCode x).isLt
  erw [idx, Equiv.symm_apply_apply]
  have hr : x.2.1.val < 2 := x.2.1.isLt
  have hb : x.1.val < 32 := x.1.isLt
  simp [innerTable, Array.getD, hb, hr, b]
  rfl

private def bitPlane (d inputDegree : ℕ) (image : Array Fq) (c j : ℕ) : ℤ :=
  let address := c * inputDegree + j
  let x := Poly.get image (address % d)
  if address / d < binaryDigits ∧ (-x.toZq).val / 2 ^ (address / d) % 2 = 1 then -1 else 0

private def binaryImage (d inputDegree : ℕ) (matrix image : Array Fq) : Array Fq :=
  matrixRow matrix inputDegree 1 128 0 (bitPlane d inputDegree image)

private theorem binaryImage_eq {d e : ℕ} [NeZero d] [NeZero e] (bound : 128 * e ≤ 2 ^ 16)
    (matrix image : Array Fq) (v : Fin 1 → Rq d) (rep : Poly.toRq d image = v 0) :
    Poly.toRq e (binaryImage d e matrix image) =
      (Setup.view ⟨e, 1, 128, false, 1⟩ (flatOf matrix)).mulVec (binaryDecompose 128 e v) 0 := by
  refine matrixRow_eq (d := e) (n := 1) (pieces := 1) (width := 128)
    (Equiv.refl (Fin 128)) matrix 0 (bitPlane d e image) bound
    (fun c j => by unfold bitPlane; dsimp only; split <;> decide) _ ?_
  intro x
  refine ext_coeff fun j small => ?_
  refine (Poly.coeff_toRq _ small).trans ((congrArg Fq.toZq (Poly.get_ofFn _ small)).trans ?_)
  rw [Fq.toZq_ofInt, binaryDecompose, coeff_ofCoeffs _ small]
  let address := x.val * e + j
  have inner := Nat.mod_lt address (NeZero.pos d)
  have see : sequence v (address % d) = (Poly.get image (address % d)).toZq := by
    calc sequence v (address % d) = coeff (v 0) (address % d) := by
           simpa only [Fin.val_zero, Nat.zero_mul, Nat.zero_add] using sequence_apply v 0 inner
         _ = _ := rep ▸ Poly.coeff_toRq _ inner
  change ((if address / d < binaryDigits ∧ _ then -1 else 0 : ℤ) : Zq) = _
  simp only [one_mul, show x.val * e + j = address by rfl, see, binaryDigit]
  by_cases inside : address / d < binaryDigits
  <;> by_cases one : (-(Poly.get image (address % d)).toZq).val / 2 ^ (address / d) % 2 = 1
  <;> simp_all [address]

def payload (matrix whole : Array Fq) : Array Fq :=
  binaryImage 64 32 matrix (binaryImage 128 64 matrix (outerImage matrix whole))

def finish (matrix : Array Fq) (images : ℕ → ℕ → Array Fq) : Array Fq :=
  let z := fun c j =>
    let x := prefixShape.outerSetupCode.symm (Fin.ofNat 4096 c)
    let image := images x.1.val x.2.1.val
    digit 16 16 (Poly.get image (x.2.2.1.val * 128 + j)) x.2.2.2.val
  let outer := matrixRow matrix 128 8 512 0 z
  binaryImage 64 32 matrix (binaryImage 128 64 matrix outer)

private theorem getTable (f : ℕ → ℕ → Array Fq) (b : Fin 32) (r : Fin 2) :
    (((Array.ofFn (n := 32) fun i => Array.ofFn (n := 2) fun j => f i.val j.val).getD b.val #[]).getD r.val #[]) = f b.val r.val := by
  simp [Array.getD, b.isLt, r.isLt]

theorem payload_of_rows (matrix whole : Array Fq) (images : ℕ → ℕ → Array Fq)
    (rows : ∀ b < 32, ∀ r < 2, row 512 4 128 (viewEntry matrix 512 512 r)
      (fun c j => balancedDigit 256 (lift 256 8
        (Poly.get whole ((b * 64 + c / 8) * 512 + j)).toZq) (c % 8)) = images b r) :
    payload matrix whole = finish matrix images := by
  have found (b : Fin 32) (r : Fin 2) :
      ((innerTable matrix whole).getD b.val #[]).getD r.val #[] = images b.val r.val := by
    exact (getTable (innerImage matrix whole) b r).trans (rows b b.isLt r r.isLt)
  have digits : outerDigit (innerTable matrix whole) = (fun c j =>
      let x := prefixShape.outerSetupCode.symm (Fin.ofNat 4096 c)
      digit 16 16 (Poly.get (images x.1.val x.2.1.val) (x.2.2.1.val * 128 + j)) x.2.2.2.val) := by
    funext c j
    let x := prefixShape.outerSetupCode.symm (Fin.ofNat 4096 c)
    exact congrArg (fun im => digit 16 16 (Poly.get im (x.2.2.1.val * 128 + j)) x.2.2.2.val)
      (found ⟨x.1.val, x.1.isLt⟩ ⟨x.2.1.val, x.2.1.isLt⟩)
  exact congrArg (fun z => binaryImage 64 32 matrix
    (binaryImage 128 64 matrix (matrixRow matrix 128 8 512 0 z))) digits

theorem payload_eq (matrix whole : Array Fq) :
    Poly.toRq 32 (payload matrix whole) =
      (commit (Key.ofSetup (flatOf matrix) prefixShape) (prefixTable whole)).1 (0 : Fin 1) := by
  let key := Key.ofSetup (flatOf matrix) prefixShape
  let top : Fin 1 → Rq 128 := stack key.outer (prefixShape.sliceInput (innerDigits matrix whole))
  have outer : Poly.toRq 128 (outerImage matrix whole) = top 0 := outerImage_eq matrix whole
  have first := binaryImage_eq (d := 128) (e := 64) (by decide) matrix _ top outer
  exact binaryImage_eq (d := 64) (e := 32) (by decide) matrix _ _ first

private def checkRows (rows : Array Fq) : Option (Array Fq) → Bool
  | none => false
  | some whole => decide (payload (whole.extract 0 524288) whole = rows)

def checkRegistry : Bool :=
  checkRows verifierRows (Setup.expandTasks Setup.sampleSeed (2 ^ prefixVars))

attribute [local irreducible] payload

private theorem result {rows : Array Fq} {input : Option (Array Fq)} (h : checkRows rows input = true) :
    ∃ whole, input = some whole ∧ payload (whole.extract 0 524288) whole = rows := by
  cases input with
  | none => exact Bool.noConfusion h
  | some a =>
    refine ⟨a, rfl, ?_⟩
    simpa only [checkRows, decide_eq_true_eq] using h

private theorem checkRows_of_payload (rows whole : Array Fq)
    (value : payload (whole.extract 0 524288) whole = rows) : checkRows rows (some whole) = true := by
  simpa only [checkRows, decide_eq_true_eq] using value

section
attribute [local irreducible] verifierRows NightstreamFPrime.Spec.Compression.Akita.Replay.Setup.expand Setup.expandTasks

theorem checkRegistry_of_payload {whole : Array Fq} (seed : seededPrefix = some whole)
    (value : payload (whole.extract 0 524288) whole = verifierRows) : checkRegistry = true := by
  change Setup.expand Setup.sampleSeed (2^prefixVars) = some whole at seed
  have task := (Setup.expandTasks_eq Setup.sampleSeed (2^prefixVars)).trans seed
  change checkRows verifierRows (Setup.expandTasks Setup.sampleSeed (2^prefixVars)) = true
  exact (congrArg (checkRows verifierRows) task).trans (checkRows_of_payload verifierRows whole value)

end

private theorem selected_eq (rows : Array Fq) (size : rows.size = 32) :
    selectedPayload rows (0 : Fin 1) = Poly.toRq 32 rows := by
  change ringOf 32 rows 0 = _
  have all : rows.extract 0 32 = rows := by rw [← size, Array.extract_size]
  change (ofCoeffs fun i => ((rows.extract 0 32).toList.getD i Fq.zero).toZq) = _
  rw [all]
  unfold Poly.toRq Poly.get
  congr 1
  funext i
  by_cases inside : i < rows.size <;> simp [List.getD_eq_getElem?_getD, Array.getD, inside]

attribute [local irreducible] verifierRows

theorem registered (passed : checkRegistry = true) :
    ∃ whole matrix, seededPrefix = some whole ∧
      Setup.expand Setup.sampleSeed (fold24 1).setupCount = some matrix ∧
      Batch.Registered (Key.ofSetup (flatOf matrix) prefixShape) (selectedPayload verifierRows)
        (prefixShape.pad (prefixTable whole))
        (commit (Key.ofSetup (flatOf matrix) prefixShape) (prefixTable whole)).2 := by
  obtain ⟨whole, input, computed⟩ := result (rows := verifierRows) (input := Setup.expandTasks Setup.sampleSeed (2 ^ prefixVars)) passed
  have expanded : seededPrefix = some whole := (Setup.expandTasks_eq _ _).symm.trans input
  obtain ⟨matrix, found, _, front⟩ := foldSetupPrefix expanded
  have sliced : whole.extract 0 524288 = matrix := by
    apply Array.toList_inj.mp
    simpa [Array.toList_extract] using front.symm
  rw [sliced] at computed
  refine ⟨whole, matrix, expanded, found, ?_⟩
  have same : selectedPayload verifierRows =
      (commit (Key.ofSetup (flatOf matrix) prefixShape) (prefixTable whole)).1 := by
    funext r
    have zero : r = (0 : Fin 1) := @Subsingleton.elim (Fin 1) _ _ _
    subst r
    rw [selected_eq _ offloadSlot_rows.2, ← computed]
    exact payload_eq matrix whole
  rw [same]
  exact Batch.registered_commit prefixHonest _ _

#audit_axioms ProtogaLattice.Akita.Fresh24.SeedCommit.payload_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.SeedCommit.registered

end ProtogaLattice.Akita.Fresh24.SeedCommit
