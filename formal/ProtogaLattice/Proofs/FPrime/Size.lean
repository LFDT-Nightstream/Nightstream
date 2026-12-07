import ProtogaLattice.Proofs.FPrime.Stack.Size
import ProtogaLattice.Proofs.Circuits.Lane.Size
import ProtogaLattice.Proofs.FPrime.Transition

/-!
# `F'` over the step on the lane cube: its size

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4 and section 6, as DR-027's
`Proofs.FPrime.Stack.Size`. Every stage's columns and rows depend only on the dimensions, so `F'`'s
size is a function of them (`laneFPrimeCols`, `laneFPrimeRows`).

* `laneAccScaleFC_sized`: one row per field element of an accumulator on the lane cube,
  `laneAccLen`, its multipliers' `sN` elements of `E` included.
* `laneFoldStepFC_sized`: `U_i`'s digest (`laneDigestSize`), the verifier on the lane cube and the
  scaling.
* `laneHashesFC_sized`: two state hashes, `U_{i+1}`'s digest, and a row per check of `z_i = z_0`,
  of `u_i`'s output state and of the public states.
* `laneFPrimeFC_sized`: `F'`, `laneFPrimeCols` columns and `laneFPrimeRows` rows.
* `laneFPrime_v1_sized`: at v1 (`κ = 17`, `ℓ₀ = 6`, `ℓ₁ = 19`, `s = 4`, `ℓ₂ = 3`, `t = 1`, `b = 2`,
  `N = 64`, a state of 4, `L = 2^6`) on the shape `linkedCCS (2^25) 4 [] (2^ℓz)`, 93,783 columns
  and 93,854 rows for every `ℓz`: the guard's 9 and 10, two digests of 1,978 elements in 165 calls
  each, the verifier's 41,696 and 41,750, the scaling's 1,978, two state hashes of 2 calls each and
  16 rows of checks.
-/

namespace ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

open FormalCircuit

/-! ## Sizes as functions of the dimensions -/

/-- An accumulator's field elements on the lane cube: `cm`, `Ŷ`, `β`, `e` and `u` of `N` each, and
`r`, `λ⃗`, `μ_0` and the `sN` entries of `K` of 2 each. -/
def laneAccLen (N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) : ℕ :=
  (κ + 2 + t + 2) * N + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1 + s * N)

/-- An accumulator's digest: `150` per call of the hash of its elements, squeezing 4. -/
def laneDigestSize (N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) : ℕ :=
  150 * RoK.Duplex.hashCalls 12 (laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4

/-- `F'`'s columns, from its dimensions, its CCS's `pub` and `terms`, the state width `zw` and the
guard's `k`: the guard's, the fold's and the state hashes'. -/
def laneFPrimeCols (N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms zw k : ℕ) : ℕ :=
  (2 + (1 + k)) +
    ((laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneVerifierCols .products N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms +
      laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)) +
    (stateHashSize zw w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + stateHashSize zw w)))

/-- `F'`'s rows. -/
def laneFPrimeRows (N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms zw k : ℕ) : ℕ :=
  (2 + (1 + (k + 1))) +
    ((laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneVerifierRows .products N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms +
      laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)) +
    (stateHashSize zw w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
      (stateHashSize zw w + (zw + 3 * w)))))

/-! ## `F'`'s stages -/

section Stages

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

theorem eMatScaleFC_sized {k n : ℕ} (e : Lin Q) (v : Fin k → Fin n → ELin Q) :
    (eMatScaleFC e v).Sized (k * (n * (1 + 1))) (k * (n * (1 + 1))) :=
  forFC_sized _ _ fun i => eVecScaleFC_sized e (v i)

/-- The scaling: one row and one column per field element of the accumulator. -/
theorem laneAccScaleFC_sized (e : Lin Q) (V : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneAccScaleFC e V).Sized (laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t) (laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t) := by
  have h : (laneAccScaleFC e V).Sized
      (κ * (N * 1) + ((ℓ₀ + ℓ₁) * (1 + 1) + (ℓ₂ * (1 + 1) + ((1 + 1) + (s * (N * (1 + 1)) +
        (2 * (N * 1) + (t * (N * 1) + (N * 1 + N * 1))))))))
      (κ * (N * 1) + ((ℓ₀ + ℓ₁) * (1 + 1) + (ℓ₂ * (1 + 1) + ((1 + 1) + (s * (N * (1 + 1)) +
        (2 * (N * 1) + (t * (N * 1) + (N * 1 + N * 1)))))))) := by
    unfold laneAccScaleFC
    refine (vecScaleNFC_sized e _).andThen fun _ => ?_
    refine (eVecScaleFC_sized e _).andThen fun _ => ?_
    refine (eVecScaleFC_sized e _).andThen fun _ => ?_
    refine (eScaleFC_sized e _).andThen fun _ => ?_
    refine (eMatScaleFC_sized e _).andThen fun _ => ?_
    refine (vecScaleNFC_sized e _).andThen fun _ => ?_
    refine (vecScaleNFC_sized e _).andThen fun _ => ?_
    exact (rScaleNFC_sized e _).andThen fun _ => (rScaleNFC_sized e _).mapOut _
  exact h.congr (by unfold laneAccLen; ring) (by unfold laneAccLen; ring)

theorem laneAccDigestFC_length (params : List ℕ)
    (a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (n : ℕ) :
    ((laneAccDigestFC params a).main.output n).length = 4 :=
  hashFC_length _ _ 4 n

theorem laneAccDigestFC_sized' (params : List ℕ)
    (a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneAccDigestFC params a).Sized (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t)
      (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t) :=
  laneAccDigestFC_sized params a

end Stages

/-! ## `F'` -/

section FPrime

open ProtogaLattice.Exec.IVC

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]
  (X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hN : N ≤ 64) (k : ℕ) (hk : 2 ^ k + 1 < Q)

/-- The fold: `U_i`'s digest, the verifier on the lane cube and the scaling. -/
theorem laneFoldStepFC_sized (hℓ : 1 ≤ ℓ₀ + ℓ₁) (ht : 1 ≤ t) (inp : LaneFInput X) (zf : Lin Q) :
    (laneFoldStepFC X hN inp zf).Sized
      (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (laneVerifierCols .products N κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.dk.cs.w (mergedKh X.b X.dk.cs.degree)
          (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((X.dk.cs.mats l).filter fun c => X.dk.cs.isPub c.col))
          (3 * (X.dk.cs.terms.map fun T => T.2.length - 1).sum) +
        laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t))
      (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (laneVerifierRows .products N κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.dk.cs.w (mergedKh X.b X.dk.cs.degree)
          (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((X.dk.cs.mats l).filter fun c => X.dk.cs.isPub c.col))
          (3 * (X.dk.cs.terms.map fun T => T.2.length - 1).sum) +
        laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)) := by
  unfold laneFoldStepFC
  refine (laneAccDigestFC_sized' X.params inp.U).andThen fun n => ?_
  refine (laneVerifierFC_sized .products X.idx X.bits X.params X.b X.dk.cs hN hℓ ht _ _ _
    (laneAccDigestFC_length X.params inp.U n) _).andThen fun _ => ?_
  exact (laneAccScaleFC_sized _ _).mapOut _

/-- The fold's first result, the digest's forms, is 4 forms long. -/
theorem laneFoldStepFC_length (inp : LaneFInput X) (zf : Lin Q) (n : ℕ) :
    ((laneFoldStepFC X hN inp zf).main.output n).1.length = 4 := by
  unfold laneFoldStepFC
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  exact laneAccDigestFC_length _ _ _

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- The state hashes on a digest of 4 forms: `h_i`, `U_{i+1}`'s digest and `x`, then a row per
check of `z_i = z_0`, of `u_i`'s output state, of `s_in` and of `s_out`. -/
theorem laneHashesFC_sized (inp : LaneFInput X) (zf : Lin Q) (dig : List (Lin Q))
    (hdig : dig.length = 4) (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneHashesFC X inp zf dig U').Sized
      (stateHashSize X.zw X.dk.cs.w +
        (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + stateHashSize X.zw X.dk.cs.w))
      (stateHashSize X.zw X.dk.cs.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (stateHashSize X.zw X.dk.cs.w + (X.zw + 3 * X.dk.cs.w)))) := by
  have hsh : ∀ (i : Lin Q) (z : Fin X.zw → Lin Q) (d : List (Lin Q)), d.length = 4 →
      (hashFC (rootForms X.stateTag) (stateForms inp.key i inp.z0 z d) X.dk.cs.w).Sized
        (stateHashSize X.zw X.dk.cs.w) (stateHashSize X.zw X.dk.cs.w) :=
    fun i z d hd => (hashFC_sized _ _ _).congr (by rw [stateForms_length, hd]; rfl)
      (by rw [stateForms_length, hd]; rfl)
  unfold laneHashesFC
  refine (hsh _ _ _ hdig).andThen fun _ => ?_
  refine (laneAccDigestFC_sized' X.params U').andThen fun n => ?_
  refine ((hsh _ _ _ (laneAccDigestFC_length X.params U' n)).andThen
    (w₂ := X.zw * 0 + (X.dk.cs.w * 0 + (X.dk.cs.w * 0 + X.dk.cs.w * 0)))
    (k₂ := X.zw * 1 + (X.dk.cs.w * 1 + (X.dk.cs.w * 1 + X.dk.cs.w * 1))) fun _ => ?_).congr
    (by ring) (by ring)
  refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
  refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
  refine (forFC_sized _ _ fun _ => eqCircuit_sized _ _).andThen fun _ => ?_
  exact (forFC_sized _ _ fun _ => eqCircuit_sized _ _).mapOut _

/-- `F'` takes `laneFPrimeCols` columns and `laneFPrimeRows` rows. -/
theorem laneFPrimeFC_sized (hℓ : 1 ≤ ℓ₀ + ℓ₁) (ht : 1 ≤ t) (inp : LaneFInput X) :
    (laneFPrimeFC X hN k hk inp).Sized
      (laneFPrimeCols N κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.dk.cs.w (mergedKh X.b X.dk.cs.degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((X.dk.cs.mats l).filter fun c => X.dk.cs.isPub c.col))
        (3 * (X.dk.cs.terms.map fun T => T.2.length - 1).sum) X.zw k)
      (laneFPrimeRows N κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.dk.cs.w (mergedKh X.b X.dk.cs.degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((X.dk.cs.mats l).filter fun c => X.dk.cs.isPub c.col))
        (3 * (X.dk.cs.terms.map fun T => T.2.length - 1).sum) X.zw k) := by
  unfold laneFPrimeCols laneFPrimeRows laneFPrimeFC
  refine (iterGuardFC_sized k hk _).andThen fun _ => ?_
  refine (laneFoldStepFC_sized X hN hℓ ht inp _).andThen fun n => ?_
  exact laneHashesFC_sized X inp _ _ (laneFoldStepFC_length X hN inp _ n) _

end FPrime

/-! ## At v1 -/

section V1

open ProtogaLattice.Exec.IVC

attribute [local instance high] neZero_64

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneIVC Q r 64 M 17 6 19 ℓz 4 3 1)
  (hk : 2 ^ 6 + 1 < Q)

/-- On v1's dimensions at `2^19` and `κ = 17`, `F'`'s size is `laneFPrimeFC_sized`'s formula with
the shape `linkedCCS (2^25) 4 [] (2^ℓz)`'s numbers: public state `w = 4`, degree 7, 8 public cells
and 21 for the terms. -/
theorem laneFPrimeFC_v1 (hcs : X.dk.cs = linkedCCS (2 ^ (6 + 19)) 4 [] (2 ^ ℓz)) (hb : X.b = 2)
    (hzw : X.zw = 4) (inp : LaneFInput X) :
    (laneFPrimeFC X le_rfl 6 hk inp).Sized
      (laneFPrimeCols 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21 4 6)
      (laneFPrimeRows 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21 4 6) := by
  have h8 : 4 + 4 < 2 ^ ℓz := by
    have h := X.dk.two_w_lt
    rw [hcs] at h
    exact h
  have hpub : (∑ l : Fin 4, lanePubSize 6 19 ((X.dk.cs.mats l).filter
      fun c => X.dk.cs.isPub c.col)) = 73 := by
    rw [hcs]
    exact lanePubSize_linked_v1 h8
  refine (laneFPrimeFC_sized X le_rfl 6 hk (by omega) le_rfl inp).congr ?_ ?_ <;>
    rw [hpub, hcs, hb, hzw] <;> rfl

set_option maxRecDepth 100000 in
/-- `F'` on the lane cube at v1, `2^19` and `κ = 17`, on the shape `linkedCCS (2^25) 4 [] (2^ℓz)`:
93,783 columns and 93,854 rows, `laneFPrimeFC_sized`'s formula evaluated there, for every
`ℓz`. -/
theorem laneFPrime_v1_sized (hcs : X.dk.cs = linkedCCS (2 ^ (6 + 19)) 4 [] (2 ^ ℓz))
    (hb : X.b = 2) (hzw : X.zw = 4) (inp : LaneFInput X) :
    (laneFPrimeFC X le_rfl 6 hk inp).Sized 93783 93854 := by
  refine (laneFPrimeFC_v1 X hk hcs hb hzw inp).congr ?_ ?_
  · rw [laneFPrimeCols, laneVerifierCols, laneStepCalls_v1]
    decide +kernel
  · rw [laneFPrimeRows, laneVerifierRows, laneStepCalls_v1]
    decide +kernel

end V1

end ProtogaLattice.Exec.Circuit
