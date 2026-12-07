import ProtogaLattice.Proofs.Circuits.Stack.Size
import ProtogaLattice.Proofs.Circuits.Stack.VerifierSize
import ProtogaLattice.Implementation.Circuits.Lane.Verifier

/-!
# The step's verifier on the lane cube: its size

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4 and section 6, on
`Proofs.Circuits.Gadgets.GadgetSize`'s gadgets, as DR-027's `Proofs.Circuits.Stack.Size` and `Proofs.Circuits.Stack.VerifierSize`.
Every gadget's columns and rows depend only on the dimensions, so the verifier's size is a function
of them (`laneVerifierCols`, `laneVerifierRows`). Every row but the equality rows is a product, 3
columns and 3 rows in `E` and `2N − 1` in `R_q`.

* `laneMultFC_sized`: `3 + 3(s + 1)N`, one product for `μ_0`'s coefficient and one per entry.
* `laneOmegaFC_sized`: the two `eq` tables, the multipliers and `2(s + 1)` products in `R_q`.
* `laneKFC_sized`: two products in `R_q`. `laneWtKFC_sized`: `K(c)` for each of the `2s` matrix
  weights, `ẽ` over the whole point, and `sN` sums of 2 products in `E`.
* `laneValuesFC_sized`, `laneCheckFC_sized`, `laneFoldFC_sized`, `laneTranscriptFC_sized` and
  `laneAccDigestFC_sized`: the check's, the fold's, the transcript's and the digest's.
* `laneVerifierFC_sized`: the verifier on a digest of 4 forms.
* At v1 (`κ = 17`, `ℓ₀ = 6`, `ℓ₁ = 19`, `s = 4`, `ℓ₂ = 3`, `t = 1`, `b = 2`, `N = 64`, rounds of
  `8` elements of `E`), for a CCS of `F'`'s public shape (state width `4`, its `8` public cells on
  matrix `0` and its terms): the multipliers `K'`, 3,862 (`laneWtKFC_v1_sized`); the step's
  Poseidon2 calls, 178 (`laneStepCalls_v1`); and the verifier (`laneVerifier_v1_sized`).
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

open FormalCircuit
open RoK.Duplex (callsFrom)

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

/-! ## The gadgets -/

theorem laneMultFC_sized [Fact q.Prime] [Fact (NonSquare q r)] {ℓ₀ ℓ M s : ℕ}
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) (N : ℕ)
    (Tlo Tlam : List (ELin q)) (μ0 : ELin q) (K : Fin s → Fin N → ELin q) :
    (laneMultFC r idx bits N Tlo Tlam μ0 K).Sized (3 + 3 * ((s + 1) * N))
      (3 + 3 * ((s + 1) * N)) := by
  unfold laneMultFC
  refine ((eMulCircuit_sized r _ _).andThen fun _ =>
    (listFC_ofFn_sized _ (fun _ => 3) (fun _ => 3) fun _ => eMulCircuit_sized r _ _).mapOut
      _).congr ?_ ?_ <;>
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] <;> ring

theorem laneOmegaFC_sized [Fact q.Prime] [Fact (NonSquare q r)] {N κ ℓ₀ ℓ₁ s ℓ₂ t M : ℕ}
    [NeZero N] (hq : 2 * N < q) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (P : List (RLin q N)) :
    (laneOmegaFC r hq idx bits a P).Sized
      (3 * (2 ^ ℓ₀ - 1) + (3 * (2 ^ ℓ₂ - 1) + ((3 + 3 * ((s + 1) * N)) +
        (2 * N - 1) * ((s + 1) * 2))))
      (3 * (2 ^ ℓ₀ - 1) + (3 * (2 ^ ℓ₂ - 1) + ((3 + 3 * ((s + 1) * N)) +
        (2 * N - 1) * ((s + 1) * 2)))) := by
  unfold laneOmegaFC
  refine (eqVecFC_sized r ℓ₀ _).andThen fun _ => ?_
  refine (eqVecFC_sized r ℓ₂ _).andThen fun _ => ?_
  exact (laneMultFC_sized r idx bits N _ _ _ _).andThen fun _ =>
    (listFC_ringMul_sized hq _ _).mapOut _

omit [Fact (Odd q)] in
theorem laneC0FC_sized [Fact q.Prime] {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} [NeZero N] (hq : 2 * N < q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (P : List (RLin q N)) :
    (laneC0FC hq a P).Sized (2 * N - 1) (2 * N - 1) :=
  (ringMulCircuit_sized hq _ _).mapOut _

omit [Fact (Odd q)] in
theorem laneVAccFC_sized [Fact q.Prime] {N κ ℓ₀ ℓ₁ s ℓ₂ t M : ℕ} [NeZero N] (hq : 2 * N < q)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q))
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (P : List (RLin q N)) :
    (laneVAccFC hq idx Tβ a P).Sized ((2 * N - 1) + 2 * N) ((2 * N - 1) + 2 * N) :=
  (laneC0FC_sized hq a P).andThen fun _ =>
    (baseDotFC_sized _).congr (by rw [List.length_ofFn]) (by rw [List.length_ofFn])

omit [Fact (Odd q)] in
theorem laneKFC_sized [Fact q.Prime] {N ℓ₀ M : ℕ} [NeZero N] (hq : 2 * N < q)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q)) (c : RLin q N) :
    (laneKFC hq idx Tβ c).Sized ((2 * N - 1) + (2 * N - 1))
      ((2 * N - 1) + (2 * N - 1)) :=
  (ringMulCircuit_sized hq _ _).andThen fun _ => (ringMulCircuit_sized hq _ _).mapOut _

theorem laneWtKFC_sized [Fact q.Prime] {N ℓ₀ ℓ₁ s M : ℕ} [NeZero N] (hq : 2 * N < q)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q)) (ω : Fin ((s + 1) * 2) → RLin q N)
    (rc ρ : Fin (ℓ₀ + ℓ₁) → ELin q) :
    (laneWtKFC r hq idx Tβ ω rc ρ).Sized
      (s * 2 * ((2 * N - 1) + (2 * N - 1)) +
        (2 * (3 * (2 * (ℓ₀ + ℓ₁) - 1)) + s * N * 6))
      (s * 2 * ((2 * N - 1) + (2 * N - 1)) +
        (2 * (3 * (2 * (ℓ₀ + ℓ₁) - 1)) + s * N * 6)) := by
  unfold laneWtKFC
  refine ((listFC_sized _ fun c hc => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact laneKFC_sized hq idx Tβ _).congr (by rw [List.length_ofFn])
      (by rw [List.length_ofFn])).andThen fun _ => ?_
  refine (eTildeFC_sized r _ _).andThen fun _ => ?_
  exact ((listFC_sized (w := 6) (k := 6) _ fun c hc => by
    obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hc
    exact (dotFC_sized r _).congr (by rw [List.length_ofFn]) (by rw [List.length_ofFn])).mapOut
      _).congr (by rw [List.length_ofFn]) (by rw [List.length_ofFn])

theorem laneFinalVFC_sized {ℓ₀ ℓ₁ ℓz s : ℕ} (hℓ : 1 ≤ ℓ₀ + ℓ₁) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (Tρ : List (ELin q)) (x : Fin (cs.w + cs.w) → Lin q)
    (α ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (γ γ2 : ELin q) (v1 : Fin (s + 1) → ELin q) (v0 : ELin q) :
    (laneFinalVFC r b cs Tρ x α ρ γ γ2 v1 v0).Sized
      (3 * (2 * b - 2) + ((∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col)) +
        (3 * (cs.terms.map fun T => T.2.length - 1).sum + (3 + (3 * (2 * (ℓ₀ + ℓ₁) - 1) +
        (3 + 3))))))
      (3 * (2 * b - 2) + ((∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col)) +
        (3 * (cs.terms.map fun T => T.2.length - 1).sum + (3 + (3 * (2 * (ℓ₀ + ℓ₁) - 1) +
        (3 + 3)))))) := by
  unfold laneFinalVFC
  refine (ncFC_sized r b _).andThen fun _ => ?_
  refine (listFC_ofFn_sized _ _ _ fun l => lanePubFC_sized r hℓ Tρ x ρ _).andThen fun _ => ?_
  refine (termsFC_sized r _ cs.terms).andThen fun _ => ?_
  refine (eMulCircuit_sized r γ _).andThen fun _ => ?_
  refine ((eqFC_sized r _).congr (by rw [List.length_ofFn]) (by rw [List.length_ofFn])).andThen
    fun _ => ?_
  exact (eMulCircuit_sized r _ _).andThen fun _ => (eMulCircuit_sized r γ2 v0).mapOut _

/-! ## The check and the fold -/

/-- The check's values, with `msgs` elements of the round messages, `pub` rows for the public
values and `terms` for the CCS's terms: every one of their rows is a product in `E` or `R_q`, so
columns and rows agree. -/
def laneValuesSize (N ℓ₀ ℓ₁ s ℓ₂ t b msgs pub terms : ℕ) : ℕ :=
  3 * (2 ^ ℓ₀ - 1) + (3 * (2 ^ ℓ₀ - 1) + ((2 * N - 1) * (2 ^ t - t - 1) + (3 +
    (((2 * N - 1) + 2 * N) + (3 + (3 * msgs +
    ((3 * (2 * b - 2) + (pub + (terms + (3 + (3 * (2 * (ℓ₀ + ℓ₁) - 1) + (3 + 3)))))) +
    ((3 * (2 ^ ℓ₀ - 1) + (3 * (2 ^ ℓ₂ - 1) + ((3 + 3 * ((s + 1) * N)) +
      (2 * N - 1) * ((s + 1) * 2)))) +
    (((0 + 1) * 2 * ((2 * N - 1) + ((2 * N - 1) + 3 * N)) +
      (2 * (3 * (2 * ℓ₁ - 1)) + (0 + 1) * 6)) +
    ((s * 2 * ((2 * N - 1) + (2 * N - 1)) +
      (2 * (3 * (2 * (ℓ₀ + ℓ₁) - 1)) + s * N * 6)) + 3 * (2 ^ ℓ₂ - 1)))))))))))

section Check

variable {N κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))

theorem laneValuesFC_sized [Fact (NonSquare q r)] (hℓ : 1 ≤ ℓ₀ + ℓ₁) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q) :
    (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms v1 v0).Sized
      (laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (∑ i, (ms i).length)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum))
      (laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (∑ i, (ms i).length)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum)) := by
  unfold laneValuesFC laneValuesSize
  refine (eqVecFC_sized r ℓ₀ _).andThen fun _ => ?_
  refine (eqVecFC_sized r ℓ₀ _).andThen fun _ => ?_
  refine (powTabFC_sized hq t _).andThen fun _ => ?_
  refine (eMulCircuit_sized r γ γ).andThen fun _ => ?_
  refine (laneVAccFC_sized hq idx _ a _).andThen fun _ => ?_
  refine (eMulCircuit_sized r _ _).andThen fun _ => ?_
  refine ((chainFC_sized r _ _).congr (by rw [List.map_ofFn, List.sum_ofFn]; rfl)
    (by rw [List.map_ofFn, List.sum_ofFn]; rfl)).andThen fun _ => ?_
  refine (laneFinalVFC_sized r hℓ b cs _ x α ρ γ _ _ _).andThen fun _ => ?_
  refine (laneOmegaFC_sized r hq idx bits a _).andThen fun _ => ?_
  refine (accWtFC_sized r hq idx _ _ _ _ ρ).andThen fun _ => ?_
  refine (laneWtKFC_sized r hq idx _ _ _ ρ).andThen fun _ => ?_
  exact (eqVecFC_sized r ℓ₂ lam).mapOut _

/-- The check: its values, the two rows of `e = 0` or the final equality, and the two checks of
`λ⃗`. -/
theorem laneCheckFC_sized [Fact (NonSquare q r)] (hℓ : 1 ≤ ℓ₀ + ℓ₁) (b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (e : Lin q) (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (v1 v0 : Fin (s + 2) → ELin q)
    (Y1 Y0 : Fin 2 → RLin q N) :
    (laneCheckFC r hq idx bits b cs e x a α βlo γ ρ lam ms v1 v0 Y1 Y0).Sized
      (laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (∑ i, (ms i).length)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum) + (0 + (3 * (s + 2) + 3 * (s + 2))))
      (laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (∑ i, (ms i).length)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum) +
          (2 + ((3 * (s + 2) + 2) + (3 * (s + 2) + 2)))) := by
  unfold laneCheckFC
  refine (laneValuesFC_sized r hq idx bits hℓ b cs x a α βlo γ ρ lam ms v1 v0).andThen
    fun _ => ?_
  refine (condEqECircuit_sized _ _ _).andThen fun _ => ?_
  refine (lamCheckFC_sized r bits _ e v1 Y1).andThen fun _ => ?_
  exact (lamCheckFC_sized r bits _ e v0 Y0).mapOut _

omit [Fact (Odd q)] in
/-- The fold at `t ≥ 1`: `foldFC`'s `κ + 2 + 5t − 3` products in `R_q`. -/
theorem laneFoldFC_sized (ht : 1 ≤ t) (cm₀ cm₁ : Fin κ → RLin q N) (u₀ : RLin q N)
    (Y₀ Y₁ : Fin 2 → RLin q N) (σ δ α c : RLin q N) (F : Fin t → RLin q N)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q)
    (K : Fin s → Fin N → ELin q) :
    (laneFoldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ lam μ0 K).Sized
      ((2 * N - 1) * (κ + 2 + 5 * t - 3)) ((2 * N - 1) * (κ + 2 + 5 * t - 3)) :=
  (foldFC_sized hq ht cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F ρ).mapOut _

end Check

/-! ## The transcript and the digest -/

section Transcript

local notation "Q" => Params.v1Modulus

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ} (params : List ℕ)

/-- The transcript: `150` columns and rows per permutation call of the step's operations, then the
four challenges of `C`. -/
theorem laneTranscriptFC_sized (hN : N ≤ 64) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin Q)) (π : LStackProof Q N ℓ₀ ℓ₁ kh kh J t) :
    (laneTranscriptFC gates params hN x dig π).Sized
      (150 * callsFrom ((0 : Fin 13), Fin.last 12)
        (stackOps (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π) (stackClaimForms π)
          (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) + 4 * gates.cols)
      (150 * callsFrom ((0 : Fin 13), Fin.last 12)
        (stackOps (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π) (stackClaimForms π)
          (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) + 4 * gates.rows) := by
  have hpos : ∀ root : Fin 4 → Lin Q, (RoK.Duplex.init root : LState Q).pos = (0, Fin.last 12) :=
    fun _ => rfl
  unfold laneTranscriptFC
  refine ((opsFC_sized _ _).andThen (w₂ := 4 * gates.cols) (k₂ := 4 * gates.rows) fun n₁ => ?_).congr ?_ ?_
  · refine ((chalNFC_sized gates hN _).andThen (w₂ := 3 * gates.cols) (k₂ := 3 * gates.rows)
      fun n₂ => ?_).congr (by ring) (by ring)
    refine ((chalNFC_sized gates hN _).andThen (w₂ := 2 * gates.cols) (k₂ := 2 * gates.rows)
      fun n₃ => ?_).congr (by ring) (by ring)
    refine ((chalNFC_sized gates hN _).andThen (w₂ := gates.cols) (k₂ := gates.rows)
      fun n₄ => ?_).congr (by ring) (by ring)
    exact (chalNFC_sized gates hN _).mapOut _
  · rw [hpos]
  · rw [hpos]

/-- The step's permutation calls are DR-027's stacked step's with every round of `kh` elements. -/
theorem callsFrom_laneOps_shape (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (dig : List (Lin Q))
    (hdig : dig.length = 4) (π : LStackProof Q N ℓ₀ ℓ₁ kh kh J t) :
    callsFrom ((0 : Fin 13), Fin.last 12)
      (stackOps (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π) (stackClaimForms π)
        (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) = stackStepCalls N κ ℓ₀ ℓ₁ kh kh J ℓ₂ t w := by
  rw [callsFrom_stackOps, stackStepCalls]
  congr 3
  · unfold laneStmtForms stackStmtShape
    by_cases hw : w = 0 <;> simp [hw, hdig, vecForms_length]
  · simp [stackMsgForms, msgsShape, List.map_ofFn, Function.comp_def, eForms, List.length_flatMap]
  · simp [stackValueForms, eForms, List.length_flatMap, List.map_ofFn, Function.comp_def]
  · simp [stackClaimForms, vecForms_length]
  · simp [vecForms_length]

/-- The accumulator digest: `150` per call of the hash of its
`(κ + 2 + t + 2) N + 2(ℓ₀ + ℓ₁) + 2(ℓ₂ + 1 + sN)` forms. -/
theorem laneAccDigestFC_sized (a : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (laneAccDigestFC params a).Sized
      (150 * RoK.Duplex.hashCalls 12
        ((κ + 2 + t + 2) * N + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1 + s * N)) 4)
      (150 * RoK.Duplex.hashCalls 12
        ((κ + 2 + t + 2) * N + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1 + s * N)) 4) := by
  have hl : (laneAccForms a).length =
      (κ + 2 + t + 2) * N + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1 + s * N) := by
    simp only [laneAccForms, List.length_append, vecForms_length, rForms, List.length_ofFn,
      List.length_flatMap, eForms, List.length_cons, List.length_nil, smul_eq_mul, List.map_ofFn,
      Function.comp_def, List.sum_ofFn, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    ring
  rw [← hl]
  exact hashFC_sized _ _ _

end Transcript

/-! ## The verifier -/

/-- The verifier's columns, with `pub` rows for the public values and `terms` for the CCS's
terms. -/
def laneVerifierCols (N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms : ℕ) : ℕ :=
  (150 * stackStepCalls N κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t w + 4 * gates.cols) +
    ((laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (ℓ₀ * kh + ℓ₁ * kh) pub terms +
      (0 + (3 * (s + 2) + 3 * (s + 2)))) + (2 * N - 1) * (κ + 2 + 5 * t - 3))

/-- The verifier's rows. -/
def laneVerifierRows (N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms : ℕ) : ℕ :=
  (150 * stackStepCalls N κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t w + 4 * gates.rows) +
    ((laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (ℓ₀ * kh + ℓ₁ * kh) pub terms +
      (2 + ((3 * (s + 2) + 2) + (3 * (s + 2) + 2)))) + (2 * N - 1) * (κ + 2 + 5 * t - 3))

section Verifier

local notation "Q" => Params.v1Modulus

variable {r : ℕ} [Fact (NonSquare Q r)] {N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t : ℕ} [NeZero N]
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (params : List ℕ)
  (b : ℕ) (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)

/-- The verifier on a digest of 4 forms, its size from the dimensions alone: the transcript, the
check and the fold. -/
theorem laneVerifierFC_sized (hN : N ≤ 64) (hℓ : 1 ≤ ℓ₀ + ℓ₁) (ht : 1 ≤ t) (e : Lin Q)
    (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q)) (hdig : dig.length = 4)
    (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t) :
    (laneVerifierFC gates r idx bits params b cs hN e x dig π).Sized
      (laneVerifierCols gates N κ ℓ₀ ℓ₁ s ℓ₂ t b cs.w (mergedKh b cs.degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum))
      (laneVerifierRows gates N κ ℓ₀ ℓ₁ s ℓ₂ t b cs.w (mergedKh b cs.degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum)) := by
  unfold laneVerifierFC laneVerifierCols laneVerifierRows
  rw [← callsFrom_laneOps_shape x dig hdig π, ← stackMsgs_length_sum π]
  refine (laneTranscriptFC_sized gates params hN x dig π).andThen fun _ => ?_
  refine (laneCheckFC_sized r (v1_twoN_lt hN) idx bits hℓ b cs e _ _ _ _ _ _ _ _ _ _ _ _).andThen
    fun _ => ?_
  exact laneFoldFC_sized (v1_twoN_lt hN) ht _ _ _ _ _ _ _ _ _ _ _ _ _ _

end Verifier

/-! ## At v1 -/

section V1

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

/-- The multipliers `K'` at `s = 4`, `N = 64` and `2^19`: 8 matrix weights of 2 products in `R_q`,
2,032, `ẽ` over the 25 coordinates, 294, and 256 sums of 2 products in `E`, 1,536: 3,862 columns
and rows. -/
theorem laneWtKFC_v1_sized [Fact q.Prime] (hq : 2 * 64 < q) (Tβ : List (ELin q))
    (ω : Fin ((4 + 1) * 2) → RLin q 64) (rc ρ : Fin (6 + 19) → ELin q) :
    (laneWtKFC r hq (binEquiv 6) Tβ ω rc ρ).Sized 3862 3862 :=
  laneWtKFC_sized r hq _ Tβ ω rc ρ

set_option maxRecDepth 100000 in
/-- The step's Poseidon2 calls at v1 and `2^19`, every round of 8 elements of `E`: 178. -/
theorem laneStepCalls_v1 :
    stackStepCalls 64 17 6 19 (mergedKh 2 7) (mergedKh 2 7) (4 + 2) 3 1 4 = 178 := by
  decide +kernel

end V1

end ProtogaLattice.Exec.Circuit
