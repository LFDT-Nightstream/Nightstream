import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-015's merged sum-check, executable: the round messages, the closed forms and the prover

DR-015 (`paper/decisions/DR-015-merged-sumcheck.md`), section 2. Each `def … : Prop` states one
claim and the `theorem` after it proves it from the library (`Implementation/Folding/Merged/Computation/`). As in
`tests/Exec/ExecFiatShamir.lean`, the targets name the executable definitions they are about.

* `MergedRoundMessages`: on nonempty messages the recovered round polynomials pass the round checks
  with the messages' lengths as the bounds, so the verifier checks the final value only; and on
  the messages of polynomials that pass the round checks the recovered polynomials are those.
* `MergedClosedForms`: the verifier's `v_acc`, `K̃_i`, `ẽ_a` and final value are the spec's
  (`vAcc`, `kVec`'s multilinear extension, `eCoord`'s, `mergedFinal`), by part 1's closed forms.
  `MergedFinalCheck`: the verifier's check accepts exactly when `mergedAccepts` does on the
  recovered polynomials.
* `MergedHonestProver`: the executable honest prover is `mergedHonest`.
* `MergedCoeffRounds`: in each coefficient round, the honest prover's accumulator term is `γ²`
  times the round's message of `∑_i K̃_i · X̃_i` on the coefficient variables, from the
  accumulator's claims `X_i` at its point.
* `MergedClaimsByColumn`: the claim of a matrix at a point, summed by column, is the claim summed
  by cell: `∑_b μ_{l,a}(b) · w′_b`, with `μ_{l,a}(b)` column `b`'s cells weighted by
  `coord_a(eq(r, j))` at their rows.
* `MergedRoundZero`: round 0's range term, `∑_y NC(c_{y,0} + x (c_{y,1} − c_{y,0})) · e_y` in `E`,
  is coordinate by coordinate the residue of the same sum in integers on the centred values, for
  every `b`; and modulo `2^64 − 59` an integer `s` has the residue of `(s mod 2^64) + 59 ⌊s / 2^64⌋`.
* `MergedRangeBound`: the coefficient rounds after round 0. An entry `∑_k ofBase(c_k) · ℓ_k` is,
  coordinate by coordinate, the residue of the integer sum of the centred values' products;
  `NC(v) = v · ∏_{k=1}^{b−1} (v · v − k²)`; the coordinates of `∑_y n_y · e_y` are the residues of
  sums of word products; a 128-bit lazy sum wraps at most once a step, is exact with its wraps, and
  reduces by `2^128 ≡ 59²`; and the CCS term factors out of the sum over the positions.
* `MergedPositionRound`: the position rounds. A line stepped by its slope `n` times is its value at
  `n`; Rust's square chain for `v^e` is `v^e`; a term multiplied out along its list of matrices is
  the product of its distinct matrices' square chains to their counts, times its coefficient; a
  sum over the pairs of a product of two lines is three sums, at `1 − x`, `x` and `x · x − x`; and
  the round's constants factor out of the sum over the pairs.
* `MergedBindLinear`: the ring tables bound to `E`. Once every coefficient bit is bound, a ring
  element's entry `∑_k ofBase(c_k) · ℓ_k` is linear, so `L_0`'s entry at `j` is `w_j`'s and
  `L_{l+1}`'s is matrix `l` applied in `E` to the entries of `w′`, with column `0` read as `u`; and a
  product with `ofBase c` is `c` times each coordinate.
* `MergedNextWitness`: the next witness's product in small integers. Coefficient `k` of `x * y` in
  `R_q` is the residue of the integer negacyclic convolution of the centred coefficients, which is
  `∑_j centre(y_j) · negaRows (centre x) (k + N − j)`, a row of `x` a coefficient of `y`; and at v1,
  for a challenge `c` and `d` with `infNorm d ≤ 1`, that sum over any set of `j` is at most `128`
  in size.

The step that runs them through DR-008's transcript is `tests/Exec/ExecFiatShamir.lean`'s.
-/

namespace ProtogaLattice.Tests.ExecMerged

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols
  ProtogaLattice.Exec

/-! ## The rounds and the closed forms -/

/-- On nonempty messages, the recovered round polynomials pass the round checks for the claimed
sum, with each message's length as its round's degree bound, and the verifier's output claim is
the last claim of the chain. On the messages of round polynomials that pass the round checks with
the bounds `K i ≥ 1`, the recovered polynomials are those polynomials. -/
def MergedRoundMessages : Prop :=
  ∀ (q r : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] (ℓ : ℕ),
    (∀ (D : Fin ℓ → ℕ) (ms : Fin ℓ → List (Fq2 q r)), (∀ i, (ms i).length = D i ∧ 0 < D i) →
      ∀ (ρ : Fin ℓ → Fq2 q r) (c₀ : Fq2 q r),
        RoundChecksAt D c₀ (fun i => (roundPolys ms ρ c₀ i).toPoly) ρ ∧
          reducedClaim c₀ (fun i => (roundPolys ms ρ c₀ i).toPoly) ρ =
            roundClaim ms ρ c₀ ℓ le_rfl) ∧
    ∀ (K : Fin ℓ → ℕ), (∀ i, 1 ≤ K i) → ∀ (g : Fin ℓ → UPoly (Fq2 q r)) (ρ : Fin ℓ → Fq2 q r)
      (c₀ : Fq2 q r), RoundChecksAt K c₀ (fun i => (g i).toPoly) ρ →
      ∀ i, (roundPolys (fun j => List.ofFn (compress (K j) (g j))) ρ c₀ i).toPoly = (g i).toPoly

theorem mergedRoundMessages : MergedRoundMessages :=
  fun _ _ _ _ _ _ => ⟨fun _ _ hms ρ c₀ => ⟨roundChecksAt_roundPolys hms ρ c₀,
    reducedClaim_roundPolys _ ρ c₀⟩, fun _ hK _ _ _ h i => toPoly_roundPolys hK h i⟩

/-- The verifier's closed forms are the spec's: `v_acc = ct(ê(β_lo) · (e + ∑_i pow_i(β) Y_i))`,
`K̃_i(x) = ct(ê(β_lo) · pow_i(β) · a(x))`, `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` and
`ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2u)`, and the final value, for a layout of `M ≥ 2μ` slots. -/
def MergedClosedForms : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] (ℓ₀ ℓ₁ s κ t : ℕ),
    μ ≤ M → ∀ idx : (Fin ℓ₀ → Bool) ≃ Fin M,
      (∀ (n : ℕ) (β : Fin t → RqC q μ) (βlo : Fin ℓ₀ → Fq2 q r) (e : RqC q μ)
          (Y : Fin n → RqC q μ),
        vAccC idx β βlo e Y = vAcc (negaCoeffRep q μ) (negaCtTwist (Fq2 q r) μ) idx
          (fun l => RqC.toRq (β l)) βlo (RqC.toRq e) fun i => RqC.toRq (Y i)) ∧
      (∀ (β : Fin t → RqC q μ) (βlo x : Fin ℓ₀ → Fq2 q r) (i : ℕ),
        kTildeC idx β βlo x i = MvPolynomial.eval x (mle (K := Fq2 q r) (kVec (negaCoeffRep q μ)
          (negaCtTwist (Fq2 q r) μ) idx (fun l => RqC.toRq (β l)) βlo i))) ∧
      (∀ (rc x : Fin ℓ₁ → Fq2 q r) (a : Fin 2),
        eTildeC rc x a = MvPolynomial.eval x (mle (eCoord Fq2.basis rc a))) ∧
      ∀ (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
        (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
        (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
        (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ),
        mergedFinalC idx b cs x inst α βlo γ ρ Y1 Y0 =
          mergedFinal (negaCoeffRep q μ) (negaCtTwist (Fq2 q r) μ) idx Fq2.basis b cs.toSpec
            cs.pubSet (cs.pubVals x) (toRqAcc inst) α βlo γ ρ (fun i => RqC.toRq (Y1 i))
            fun i => RqC.toRq (Y0 i)

theorem mergedClosedForms : MergedClosedForms :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ hM idx => ⟨fun _ β βlo e Y => vAccC_eq idx β βlo e Y,
    fun β βlo x i => kTildeC_eq hM idx β βlo x i, fun rc x a => eTildeC_eq rc x a,
    fun b cs x inst α βlo γ ρ Y1 Y0 => mergedFinalC_eq hM idx b cs x inst α βlo γ ρ Y1 Y0⟩

/-- The verifier's check, the claims run from `γ² v_acc` and the last one compared with the final
value, accepts exactly when the spec's verifier on one path, `mergedAccepts`, accepts the recovered
round polynomials, for messages of the lengths `mergedDeg` and `b ≥ 1`. -/
def MergedFinalCheck : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] (ℓ₀ ℓ₁ s κ t b : ℕ),
    μ ≤ M → 1 ≤ b → ∀ (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
      (x : Fin (cs.w + cs.w) → Fin q)
      (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
      (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
      (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)),
      (∀ i, (ms i).length = mergedDeg ℓ₀ ℓ₁ b cs.degree i) →
      ∀ Y1 Y0 : Fin ((s + 1) * 2) → RqC q μ,
        mergedHolds idx b cs x inst α βlo γ ρ ms Y1 Y0 = true ↔
          mergedAccepts (negaCoeffRep q μ) (negaCtTwist (Fq2 q r) μ) idx Fq2.basis b cs.toSpec
            cs.pubSet (cs.pubVals x) (toRqAcc inst) α βlo γ ρ
            (fun i => (roundPolys ms ρ (γ ^ 2 * vAccC idx inst.β βlo inst.e inst.Y) i).toPoly)
            (fun i => RqC.toRq (Y1 i)) fun i => RqC.toRq (Y0 i)

theorem mergedFinalCheck : MergedFinalCheck :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ hM hb idx cs x inst α βlo γ ρ _ hms Y1 Y0 =>
    mergedHolds_iff hM hb idx cs x inst α βlo γ ρ hms Y1 Y0

/-- The executable honest prover, on the accumulator witness `w_0` and the fresh witness `w_1`, is
the spec's `mergedHonest` at the public values `x`, when the decoded `w_1` holds `x` at its public
columns. -/
def MergedHonestProver : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] (ℓ₀ ℓ₁ s κ t b : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (x : Fin (cs.w + cs.w) → Fin q) (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ), cs.pubOf (decodeC w1) = x →
      (mergedHonestC b idx cs inst w0 w1).toSpec =
        mergedHonest (negaCoeffRep q μ) (negaCtTwist (Fq2 q r) μ) idx Fq2.basis (binEquiv ℓ₁) b
          cs.toSpec cs.pubSet (cs.pubVals x) (toRqAcc inst) (fun i => RqC.toRq (w0 i))
          fun i => RqC.toRq (w1 i)

theorem mergedHonestProver : MergedHonestProver :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ b idx cs x inst w0 w1 hx =>
    toSpec_mergedHonestC b idx cs x inst w0 w1 hx

/-- In each coefficient round `i < ℓ₀`, on any challenge path `ρ`, the message of the honest prover
for the accumulator's linear equation `L` is the message of `Q` with the accumulator's tables `L_l`
zero, plus `γ²` times the round's message of `∑_i K̃_i(X_lo) · X̃_i(X_lo)` on the `ℓ₀` coefficient
variables alone, where `X_{2l+a} = ∑_j coord_a(eq(r, j)) L_l(u, w_0)_j` are the accumulator's
claims at its own point `r` and `X̃_i` the multilinear extension of `X_i`'s coefficients. -/
def MergedCoeffRounds : Prop :=
  ∀ (q r μ M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (ℓ₀ ℓ₁ s t b : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (i : Fin ℓ₀),
    (((mergedHonestLC (t := t) b idx cs L w0 w1).sc α βlo γ).run.msgs ρ
        (Fin.castAdd ℓ₁ i)).toPoly =
      ((VPoly.prover (mergedVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
          (fun l => mulVecTab cs l (decodeC w1)) (fun i => kVecP idx (L.ω i) βlo)
          (eCoordC (eqVec L.r)) (fun _ _ => 0) α γ)).msgs ρ (Fin.castAdd ℓ₁ i)).toPoly +
        Polynomial.C (γ ^ 2) * ((VPoly.prover (accLoVPoly idx (fun i => kVecP idx (L.ω i) βlo)
          (accClaimsC cs L w0))).msgs (fun j => ρ (Fin.castAdd ℓ₁ j)) i).toPoly

theorem mergedCoeffRounds : MergedCoeffRounds :=
  fun _ _ _ _ _ _ _ _ _ _ b idx cs L w0 w1 α βlo γ ρ i =>
    msgs_mergedHonestLC_coeff b idx cs L w0 w1 α βlo γ ρ i

/-- The claim of matrix `l` of the private CCS at a point `r`, `∑_j coord_a(eq(r, j)) (M_l w′)_j`,
summed by column: `∑_b μ_{l,a}(b) · w′_b`, with `w′_0 = u`, `w′_b = w_b`, and `μ_{l,a}(b)` the sum
of `coord_a(eq(r, j)) · v` over the cells `(j, b, v)` of matrix `l` in column `b`. -/
def MergedClaimsByColumn : Prop :=
  ∀ (q r μ : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] (ℓ₁ s : ℕ)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (u : RqC q μ) (w : Fin (2 ^ ℓ₁) → RqC q μ)
    (rc : Fin ℓ₁ → Fq2 q r) (l : Fin s) (a : Fin 2),
    claimsOfVec (Vector.ofFn (claimLC cs u w l.succ)) rc a =
      sumCube ℓ₁ fun b =>
        RqC.scale (colWeightC cs rc l a (binEquiv ℓ₁ b)) (ringValUC u w (binEquiv ℓ₁ b))

theorem mergedClaimsByColumn : MergedClaimsByColumn :=
  fun _ _ _ _ _ _ _ _ cs u w rc l a => claimsOfVec_claimLC_succ cs u w rc l a

/-- Round 0's range term in small integers: for residues `c_{y,0}`, `c_{y,1}` at slot pair `y` and
any `e_y` in `E`, coordinate `i` of `∑_y NC(c_{y,0} + x (c_{y,1} − c_{y,0})) · e_y`, with
`NC(Y) = ∏_{a=−b+1}^{b−1} (Y − a)`, is the residue of the integer sum
`∑_y NC(d_{y,0} + x (d_{y,1} − d_{y,0})) · centre(coord_i e_y)` with `d = centre c`, for every `b`
and every point `x`; and modulo `2^64 − 59` an integer `s` has the residue of
`(s mod 2^64) + 59 ⌊s / 2^64⌋`. -/
def MergedRoundZero : Prop :=
  (∀ (q r : ℕ) [NeZero q] (k b x : ℕ) (c : Fin k → Fin 2 → Fin q) (e : Fin k → Fq2 q r)
      (i : Fin 2),
    (∑ y, (∏ a ∈ Finset.Ioo (-(b : ℤ)) b, (Fq2.ofBase (c y 0) +
        (x : Fq2 q r) * (Fq2.ofBase (c y 1) - Fq2.ofBase (c y 0)) - (a : Fq2 q r))) * e y).coord i =
      ofInt (∑ y, (∏ a ∈ Finset.Ioo (-(b : ℤ)) b,
        (centre (c y 0) + x * (centre (c y 1) - centre (c y 0)) - a)) * centre ((e y).coord i))) ∧
  ∀ s : ℤ, (ofInt s : Fin Params.v1Modulus) =
    Fin.ofNat _ (s % 2 ^ 64).toNat + ofInt (59 * (s / 2 ^ 64))

theorem mergedRoundZero : MergedRoundZero :=
  ⟨fun _ _ _ _ b x c e i => coord_roundZero b x c e i, ofInt_split⟩

/-- The coefficient rounds after round 0, in integers and lazy sums: for residues `c_k` and any
`ℓ_k` in `E`, coordinate `i` of `∑_k ofBase(c_k) · ℓ_k` is the residue of
`∑_k centre(c_k) · centre(coord_i ℓ_k)`; for `b ≥ 1`,
`∏_{a=−b+1}^{b−1} (v − a) = v · ∏_{k=1}^{b−1} (v · v − k²)` in any commutative ring; the
coordinates of `∑_y n_y · e_y` are the residues of `∑_y (n_y.re · e_y.re + n_y.im · (r e_y.im))`
and `∑_y (n_y.re · e_y.im + n_y.im · e_y.re)` on the words; a lazy step on a low part and a summand
below `2^128` wraps at most once, the low part plus `2^128` times the wraps is the sum, and modulo
`2^64 − 59`, where `2^128 ≡ 59²`, the sum has the residue of
`(lo mod 2^64) + 59 ⌊lo / 2^64⌋ + 59² · wraps`; and
`∑_p (a_p + f_p · g) · h_p = ∑_p a_p · h_p + g · ∑_p f_p · h_p`. -/
def MergedRangeBound : Prop :=
  (∀ (q r : ℕ) [NeZero q] (k : ℕ) (c : Fin k → Fin q) (ℓ : Fin k → Fq2 q r) (i : Fin 2),
    (∑ t, Fq2.ofBase (c t) * ℓ t).coord i = ofInt (∑ t, centre (c t) * centre ((ℓ t).coord i))) ∧
  (∀ (R : Type) [CommRing R] (b : ℕ), 1 ≤ b → ∀ v : R,
    ∏ a ∈ Finset.Ioo (-(b : ℤ)) b, (v - (a : R)) =
      v * ∏ k ∈ Finset.Ico 1 b, (v * v - (k : R) ^ 2)) ∧
  (∀ (q r : ℕ) [NeZero q] (k : ℕ) (n e : Fin k → Fq2 q r),
    (∑ y, n y * e y).re =
        Fin.ofNat q (∑ y, ((n y).re.val * (e y).re.val +
          (n y).im.val * (Fin.ofNat q r * (e y).im).val)) ∧
      (∑ y, n y * e y).im =
        Fin.ofNat q (∑ y, ((n y).re.val * (e y).im.val + (n y).im.val * (e y).re.val))) ∧
  (∀ (s : ℕ × ℕ) (x : ℕ), s.1 < 2 ^ 128 → x < 2 ^ 128 → (s.1 + x) / 2 ^ 128 ≤ 1) ∧
  (∀ (xs : List ℕ) (s : ℕ × ℕ),
    (xs.foldl lazyStep s).1 + 2 ^ 128 * (xs.foldl lazyStep s).2 = s.1 + 2 ^ 128 * s.2 + xs.sum) ∧
  (2 : ZMod Params.v1Modulus) ^ 128 = 59 ^ 2 ∧
  (∀ xs : List ℕ, Fin.ofNat Params.v1Modulus xs.sum =
    Fin.ofNat _ ((xs.foldl lazyStep (0, 0)).1 % 2 ^ 64 +
      59 * ((xs.foldl lazyStep (0, 0)).1 / 2 ^ 64) + 59 ^ 2 * (xs.foldl lazyStep (0, 0)).2)) ∧
  ∀ (R ι : Type) [CommRing R] (s : Finset ι) (a f h : ι → R) (g : R),
    ∑ p ∈ s, (a p + f p * g) * h p = ∑ p ∈ s, a p * h p + g * ∑ p ∈ s, f p * h p

theorem mergedRangeBound : MergedRangeBound :=
  ⟨fun _ _ _ _ c ℓ i => coord_entry_int c ℓ i, fun _ _ _ hb v => nc_square hb v,
    fun _ _ _ _ n e => coord_sum_mul_words n e, fun _ _ hs hx => lazyStep_wrap hs hx, lazy_sum,
    two_pow_128_v1, lazy_residue, fun _ _ _ s a f h g => sum_add_mul_factor s a f h g⟩

/-- The position rounds, stepped and factored: in any ring, a line stepped `n` times from `v₀` by
`v₁ − v₀` is `v₀ + (v₁ − v₀) · n`; for `e ≥ 1` Rust's square chain for `v^e` is `v^e`; a term
`c ∏_{l ∈ S} M_l` multiplied out along `S` from `c` is the product over any list of `S`'s distinct
matrices without repeats of each one's square chain to its count in `S`, times `c`;
`∑_y (a_y + (b_y − a_y) x)(c_y + (d_y − c_y) x)` is
`(∑_y a_y c_y)(1 − x) + (∑_y b_y d_y) x + (∑_y (b_y − a_y)(d_y − c_y))(x · x − x)`; and
`∑_y ((n_y + f_y γ)(c h_y) + (∑_i ℓ_{i,y} (κ_i e_{i,y})) γ₂)` is
`(∑_y (n_y + f_y γ) h_y) c + (∑_i (∑_y ℓ_{i,y} e_{i,y}) κ_i) γ₂`. -/
def MergedPositionRound : Prop :=
  (∀ (R : Type) [Ring R] (v₀ v₁ : R) (n : ℕ), lineStep v₀ (v₁ - v₀) n = v₀ + (v₁ - v₀) * (n : R)) ∧
  (∀ (R : Type) [Monoid R] (v : R) (e : ℕ), 1 ≤ e → powSq v e = v ^ e) ∧
  (∀ (R ι : Type) [CommMonoid R] [DecidableEq ι] (S : List ι) (M : ι → R) (c : R) (ds : List ι),
    ds.Nodup → ds.toFinset = S.toFinset →
      S.foldl (fun p l => p * M l) c = (ds.map fun l => powSq (M l) (S.count l)).prod * c) ∧
  (∀ (R ι : Type) [CommRing R] (s : Finset ι) (a b c d : ι → R) (x : R),
    ∑ y ∈ s, (a y + (b y - a y) * x) * (c y + (d y - c y) * x) =
      (∑ y ∈ s, a y * c y) * (1 - x) + (∑ y ∈ s, b y * d y) * x +
        (∑ y ∈ s, (b y - a y) * (d y - c y)) * (x * x - x)) ∧
  ∀ (R ι κ : Type) [CommRing R] (s : Finset ι) (t : Finset κ) (n f h : ι → R) (ℓ e : κ → ι → R)
    (k : κ → R) (γ c γ₂ : R),
    ∑ y ∈ s, ((n y + f y * γ) * (c * h y) + (∑ i ∈ t, ℓ i y * (k i * e i y)) * γ₂) =
      (∑ y ∈ s, (n y + f y * γ) * h y) * c + (∑ i ∈ t, (∑ y ∈ s, ℓ i y * e i y) * k i) * γ₂

theorem mergedPositionRound : MergedPositionRound :=
  ⟨fun _ _ v₀ v₁ n => lineStep_eq v₀ v₁ n, fun _ _ v _ he => powSq_eq v he,
    fun _ _ _ _ S M c _ hd hs => foldl_mul_eq_prod_powSq S M c hd hs,
    fun _ _ _ s a b c d x => sum_mul_lines s a b c d x,
    fun _ _ _ _ s t n f h ℓ e k γ c γ₂ => sum_position_factor s t n f h ℓ e k γ c γ₂⟩

/-- The ring tables bound to `E` through the matrices: for any weights `ℓ` over the slots, the
entry `∑_k ofBase(c_k) · ℓ_k` of `L_0(u, w)_j` is that of `w_j`, and that of `L_{l+1}(u, w)_j` is
`∑ ofBase(v) · e_b` over the cells `(j, b, v)` of the private matrix `l` in row `j`, with `e_0` the
entry of `u` and `e_b` that of `w_b` for `b ≥ 1`; and `ofBase(c) · x = c · x.re + c · x.im · u`. -/
def MergedBindLinear : Prop :=
  (∀ (q r μ : ℕ) [Fact q.Prime] [NeZero μ] (ℓ₁ s : ℕ) (ℓ : Fin μ → Fq2 q r)
      (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (u : RqC q μ) (w : Fin (2 ^ ℓ₁) → RqC q μ),
    (∀ j, entryC ℓ (claimLC cs u w 0 j) = entryC ℓ (w j)) ∧
      ∀ (l : Fin s) (j : Fin (2 ^ ℓ₁)), entryC ℓ (claimLC cs u w l.succ j) =
        mulVecE (privCCS cs) l (fun b => if b.val = 0 then entryC ℓ u else entryC ℓ (w b)) j) ∧
  ∀ (q r : ℕ) [Fact q.Prime] (c : Fin q) (x : Fq2 q r), Fq2.ofBase c * x = ⟨c * x.re, c * x.im⟩

theorem mergedBindLinear : MergedBindLinear :=
  ⟨fun _ _ _ _ _ _ _ ℓ cs u w => ⟨fun _ => rfl, fun l j => entryC_claimLC_succ ℓ cs u w l j⟩,
    fun _ _ _ c x => ofBase_mul c x⟩

/-- The next witness's product in small integers: for any `q` and `N`, coefficient `k` of `x * y`
in `R_q` is the residue of `negaConv` of the centred coefficients, the integer negacyclic
convolution `∑_{i,j} u_i v_j · negaSign N i j k`, and that is
`∑_j centre(y_j) · negaRows (centre x) (k + N − j)`; and at v1, for a challenge `c` and any `d`
with `infNorm d ≤ 1`, the sum of those terms over any set of `j` is at most `128` in size. -/
def MergedNextWitness : Prop :=
  (∀ (q N : ℕ) [NeZero q] (x y : RqC q N) (k : Fin N),
    (x * y).coeff k =
        ofInt (negaConv (fun i => centre (x.coeff i)) (fun j => centre (y.coeff j)) k) ∧
      negaConv (fun i => centre (x.coeff i)) (fun j => centre (y.coeff j)) k =
        ∑ j, centre (y.coeff j) * negaRows (fun i => centre (x.coeff i)) (rowAt k j)) ∧
  ∀ (c d : RqC Params.v1Modulus 64), c.isChallenge = true → d.infNorm ≤ 1 →
    ∀ (k : Fin 64) (s : Finset (Fin 64)),
      |∑ j ∈ s, centre (d.coeff j) * negaRows (fun i => centre (c.coeff i)) (rowAt k j)| ≤ 128

theorem mergedNextWitness : MergedNextWitness :=
  ⟨fun _ _ _ x y k => ⟨coeff_mul_negaConv x y k, negaConv_eq_rows _ _ k⟩,
    fun c d hc hd k s => (mul_rows_v1 c d hc hd k).2 s⟩

/-! ## Axiom audit: targets and every library theorem of `Implementation/Folding/Merged/Computation/` -/

#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedRoundMessages
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedClosedForms
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedFinalCheck
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedHonestProver
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedCoeffRounds
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedClaimsByColumn
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedRoundZero
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedRangeBound
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedPositionRound
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedBindLinear
#audit_axioms ProtogaLattice.Tests.ExecMerged.mergedNextWitness

-- Implementation.Folding.Merged.Computation.Verifier
#audit_axioms ProtogaLattice.Exec.eval_zero_add_eval_one_roundPoly
#audit_axioms ProtogaLattice.Exec.natDegree_roundPoly
#audit_axioms ProtogaLattice.Exec.claims_roundPolys
#audit_axioms ProtogaLattice.Exec.roundChecksAt_roundPolys
#audit_axioms ProtogaLattice.Exec.reducedClaim_roundPolys
#audit_axioms ProtogaLattice.Exec.roundClaim_compress
#audit_axioms ProtogaLattice.Exec.toPoly_roundPolys
#audit_axioms ProtogaLattice.Exec.toRq_pow
#audit_axioms ProtogaLattice.Exec.toRq_add_sum_pow
#audit_axioms ProtogaLattice.Exec.toRqLin_toLin
#audit_axioms ProtogaLattice.Exec.toRq_ofFn
#audit_axioms ProtogaLattice.Exec.liftECoeff_fst
#audit_axioms ProtogaLattice.Exec.ctAtC_eq
#audit_axioms ProtogaLattice.Exec.vAccC_eq_lin
#audit_axioms ProtogaLattice.Exec.vAccLC_eq
#audit_axioms ProtogaLattice.Exec.vAccC_eq
#audit_axioms ProtogaLattice.Exec.toRq_eqLoEltC
#audit_axioms ProtogaLattice.Exec.kTildeC_eq_lin
#audit_axioms ProtogaLattice.Exec.kTildeLC_eq
#audit_axioms ProtogaLattice.Exec.kTildeC_eq
#audit_axioms ProtogaLattice.Exec.two_ne_zero_fq2
#audit_axioms ProtogaLattice.Exec.eTildeC_eq
#audit_axioms ProtogaLattice.Exec.mergedFinalC_eq_lin
#audit_axioms ProtogaLattice.Exec.mergedFinalLC_eq
#audit_axioms ProtogaLattice.Exec.mergedFinalC_eq
#audit_axioms ProtogaLattice.Exec.accWtC_eq
#audit_axioms ProtogaLattice.Exec.mergedHolds_eq_lin
#audit_axioms ProtogaLattice.Exec.mergedHoldsL_iff
#audit_axioms ProtogaLattice.Exec.mergedHolds_iff
-- Implementation.Folding.Merged.Computation.Prover
#audit_axioms ProtogaLattice.Exec.sum_prod_cube
#audit_axioms ProtogaLattice.Exec.tabPoly_castAdd
#audit_axioms ProtogaLattice.Exec.tabPoly_natAdd
#audit_axioms ProtogaLattice.Exec.mle_self
#audit_axioms ProtogaLattice.Exec.toRq_ringValUC
#audit_axioms ProtogaLattice.Exec.toRq_claimLC
#audit_axioms ProtogaLattice.Exec.toRq_claimsOfVec
#audit_axioms ProtogaLattice.Exec.toRq_monoC
#audit_axioms ProtogaLattice.Exec.kVecP_eq
#audit_axioms ProtogaLattice.Exec.kVecC_eq
#audit_axioms ProtogaLattice.Exec.tabPoly_eCoordC
#audit_axioms ProtogaLattice.Exec.poly_inst_eq_pubSubst
#audit_axioms ProtogaLattice.Exec.toMv_mergedVPolyL
#audit_axioms ProtogaLattice.Exec.toMv_mergedVPoly
#audit_axioms ProtogaLattice.Exec.cubeGet_liftHi
#audit_axioms ProtogaLattice.Exec.cubeGet_liftLo
#audit_axioms ProtogaLattice.Exec.getElem_mergedTabs_eq
#audit_axioms ProtogaLattice.Exec.getElem_mergedTabs_cf
#audit_axioms ProtogaLattice.Exec.getElem_mergedTabs_ccs
#audit_axioms ProtogaLattice.Exec.getElem_mergedTabs_k
#audit_axioms ProtogaLattice.Exec.getElem_mergedTabs_e
#audit_axioms ProtogaLattice.Exec.getElem_mergedTabs_L
#audit_axioms ProtogaLattice.Exec.toV_mergedTExpr
#audit_axioms ProtogaLattice.Exec.mergedHonestC_eq_lin
#audit_axioms ProtogaLattice.Exec.toSpec_mergedHonestLC
#audit_axioms ProtogaLattice.Exec.toSpec_mergedHonestC
-- Implementation.Folding.Merged.Computation.CoeffRounds
#audit_axioms ProtogaLattice.Exec.roundPt_append
#audit_axioms ProtogaLattice.Exec.honest_msgs_castAdd
#audit_axioms ProtogaLattice.Exec.honest_msgs_add
#audit_axioms ProtogaLattice.Exec.honest_msgs_C_mul
#audit_axioms ProtogaLattice.Exec.prod_C_cube_eq
#audit_axioms ProtogaLattice.Exec.aeval_append_tabPoly
#audit_axioms ProtogaLattice.Exec.tabPoly_const
#audit_axioms ProtogaLattice.Exec.sum_C_mul_tabPoly
#audit_axioms ProtogaLattice.Exec.sum_eCoord_mul_cfTab
#audit_axioms ProtogaLattice.Exec.sum_aeval_accTerm
#audit_axioms ProtogaLattice.Exec.toSpec_sc_mergedHonestLC
#audit_axioms ProtogaLattice.Exec.msgs_mergedHonestLC_coeff
#audit_axioms ProtogaLattice.Exec.accClaimsC_fold
-- Implementation.Folding.Merged.Computation.Columns
#audit_axioms ProtogaLattice.Exec.toZ_foldr_col
#audit_axioms ProtogaLattice.Exec.claimsOfVec_mulVecRing
#audit_axioms ProtogaLattice.Exec.claimsOfVec_claimLC_succ
-- Implementation.Folding.Merged.Computation.RoundZero
#audit_axioms ProtogaLattice.Exec.ofInt_centre
#audit_axioms ProtogaLattice.Exec.coord_roundZero
#audit_axioms ProtogaLattice.Exec.ofInt_split
-- Proofs.Folding.Merged.Computation.RangeBound
#audit_axioms ProtogaLattice.Exec.coordEquiv_ofBase_mul
#audit_axioms ProtogaLattice.Exec.coord_entry_int
#audit_axioms ProtogaLattice.Exec.nc_square
#audit_axioms ProtogaLattice.Exec.coord_sum_mul_words
#audit_axioms ProtogaLattice.Exec.lazyStep_wrap
#audit_axioms ProtogaLattice.Exec.lazy_sum
#audit_axioms ProtogaLattice.Exec.two_pow_64_v1
#audit_axioms ProtogaLattice.Exec.two_pow_128_v1
#audit_axioms ProtogaLattice.Exec.lazy_residue
#audit_axioms ProtogaLattice.Exec.sum_add_mul_factor
-- Implementation.Folding.Merged.Computation.PositionRound
#audit_axioms ProtogaLattice.Exec.lineStep_eq
#audit_axioms ProtogaLattice.Exec.powSq_foldl
#audit_axioms ProtogaLattice.Exec.powSq_eq
#audit_axioms ProtogaLattice.Exec.foldl_mul_eq_prod_powSq
#audit_axioms ProtogaLattice.Exec.sum_mul_lines
#audit_axioms ProtogaLattice.Exec.sum_position_factor
-- Implementation.Folding.Merged.Computation.BindLinear
#audit_axioms ProtogaLattice.Exec.ofBase_mul
#audit_axioms ProtogaLattice.Exec.entryC_zero
#audit_axioms ProtogaLattice.Exec.entryC_add
#audit_axioms ProtogaLattice.Exec.entryC_scale
#audit_axioms ProtogaLattice.Exec.entryC_mulVecRing
#audit_axioms ProtogaLattice.Exec.entryC_claimLC_succ
-- Implementation.Folding.Merged.Computation.NextWitness
#audit_axioms ProtogaLattice.Exec.negaSign_comm
#audit_axioms ProtogaLattice.Exec.cast_centre
#audit_axioms ProtogaLattice.Exec.coeff_mul_negaConv
#audit_axioms ProtogaLattice.Exec.negaConv_eq_rows
#audit_axioms ProtogaLattice.Exec.abs_negaRows_le
#audit_axioms ProtogaLattice.Exec.abs_sum_rows_le
#audit_axioms ProtogaLattice.Exec.mul_rows_v1

end ProtogaLattice.Tests.ExecMerged

#audit_axioms ProtogaLattice.Exec.ofInt_signedWitness
