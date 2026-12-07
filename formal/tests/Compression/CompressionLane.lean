import ProtogaLattice.Implementation.Folding.Lane.Computation.CompressError
import tests.Meta.AxiomAudit

/-!
# The claims of the compression argument on the lane cube: soundness, completeness and the error at v1

Decision records: `paper/decisions/DR-028-akita-compression.md`, section 1,
`paper/decisions/DR-030-hybrid-encoding.md`, section 2, and
`paper/decisions/DR-033-superneo-configuration.md`, item 6. A claim of SuperNeo's verifier
model (`Spec/Compression/Verifier/Model.lean`) is a witness of one run's circuit at a point, with or without a
table: a run's accumulator with its table, or its last fresh instance without one
(`Implementation.Folding.Lane.Computation.Compress`). Claim `c` has its run's private CCS and layout, and every claim shares the
Ajtai key. An accumulator's claim sits at its whole point `r_lo ‖ r_hi`, and the verifier reads the
witness claim through `Eval_K` with the scalar `g` of the accumulator's witness multiplier
`g · eq(r_lo, ·)`.

* `CompressLaneSound`: `Relation` and a claim's check against its run's accumulator give DR-030's
  `LaneAccRel` at the claim's bound for the witness of its slice of `W`, for each claim with a
  table.
* `CompressLaneDecide`: the same for the executable accumulators with the coefficient slots
  `binEquiv ℓ₀`, as the final check `laneDecide` of each claim with a table.
* `CompressLaneComplete`: the honest values of claims whose commitments open to their witnesses,
  those with a table within their bounds, satisfy `Relation`, and an accumulator's pass its check
  when its witness is in `LaneAccRel`.
* `CompressLaneGame`: with ideal Akita openings, a prover with `Q` queries makes the verifier
  accept claims that pass their checks while a claim with a table has a witness not in `LaneAccRel`
  with probability at most `Q · error`. The verifier's matrix part is its one pass over each claim's
  private CCS on cells through its layout, which computes the honest weights'
  (`matrixSpec_laneVerifier`).
* `CompressLaneError`: `error` of the claims written out, and at v1's shapes on the lane cube with
  `L = 4`: at most `2^−120` for up to `128` claims below a span of `2^32` cells, below `2^−121`
  for up to `4` claims below `2^27`, and above `2^−120` for `131` claims or more below `2^32` or
  more; with `L = 3` one table's lookup alone puts it above `2^−120`.
-/

namespace ProtogaLattice.Tests.CompressionLane

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Exec ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
open ProtogaLattice.Params (v1Modulus)
open scoped Matrix

/-- Soundness of the claims on the lane cube: for any number of claims, `Relation` on a well-formed
layout and a claim's check against its run's accumulator, whose witness multiplier is
`g c · eq(r_lo, ·)`, give `LaneAccRel` at the claim's bound, for the private CCS and the layout of
its run's circuit and the witness of its slice of `W`, for each claim with a table. -/
def CompressLaneSound : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type) [Field E] [Algebra (ZMod q) E] (ν : ℕ)
    (bE : Module.Basis (Fin ν) (ZMod q) E) (κ ℓ₀ ℓ₁ ℓz s n t : ℕ)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)
    (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t) (g : Fin n → E)
    (st : Statement (params (E := E) A L cs bound table lookups rowVars layout)) (W : ℕ → ZMod q),
    WellFormed (params (E := E) A L cs bound table lookups rowVars layout) →
    Relation (params A L cs bound table lookups rowVars layout) st W →
    (∀ c t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t) →
    ∀ c, table c = true → ClaimCheck bE (cs c) (inst c) (g c) (st c) →
      LaneAccRel bE (negaRingTwist q (2 ^ ℓ₀)) (binEquiv ℓ₁) ((L c).toLayout q)
        (negaNorm q (2 ^ ℓ₀)) A (cs c) (bound c) (inst c) (sliceWitness W (layout.witness c))

theorem compressLaneSound : CompressLaneSound := by
  intro q _ E _ _ ν bE κ ℓ₀ ℓ₁ ℓz s n t A L cs bound table lookups rowVars layout inst g st W wf
    holds hG c tab check
  exact claims_sound bE A L cs bound table lookups rowVars layout inst g st W wf holds hG c tab check

/-- The final check of each claim with a table: for the executable accumulators `a c` with v1's
ring twist, the basis `1, u` of `F_{q^2}` and the coefficient slots `binEquiv ℓ₀`, `Relation` on a
well-formed layout and the claim's check with the scalar `laneScale` give `laneDecide` at its
bound, for its run's circuit and layout and the executable witness of its slice of `W`. -/
def CompressLaneDecide : Prop :=
  ∀ (q r : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (κ ℓ₀ ℓ₁ ℓz s ℓ₂ t n : ℕ)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q (2 ^ ℓ₀)))
    (L : Fin n → LaneLayoutC ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)
    (a : Fin n → LaneAccC (RqC q (2 ^ ℓ₀)) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₀))
    (st : Statement (params (E := Fq2 q r) (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout))
    (W : ℕ → ZMod q),
    WellFormed (params (E := Fq2 q r) (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout) →
    Relation (params (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout) st W →
    ∀ c, table c = true → ClaimCheck Fq2.basis ((cs c).toSpec.priv (cs c).pubSet)
      (toLaneAcc (binEquiv ℓ₀) bits (a c)) (laneScale bits (a c)) (st c) →
      laneDecide (L c) (binEquiv ℓ₀) bits (cs c) A (bound c) (a c)
        (sliceWitnessC W (layout.witness c)) = true

theorem compressLaneDecide : CompressLaneDecide := by
  intro q r _ _ κ ℓ₀ ℓ₁ ℓz s ℓ₂ t n bits A L cs bound table lookups rowVars layout a st W wf holds c
    tab check
  exact claims_decide bits A L cs bound table lookups rowVars layout a st W wf holds c tab check

/-- Completeness of the claims on the lane cube: for claims with commitments `cm c = A w_c`, points
`r c` and slacks `u c`, whose witnesses with a table are within their bounds, and a table `W` that
holds each witness on its claim's slice, the honest values satisfy `Relation`; and the honest values
of an accumulator whose witness is in `LaneAccRel`, with witness multiplier `g · eq(r_lo, ·)`, pass
its check. -/
def CompressLaneComplete : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type) [Field E] [Algebra (ZMod q) E] (ν : ℕ)
    (bE : Module.Basis (Fin ν) (ZMod q) E) (κ ℓ₀ ℓ₁ ℓz s n t : ℕ)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)
    (cm : Fin n → Fin κ → NegaQ q (2 ^ ℓ₀)) (r : Fin n → Fin (ℓ₀ + ℓ₁) → E)
    (u : Fin n → NegaQ q (2 ^ ℓ₀)) (w : Fin n → Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (W : ℕ → ZMod q),
    (∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (layout.witness c).vars) → (∀ c, A *ᵥ w c = cm c) →
    (∀ c, table c = true → (negaNorm q (2 ^ ℓ₀)).vecNorm (w c) ≤ bound c) →
    (∀ c, ∀ y < 2 ^ (layout.witness c).vars,
      W ((layout.witness c).offset + y) = witnessCell (w c) y) →
    Relation (params (E := E) A L cs bound table lookups rowVars layout)
        (fun c => honestValues (L c) (cs c) (cm c) (r c) (u c) (w c)) W ∧
      ∀ (L' : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs' : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (γ : ℕ)
        (inst : StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t) (g : E)
        (w' : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)),
        (∀ t, inst.G 0 t = g * eqAt (List.ofFn fun i => inst.r (Fin.castAdd ℓ₁ i)) t) →
        LaneAccRel bE (negaRingTwist q (2 ^ ℓ₀)) (binEquiv ℓ₁) (L'.toLayout q)
          (negaNorm q (2 ^ ℓ₀)) A cs' γ inst w' →
        ClaimCheck bE cs' inst g (honestValues L' cs' inst.cm inst.r inst.u w')

theorem compressLaneComplete : CompressLaneComplete := by
  intro q _ E _ _ ν bE κ ℓ₀ ℓ₁ ℓz s n t A L cs bound table lookups rowVars layout cm r u w W fits
    commit norm holds
  exact ⟨claims_complete A L cs bound table lookups rowVars layout cm r u w W fits commit norm holds,
    fun L' cs' γ inst g w' hG rel => claimCheck_honest bE A L' cs' γ inst g w' hG rel⟩

/-- The argument's soundness for the claims on the lane cube with ideal Akita openings: on a
well-formed layout whose slices have fewer than `q` cells, with the verifier's matrix part its one
pass over each claim's private CCS on cells through its layout and the columns, rows and key blocks
within their variables, a prover with `Q` oracle queries in the state-restoration experiment names
an accepted proof whose claims with a table pass their checks against some accumulators, whose
witness multipliers are `g c · eq(r_lo, ·)`, while such a claim's slice of `W` is not in
`LaneAccRel` with probability at most `Q · error`. -/
def CompressLaneGame : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra (ZMod q) E]
    (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E) (κ ℓ₀ ℓ₁ ℓz s n t : ℕ)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)
    (columnVars zeros : ℕ),
    WellFormed (params (E := E) A L cs bound table lookups rowVars layout) →
    (∀ c, 2 ^ (layout.witness c).vars < q) → lookups ≤ 2 ^ columnVars →
    κ ≤ 2 ^ rowVars → (∀ c, (layout.witness c).vars - ℓ₀ ≤ layout.keyBlockVars) →
    ∀ (S : Strategy (Option (Option (Statement (params (E := E) A L cs bound table lookups rowVars
      layout) × (ℕ → ZMod q))))) (Q : ℕ),
      prob S (restore (game (laneVerifier (E := E) A L cs bound table lookups rowVars layout
        columnVars zeros)) Q []) (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o →
        ∀ (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
          (g : Fin n → E),
          (∀ c t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t) →
          ∀ c, table c = true → ClaimCheck bE (cs c) (inst c) (g c) (o.1 c) →
            LaneAccRel bE (negaRingTwist q (2 ^ ℓ₀)) (binEquiv ℓ₁) ((L c).toLayout q)
              (negaNorm q (2 ^ ℓ₀)) A (cs c) (bound c) (inst c)
              (sliceWitness o.2 (layout.witness c))) ≤
        Q * error (laneVerifier (E := E) A L cs bound table lookups rowVars layout columnVars zeros)

theorem compressLaneGame : CompressLaneGame := by
  intro q _ E _ _ _ _ ν bE κ ℓ₀ ℓ₁ ℓz s n t A L cs bound table lookups rowVars layout columnVars
    zeros wf small columns rows key_fits S Q
  exact compress_sound bE A L cs bound table lookups rowVars layout columnVars zeros wf
    (countsNonzero_params A L cs bound table lookups rowVars layout small) columns rows key_fits S Q

/-- The error of the claims on the lane cube, and its bits at v1's shapes. `error` is each claim's
lookup `((2^vars + 2 bound + 1) / q)^L` when it has a table, then `(n − 1 + κ + 1 + s + D − 1) / |K|`
for the claims, the ring equations and the lanes, `(2 + span) / |K|`, and `(3 + cv + 2) / |K|` for
the sum-checks and the column point. At `q = 2^64 − 59`, `K = F_{q^2}`, `D = 64`, `κ = 17`, `s = 4`,
`cv = 2` and `L = 4`, with claims of at most `2^25` cells and bound `8192`: at most `128` claims
below a span of `2^32` cells give at most `2^−120`, at most `4` below `2^27` give less than
`2^−121`, and at least `131` below at least `2^32` give more than `2^−120`. With `L = 3` one claim
with a table of `2^25` cells gives more than `2^−120`. -/
def CompressLaneError : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type) [Field E] [Fintype E] [Algebra (ZMod q) E]
    (κ ℓ₀ ℓ₁ ℓz s n : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)
    (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout)),
    error vf = ∑ c, (if table c then
        (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) / q) ^ lookups else 0) +
      ((((n - 1 + (κ + 1 + s + (2 ^ ℓ₀ - 1)) : ℕ) : ℝ) / Fintype.card E +
        ((2 + layout.spanVars : ℕ) : ℝ) / Fintype.card E) +
      3 / Fintype.card E + vf.columnVars / Fintype.card E + 2 / Fintype.card E) ∧
    (q = v1Modulus → Fintype.card E = q ^ 2 → ℓ₀ = 6 → κ = 17 → s = 4 → vf.columnVars = 2 →
      (lookups = 4 → (∀ c, (layout.witness c).vars ≤ 25) → (∀ c, bound c ≤ 8192) →
        (n ≤ 128 → layout.spanVars ≤ 32 → error vf ≤ 1 / 2 ^ 120) ∧
        (n ≤ 4 → layout.spanVars ≤ 27 → error vf < 1 / 2 ^ 121)) ∧
      (131 ≤ n → 32 ≤ layout.spanVars → 1 / 2 ^ 120 < error vf)) ∧
    (q = v1Modulus → lookups = 3 → ∀ c₀, table c₀ = true → 25 ≤ (layout.witness c₀).vars →
      1 / 2 ^ 120 < error vf)

attribute [local irreducible] Real.instLT in
theorem compressLaneError : CompressLaneError := by
  intro q _ E _ _ _ κ ℓ₀ ℓ₁ ℓz s n A L cs bound table lookups rowVars layout vf
  refine ⟨error_params A L cs bound table lookups rowVars layout vf,
    fun hq card_E hℓ₀ hκ hs columns => ⟨fun hL cells bounds => ⟨fun claims span => ?_,
      fun claims span => ?_⟩, error_gt_v1 A L cs bound table lookups rowVars layout vf hq card_E hℓ₀
        hκ hs columns⟩,
    error_three_gt_v1 A L cs bound table lookups rowVars layout vf⟩
  · exact (error_le_v1 A L cs bound table lookups rowVars layout vf hq card_E hℓ₀ hκ hs hL columns
      cells bounds claims span).trans v1_error_128
  · exact lt_of_le_of_lt (error_le_v1 A L cs bound table lookups rowVars layout vf hq card_E hℓ₀ hκ
      hs hL columns cells bounds claims span) v1_error_4

/-! ## Axiom audit: the targets and every theorem of `Spec/Compression/Accumulator.lean` and `Implementation/Folding/Lane/Computation/Compress*.lean` -/

#audit_axioms ProtogaLattice.Tests.CompressionLane.compressLaneSound
#audit_axioms ProtogaLattice.Tests.CompressionLane.compressLaneDecide
#audit_axioms ProtogaLattice.Tests.CompressionLane.compressLaneComplete
#audit_axioms ProtogaLattice.Tests.CompressionLane.compressLaneGame
#audit_axioms ProtogaLattice.Tests.CompressionLane.compressLaneError
-- Spec.Compression.Accumulator
#audit_axioms ProtogaLattice.Exec.Fq2.card
#audit_axioms ProtogaLattice.Exec.Compress.mul_congr_left
#audit_axioms ProtogaLattice.Exec.Compress.mul_congr_right
#audit_axioms ProtogaLattice.Exec.Compress.ringMul_map
#audit_axioms ProtogaLattice.Exec.Compress.mul_const
#audit_axioms ProtogaLattice.Exec.Compress.mul_sum_left
#audit_axioms ProtogaLattice.Exec.Compress.mul_smul_left
#audit_axioms ProtogaLattice.Exec.Compress.mul_sum_right
#audit_axioms ProtogaLattice.Exec.Compress.mul_smul_right
#audit_axioms ProtogaLattice.Exec.Compress.conjugate_sum
#audit_axioms ProtogaLattice.Exec.Compress.conjugate_smul
#audit_axioms ProtogaLattice.Exec.Compress.conjugate_map
#audit_axioms ProtogaLattice.Exec.Compress.conjugate_congr
#audit_axioms ProtogaLattice.Exec.Compress.cells_mul
#audit_axioms ProtogaLattice.Exec.Compress.cells_sum
#audit_axioms ProtogaLattice.Exec.Compress.cells_add
#audit_axioms ProtogaLattice.Exec.Compress.cells_algebraMap_mul
#audit_axioms ProtogaLattice.Exec.Compress.eq_of_cells
#audit_axioms ProtogaLattice.Exec.Compress.cells_cf_symm
#audit_axioms ProtogaLattice.Exec.Compress.eqAt_replicate_zero
#audit_axioms ProtogaLattice.Exec.Compress.eqAt_ofFn
#audit_axioms ProtogaLattice.Exec.Compress.eqVal_cube
#audit_axioms ProtogaLattice.Exec.Compress.eqAt_binEquiv
#audit_axioms ProtogaLattice.Exec.Compress.sum_map_filter
#audit_axioms ProtogaLattice.Exec.Compress.coords_eq
#audit_axioms ProtogaLattice.Exec.Compress.cabs_tableValue
#audit_axioms ProtogaLattice.Exec.Compress.witnessCell_block
#audit_axioms ProtogaLattice.Exec.Compress.exists_tableValue
#audit_axioms ProtogaLattice.Exec.Compress.cabs_witnessCell
#audit_axioms ProtogaLattice.Exec.Compress.toRq_sliceWitnessC
-- Implementation.Folding.Lane.Computation.Compress
#audit_axioms ProtogaLattice.Exec.Compress.Lane.cells_negaTwR
#audit_axioms ProtogaLattice.Exec.Compress.Lane.repr_lanesOf
#audit_axioms ProtogaLattice.Exec.Compress.Lane.eq_of_lanesOf
#audit_axioms ProtogaLattice.Exec.Compress.Lane.lanesOf_mulCoord
#audit_axioms ProtogaLattice.Exec.Compress.Lane.mulCoord_witness
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRows_rows
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRows_entry
#audit_axioms ProtogaLattice.Exec.Compress.Lane.sum_range_rows
#audit_axioms ProtogaLattice.Exec.Compress.Lane.cells_laneEntry
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneRows_val
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneForm_point
#audit_axioms ProtogaLattice.Exec.Compress.Lane.take_ofFn
#audit_axioms ProtogaLattice.Exec.Compress.Lane.drop_ofFn
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_commit
#audit_axioms ProtogaLattice.Exec.Compress.Lane.form_evalK
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_evalK
#audit_axioms ProtogaLattice.Exec.Compress.Lane.form_evalA
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_evalA
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_commit
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_evalK
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_evalA
#audit_axioms ProtogaLattice.Exec.Compress.Lane.lanesOf_witness
#audit_axioms ProtogaLattice.Exec.Compress.Lane.lanesOf_namedClaims
#audit_axioms ProtogaLattice.Exec.Compress.Lane.named_eq
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claim_rings
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claim_sound
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_sound
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claimCheck_honest
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_complete
#audit_axioms ProtogaLattice.Exec.Compress.Lane.countsNonzero_params
#audit_axioms ProtogaLattice.Exec.Compress.Lane.matrixSpec_laneVerifier
#audit_axioms ProtogaLattice.Exec.Compress.Lane.compress_sound
#audit_axioms ProtogaLattice.Exec.Compress.Lane.toLaneAcc_G_zero
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_decide
-- Implementation.Folding.Lane.Computation.CompressError
#audit_axioms ProtogaLattice.Exec.Compress.Lane.maxPublic_params
#audit_axioms ProtogaLattice.Exec.Compress.Lane.error_params
#audit_axioms ProtogaLattice.Exec.Compress.Lane.error_le_v1
#audit_axioms ProtogaLattice.Exec.Compress.Lane.error_gt_v1
#audit_axioms ProtogaLattice.Exec.Compress.Lane.error_three_gt_v1
#audit_axioms ProtogaLattice.Exec.Compress.Lane.v1_error_128
#audit_axioms ProtogaLattice.Exec.Compress.Lane.v1_error_4

end ProtogaLattice.Tests.CompressionLane
