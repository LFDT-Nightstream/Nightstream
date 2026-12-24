import ProtogaLattice.Implementation.Compression.Verifier.Pass
import ProtogaLattice.Spec.Compression.Accumulator
import ProtogaLattice.Implementation.Folding.Lane.Computation.Decide

/-!
# The claims of the compression argument on the lane cube

Decision records: `paper/decisions/DR-028-akita-compression.md`, section 1,
`paper/decisions/DR-030-hybrid-encoding.md`, section 2, and
`paper/decisions/DR-033-superneo-configuration.md`, item 6. A claim is a witness of one run's
circuit at a point: a run's accumulator `U_n` with its final check `laneDecide` (`Implementation.Folding.Lane.Computation.Decide`)
and a table, or the run's last fresh instance at the point of its own sum-check, without one
(`Implementation.Folding.Lane.Computation.Fresh`). Each is one claim of the verifier model ported from SuperNeo
(`Compression/Verifier/`), and the claims of `n` runs share one argument. The model stays as
ported: this module sets its `Params`, adds the verifier's check of a claim against its run's
accumulator, and proves what the final verifier needs.

`params A L cs bound table lookups rowVars layout`: claim `c` has `2^ℓ₁` blocks of `2^ℓ₀` lanes, no
public cells, with `table c` the table `[−bound c, bound c]`, and the slices of `W` that `layout`
gives it. The claims share the Ajtai key `A` (`keyOf`), and claim `c` has its run's private CCS
`cs c` on the lane cube and its run's layout `L c` (`laneForm`). The claim's point is a point
`r = r_lo ‖ r_hi` of the lane cube, its `ℓ₀` coefficient coordinates first, so the model's lane
point is `r_lo`. At `r` the `κ + 1 + s` ring equations of a claim are (`claim_rings`):

* rows `e < κ`: row `e` of the commitment `A w` (`ringLeft_commit`);
* row `κ`, `Eval_K`: the key element of block `j` is `eq(r_hi, j) · conjugate(eq(r_lo, ·))`, so
  `Eval_K` is `conjugate(eq(r_lo, ·))` times the witness claim `X_0 = Σ_x eq(x, r_hi) w_x`, lane
  by lane (`ringLeft_evalK`), not `X_0` itself;
* row `κ + 1 + m`, `Eval_A` of matrix `m`: the key element of block `k` is the ring weight
  `Σ_y eq(r, y) entry_m(y, k)` of element `k` through the layout, and the verifier adds
  `u · Σ_y eq(r, y) M_m(y, 0)` (`colWeight`), which gives the claim `X_{m+1}` of the rows'
  values `ρ_m(u, w, y)` (`ringLeft_evalA`).

The key elements of `Eval_A` are the `Matrices.form` of each run's private CCS on cells
(`laneRows`): row `y` of the lane cube holds one entry a digit `i` of a column `c ≠ 0`, the
coefficient `M_m(y, c) · 3^i` at the one cell `2^ℓ₀ k + t` of the digit's lane `(k, t)`
(`runRows_entry`). The verifier's matrix part is the ported `matrixPass` over these rows, one
group per run (`laneVerifier`), so the ported `matrixPass_spec` proves that it is the honest
weights' (`matrixSpec_laneVerifier`).

The accumulator's multiplier of the witness claim is `G_0 = g · ê(r_lo)` with the scalar
`g = eq(λ, bits 0) + eq(λ, bits (s + 1)) μ_0` (`laneScale`, `toLaneAcc_G_zero`), and v1's twist
is the model's `conjugate` (`cells_negaTwR`), so `G_0 · X_0 = g · Eval_K` in `R_q ⊗ E`
(`mulCoord_witness`). `lanesOf` reads `y ∈ R_q ⊗ E` lane by lane in `E`, and the lanes of
`G_C · y` are the model's product of `conjugate(C)` and the lanes of `y` (`lanesOf_mulCoord`).

`namedClaims` reads coordinate `b` of each lane of a claim's named values as a ring element. On
the matrix claims it is the claims `X_{νl+b}(u, w)` when the ring equations hold, and the
verifier reads the witness claim through `Eval_K` with the multiplier `g` (`namedMult`,
`named_eq`). `ClaimCheck` is the verifier's check of a claim against its run's accumulator: the
named commitment is `cm`, the named point is `r`, and `Σ_a pow_a(β) row_a = e` holds on the named
claims with those multipliers.

* `claim_sound`, `claims_sound`: for a claim with a table, `Relation` and the check give DR-030's
  `LaneAccRel` at its bound for the witness of its slice of `W` (`sliceWitness`), for accumulators
  whose witness multiplier is `g · ê(r_lo)`.
* `claims_complete`, `claimCheck_honest`: for claims whose commitments open to their witnesses,
  those with a table within their bounds, and a `W` that holds each witness on its slice
  (`witnessCell`), the honest values (`honestValues`) satisfy `Relation`, and an accumulator's
  pass its check when its witness is in `LaneAccRel`.
* `compress_sound`: with the ported `soundness` and ideal Akita openings, a prover with `Q`
  queries makes the verifier `laneVerifier` accept claims with a table that pass their checks
  while a witness is not in `LaneAccRel` with probability at most `Q · error`.
  `countsNonzero_params` gives the model's `CountsNonzero` for slices below `q` cells.
* `claims_decide`: the same for the executable accumulators with the coefficient slots
  `binEquiv ℓ₀`, as `laneDecide` on the executable witness of the claim's slice.
-/

namespace ProtogaLattice.Exec.Compress.Lane

variable (radix : ℕ)

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.RoK
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Game
open scoped Matrix

section Lanes

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
  (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₀ : ℕ}

local notation "ι" => algebraMap (ZMod q) E

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

/-- The cells of v1's twist `tw(c)` are the model's `conjugate` of `c`. -/
theorem cells_negaTwR (c : Fin (2 ^ ℓ₀) → ZMod q) {h : ℕ} (lane : h < 2 ^ ℓ₀) :
    cells (negaTwR c : NegaQ q (2 ^ ℓ₀)) h =
      conjugate (2 ^ ℓ₀) (fun t => if ht : t < 2 ^ ℓ₀ then c ⟨t, ht⟩ else 0) h := by
  rw [cells, dite_eq_left lane, negaTwR,
    Nega.cf_mk_of_natDegree_lt (natDegree_negaTwist_lt (pow_pos two_pos _) _), coeff_negaTwist,
    ite_eq_left lane]
  rfl

/-- Lane `h` of `y ∈ R_q ⊗ E` by its coordinates: `Σ_b cell_h(y_b) e_b`. -/
noncomputable def lanesOf (y : Fin ν → NegaQ q (2 ^ ℓ₀)) (h : ℕ) : E :=
  ∑ b, cells (y b) h • bE b

theorem repr_lanesOf (y : Fin ν → NegaQ q (2 ^ ℓ₀)) (h : ℕ) (b : Fin ν) :
    bE.repr (lanesOf bE y h) b = cells (y b) h := by
  rw [lanesOf, bE.repr_sum_self]

/-- An element of `R_q ⊗ E` is its lanes. -/
theorem eq_of_lanesOf {y y' : Fin ν → NegaQ q (2 ^ ℓ₀)}
    (same : ∀ h < 2 ^ ℓ₀, lanesOf bE y h = lanesOf bE y' h) : y = y' :=
  funext fun b => eq_of_cells fun h lane => by
    rw [← repr_lanesOf bE y h b, ← repr_lanesOf bE y' h b, same h lane]

/-- Coordinate `c` of `C ∈ E^{2^ℓ₀}` on lanes below `2^ℓ₀`, and `0` from there. -/
noncomputable def coordOf (C : Fin (2 ^ ℓ₀) → E) (c : Fin ν) (t : ℕ) : ZMod q :=
  if ht : t < 2 ^ ℓ₀ then bE.repr (C ⟨t, ht⟩) c else 0

/-- The lanes of `G_C · y` are the model's product of `conjugate(C)` and the lanes of `y`. -/
theorem lanesOf_mulCoord (C : Fin (2 ^ ℓ₀) → E) (y : Fin ν → NegaQ q (2 ^ ℓ₀)) {l : ℕ}
    (lane : l < 2 ^ ℓ₀) :
    lanesOf bE (mulCoord bE rtT C y) l =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (fun t => if ht : t < 2 ^ ℓ₀ then C ⟨t, ht⟩ else 0))
        (lanesOf bE y) l := by
  have twist : ∀ c b, cells (twR bE rtT C c * y b) l =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (coordOf bE C c)) (cells (y b)) l := fun c b => by
    rw [cells_mul _ _ lane]
    refine mul_congr_left lane (fun i hi => ?_) _
    rw [twR, show (negaRingTwist q (2 ^ ℓ₀)).tw = negaTwR from rfl, cells_negaTwR _ hi]
    rfl
  have left : lanesOf bE (mulCoord bE rtT C y) l = ∑ c, ∑ b, bE c * (bE b *
      ι (mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (coordOf bE C c)) (cells (y b)) l)) := by
    have each : ∀ a, cells (mulCoord bE rtT C y a) l = ∑ c, ∑ b, bE.repr (bE c * bE b) a *
        mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (coordOf bE C c)) (cells (y b)) l := fun a => by
      simp only [mulCoord, cells_sum, cells_algebraMap_mul, twist]
    simp only [lanesOf, each, sum_smul]
    rw [sum_comm]
    refine sum_congr rfl fun c _ => ?_
    rw [sum_comm]
    refine sum_congr rfl fun b _ => ?_
    have split : ∀ a, (bE.repr (bE c * bE b) a *
        mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (coordOf bE C c)) (cells (y b)) l) • bE a =
          mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (coordOf bE C c)) (cells (y b)) l •
            (bE.repr (bE c * bE b) a • bE a) := fun a => by
      rw [smul_smul, mul_comm]
    rw [sum_congr rfl fun a _ => split a, ← smul_sum, bE.sum_repr, Algebra.smul_def]
    ring
  have expand : (fun t => if ht : t < 2 ^ ℓ₀ then C ⟨t, ht⟩ else 0) =
      fun t => ∑ c, bE c * ι (coordOf bE C c t) := funext fun t => by
    by_cases ht : t < 2 ^ ℓ₀
    · simp only [dite_eq_left ht, coordOf]
      conv_lhs => rw [← bE.sum_repr (C ⟨t, ht⟩)]
      refine sum_congr rfl fun c _ => ?_
      rw [Algebra.smul_def, mul_comm]
    · simp [ht, coordOf]
  have conj : ∀ h, conjugate (2 ^ ℓ₀) (fun t => ∑ c, bE c * ι (coordOf bE C c t)) h =
      ∑ c, bE c * ι (conjugate (2 ^ ℓ₀) (coordOf bE C c) h) := fun h => by
    rw [conjugate_sum]
    refine sum_congr rfl fun c _ => ?_
    rw [conjugate_smul, conjugate_map]
  have lanes : lanesOf bE y = fun h => ∑ b, bE b * ι (cells (y b) h) :=
    funext fun h => sum_congr rfl fun b _ => by rw [Algebra.smul_def, mul_comm]
  rw [left, expand, mul_congr_left lane
    (a' := fun h => ∑ c, bE c * ι (conjugate (2 ^ ℓ₀) (coordOf bE C c) h)) (fun h _ => conj h),
    mul_sum_left]
  refine sum_congr rfl fun c _ => ?_
  rw [mul_smul_left, lanes, mul_sum_right, mul_sum]
  refine sum_congr rfl fun b _ => ?_
  rw [mul_smul_right, ringMul_map]

/-- The constant multiplier `g ∈ E`, `g` on lane `0` and `0` elsewhere. -/
def scaleRead (g : E) : Fin (2 ^ ℓ₀) → E :=
  fun t => if (t : ℕ) = 0 then g else 0

/-- The witness claim's term: when the lanes of `Z` are `conjugate(eq(r_lo, ·))` times the lanes of
`X`, and `G = g · eq(r_lo, ·)`, then `g · Z = G · X` in `R_q ⊗ E`. -/
theorem mulCoord_witness (g : E) (rlo : Fin ℓ₀ → E) (Z X : Fin ν → NegaQ q (2 ^ ℓ₀))
    (hZ : ∀ h < 2 ^ ℓ₀, lanesOf bE Z h =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn rlo))) (lanesOf bE X) h)
    (G : Fin (2 ^ ℓ₀) → E) (hG : ∀ t, G t = g * eqAt (List.ofFn rlo) t) :
    mulCoord bE rtT (scaleRead g) Z = mulCoord bE rtT G X := by
  refine eq_of_lanesOf bE fun h lane => ?_
  have pos : 0 < 2 ^ ℓ₀ := pow_pos two_pos _
  rw [lanesOf_mulCoord bE _ _ lane, lanesOf_mulCoord bE _ _ lane]
  have left := mul_const lane (conjugate (2 ^ ℓ₀)
    (fun t => if ht : t < 2 ^ ℓ₀ then scaleRead g ⟨t, ht⟩ else 0)) (lanesOf bE Z) g
    (by simp [conjugate, scaleRead, pos]) (fun i hi lt => by
      simp [conjugate, scaleRead, show i ≠ 0 by omega, show 2 ^ ℓ₀ - i < 2 ^ ℓ₀ by omega,
        show 2 ^ ℓ₀ - i ≠ 0 by omega])
  rw [left, mul_congr_left lane (a' := fun i => g * conjugate (2 ^ ℓ₀) (eqAt (List.ofFn rlo)) i)
    (fun i hi => by
      rw [← conjugate_smul]
      exact conjugate_congr hi fun t ht => by rw [dite_eq_left ht, hG]), mul_smul_left, hZ h lane]

end Lanes

section Claims

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {κ ℓ₀ ℓ₁ ℓz s : ℕ}

local notation "ι" => algebraMap (ZMod q) E

/-- `Σ_y eq(r, y) M_m(y, b)`: the weight of column `b` in the claim of matrix `m` at `r`, over the
lane cube's rows. -/
noncomputable def colWeight (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (m : Fin s) (b : Fin ℓz → Bool) : E :=
  ∑ y, eqVal (cube y) r * ι (cs.M m y b)

noncomputable def runRowsBase (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) : Factored (ZMod q) where
  rows := 2 ^ (ℓ₀ + ℓ₁)
  columns := 2 ^ ℓ₀ * 2 ^ ℓ₁
  entries m y :=
    if h : m < s ∧ y < 2 ^ (ℓ₀ + ℓ₁) then
      (univ : Finset (Σ c : Fin ℓz → Bool, Fin (L.width c))).toList.map fun x =>
        (2 ^ ℓ₀ * (L.lane x).1 + (L.lane x).2,
          (if x.1 = (fun _ => false) then 0
            else cs.M ⟨m, h.1⟩ ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨y, h.2⟩) x.1) * (radix : ZMod q) ^ (x.2 : ℕ))
    else []
  start x := x
  width _ := 1
  ratio := 1

/-- A private CCS on cells through a layout `L`, as factored rows. For matrix `m < s`, row `y` of
the lane cube holds one entry a digit `d` of a column `c ≠ 0`: the coefficient `M_m(y, c) · 3^d` at
the slot of the one cell `2^ℓ₀ k + t` of the digit's lane `(k, t)`. Column `0` holds no entry,
since it reads `u`, which the verifier adds. These are the cells that the verifier's matrix part
passes over. -/
noncomputable def runRows (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) : Factored (ZMod q) where
  rows := 2 ^ (ℓ₀ + ℓ₁)
  columns := 2 ^ ℓ₀ * 2 ^ ℓ₁
  entries m y :=
    if h : m < s ∧ y < 2 ^ (ℓ₀ + ℓ₁) then
      (univ : Finset (Σ c : Fin ℓz → Bool, Fin (L.width c))).toList.map fun x =>
        (2 ^ ℓ₀ * (L.lane x).1 + (L.lane x).2,
          (if x.1 = (fun _ => false) then 0
            else cs.M ⟨m, h.1⟩ ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨y, h.2⟩) x.1) * 3 ^ (x.2 : ℕ))
    else []
  start x := x
  width _ := 1
  ratio := 1

theorem runRowsBase_three :
    runRowsBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) 3 = runRows := rfl

noncomputable def laneRowsBase {n : ℕ} (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (i : ℕ) : Factored (ZMod q) :=
  if h : i < n then runRowsBase radix (L ⟨i, h⟩) (cs ⟨i, h⟩) else ⟨0, 0, fun _ _ => [], id, fun _ => 1, 1⟩

/-- The rows of run `i < n`: its private CCS `cs i` on cells through its layout `L i`
(`runRows`), and no rows past the runs. -/
noncomputable def laneRows {n : ℕ} (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (i : ℕ) : Factored (ZMod q) :=
  if h : i < n then runRows (L ⟨i, h⟩) (cs ⟨i, h⟩) else ⟨0, 0, fun _ _ => [], id, fun _ => 1, 1⟩

theorem laneRowsBase_three {n : ℕ} :
    laneRowsBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) (n := n) 3 = laneRows := rfl

noncomputable def laneFormBase {n : ℕ} (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (c : Fin n) : List E → ℕ → ℕ → ℕ → E :=
  (laneRowsBase radix L cs c).matrices.form (2 ^ ℓ₀)

/-- Lane `h` of the key element of block `k` in `Eval_A` of matrix `m` for run `c` at the point
`p`, the `Matrices.form` of the run's rows. At the point `r` it is lane `h` of the ring weight
`Σ_y eq(r, y) entry_m(y, k)` (`laneForm_point`). -/
noncomputable def laneForm {n : ℕ} (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (c : Fin n) : List E → ℕ → ℕ → ℕ → E :=
  (laneRows L cs c).matrices.form (2 ^ ℓ₀)

theorem laneFormBase_three {n : ℕ} :
    laneFormBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s)
      (E := E) (n := n) 3 = laneForm := rfl

noncomputable def entryCellsBase (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool)
    (k : Fin (2 ^ ℓ₁)) (t : ℕ) : ZMod q :=
  if ht : t < 2 ^ ℓ₀ then
    ∑ col, (if col = (fun _ => false) then 0 else cs.M m y col) * L.toLayoutBase radix q col k ⟨t, ht⟩
  else 0

/-- `Σ_{col ≠ 0} M_m(y, col) G(col, k, t)` with the layout's weights `G` on lanes `t < 2^ℓ₀`, and
`0` from there: the twisted cells of the ring entry `entry_m(y, k)` (`cells_laneEntry`). -/
noncomputable def entryCells (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool)
    (k : Fin (2 ^ ℓ₁)) (t : ℕ) : ZMod q :=
  if ht : t < 2 ^ ℓ₀ then
    ∑ col, (if col = (fun _ => false) then 0 else cs.M m y col) * L.toLayout q col k ⟨t, ht⟩
  else 0

theorem entryCellsBase_three :
    entryCellsBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) 3 = entryCells := rfl

noncomputable def paramsBase {n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n) :
    Compression.Verifier.Params (ZMod q) E where
  claims := n
  shape c :=
    { blocks := 2 ^ ℓ₁
      witness := layout.witness c
      publicCells := 0
      lookup := table c
      bound := bound c
      counts := layout.counts c }
  witnessVars := layout.witnessVars
  spanVars := layout.spanVars
  lookups := lookups
  laneVars := ℓ₀
  rows := κ
  rowVars := rowVars
  keyBlockVars := layout.keyBlockVars
  key := keyOf A
  matrices := s
  matrixForm := laneFormBase radix L cs

/-- The argument's parameters for `n` claims on the lane cube: claim `c` has the private CCS
`cs c` and the layout `L c`, and with `table c` the table `[−bound c, bound c]`; every claim
shares the Ajtai key `A` and has `2^ℓ₁` blocks of `2^ℓ₀` lanes. -/
noncomputable def params {n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n) :
    Compression.Verifier.Params (ZMod q) E where
  claims := n
  shape c :=
    { blocks := 2 ^ ℓ₁
      witness := layout.witness c
      publicCells := 0
      lookup := table c
      bound := bound c
      counts := layout.counts c }
  witnessVars := layout.witnessVars
  spanVars := layout.spanVars
  lookups := lookups
  laneVars := ℓ₀
  rows := κ
  rowVars := rowVars
  keyBlockVars := layout.keyBlockVars
  key := keyOf A
  matrices := s
  matrixForm := laneForm L cs

theorem paramsBase_three {n : ℕ} :
    paramsBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) (E := E)
      (κ := κ) (n := n) 3 = params := rfl

end Claims

section Rows

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ℓ₀ ℓ₁ ℓz s n : ℕ}

local notation "ι" => algebraMap (ZMod q) E

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

theorem runRowsBase_rows (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) :
    (runRowsBase radix L cs).matrices.rows = 2 ^ (ℓ₀ + ℓ₁) :=
  rfl

theorem runRows_rows (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) :
    (runRows L cs).matrices.rows = 2 ^ (ℓ₀ + ℓ₁) :=
  runRowsBase_rows 3 L cs

theorem runRowsBase_entry (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool) (k : Fin (2 ^ ℓ₁)) {t : ℕ} (lane : t < 2 ^ ℓ₀) :
    (runRowsBase radix L cs).matrices.entry m (binEquiv (ℓ₀ + ℓ₁) y) (2 ^ ℓ₀ * k + t) =
      entryCellsBase radix L cs m y k t := by
  have guard : (m : ℕ) < s ∧ (binEquiv (ℓ₀ + ℓ₁) y : ℕ) < 2 ^ (ℓ₀ + ℓ₁) :=
    ⟨m.isLt, (binEquiv (ℓ₀ + ℓ₁) y).isLt⟩
  have cell : ∀ (k' : Fin (2 ^ ℓ₁)) (t' : Fin (2 ^ ℓ₀)),
      2 ^ ℓ₀ * (k' : ℕ) + t' = 2 ^ ℓ₀ * k + t ↔ (k', t') = (k, ⟨t, lane⟩) := fun k' t' => by
    constructor
    · intro equal
      have pos : 0 < 2 ^ ℓ₀ := pow_pos two_pos _
      have hdiv := congrArg (· / 2 ^ ℓ₀) equal
      have hmod := congrArg (· % 2 ^ ℓ₀) equal
      simp only [Nat.mul_add_div pos, Nat.div_eq_of_lt t'.isLt, Nat.div_eq_of_lt lane, add_zero,
        Nat.mul_add_mod, Nat.mod_eq_of_lt t'.isLt, Nat.mod_eq_of_lt lane] at hdiv hmod
      exact Prod.ext (Fin.ext hdiv) (Fin.ext hmod)
    · intro equal
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj equal
      rfl
  have run : ∀ x : ℕ, (x ≤ 2 ^ ℓ₀ * k + t ∧ 2 ^ ℓ₀ * k + t < x + 1) ↔ x = 2 ^ ℓ₀ * k + t :=
    fun x => by omega
  rw [entryCellsBase, dite_eq_left lane]
  simp only [runRowsBase, Factored.matrices, dite_eq_left guard, Fin.eta, Equiv.symm_apply_apply,
    List.map_map, Function.comp_def, Factored.run, Finset.sum_map_toList, SpanLayout.toLayoutBase,
    mul_sum, one_pow, mul_one, run, cell, Prod.mk.eta, mul_ite, mul_zero]
  rw [Fintype.sum_sigma]

/-- Entry `(y, 2^ℓ₀ k + t)` of matrix `m` in the rows, for a lane `t < 2^ℓ₀`, is
`Σ_{col ≠ 0} M_m(y, col) G(col, k, t)`. -/
theorem runRows_entry (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool) (k : Fin (2 ^ ℓ₁)) {t : ℕ} (lane : t < 2 ^ ℓ₀) :
    (runRows L cs).matrices.entry m (binEquiv (ℓ₀ + ℓ₁) y) (2 ^ ℓ₀ * k + t) =
      entryCells L cs m y k t :=
  runRowsBase_entry 3 L cs m y k lane

/-- `Σ` over the rows `range (2^{ℓ₀+ℓ₁})` as a sum over the lane cube's points. -/
theorem sum_range_rows (f : ℕ → E) :
    ∑ row ∈ range (2 ^ (ℓ₀ + ℓ₁)), f row = ∑ y, f (binEquiv (ℓ₀ + ℓ₁) y) := by
  rw [← Fin.sum_univ_eq_sum_range, ← (binEquiv (ℓ₀ + ℓ₁)).sum_comp]

theorem cells_laneEntryBase (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool)
    (k : Fin (2 ^ ℓ₁)) {i : ℕ} (hi : i < 2 ^ ℓ₀) :
    cells (laneEntry rtT (L.toLayoutBase radix q) cs m y k) i = conjugate (2 ^ ℓ₀) (entryCellsBase radix L cs m y k) i := by
  rw [laneEntry, show (negaRingTwist q (2 ^ ℓ₀)).tw = negaTwR from rfl, cells_negaTwR _ hi]
  rfl

/-- The cells of the ring entry `entry_m(y, k) = tw(Σ_{col ≠ 0} M_m(y, col) G(col, k, ·))` are the
model's `conjugate` of `entryCells`. -/
theorem cells_laneEntry (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool)
    (k : Fin (2 ^ ℓ₁)) {i : ℕ} (hi : i < 2 ^ ℓ₀) :
    cells (laneEntry rtT (L.toLayout q) cs m y k) i = conjugate (2 ^ ℓ₀) (entryCells L cs m y k) i :=
  cells_laneEntryBase 3 L cs m y k hi

variable (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)

theorem laneRowsBase_val (c : Fin n) : laneRowsBase radix L cs c = runRowsBase radix (L c) (cs c) :=
  dite_eq_left c.isLt

theorem laneRows_val (c : Fin n) : laneRows L cs c = runRows (L c) (cs c) :=
  laneRowsBase_val 3 L cs c

theorem laneFormBase_point (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (m : Fin s) (k : Fin (2 ^ ℓ₁)) {h : ℕ}
    (lane : h < 2 ^ ℓ₀) :
    laneFormBase radix L cs c (List.ofFn r) m k h = conjugate (2 ^ ℓ₀)
      (fun t => ∑ y, eqVal (cube y) r * ι (entryCellsBase radix (L c) (cs c) m y k t)) h := by
  simp only [laneFormBase, laneRowsBase_val, Matrices.form]
  refine conjugate_congr lane fun t ht => ?_
  rw [runRowsBase_rows, sum_range_rows]
  refine sum_congr rfl fun y _ => ?_
  rw [eqAt_binEquiv, runRowsBase_entry radix (L c) (cs c) m y k ht]

/-- At the point `r`, lane `h < 2^ℓ₀` of the key element of block `k` in `Eval_A` of matrix `m` is
lane `h` of `Σ_y eq(r, y) conjugate(entryCells(y, k))`. -/
theorem laneForm_point (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (m : Fin s) (k : Fin (2 ^ ℓ₁)) {h : ℕ}
    (lane : h < 2 ^ ℓ₀) :
    laneForm L cs c (List.ofFn r) m k h = conjugate (2 ^ ℓ₀)
      (fun t => ∑ y, eqVal (cube y) r * ι (entryCells (L c) (cs c) m y k t)) h :=
  laneFormBase_point 3 L cs c r m k lane

end Rows

section Left

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {κ ℓ₀ ℓ₁ ℓz s n : ℕ}
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

local notation "ι" => algebraMap (ZMod q) E

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

theorem take_ofFn {α : Type} (r : Fin (ℓ₀ + ℓ₁) → α) :
    (List.ofFn r).take ℓ₀ = List.ofFn fun i => r (Fin.castAdd ℓ₁ i) := by
  rw [List.ofFn_add, List.take_left' (List.length_ofFn ..)]
  rfl

theorem drop_ofFn {α : Type} (r : Fin (ℓ₀ + ℓ₁) → α) :
    (List.ofFn r).drop ℓ₀ = List.ofFn fun j => r (Fin.natAdd ℓ₀ j) := by
  rw [List.ofFn_add, List.drop_left' (List.length_ofFn ..)]

theorem ringLeft_commitBase (c : Fin n) (p : List E) {z : ℕ → E} {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    {e : ℕ} (row : e < κ) {l : ℕ} (lane : l < 2 ^ ℓ₀) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((paramsBase radix (E := E) A L cs bound table lookups rowVars layout).form c p) z e
        l = ι (cells ((A *ᵥ w) ⟨e, row⟩) l) := by
  simp only [ringLeft, Params.form, paramsBase, row, ite_true]
  rw [Matrix.mulVec, dotProduct, cells_sum, map_sum, ← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun j _ => ?_
  rw [cells_mul _ _ lane, ringMul_map]
  refine (mul_congr_left lane (fun i _ => ?_) _).trans (mul_congr_right _ _ _ fun h lt => ?_)
  · rw [keyOf, dite_eq_left row, dite_eq_left j.isLt]
  · exact hz j h lt

/-- On the rows `e < κ` the left side is row `e` of the commitment `A w`. -/
theorem ringLeft_commit (c : Fin n) (p : List E) {z : ℕ → E} {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    {e : ℕ} (row : e < κ) {l : ℕ} (lane : l < 2 ^ ℓ₀) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((params (E := E) A L cs bound table lookups rowVars layout).form c p) z e
        l = ι (cells ((A *ᵥ w) ⟨e, row⟩) l) :=
  ringLeft_commitBase 3 A L cs bound table lookups rowVars layout c p hz row lane

theorem form_evalKBase (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (j : ℕ) :
    (paramsBase radix (E := E) A L cs bound table lookups rowVars layout).form c (List.ofFn r) κ j =
      fun h => eqAt (List.ofFn fun j => r (Fin.natAdd ℓ₀ j)) j *
        conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))) h := by
  simp only [Params.form, paramsBase, lt_irrefl, ite_false, ite_true, Params.lanes]
  rw [take_ofFn, drop_ofFn]

theorem form_evalK (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (j : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).form c (List.ofFn r) κ j =
      fun h => eqAt (List.ofFn fun j => r (Fin.natAdd ℓ₀ j)) j *
        conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))) h :=
  form_evalKBase 3 A L cs bound table lookups rowVars layout c r j

theorem ringLeft_evalKBase (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) {z : ℕ → E}
    {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    (l : ℕ) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((paramsBase radix (E := E) A L cs bound table lookups rowVars layout).form c
        (List.ofFn r)) z κ l =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
          ι (cells (w (binEquiv ℓ₁ x)) h)) l := by
  simp only [ringLeft, form_evalKBase]
  rw [mul_sum_right, ← Fin.sum_univ_eq_sum_range, ← (binEquiv ℓ₁).sum_comp]
  refine sum_congr rfl fun x _ => ?_
  rw [mul_smul_left, mul_smul_right, eqAt_binEquiv]
  congr 1
  exact mul_congr_right _ _ _ fun h lt => hz _ h lt

/-- On row `κ` the left side is `conjugate(eq(r_lo, ·))` times `Σ_x eq(x, r_hi) w_x`, lane by
lane: `Eval_K` at the point `r`. -/
theorem ringLeft_evalK (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) {z : ℕ → E}
    {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    (l : ℕ) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((params (E := E) A L cs bound table lookups rowVars layout).form c
        (List.ofFn r)) z κ l =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
          ι (cells (w (binEquiv ℓ₁ x)) h)) l :=
  ringLeft_evalKBase 3 A L cs bound table lookups rowVars layout c r hz l

theorem form_evalABase (c : Fin n) (p : List E) (m : Fin s) (j : ℕ) :
    (paramsBase radix (E := E) A L cs bound table lookups rowVars layout).form c p (κ + 1 + m) j =
      laneFormBase radix L cs c p m j := by
  simp only [Params.form, paramsBase, show ¬ (κ + 1 + (m : ℕ) < κ) by omega,
    show κ + 1 + (m : ℕ) ≠ κ by omega, ite_false, show κ + 1 + (m : ℕ) - κ - 1 = m by omega]

theorem form_evalA (c : Fin n) (p : List E) (m : Fin s) (j : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).form c p (κ + 1 + m) j =
      laneForm L cs c p m j :=
  form_evalABase 3 A L cs bound table lookups rowVars layout c p m j

theorem ringLeft_evalABase (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (m : Fin s) (u : NegaQ q (2 ^ ℓ₀))
    {z : ℕ → E} {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    {l : ℕ} (lane : l < 2 ^ ℓ₀) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((paramsBase radix (E := E) A L cs bound table lookups rowVars layout).form c
        (List.ofFn r)) z (κ + 1 + m) l +
        colWeight (cs c) r m (fun _ => false) * ι (cells u l) =
      ∑ y, eqVal (cube y) r *
        ι (cells (laneRowVal rtT ((L c).toLayoutBase radix q) (cs c) m u w y) l) := by
  have block : ∀ k : Fin (2 ^ ℓ₁), ∑ y, eqVal (cube y) r *
      ι (cells (laneEntry rtT ((L c).toLayoutBase radix q) (cs c) m y k * w k) l) =
        mul (2 ^ ℓ₀) (laneFormBase radix L cs c (List.ofFn r) m k) (fun h => z (2 ^ ℓ₀ * k + h)) l :=
    fun k => by
      have each : ∀ y, eqVal (cube y) r *
          ι (cells (laneEntry rtT ((L c).toLayoutBase radix q) (cs c) m y k * w k) l) =
            mul (2 ^ ℓ₀) (fun i => eqVal (cube y) r *
              ι (conjugate (2 ^ ℓ₀) (entryCellsBase radix (L c) (cs c) m y k) i))
                (fun h => ι (cells (w k) h)) l := fun y => by
        rw [cells_mul _ _ lane,
          mul_congr_left lane (fun i hi => cells_laneEntryBase radix (L c) (cs c) m y k hi), ringMul_map,
          mul_smul_left]
      rw [sum_congr rfl fun y _ => each y, ← mul_sum_left,
        mul_congr_right _ _ _ fun h lt => hz k h lt]
      refine mul_congr_left lane (fun i hi => ?_) _
      rw [laneFormBase_point radix L cs c r m k hi, conjugate_sum]
      refine sum_congr rfl fun y _ => ?_
      rw [conjugate_smul, conjugate_map]
  have rhs : ∀ y, eqVal (cube y) r * ι (cells (laneRowVal rtT ((L c).toLayoutBase radix q) (cs c) m u w y) l) =
      eqVal (cube y) r * ι ((cs c).M m y fun _ => false) * ι (cells u l) +
        ∑ k, eqVal (cube y) r * ι (cells (laneEntry rtT ((L c).toLayoutBase radix q) (cs c) m y k * w k) l) :=
    fun y => by
      rw [laneRowVal, cells_add, cells_algebraMap_mul, cells_sum, map_add, map_sum, _root_.map_mul,
        mul_add, mul_sum]
      ring
  simp only [rhs, sum_add_distrib]
  rw [sum_comm, add_comm]
  congr 1
  · rw [colWeight, sum_mul]
  · simp only [block]
    simp only [ringLeft, form_evalABase]
    rw [← Fin.sum_univ_eq_sum_range (fun j => mul (2 ^ ℓ₀) (laneFormBase radix L cs c (List.ofFn r) m j)
      (fun h => z (2 ^ ℓ₀ * j + h)) l)]

/-- On row `κ + 1 + m` the left side, with the verifier's term of the constant column, is
`Σ_y eq(r, y) ρ_m(u, w, y)` lane by lane: `X_{m+1}` at the point `r`. -/
theorem ringLeft_evalA (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (m : Fin s) (u : NegaQ q (2 ^ ℓ₀))
    {z : ℕ → E} {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    {l : ℕ} (lane : l < 2 ^ ℓ₀) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((params (E := E) A L cs bound table lookups rowVars layout).form c
        (List.ofFn r)) z (κ + 1 + m) l +
        colWeight (cs c) r m (fun _ => false) * ι (cells u l) =
      ∑ y, eqVal (cube y) r *
        ι (cells (laneRowVal rtT ((L c).toLayout q) (cs c) m u w y) l) :=
  ringLeft_evalABase 3 A L cs bound table lookups rowVars layout c r m u hz lane

theorem right_commitBase (v : ClaimValues (ZMod q) E) {e : ℕ} (row : e < κ) (l : ℕ) :
    (paramsBase radix (E := E) A L cs bound table lookups rowVars layout).right v e l = ι (v.commitment e l) := by
  rw [Params.right, ite_eq_left (show e < (paramsBase radix (E := E) A L cs bound table lookups
    rowVars layout).rows from row)]

theorem right_commit (v : ClaimValues (ZMod q) E) {e : ℕ} (row : e < κ) (l : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).right v e l = ι (v.commitment e l) :=
  right_commitBase 3 A L cs bound table lookups rowVars layout v row l

theorem right_evalKBase (v : ClaimValues (ZMod q) E) :
    (paramsBase radix (E := E) A L cs bound table lookups rowVars layout).right v κ = v.evalK := by
  rw [Params.right, ite_eq_right (show ¬ κ < (paramsBase radix (E := E) A L cs bound table lookups
    rowVars layout).rows from lt_irrefl κ), ite_eq_left (show κ = (paramsBase radix (E := E) A L cs bound
    table lookups rowVars layout).rows from rfl)]

theorem right_evalK (v : ClaimValues (ZMod q) E) :
    (params (E := E) A L cs bound table lookups rowVars layout).right v κ = v.evalK :=
  right_evalKBase 3 A L cs bound table lookups rowVars layout v

theorem right_evalABase (v : ClaimValues (ZMod q) E) (m : ℕ) :
    (paramsBase radix (E := E) A L cs bound table lookups rowVars layout).right v (κ + 1 + m) = v.evalA m := by
  rw [Params.right, ite_eq_right (show ¬ κ + 1 + m < (paramsBase radix (E := E) A L cs bound table
    lookups rowVars layout).rows by change ¬ κ + 1 + m < κ; omega), ite_eq_right (show κ + 1 + m ≠
    (paramsBase radix (E := E) A L cs bound table lookups rowVars layout).rows by change κ + 1 + m ≠ κ; omega)]
  congr 1
  change κ + 1 + m - κ - 1 = m
  omega

theorem right_evalA (v : ClaimValues (ZMod q) E) (m : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).right v (κ + 1 + m) = v.evalA m :=
  right_evalABase 3 A L cs bound table lookups rowVars layout v m

end Left

section Named

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
  (bE : Module.Basis (Fin ν) (ZMod q) E) {κ ℓ₀ ℓ₁ ℓz s t : ℕ}

local notation "ι" => algebraMap (ZMod q) E

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

/-- The lanes of the witness claim `X_0` at `r`: `Σ_x eq(x, r_hi) w_x`, lane by lane in `E`. -/
theorem lanesOf_witness {m : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Protocols.Layout q ℓz m (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E) (u : NegaQ q (2 ^ ℓ₀))
    (w : Fin m → NegaQ q (2 ^ ℓ₀)) (h : ℕ) :
    lanesOf bE (claimOf (fun i => laneVal bE rtT pos lay cs r i u w) 0) h =
      ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) * ι (cells (w (pos x)) h) := by
  simp only [lanesOf, claimOf, laneVal_zero_idx, cells_sum, cells_algebraMap_mul, sum_smul]
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  conv_rhs => rw [← bE.sum_repr (eqVal (cube x) fun j => r (Fin.natAdd ℓ₀ j)), sum_mul]
  refine sum_congr rfl fun b _ => ?_
  simp only [eCoord, Algebra.smul_def, _root_.map_mul]
  ring

/-- Claim `l` of the named values, lane by lane in `E`: `Eval_K` for `l = 0`, and for `l = m + 1`
`Eval_A` of matrix `m` plus the verifier's term of the constant column,
`u · Σ_y eq(r, y) M_m(y, 0)`. -/
noncomputable def namedLanes (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (v : ClaimValues (ZMod q) E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (u : NegaQ q (2 ^ ℓ₀)) (l : Fin (s + 1)) (h : ℕ) : E :=
  Fin.cases (v.evalK h) (fun m => v.evalA m h + colWeight cs r m (fun _ => false) * ι (cells u h)) l

/-- The claims `X̂_{νl+b}` of the named values: coordinate `b` of each lane of claim `l`, as a
ring element. -/
noncomputable def namedClaims (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (v : ClaimValues (ZMod q) E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (u : NegaQ q (2 ^ ℓ₀)) (i : Fin ((s + 1) * ν)) : NegaQ q (2 ^ ℓ₀) :=
  (Nega.cf (ZMod q) (2 ^ ℓ₀)).symm fun h =>
    bE.repr (namedLanes cs v r u (finProdFinEquiv.symm i).1 h) (finProdFinEquiv.symm i).2

/-- The multipliers the verifier applies to the named claims: the constant `g` on `Eval_K`, and
the accumulator's `G_{m+1}` on the claim of matrix `m`. -/
def namedMult (inst : StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t) (g : E) :
    Fin (s + 1) → Fin (2 ^ ℓ₀) → E :=
  Fin.cases (motive := fun _ => Fin (2 ^ ℓ₀) → E) (scaleRead g) fun m => inst.G m.succ

theorem lanesOf_namedClaims (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (v : ClaimValues (ZMod q) E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (u : NegaQ q (2 ^ ℓ₀)) {h : ℕ} (lane : h < 2 ^ ℓ₀) :
    lanesOf bE (claimOf (namedClaims bE cs v r u) 0) h = v.evalK h := by
  simp only [lanesOf, claimOf, namedClaims, cells_cf_symm _ lane, Equiv.symm_apply_apply,
    namedLanes, Fin.cases_zero]
  exact bE.sum_repr _

/-- When `Eval_K` is `conjugate(eq(r_lo, ·))` times `X_0` and each `Eval_A` with the verifier's term
is `X_{m+1}`, and the accumulator's witness multiplier is `g · eq(r_lo, ·)`, each named claim with
its multiplier is the accumulator's claim of `(u, w)` with its multiplier. -/
theorem named_eq {m : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Protocols.Layout q ℓz m (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (v : ClaimValues (ZMod q) E)
    (inst : StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t) (g : E)
    (w : Fin m → NegaQ q (2 ^ ℓ₀))
    (hG : ∀ t, inst.G 0 t = g * eqAt (List.ofFn fun i => inst.r (Fin.castAdd ℓ₁ i)) t)
    (hK : ∀ h < 2 ^ ℓ₀, v.evalK h =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => inst.r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => inst.r (Fin.natAdd ℓ₀ j)) *
          ι (cells (w (pos x)) h)) h)
    (hA : ∀ (k : Fin s), ∀ h < 2 ^ ℓ₀,
      v.evalA k h + colWeight cs inst.r k (fun _ => false) * ι (cells inst.u h) =
        ∑ y, eqVal (cube y) inst.r * ι (cells (laneRowVal rtT lay cs k inst.u w y) h))
    (l : Fin (s + 1)) :
    mulCoord bE rtT (namedMult inst g l) (claimOf (namedClaims bE cs v inst.r inst.u) l) =
      mulCoord bE rtT (inst.G l)
        (claimOf (fun i => laneVal bE rtT pos lay cs inst.r i inst.u w) l) := by
  cases l using Fin.cases with
  | zero =>
    simp only [namedMult, Fin.cases_zero]
    refine mulCoord_witness bE g _ _ _ (fun h lane => ?_) _ hG
    rw [lanesOf_namedClaims bE cs v inst.r inst.u lane, hK h lane]
    exact mul_congr_right _ _ _ fun h' _ => (lanesOf_witness bE pos lay cs inst.r inst.u w h').symm
  | succ k =>
    simp only [namedMult, Fin.cases_succ]
    congr 1
    funext b
    simp only [claimOf, namedClaims, Equiv.symm_apply_apply, namedLanes, Fin.cases_succ]
    rw [laneVal_succ]
    exact coords_eq bE inst.r
      (fun h => v.evalA k h + colWeight cs inst.r k (fun _ => false) * ι (cells inst.u h))
      (fun y => laneRowVal rtT lay cs k inst.u w y) (fun h lane => hA k h lane) b

/-- The verifier's check of a claim against its run's accumulator `inst` with the witness
multiplier's scalar `g`: the named commitment is `cm`, the named point is `r`, and the stacked
equation `Σ_a pow_a(β) row_a = e` holds on the named claims with the multipliers `namedMult`. -/
def ClaimCheck (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (inst : StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t) (g : E)
    (v : ClaimValues (ZMod q) E) : Prop :=
  (∀ e (row : e < κ), ∀ h < 2 ^ ℓ₀, v.commitment e h = cells (inst.cm ⟨e, row⟩) h) ∧
    v.point = List.ofFn inst.r ∧
    ∑ a : Fin ν, pow inst.β a * (∑ l, mulCoord bE rtT (namedMult inst g l)
      (claimOf (namedClaims bE cs v inst.r inst.u) l) a - inst.Y a) = inst.e

end Named

section Sound

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
  (bE : Module.Basis (Fin ν) (ZMod q) E) {κ ℓ₀ ℓ₁ ℓz s n t : ℕ}
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

local notation "ι" => algebraMap (ZMod q) E

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

theorem claim_ringsBase (st : Statement (paramsBase radix (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (holds : Relation (paramsBase radix A L cs bound table lookups rowVars layout) st W)
    (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (point : (st c).point = List.ofFn r) :
    (∀ e (row : e < κ), ∀ l < 2 ^ ℓ₀,
      cells ((A *ᵥ sliceWitness W (layout.witness c)) ⟨e, row⟩) l = (st c).commitment e l) ∧
    (∀ h < 2 ^ ℓ₀, (st c).evalK h =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
          ι (cells (sliceWitness (lv := ℓ₀) W (layout.witness c) (binEquiv ℓ₁ x)) h)) h) ∧
    ∀ (u : NegaQ q (2 ^ ℓ₀)) (k : Fin s), ∀ h < 2 ^ ℓ₀, (st c).evalA k h +
      colWeight (cs c) r k (fun _ => false) * ι (cells u h) =
        ∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT ((L c).toLayoutBase radix q) (cs c) k u
          (sliceWitness W (layout.witness c)) y) h) := by
  obtain ⟨rings, -, -⟩ := holds c
  have hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ →
      sliceOf W (layout.witness c) (2 ^ ℓ₀ * j + h) =
        ι (cells (sliceWitness (lv := ℓ₀) W (layout.witness c) j) h) := fun j h lane => by
    rw [sliceOf, sliceWitness, cells_cf_symm _ lane]
  simp only [point] at rings
  refine ⟨fun e row l lane => (algebraMap (ZMod q) E).injective ?_, fun h lane => ?_,
    fun u k h lane => ?_⟩
  · have ring := rings e (by change e < κ + 1 + s; omega) l lane
    have left := ringLeft_commitBase radix A L cs bound table lookups rowVars layout c (List.ofFn r) hz row
      lane
    exact left.symm.trans (ring.trans (right_commitBase radix A L cs bound table lookups rowVars layout _ row l))
  · have ring := rings κ (by change κ < κ + 1 + s; omega) h lane
    rw [right_evalKBase] at ring
    exact ring.symm.trans (ringLeft_evalKBase radix A L cs bound table lookups rowVars layout c r hz h)
  · have ring := rings (κ + 1 + k) (by change κ + 1 + (k : ℕ) < κ + 1 + s; omega) h lane
    rw [right_evalABase] at ring
    rw [← ring]
    exact ringLeft_evalABase radix A L cs bound table lookups rowVars layout c r k u hz lane

/-- The ring equations of any claim `c` at its named point `r`, for the witness `w` that its
slice of `W` holds: the named commitment is `A w`, `Eval_K` is `conjugate(eq(r_lo, ·))` times the
witness claim, and each `Eval_A` with the verifier's term of the constant column at any `u` is the
claim of the rows' values `ρ_m(u, w, y)`. -/
theorem claim_rings (st : Statement (params (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (holds : Relation (params A L cs bound table lookups rowVars layout) st W)
    (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (point : (st c).point = List.ofFn r) :
    (∀ e (row : e < κ), ∀ l < 2 ^ ℓ₀,
      cells ((A *ᵥ sliceWitness W (layout.witness c)) ⟨e, row⟩) l = (st c).commitment e l) ∧
    (∀ h < 2 ^ ℓ₀, (st c).evalK h =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
          ι (cells (sliceWitness (lv := ℓ₀) W (layout.witness c) (binEquiv ℓ₁ x)) h)) h) ∧
    ∀ (u : NegaQ q (2 ^ ℓ₀)) (k : Fin s), ∀ h < 2 ^ ℓ₀, (st c).evalA k h +
      colWeight (cs c) r k (fun _ => false) * ι (cells u h) =
        ∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT ((L c).toLayout q) (cs c) k u
          (sliceWitness W (layout.witness c)) y) h) :=
  claim_ringsBase 3 A L cs bound table lookups rowVars layout st W holds c r point

theorem claim_soundBase (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
    (g : Fin n → E) (st : Statement (paramsBase radix (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (fits : ∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (layout.witness c).vars)
    (holds : Relation (paramsBase radix A L cs bound table lookups rowVars layout) st W) (c : Fin n)
    (tab : table c = true)
    (hG : ∀ t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t)
    (check : ClaimCheck bE (cs c) (inst c) (g c) (st c)) :
    LaneAccRel bE rtT (binEquiv ℓ₁) ((L c).toLayoutBase radix q) (negaNorm q (2 ^ ℓ₀)) A (cs c) (bound c)
      (inst c) (sliceWitness W (layout.witness c)) := by
  obtain ⟨-, -, cellsIn⟩ := holds c
  obtain ⟨commit, point, stacked⟩ := check
  obtain ⟨hcm, hK, hA⟩ := claim_ringsBase radix A L cs bound table lookups rowVars layout st W holds c
    (inst c).r point
  refine ⟨funext fun e => eq_of_cells fun l lane =>
    (hcm e e.isLt l lane).trans (commit e e.isLt l lane), ?_, ?_⟩
  · rw [(negaNorm q (2 ^ ℓ₀)).vecNorm_le_iff]
    intro j
    rw [negaNorm_norm, negaInfNorm_le_iff]
    intro h
    have cell : 2 ^ ℓ₀ * (j : ℕ) + h < 2 ^ (layout.witness c).vars := by
      have := Nat.mul_le_mul_left (2 ^ ℓ₀) (show (j : ℕ) + 1 ≤ 2 ^ ℓ₁ from j.isLt)
      have := h.isLt
      have := fits c
      rw [mul_add, mul_one] at *
      omega
    obtain ⟨v, v_lt, equal⟩ := cellsIn tab _ cell
    have equal : W ((layout.witness c).offset + (2 ^ ℓ₀ * j + h)) = tableValue (bound c) v := equal
    rw [sliceWitness, LinearEquiv.apply_symm_apply]
    change cabs (W ((layout.witness c).offset + (2 ^ ℓ₀ * j + h))) ≤ bound c
    rw [equal]
    exact cabs_tableValue v_lt
  · have named := named_eq bE (binEquiv ℓ₁) ((L c).toLayoutBase radix q) (cs c) (st c) (inst c) (g c)
      (sliceWitness W (layout.witness c)) hG hK (hA (inst c).u)
    simp only [named] at stacked
    exact stacked

/-- Soundness of a claim with a table: `Relation` and the claim's check give DR-030's relation
`LaneAccRel` at the claim's bound for the witness that its slice of `W` holds, for an accumulator
whose witness multiplier is `g · eq(r_lo, ·)`. -/
theorem claim_sound (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
    (g : Fin n → E) (st : Statement (params (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (fits : ∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (layout.witness c).vars)
    (holds : Relation (params A L cs bound table lookups rowVars layout) st W) (c : Fin n)
    (tab : table c = true)
    (hG : ∀ t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t)
    (check : ClaimCheck bE (cs c) (inst c) (g c) (st c)) :
    LaneAccRel bE rtT (binEquiv ℓ₁) ((L c).toLayout q) (negaNorm q (2 ^ ℓ₀)) A (cs c) (bound c)
      (inst c) (sliceWitness W (layout.witness c)) :=
  claim_soundBase 3 bE A L cs bound table lookups rowVars layout inst g st W fits holds c tab hG check

theorem claims_soundBase (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
    (g : Fin n → E) (st : Statement (paramsBase radix (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (wf : WellFormed (paramsBase radix (E := E) A L cs bound table lookups rowVars layout))
    (holds : Relation (paramsBase radix A L cs bound table lookups rowVars layout) st W)
    (hG : ∀ c t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t)
    (c : Fin n) (tab : table c = true) (check : ClaimCheck bE (cs c) (inst c) (g c) (st c)) :
    LaneAccRel bE rtT (binEquiv ℓ₁) ((L c).toLayoutBase radix q) (negaNorm q (2 ^ ℓ₀)) A (cs c) (bound c)
      (inst c) (sliceWitness W (layout.witness c)) :=
  claim_soundBase radix bE A L cs bound table lookups rowVars layout inst g st W wf.blocks_fit holds c tab
    (hG c) check

/-- Soundness of the claims with a table on a well-formed layout: `Relation` and a claim's check
give `LaneAccRel` at its bound for the witness of its slice of `W`, for an accumulator whose
witness multiplier is `g c · eq(r_lo, ·)`. -/
theorem claims_sound (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
    (g : Fin n → E) (st : Statement (params (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (wf : WellFormed (params (E := E) A L cs bound table lookups rowVars layout))
    (holds : Relation (params A L cs bound table lookups rowVars layout) st W)
    (hG : ∀ c t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t)
    (c : Fin n) (tab : table c = true) (check : ClaimCheck bE (cs c) (inst c) (g c) (st c)) :
    LaneAccRel bE rtT (binEquiv ℓ₁) ((L c).toLayout q) (negaNorm q (2 ^ ℓ₀)) A (cs c) (bound c)
      (inst c) (sliceWitness W (layout.witness c)) :=
  claims_soundBase 3 bE A L cs bound table lookups rowVars layout inst g st W wf holds hG c tab check

end Sound

section Complete

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
  (bE : Module.Basis (Fin ν) (ZMod q) E) {κ ℓ₀ ℓ₁ ℓz s n t : ℕ}

local notation "ι" => algebraMap (ZMod q) E

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

noncomputable def honestValuesBase (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (cm : Fin κ → NegaQ q (2 ^ ℓ₀))
    (r : Fin (ℓ₀ + ℓ₁) → E) (u : NegaQ q (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    ClaimValues (ZMod q) E where
  commitment e h := if row : e < κ then cells (cm ⟨e, row⟩) h else 0
  publicInput _ := 0
  point := List.ofFn r
  evalK :=
    mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
      (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
        ι (cells (w (binEquiv ℓ₁ x)) h))
  evalA m h :=
    if hm : m < s then
      ∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT (L.toLayoutBase radix q) cs ⟨m, hm⟩ u w y) h) -
        colWeight cs r ⟨m, hm⟩ (fun _ => false) * ι (cells u h)
    else 0

/-- The values that the honest prover names for a claim with layout `L`, commitment `cm`, point
`r`, slack `u` and witness `w`: `cm`, the point `r`,
`Eval_K = conjugate(eq(r_lo, ·)) · Σ_x eq(x, r_hi) w_x` and `Eval_A` of matrix `m`,
`Σ_y eq(r, y) ρ_m(u, w, y)` without the verifier's term. A running claim takes its accumulator's
`cm`, `r` and `u`, and a fresh claim the fresh commitment, its point and `u = 1`. -/
noncomputable def honestValues (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (cm : Fin κ → NegaQ q (2 ^ ℓ₀))
    (r : Fin (ℓ₀ + ℓ₁) → E) (u : NegaQ q (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    ClaimValues (ZMod q) E where
  commitment e h := if row : e < κ then cells (cm ⟨e, row⟩) h else 0
  publicInput _ := 0
  point := List.ofFn r
  evalK :=
    mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
      (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
        ι (cells (w (binEquiv ℓ₁ x)) h))
  evalA m h :=
    if hm : m < s then
      ∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT (L.toLayout q) cs ⟨m, hm⟩ u w y) h) -
        colWeight cs r ⟨m, hm⟩ (fun _ => false) * ι (cells u h)
    else 0

theorem honestValuesBase_three :
    honestValuesBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s)
      (E := E) (κ := κ) 3 = honestValues := rfl

theorem claimCheck_honestBase (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (γ : ℕ)
    (inst : StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t) (g : E)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (hG : ∀ t, inst.G 0 t = g * eqAt (List.ofFn fun i => inst.r (Fin.castAdd ℓ₁ i)) t)
    (rel : LaneAccRel bE rtT (binEquiv ℓ₁) (L.toLayoutBase radix q) (negaNorm q (2 ^ ℓ₀)) A cs γ inst w) :
    ClaimCheck bE cs inst g (honestValuesBase radix L cs inst.cm inst.r inst.u w) := by
  have hA : ∀ (k : Fin s), ∀ h < 2 ^ ℓ₀, (honestValuesBase radix L cs inst.cm inst.r inst.u w).evalA k h +
      colWeight cs inst.r k (fun _ => false) * ι (cells inst.u h) =
        ∑ y, eqVal (cube y) inst.r *
          ι (cells (laneRowVal rtT (L.toLayoutBase radix q) cs k inst.u w y) h) := fun k h _ => by
    simp only [honestValuesBase, dite_eq_left k.isLt, Fin.eta]
    exact sub_add_cancel _ _
  refine ⟨fun e row h _ => ?_, rfl, ?_⟩
  · simp only [honestValuesBase, dite_eq_left row]
  · have named := named_eq bE (binEquiv ℓ₁) (L.toLayoutBase radix q) cs
      (honestValuesBase radix L cs inst.cm inst.r inst.u w) inst g w hG (fun h _ => rfl) hA
    simp only [named]
    exact rel.2.2

/-- The honest values of an accumulator whose witness is in `LaneAccRel` pass its check, for a
witness multiplier `g · eq(r_lo, ·)`. -/
theorem claimCheck_honest (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (γ : ℕ)
    (inst : StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t) (g : E)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (hG : ∀ t, inst.G 0 t = g * eqAt (List.ofFn fun i => inst.r (Fin.castAdd ℓ₁ i)) t)
    (rel : LaneAccRel bE rtT (binEquiv ℓ₁) (L.toLayout q) (negaNorm q (2 ^ ℓ₀)) A cs γ inst w) :
    ClaimCheck bE cs inst g (honestValues L cs inst.cm inst.r inst.u w) :=
  claimCheck_honestBase 3 bE A L cs γ inst g w hG rel

variable (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

theorem claims_completeBase (cm : Fin n → Fin κ → NegaQ q (2 ^ ℓ₀)) (r : Fin n → Fin (ℓ₀ + ℓ₁) → E)
    (u : Fin n → NegaQ q (2 ^ ℓ₀)) (w : Fin n → Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (W : ℕ → ZMod q)
    (fits : ∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (layout.witness c).vars)
    (commit : ∀ c, A *ᵥ w c = cm c)
    (norm : ∀ c, table c = true → (negaNorm q (2 ^ ℓ₀)).vecNorm (w c) ≤ bound c)
    (holds : ∀ c, ∀ y < 2 ^ (layout.witness c).vars,
      W ((layout.witness c).offset + y) = witnessCell (w c) y) :
    Relation (paramsBase radix A L cs bound table lookups rowVars layout)
      (fun c => honestValuesBase radix (L c) (cs c) (cm c) (r c) (u c) (w c)) W := by
  have hz : ∀ c (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ →
      sliceOf W (layout.witness c) (2 ^ ℓ₀ * j + h) = ι (cells (w c j) h) := fun c j h lane => by
    have cell : 2 ^ ℓ₀ * (j : ℕ) + h < 2 ^ (layout.witness c).vars := by
      have := Nat.mul_le_mul_left (2 ^ ℓ₀) (show (j : ℕ) + 1 ≤ 2 ^ ℓ₁ from j.isLt)
      have := fits c
      rw [mul_add, mul_one] at *
      omega
    rw [sliceOf, holds c _ cell, witnessCell_block _ _ lane]
  refine fun c => ⟨fun e e_lt l lane => ?_, fun y small => absurd small (Nat.not_lt_zero y),
    fun tab y cell => ?_⟩
  · change e < κ + 1 + s at e_lt
    change l < 2 ^ ℓ₀ at lane
    rcases lt_trichotomy e κ with row | same | above
    · refine (ringLeft_commitBase radix A L cs bound table lookups rowVars layout c _ (hz c) row lane).trans ?_
      rw [right_commitBase radix A L cs bound table lookups rowVars layout _ row]
      simp only [honestValuesBase, dite_eq_left row, commit c]
    · rw [same]
      exact (ringLeft_evalKBase radix A L cs bound table lookups rowVars layout c (r c) (hz c) l).trans
        (congrFun (right_evalKBase radix A L cs bound table lookups rowVars layout
          (honestValuesBase radix (L c) (cs c) (cm c) (r c) (u c) (w c))) l).symm
    · obtain ⟨m, rfl⟩ : ∃ m, e = κ + 1 + m := ⟨e - κ - 1, by omega⟩
      have m_lt : m < s := by omega
      have left := ringLeft_evalABase radix A L cs bound table lookups rowVars layout c (r c) ⟨m, m_lt⟩
        (u c) (hz c) lane
      refine (eq_sub_of_add_eq left).trans (Eq.trans ?_ (congrFun (right_evalABase radix A L cs bound table
        lookups rowVars layout (honestValuesBase radix (L c) (cs c) (cm c) (r c) (u c) (w c)) m) l).symm)
      simp only [honestValuesBase, dite_eq_left m_lt]
  · obtain ⟨v, v_lt, equal⟩ := exists_tableValue (cabs_witnessCell (w c) (norm c tab) y)
    exact ⟨v, v_lt, (holds c y cell).trans equal⟩

/-- Completeness: for claims with commitments `cm c = A w_c`, points `r c` and slacks `u c`, whose
witnesses with a table are within their bounds, and a table `W` that holds each witness on its
claim's slice, the honest values satisfy `Relation`. -/
theorem claims_complete (cm : Fin n → Fin κ → NegaQ q (2 ^ ℓ₀)) (r : Fin n → Fin (ℓ₀ + ℓ₁) → E)
    (u : Fin n → NegaQ q (2 ^ ℓ₀)) (w : Fin n → Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (W : ℕ → ZMod q)
    (fits : ∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (layout.witness c).vars)
    (commit : ∀ c, A *ᵥ w c = cm c)
    (norm : ∀ c, table c = true → (negaNorm q (2 ^ ℓ₀)).vecNorm (w c) ≤ bound c)
    (holds : ∀ c, ∀ y < 2 ^ (layout.witness c).vars,
      W ((layout.witness c).offset + y) = witnessCell (w c) y) :
    Relation (params A L cs bound table lookups rowVars layout)
      (fun c => honestValues (L c) (cs c) (cm c) (r c) (u c) (w c)) W :=
  claims_completeBase 3 A L cs bound table lookups rowVars layout cm r u w W fits commit norm holds

end Complete

section Game

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {κ ℓ₀ ℓ₁ ℓz s n t : ℕ}
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

omit [Fintype E] [DecidableEq E] in
theorem countsNonzero_paramsBase (small : ∀ c, 2 ^ (layout.witness c).vars < q) :
    CountsNonzero (paramsBase radix (E := E) A L cs bound table lookups rowVars layout) := by
  intro c _ count positive le
  rw [Ne, ZMod.natCast_eq_zero_iff]
  intro divides
  have := Nat.le_of_dvd positive divides
  have := small c
  change count ≤ 2 ^ (layout.witness c).vars at le
  omega

omit [Fintype E] [DecidableEq E] in
/-- The counts of a slice below `q` cells are nonzero in `F_q`. -/
theorem countsNonzero_params (small : ∀ c, 2 ^ (layout.witness c).vars < q) :
    CountsNonzero (params (E := E) A L cs bound table lookups rowVars layout) :=
  countsNonzero_paramsBase 3 A L cs bound table lookups rowVars layout small

omit [Fintype E] in
noncomputable def laneVerifierBase (columnVars zeros : ℕ) :
    VerifierData (paramsBase radix (E := E) A L cs bound table lookups rowVars layout) :=
  ⟨matrixPass _ (laneRowsBase radix L cs) Fin.val, columnVars, zeros⟩

omit [Fintype E] in
/-- The verifier's data for the runs' claims. Its matrix part is `matrixPass`, one pass over each
run's rows `laneRows` with one group per run. It has `columnVars` variables of the column point and
`zeros` zeros of `V`'s opening point. -/
noncomputable def laneVerifier (columnVars zeros : ℕ) :
    VerifierData (params (E := E) A L cs bound table lookups rowVars layout) :=
  ⟨matrixPass _ (laneRows L cs) Fin.val, columnVars, zeros⟩

omit [Fintype E] in
theorem laneVerifierBase_three :
    laneVerifierBase (E := E) 3 A L cs bound table lookups rowVars layout =
      laneVerifier A L cs bound table lookups rowVars layout := rfl

theorem matrixSpec_laneVerifierBase (columnVars zeros : ℕ) :
    MatrixSpec (laneVerifierBase radix (E := E) A L cs bound table lookups rowVars layout columnVars zeros) :=
  matrixPass_spec _ _ _ (fun _ => rfl) (fun _ _ _ => rfl) columnVars zeros

/-- The verifier's pass computes the matrix part of the honest weights. This is the ported
`matrixPass_spec`, since each run's matrix weights are the `Matrices.form` of its rows and every
run has `2^ℓ₁` blocks. -/
theorem matrixSpec_laneVerifier (columnVars zeros : ℕ) :
    MatrixSpec (laneVerifier (E := E) A L cs bound table lookups rowVars layout columnVars zeros) :=
  matrixSpec_laneVerifierBase 3 A L cs bound table lookups rowVars layout columnVars zeros

theorem compress_soundBase (columnVars zeros : ℕ)
    (wf : WellFormed (paramsBase radix (E := E) A L cs bound table lookups rowVars layout))
    (counts : CountsNonzero (paramsBase radix (E := E) A L cs bound table lookups rowVars layout))
    (columns : lookups ≤ 2 ^ columnVars) (rows : κ ≤ 2 ^ rowVars)
    (key_fits : ∀ c, (layout.witness c).vars - ℓ₀ ≤ layout.keyBlockVars)
    (S : Strategy (Option (Option (Statement (paramsBase radix (E := E) A L cs bound table lookups rowVars layout) ×
      (ℕ → ZMod q))))) (Q : ℕ) :
    prob S (restore (game (laneVerifierBase radix (E := E) A L cs bound table lookups rowVars layout columnVars
      zeros)) Q [])
      (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o →
        ∀ (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
          (g : Fin n → E),
          (∀ c t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t) →
          ∀ c, table c = true → ClaimCheck bE (cs c) (inst c) (g c) (o.1 c) →
            LaneAccRel bE rtT (binEquiv ℓ₁) ((L c).toLayoutBase radix q) (negaNorm q (2 ^ ℓ₀)) A (cs c)
              (bound c) (inst c) (sliceWitness o.2 (layout.witness c))) ≤
      Q * error (laneVerifierBase radix (E := E) A L cs bound table lookups rowVars layout columnVars zeros) :=
  (prob_mono S _ fun _ bad good => bad fun a ha o ho inst g hG c tab check =>
    claims_soundBase radix bE A L cs bound table lookups rowVars layout inst g o.1 o.2 wf (good a ha o ho) hG
      c tab check).trans (soundness _ wf counts
        (matrixSpec_laneVerifierBase radix A L cs bound table lookups rowVars layout columnVars zeros) columns rows
        key_fits S Q)

/-- The argument's soundness for the claims with ideal Akita openings: a prover with `Q` oracle
queries in the state-restoration experiment names an accepted proof whose claims with a table pass
their checks against some accumulators, whose witness multipliers are `g c · eq(r_lo, ·)`, while
the slice of `W` of such a claim is not in `LaneAccRel` with probability at most `Q · error`. -/
theorem compress_sound (columnVars zeros : ℕ)
    (wf : WellFormed (params (E := E) A L cs bound table lookups rowVars layout))
    (counts : CountsNonzero (params (E := E) A L cs bound table lookups rowVars layout))
    (columns : lookups ≤ 2 ^ columnVars) (rows : κ ≤ 2 ^ rowVars)
    (key_fits : ∀ c, (layout.witness c).vars - ℓ₀ ≤ layout.keyBlockVars)
    (S : Strategy (Option (Option (Statement (params (E := E) A L cs bound table lookups rowVars layout) ×
      (ℕ → ZMod q))))) (Q : ℕ) :
    prob S (restore (game (laneVerifier (E := E) A L cs bound table lookups rowVars layout columnVars
      zeros)) Q [])
      (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o →
        ∀ (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
          (g : Fin n → E),
          (∀ c t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t) →
          ∀ c, table c = true → ClaimCheck bE (cs c) (inst c) (g c) (o.1 c) →
            LaneAccRel bE rtT (binEquiv ℓ₁) ((L c).toLayout q) (negaNorm q (2 ^ ℓ₀)) A (cs c)
              (bound c) (inst c) (sliceWitness o.2 (layout.witness c))) ≤
      Q * error (laneVerifier (E := E) A L cs bound table lookups rowVars layout columnVars zeros) :=
  compress_soundBase 3 bE A L cs bound table lookups rowVars layout columnVars zeros wf counts columns rows key_fits S Q

end Game

section Decide

variable {q r : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t n : ℕ}

/-- DR-003's basis `1, u` of `E = F_q[u]/(u^2 − r)`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The scalar of an executable accumulator's witness multiplier `G_0 = g · ê(r_lo)`:
`g = eq(λ, bits 0) + eq(λ, bits (s + 1)) μ_0`, from the witness reading and the accumulator's. -/
def laneScale (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (a : LaneAccC (RqC q (2 ^ ℓ₀)) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₀)) : Fq2 q r :=
  eqVal a.lam (cube (bits (Fin.castSucc 0))) + eqVal a.lam (cube (bits (Fin.last (s + 1)))) * a.μ0

/-- With the coefficient slots `binEquiv ℓ₀`, an executable accumulator's witness multiplier is
`laneScale · eq(r_lo, ·)`. -/
theorem toLaneAcc_G_zero (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (a : LaneAccC (RqC q (2 ^ ℓ₀)) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₀)) (j : Fin (2 ^ ℓ₀)) :
    (toLaneAcc (binEquiv ℓ₀) bits a).G 0 j =
      laneScale bits a * eqAt (List.ofFn fun i => a.r (Fin.castAdd ℓ₁ i)) j := by
  have lo : eqLo (binEquiv ℓ₀) (fun i => a.r (Fin.castAdd ℓ₁ i)) j =
      eqAt (List.ofFn fun i => a.r (Fin.castAdd ℓ₁ i)) j := by
    rw [eqLo, dite_eq_left j.isLt, Fin.eta, ← eqAt_binEquiv, Equiv.apply_symm_apply]
  have first : laneCfOf (binEquiv ℓ₀) (fun i => a.r (Fin.castAdd ℓ₁ i)) a.μ0 a.K
      (Fin.castSucc 0) 0 j = eqLo (binEquiv ℓ₀) (fun i => a.r (Fin.castAdd ℓ₁ i)) j := by
    simp only [laneCfOf, Fin.snoc_castSucc, Pi.single_eq_same, Fin.cases_zero]
  have rest : ∀ k : Fin s, laneCfOf (binEquiv ℓ₀) (fun i => a.r (Fin.castAdd ℓ₁ i)) a.μ0 a.K
      (Fin.castSucc k.succ) 0 j = 0 := fun k => by
    simp only [laneCfOf, Fin.snoc_castSucc]
    rw [Pi.single_eq_of_ne (Fin.succ_ne_zero k).symm]
    rfl
  have last : laneCfOf (binEquiv ℓ₀) (fun i => a.r (Fin.castAdd ℓ₁ i)) a.μ0 a.K
      (Fin.last (s + 1)) 0 j = a.μ0 * eqLo (binEquiv ℓ₀) (fun i => a.r (Fin.castAdd ℓ₁ i)) j := by
    simp only [laneCfOf, Fin.snoc_last, Fin.cases_zero]
  simp only [toLaneAcc, stackCf, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_succ]
  simp only [first, rest, last, mul_zero, sum_const_zero, add_zero, lo, laneScale]
  ring

theorem claims_decideBase (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q (2 ^ ℓ₀))) (L : Fin n → LaneLayoutC ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (bound : Fin n → ℕ) (table : Fin n → Bool)
    (lookups rowVars : ℕ)
    (layout : Layout n) (a : Fin n → LaneAccC (RqC q (2 ^ ℓ₀)) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₀))
    (st : Statement (paramsBase radix (E := Fq2 q r) (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout))
    (W : ℕ → ZMod q)
    (wf : WellFormed (paramsBase radix (E := Fq2 q r) (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout))
    (holds : Relation (paramsBase radix (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout) st W)
    (c : Fin n) (tab : table c = true)
    (check : ClaimCheck bF ((cs c).toSpec.priv (cs c).pubSet)
      (toLaneAcc (binEquiv ℓ₀) bits (a c)) (laneScale bits (a c)) (st c)) :
    laneDecideBase radix (L c) (binEquiv ℓ₀) bits (cs c) A (bound c) (a c)
      (sliceWitnessC W (layout.witness c)) = true := by
  rw [laneDecideBase_iff]
  have same : (fun j => RqC.toRq (sliceWitnessC (lv := ℓ₀) W (layout.witness c) j)) =
      sliceWitness W (layout.witness c) :=
    funext fun j => toRq_sliceWitnessC (lv := ℓ₀) (ℓ₁ := ℓ₁) W _ j
  rw [same]
  exact claims_soundBase radix bF (A.map RqC.toRq) (fun c => (L c).span)
    (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout
    (fun c => toLaneAcc (binEquiv ℓ₀) bits (a c)) (fun c => laneScale bits (a c)) st W wf holds
    (fun c => toLaneAcc_G_zero bits (a c)) c tab check

/-- The final check of each claim with a table: `Relation` and its check against the executable
accumulator `a c`, with the coefficient slots `binEquiv ℓ₀` and the witness multiplier's scalar
`laneScale`, give `laneDecide` at its bound, for the private CCS of its circuit, its layout and the
executable witness of its slice of `W`. -/
theorem claims_decide (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q (2 ^ ℓ₀))) (L : Fin n → LaneLayoutC ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (bound : Fin n → ℕ) (table : Fin n → Bool)
    (lookups rowVars : ℕ)
    (layout : Layout n) (a : Fin n → LaneAccC (RqC q (2 ^ ℓ₀)) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₀))
    (st : Statement (params (E := Fq2 q r) (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout))
    (W : ℕ → ZMod q)
    (wf : WellFormed (params (E := Fq2 q r) (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout))
    (holds : Relation (params (A.map RqC.toRq) (fun c => (L c).span)
      (fun c => (cs c).toSpec.priv (cs c).pubSet) bound table lookups rowVars layout) st W)
    (c : Fin n) (tab : table c = true)
    (check : ClaimCheck bF ((cs c).toSpec.priv (cs c).pubSet)
      (toLaneAcc (binEquiv ℓ₀) bits (a c)) (laneScale bits (a c)) (st c)) :
    laneDecide (L c) (binEquiv ℓ₀) bits (cs c) A (bound c) (a c)
      (sliceWitnessC W (layout.witness c)) = true :=
  claims_decideBase 3 bits A L cs bound table lookups rowVars layout a st W wf holds c tab check

end Decide

end ProtogaLattice.Exec.Compress.Lane
