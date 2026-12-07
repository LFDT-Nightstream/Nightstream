import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# The lane prover's kernels as Lean identities

DR-030 (`paper/decisions/DR-030-hybrid-encoding.md`, units H6b and H6c, "The lane fold's cost").
Rust's prover on the lane cube (`crates/protogalattice/src/folding/`) computes Lean's `laneScC` and
`laneValC` by restructured kernels. Each `def … : Prop` states one kernel's computation as Lean
functions and the `theorem` after it proves it equal to Lean's reference, from the library
(`Implementation.Folding.Lane.Computation.Rounds`, `Implementation.Folding.Lane.Computation.Claims`, `Implementation.Folding.Lane.Computation.Extend`, `Implementation.Folding.Lane.Computation.Encode`). Each target's
docstring names the Rust functions it covers.

* `LaneCoeffRounds`: the coefficient rounds by ring element (`lane::tables`).
* `LaneClaimsByElement`: the claims by element and by its pieces' patterns
  (`lane::claims::secret_claims`).
* `LaneTwistedReads`: the twisted reads and the rows' reads (`lane::claims::twisted_reads`,
  `row_reads`).
* `LanePositionRounds`: the accumulator's term in the position rounds through the conjugate
  (`Coefficients::positions`, `Positions::evals`). `LaneEqPrefix`: the eq tables on a prefix and
  their binds (`sumcheck::eq_prefix`, `Positions::bind`).
* `LaneRangeExtend`: the range term summed at `2b + 1` points and extended (`lin::prover::extend`).
  `LaneRowElements`: `F` summed on the elements with a row.
* `LaneEncodeCount`: Rust's digits, its `w₁` and its count of the columns that do not fit
  (`Secret::lane_digits`, `ternary_step`, `lane::claims::encode`).
-/

namespace ProtogaLattice.Tests.ExecLaneKernels

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Exec

/-! ## The coefficient rounds -/

/-- Rust's coefficient rounds by ring element (`lane::tables::LaneTables::new`'s slot terms with
`slot_reads`, and `Coefficients::evals` and `Coefficients::bind` on them): `e_a(t + 64p)` is
`L_0(t) H_0(p) + r L_1(t) H_1(p)` at `a = 0` and `L_0(t) H_1(p) + L_1(t) H_0(p)` at `a = 1`, the
coordinates of `eq(r_lo, t) · eq(r_hi, p)`; the matrix claims' term `∑_{l,a} ẽ_a Ṽ_{l,a}` is
`∑_a ẽ_a Ũ_a` with `U_a = ∑_l V_{l,a}`; and in each coefficient round `i < ℓ₀`, on any challenge
path, `laneScC`'s message is the message of `Q` with the accumulator's tables zero plus `γ²` times
the message of the 64-slot polynomial `∑_a K̃_{0,a} X̃_{0,a} + L̃_0 Ũ'_{0,0} + r L̃_1 Ũ'_{0,1} +
L̃_0 Ũ'_{1,1} + L̃_1 Ũ'_{1,0}` (`laneSlotHonest`), `X_{0,a}` the carried witness claim at `r` and
`U'_{a,b}(t) = ∑_p H_b(p) U_a(t + 64p)`. -/
def LaneCoeffRounds : Prop :=
  (∀ (q r : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (ℓ₀ ℓ₁ : ℕ) (rc : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
      (y : Fin ℓ₀ → Bool) (z : Fin ℓ₁ → Bool),
    eCoordC (eqVec rc) 0 (Fin.append y z) =
        eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 0 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 0 z +
          (r : Fq2 q r) * (eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 1 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 1 z) ∧
      eCoordC (eqVec rc) 1 (Fin.append y z) =
        eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 0 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 1 z +
          eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 1 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 0 z) ∧
  (∀ (q r : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (s n : ℕ)
      (eT : Fin 2 → (Fin n → Bool) → Fq2 q r) (VT : Fin (s * 2) → (Fin n → Bool) → Fq2 q r),
    ∑ i : Fin (s * 2), VPoly.tabPoly (eT (finProdFinEquiv.symm i).2) * VPoly.tabPoly (VT i) =
      ∑ a : Fin 2, VPoly.tabPoly (eT a) * VPoly.tabPoly (laneUTab VT a)) ∧
  ∀ (q r N M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ ℓ₁ ℓz s b : ℕ)
    (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (i : Fin ℓ₀),
    ((laneScC b L idx cs x Lin w0 w1 α βlo γ).run.msgs ρ (Fin.castAdd ℓ₁ i)).toPoly =
      ((VPoly.prover (laneQ0 b L idx cs x Lin w1 α βlo γ)).msgs ρ (Fin.castAdd ℓ₁ i)).toPoly +
        Polynomial.C (γ ^ 2) * ((VPoly.prover (laneSlotHonest L idx cs Lin w0 βlo)).msgs
          (fun j => ρ (Fin.castAdd ℓ₁ j)) i).toPoly

theorem laneCoeffRounds : LaneCoeffRounds :=
  ⟨fun _ _ _ _ _ _ rc y z => eCoordC_append rc y z, fun _ _ _ _ _ _ eT VT => sum_laneVTab_tabPoly eT VT,
    fun _ _ _ _ _ _ _ _ _ _ _ b L idx cs x Lin w0 w1 α βlo γ ρ i =>
      msgs_laneScC_coeff b L idx cs x Lin w0 w1 α βlo γ ρ i⟩

/-! ## The claims -/

/-- Rust's claims by element (`lane::claims::secret_claims`, with `weights` and
`layout::Owners::{of, pieces, patterns}`): matrix claim `(l + 1, a)` at `ρ` (`laneValC`) is
`∑_c μ_{l,a}(c) · col_c`, with `μ_{l,a}(c) = ∑ coord_a(eq(ρ, y)) · v` over column `c`'s private
cells (`colWeightC`) and `col_c` the columns' ring values; when the constant column has no digit,
that is `μ(0) u + ∑_k B(k) w_k` with the public blocks `B(k) = ∑ μ(c) 3^i X^{−t}` over element
`k`'s lanes; and on elements read by their pieces, each piece `(k, c)` with a pattern `P`, it is
`∑_P P · ∑_{(k,c)} μ(c) w_k` plus the blocks of the other elements (DR-033, item 4). -/
def LaneClaimsByElement : Prop :=
  (∀ (q r N : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ ℓ₁ ℓz s : ℕ)
      (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
      (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N) (l : Fin s)
      (a : Fin 2),
    laneValC L cs ρ u w (finProdFinEquiv (l.succ, a)) =
      sumCube ℓz fun b => RqC.scale (colWeightC cs ρ l a (binEquiv ℓz b))
        (L.colDigC u w (binEquiv ℓz b))) ∧
  (∀ (q r N : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓz m : ℕ)
      (L : LaneLayoutC ℓz m N), L.span.width (fun _ => false) = 0 →
    ∀ (μ : Fin (2 ^ ℓz) → Fin q) (u : RqC q N) (w : Fin m → RqC q N),
      sumCube ℓz (fun b => RqC.scale (μ (binEquiv ℓz b)) (L.colDigC u w (binEquiv ℓz b))) =
        RqC.scale (μ (binEquiv ℓz fun _ => false)) u + ∑ k, L.blockC μ k * w k) ∧
  ∀ (q r N : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓz m np : ℕ)
    (L : LaneLayoutC ℓz m N) (A : L.Pieces q np) (μ : Fin (2 ^ ℓz) → Fin q)
    (w : Fin m → RqC q N),
    ∑ k, L.blockC μ k * w k =
      ∑ p : Fin np, A.P p * ∑ kc ∈ Finset.univ.filter (fun kc : Fin m × (Fin ℓz → Bool) =>
          A.sel kc.1 = true ∧ L.onC kc.1 kc.2 ∧ A.pat kc.1 kc.2 = p),
          RqC.scale (μ (binEquiv ℓz kc.2)) (w kc.1) +
        ∑ k ∈ Finset.univ.filter (fun k => A.sel k = false), L.blockC μ k * w k

theorem laneClaimsByElement : LaneClaimsByElement :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ L cs ρ u w l a => laneValC_succ_eq_sum_col L cs ρ u w l a,
    fun _ _ _ _ _ _ _ _ L hconst μ u w => sum_col_eq_blocks L hconst μ u w,
    fun _ _ _ _ _ _ _ _ _ L A μ w => sum_blocks_pieces L A μ w⟩

/-! ## The twisted reads -/

/-- Rust's twisted reads (`lane::claims::twisted_reads`, `Secret::dot`, and `row_reads`): the
reading `ct(ê(β_lo) · p)` is coefficient `0` of `tw(ê_b) · p` in each coordinate `b`; so with the
public factors `g_b = tw(ê_b) · ω` (`twFactorC`) a lane's read `ct(ê(β_lo) · ω · X^{−t} · w)` is
coefficient `t` of the twisted copy `g_b · w`, and a piece's `ct(ê(β_lo) · ω · P · w)` is
`∑_t tw(g_b P)_t cf(w)_t`; column `c`'s read `κ(c) = ct(ê(β_lo) · ω · col_c)` is `(g_b u)_0` at
column `0`, and elsewhere `∑_i 3^i (g_b w_{k_i})_{t_i}` over its digits on elements read by their
blocks plus its pieces' reads; and `V_{l,a}(y)` is row `y`'s private cells applied to the reads
`κ_{2l+a}(c)`. -/
def LaneTwistedReads : Prop :=
  (∀ (q r N M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ : ℕ)
      (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (p : RqC q N),
    ctAtC idx βlo p =
      ⟨(negaTwRC (fun j => (eqLoC idx βlo j).re) * p).coeff
          ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩,
        (negaTwRC (fun j => (eqLoC idx βlo j).im) * p).coeff
          ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩⟩) ∧
  (∀ (q r N M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ : ℕ)
      (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (ω w : RqC q N) (t : Fin N),
    ctAtC idx βlo (ω * (monoInvC t * w)) =
      ⟨((twFactorC idx βlo ω).1 * w).coeff t, ((twFactorC idx βlo ω).2 * w).coeff t⟩) ∧
  (∀ (q r N M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ : ℕ)
      (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (ω P w : RqC q N),
    ctAtC idx βlo (ω * (P * w)) =
      ∑ t, ⟨twReadC ((twFactorC idx βlo ω).1 * P) t, twReadC ((twFactorC idx βlo ω).2 * P) t⟩ *
        Fq2.ofBase (w.coeff t)) ∧
  (∀ (q r N M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ ℓz m np : ℕ)
      (L : LaneLayoutC ℓz m N) (A : L.Pieces q np) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
      (βlo : Fin ℓ₀ → Fq2 q r) (ω u : RqC q N) (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)),
    ctAtC idx βlo (ω * L.colDigC u w c) =
      if c.val = 0 then
        ⟨((twFactorC idx βlo ω).1 * u).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩,
          ((twFactorC idx βlo ω).2 * u).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩⟩
      else
        ∑ i ∈ Finset.univ.filter (fun i : Fin (L.span.width ((binEquiv ℓz).symm c)) =>
            A.sel (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1 = false),
          Fq2.ofBase (Fin.ofNat q (3 ^ (i : ℕ))) *
            ⟨((twFactorC idx βlo ω).1 * w (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1).coeff
                (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2,
              ((twFactorC idx βlo ω).2 * w (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1).coeff
                (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2⟩ +
        ∑ k ∈ Finset.univ.filter (fun k => A.sel k = true ∧ L.onC k ((binEquiv ℓz).symm c)),
          ∑ t, ⟨twReadC ((twFactorC idx βlo ω).1 * A.P (A.pat k ((binEquiv ℓz).symm c))) t,
              twReadC ((twFactorC idx βlo ω).2 * A.P (A.pat k ((binEquiv ℓz).symm c))) t⟩ *
            Fq2.ofBase ((w k).coeff t)) ∧
  ∀ (q r N M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ ℓ₁ ℓz s : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (col : Fin (2 ^ ℓz) → RqC q N) (l : Fin s) (a : Fin 2) (y : Fin (ℓ₀ + ℓ₁) → Bool),
    laneVTab (laneVK idx Lin βlo) (fun l => mulVecRing (privCCS cs) l col)
        (finProdFinEquiv (l, a)) y =
      mulVecE (privCCS cs) l
        (fun c => ctAtC idx βlo (Lin.ω (finProdFinEquiv (l.succ, a)) * col c)) (binEquiv _ y)

theorem laneTwistedReads : LaneTwistedReads :=
  ⟨fun _ _ _ _ _ _ _ _ idx βlo p => ctAtC_eq_coeff_zero idx βlo p,
    fun _ _ _ _ _ _ _ _ idx βlo ω w t => ctAtC_mul_monoInvC_mul idx βlo ω w t,
    fun _ _ _ _ _ _ _ _ idx βlo ω P w => ctAtC_mul_mul_dot idx βlo ω P w,
    fun _ _ _ _ _ _ _ _ _ _ _ L A idx βlo ω u w c => ctAtC_mul_colDigC L A idx βlo ω u w c,
    fun _ _ _ _ _ _ _ _ _ _ _ cs idx Lin βlo col l a y => laneVTab_eq_mulVecE cs idx Lin βlo col l a y⟩

/-! ## The position rounds -/

/-- Rust's position rounds (`lane::tables::Coefficients::positions` and `Positions::evals`):
`H_0 = (E + Ē)/2` and `H_1 = (E − Ē)/(2u)` on the cube, `E = eq(r_hi, ·)` and `Ē = eq(r̄_hi, ·)`;
with the coefficient bits at `ρ_lo`, the accumulator's term is `T̃_+ · Ẽ + T̃_− · Ē̃`, with
`T_± = S_0/2 ± S_1/(2u)`, `S_0 = K_{0,0} w̃₀ + L̃_0 Ũ_0 + L̃_1 Ũ_1` and
`S_1 = K_{0,1} w̃₀ + r L̃_1 Ũ_0 + L̃_0 Ũ_1` from the tables bound at `ρ_lo`; so in each position
round `laneScC`'s message is the message of `Q` with the accumulator's tables zero plus `γ²` times
that term's (`lanePosHonest`); and at `r = 2`, `(2u)⁻¹ = u/4`, Rust's `quarter_u`. -/
def LanePositionRounds : Prop :=
  (∀ (q r : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (ℓ₁ : ℕ) (rc : Fin ℓ₁ → Fq2 q r)
      (z : Fin ℓ₁ → Bool),
    eCoordC (eqVec rc) 0 z =
        (cubeGet (eqVec rc) z + cubeGet (eqVec fun k => Fq2.conj (rc k)) z) * 2⁻¹ ∧
      eCoordC (eqVec rc) 1 z =
        (cubeGet (eqVec rc) z - cubeGet (eqVec fun k => Fq2.conj (rc k)) z) * (2 * ⟨0, 1⟩)⁻¹) ∧
  (∀ (q r : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (ℓ₀ ℓ₁ s : ℕ) (ρlo : Fin ℓ₀ → Fq2 q r)
      (kT : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r) (cf0 : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
      (rc : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (VT : Fin (s * 2) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r),
    aeval (Fin.append (fun j => C (ρlo j)) X : Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₁) (Fq2 q r))
        (VPoly.toMv (laneAccVPoly kT (eCoordC (eqVec fun k => rc (Fin.natAdd ℓ₀ k))) cf0
          (eCoordC (eqVec rc)) VT)) =
      VPoly.tabPoly (lanePosT (lanePosCoef (fun a => eval ρlo (VPoly.tabPoly (kT a)))
          (fun b => eval ρlo (VPoly.tabPoly (eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) b))) 1)
          (boundLo ρlo cf0) fun a => boundLo ρlo (laneUTab VT a)) *
          VPoly.tabPoly (cubeGet (eqVec fun k => rc (Fin.natAdd ℓ₀ k))) +
        VPoly.tabPoly (lanePosT (lanePosCoef (fun a => eval ρlo (VPoly.tabPoly (kT a)))
          (fun b => eval ρlo (VPoly.tabPoly (eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) b)))
            (-1))
          (boundLo ρlo cf0) fun a => boundLo ρlo (laneUTab VT a)) *
          VPoly.tabPoly (cubeGet (eqVec fun k => Fq2.conj (rc (Fin.natAdd ℓ₀ k))))) ∧
  (∀ (q r N M : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (ℓ₀ ℓ₁ ℓz s b : ℕ)
      (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
      (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
      (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
      (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r)
      (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (j : Fin ℓ₁),
    ((laneScC b L idx cs x Lin w0 w1 α βlo γ).run.msgs ρ (Fin.natAdd ℓ₀ j)).toPoly =
      ((VPoly.prover (laneQ0 b L idx cs x Lin w1 α βlo γ)).msgs ρ (Fin.natAdd ℓ₀ j)).toPoly +
        Polynomial.C (γ ^ 2) * ((VPoly.prover (lanePosHonest L idx cs Lin w0 βlo
          fun k => ρ (Fin.castAdd ℓ₁ k))).msgs (fun k => ρ (Fin.natAdd ℓ₀ k)) j).toPoly) ∧
  ∀ (q : ℕ) [Fact q.Prime] [Fact (NonSquare q 2)],
    ((2 : Fq2 q 2) * ⟨0, 1⟩)⁻¹ = ⟨0, 1⟩ * (4 : Fq2 q 2)⁻¹

theorem lanePositionRounds : LanePositionRounds :=
  ⟨fun _ _ _ _ _ rc z => eCoordC_eq_conj rc z,
    fun _ _ _ _ _ _ _ ρlo kT cf0 rc VT => aeval_laneAccVPoly_positions ρlo kT cf0 rc VT,
    fun _ _ _ _ _ _ _ _ _ _ _ b L idx cs x Lin w0 w1 α βlo γ ρ j =>
      msgs_laneScC_pos b L idx cs x Lin w0 w1 α βlo γ ρ j,
    fun _ _ _ => inv_two_mul_u_v1⟩

/-- Rust's eq tables on a prefix of the positions (`sumcheck::eq_prefix` and `eq_table`) and their
binds (`lane::tables::Positions::bind`): `eq(p, (y, z)) = eq(p_lo, y) · eq(p_hi, z)`; an entry whose
bits past the first `a` are zero is the first `a` coordinates' entry times `∏_j (1 − p_{a+j})`;
and binding the first coordinate at `ρ` leaves `ρ p_0 + (1 − ρ)(1 − p_0)` times the table of the
coordinates after it. -/
def LaneEqPrefix : Prop :=
  ∀ (R : Type) [CommRing R],
    (∀ (a b : ℕ) (p : Fin (a + b) → R) (y : Fin a → Bool) (z : Fin b → Bool),
      cubeGet (eqVec p) (Fin.append y z) =
        cubeGet (eqVec fun j => p (Fin.castAdd b j)) y *
          cubeGet (eqVec fun j => p (Fin.natAdd a j)) z) ∧
    (∀ (a b : ℕ) (p : Fin (a + b) → R) (y : Fin a → Bool),
      cubeGet (eqVec p) (Fin.append y fun _ => false) =
        cubeGet (eqVec fun j => p (Fin.castAdd b j)) y * ∏ j, (1 - p (Fin.natAdd a j))) ∧
    ∀ (n : ℕ) (ρ : R) (p : Fin (n + 1) → R) (y : Fin n → Bool),
      cubeGet (foldVec ρ (eqVec p)) y =
        (ρ * p 0 + (1 - ρ) * (1 - p 0)) * cubeGet (eqVec (Fin.tail p)) y

theorem laneEqPrefix : LaneEqPrefix :=
  fun _ _ => ⟨fun _ _ p y z => cubeGet_eqVec_append p y z, fun _ _ p y => cubeGet_eqVec_prefix p y,
    fun _ ρ p y => cubeGet_foldVec_eqVec ρ p y⟩

/-! ## The range term and `F` -/

/-- Rust's extension of the range term (`lin::prover::extend`, from `Coefficients::evals` and
`position_evals`, which sum the range term at `2b + 1` points): over a field in which
`0, …, k − 1` are distinct, a polynomial of degree below `k` is at every point `extendAt k` of its
values at them, `∑_{j<k} v_j ∏_{m≠j}(x − m) / ∏_{m≠j}(j − m)`; the range term
`∑_y h_y NC(a_y + X d_y)(e_y + X f_y)` has degree at most `2b` for `b ≥ 1`; so over `E` with
`2b + 1 ≤ q` its value at every point is `extendAt (2b + 1)` of its values at `0, …, 2b`. -/
def LaneRangeExtend : Prop :=
  (∀ (F : Type) [Field F] (k : ℕ), Set.InjOn (fun n : ℕ => (n : F)) (Finset.range k) →
    ∀ f : Polynomial F, f.degree < k → ∀ x : ℕ,
      f.eval (x : F) = extendAt k (fun j => f.eval (j : F)) x) ∧
  (∀ (F ι : Type) [Field F] (S : Finset ι) (b : ℕ), 1 ≤ b → ∀ h a d e f : ι → F,
    (rangeRoundPoly S b h a d e f).natDegree ≤ 2 * b) ∧
  ∀ (q r : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (ι : Type) (S : Finset ι) (b : ℕ), 1 ≤ b →
    2 * b + 1 ≤ q → ∀ (h a d e f : ι → Fq2 q r) (x : ℕ),
      (rangeRoundPoly S b h a d e f).eval (x : Fq2 q r) =
        extendAt (2 * b + 1) (fun j => (rangeRoundPoly S b h a d e f).eval (j : Fq2 q r)) x

theorem laneRangeExtend : LaneRangeExtend :=
  ⟨fun _ _ _ hk f hf x => eval_eq_extendAt hk f hf x,
    fun _ _ _ S _ hb h a d e f => natDegree_rangeRoundPoly S hb h a d e f,
    fun _ _ _ _ _ S _ hb hq h a d e f x => eval_rangeRoundPoly_eq_extendAt S hb hq h a d e f x⟩

/-- Rust's `F` on the elements with a row (`lane::tables::Coefficients::f_front` on the
`row_elements`, and `position_evals` on the `f_pairs`): when every term of `F` reads a matrix
(Rust's `CcsError::EmptyTerm`), `F(0) = 0`; so a sum of `F` over the positions is its sum over
those whose rows are not all zero; a row with no cell of `M_l` is zero in `M_l z`; and a row with
no cell reads `0` in the matrix claims' tables (`slot_reads` and `positions` on the rows' elements,
by `LaneTwistedReads`' rows' reads). -/
def LaneRowElements : Prop :=
  (∀ (q r s : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (terms : List (Fin q × List (Fin s))),
    (∀ T ∈ terms, T.2 ≠ []) → fAtE terms (0 : Fin s → Fq2 q r) = 0) ∧
  (∀ (q r s : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (ι : Type)
      (terms : List (Fin q × List (Fin s))), (∀ T ∈ terms, T.2 ≠ []) →
    ∀ (S T : Finset ι), T ⊆ S → ∀ (v : ι → Fin s → Fq2 q r) (g : ι → Fq2 q r),
      (∀ p ∈ S, p ∉ T → v p = 0) →
        ∑ p ∈ S, fAtE terms (v p) * g p = ∑ p ∈ T, fAtE terms (v p) * g p) ∧
  (∀ (q r ℓn ℓz s : ℕ) [Fact q.Prime] (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s)
    (z : Fin (2 ^ ℓz) → Fin q) (y : Fin ℓn → Bool),
    (∀ c ∈ C.mats l, c.row ≠ binEquiv ℓn y) → mulVecTab (r := r) C l z y = 0) ∧
  ∀ (q r n M s : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (C : FqCCS q n M s) (l : Fin s)
    (v : Fin M → Fq2 q r) (j : Fin n), (∀ c ∈ C.mats l, c.row ≠ j) → mulVecE C l v j = 0

theorem laneRowElements : LaneRowElements :=
  ⟨fun _ _ _ _ _ terms h => fAtE_zero terms h,
    fun _ _ _ _ _ _ terms h _ _ hTS v g hv => sum_fAtE_subset terms h hTS v g hv,
    fun _ _ _ _ _ _ C l z y hy => mulVecTab_eq_zero C l z y hy,
    fun _ _ _ _ _ _ _ C l v j hj => mulVecE_eq_zero C l v j hj⟩

/-! ## The encoding -/

/-- Rust's digits and encoding on the lane cube (`backend::Secret::lane_digits` with
`ternary_step`, `lane::claims::encode`, and `Coefficients::evals`' count at round 0's `0`): a
round of `ternaryStep` is balanced ternary's unclamped round; `ternary_step`'s multiple-of-3 test
and exact division by `3`'s inverse modulo `2^64` are right on words below `2^63` in size; on
`|c| ≤ balReach 3 1 n`, `n` rounds give `balDigits 3 1 n c` and the rest `0`; for `q ≤ 2^64`,
Rust's digits of a value that fits its width are `balDigit 3 1 width`, and its test is `0` exactly
when the value fits; when every column of positive width fits, Rust's `w₁` is `encodeLaneC z`;
for `2^{ℓz} < q` the count is `0` exactly when every such column fits; and round 0's values with
the count added at `0` pass the round's sum check exactly when the count is `0`. -/
def LaneEncodeCount : Prop :=
  (∀ c : ℤ, ternaryStep c = (c - 3 * ((c + 1) / 3), (c + 1) / 3)) ∧
  (∀ x : ℤ, -2 ^ 63 ≤ x → x < 2 ^ 63 →
    ((x * 12297829382473034411 + 3074457345618258602) % 2 ^ 64 ≤ 6148914691236517204 ↔
      x % 3 = 0)) ∧
  (∀ k : ℤ, 3 * k * 12297829382473034411 % 2 ^ 64 = k % 2 ^ 64) ∧
  (∀ (n : ℕ) (c : ℤ), |c| ≤ balReach 3 1 n → ternaryRounds n c = (balDigits 3 1 n c, 0)) ∧
  (∀ (q : ℕ) [Fact q.Prime], q ≤ 2 ^ 64 → ∀ (w : ℕ) (z : Fin q),
    (|centre z| ≤ balReach 3 1 w → ∀ i, (laneDigitsR w z).1 i = balDigit 3 1 w (centre z) i) ∧
      ((laneDigitsR w z).2 = 0 ↔ |centre z| ≤ balReach 3 1 w)) ∧
  (∀ (q ℓz m N : ℕ) [Fact q.Prime] (L : LaneLayoutC ℓz m N) (z : Fin (2 ^ ℓz) → Fin q),
    q ≤ 2 ^ 64 →
      ((∀ c, 1 ≤ L.span.width c →
          |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (L.span.width c)) →
        L.encodeLaneR z = L.encodeLaneC z) ∧
      (2 ^ ℓz < q → (L.outsideCountR z = 0 ↔ ∀ c, 1 ≤ L.span.width c →
        |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (L.span.width c)))) ∧
  ∀ (q r : ℕ) [Fact q.Prime] (g0 g1 c : Fq2 q r) (n : Fin q),
    g0 + g1 = c → (g0 + Fq2.ofBase n + g1 = c ↔ n = 0)

theorem laneEncodeCount : LaneEncodeCount :=
  ⟨ternaryStep_eq, multipleOf3_word, divThree_word, ternaryRounds_of_le,
    fun _ _ hq _ _ => ⟨fun hfit => (laneDigitsR_of_fits hq hfit).1,
      laneDigitsR_outside_eq_zero_iff hq _ _⟩,
    fun _ _ _ _ _ L z hq => ⟨L.encodeLaneR_eq hq z, fun hcols => L.outsideCountR_eq_zero_iff hq hcols z⟩,
    fun _ _ _ g0 g1 c n h => add_count_round_iff g0 g1 c n h⟩


/-! ## S-absent row blocks -/

/-- The optimized gate and four-point extension equal the generic CCS on S-absent blocks. -/
def LaneGateFourPoint : Prop :=
  ∀ (q r : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (_hq : 4 ≤ q)
    (s : Finset ℕ) (h a da b db c dc e de : ℕ → Fq2 q r) (x : ℕ),
    (gateRound s h a da b db c dc e de).eval (x : Fq2 q r) =
      (∑ y ∈ s, h y * fAtE [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]
        ![a y + (x : Fq2 q r) * da y, b y + (x : Fq2 q r) * db y,
          c y + (x : Fq2 q r) * dc y, 0] * (e y + (x : Fq2 q r) * de y)) ∧
    (gateRound s h a da b db c dc e de).eval (x : Fq2 q r) =
      extendAt 4 (fun j => (gateRound s h a da b db c dc e de).eval (j : Fq2 q r)) x

theorem laneGateFourPoint : LaneGateFourPoint := by
  intro q r _ _ hq s h a da b db c dc e de x
  exact ⟨gateRound_eq_generic s h a da b db c dc e de x,
    gateRound_fq2_extend s hq h a da b db c dc e de x⟩

#audit_axioms ProtogaLattice.Exec.centreWord_eq
#audit_axioms ProtogaLattice.Exec.centre_natAbs_le
#audit_axioms ProtogaLattice.Exec.chunk40_high
#audit_axioms ProtogaLattice.Exec.chunk40_high_le_one
#audit_axioms ProtogaLattice.Exec.chunk41_low
#audit_axioms ProtogaLattice.Exec.chunk4_digit
#audit_axioms ProtogaLattice.Exec.chunk4_offset_digit
#audit_axioms ProtogaLattice.Exec.chunk8_digit
#audit_axioms ProtogaLattice.Exec.chunk8_offset_digit
#audit_axioms ProtogaLattice.Exec.chunkMagnitudeDigit_eq
#audit_axioms ProtogaLattice.Exec.chunkMagnitudeDigit_small
#audit_axioms ProtogaLattice.Exec.chunkSignedDigit_eq
#audit_axioms ProtogaLattice.Exec.cubic_differences
#audit_axioms ProtogaLattice.Exec.eval_gateRound
#audit_axioms ProtogaLattice.Exec.eval_gateRound_cubic
#audit_axioms ProtogaLattice.Exec.fAtE_gate_noS
#audit_axioms ProtogaLattice.Exec.gateRound_extend
#audit_axioms ProtogaLattice.Exec.gateRound_recover
#audit_axioms ProtogaLattice.Exec.laneDigitsFast_eq
#audit_axioms ProtogaLattice.Exec.offsetRounds_get
#audit_axioms ProtogaLattice.Exec.offsetRounds_rest
#audit_axioms ProtogaLattice.Exec.reach40
#audit_axioms ProtogaLattice.Exec.reachFast_eq
#audit_axioms ProtogaLattice.Exec.signedWord64_toInt
#audit_axioms ProtogaLattice.Exec.ternaryRounds_length
#audit_axioms ProtogaLattice.Exec.xorSign_small
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneGateFourPoint
#audit_axioms ProtogaLattice.Exec.fAtE_gate
#audit_axioms ProtogaLattice.Exec.compiled_gate
#audit_axioms ProtogaLattice.Exec.gate_ofBase
#audit_axioms ProtogaLattice.Exec.absentS_mulVecTab
#audit_axioms ProtogaLattice.Exec.absentS_filtered
#audit_axioms ProtogaLattice.Exec.absentS_bind
#audit_axioms ProtogaLattice.Exec.natDegree_gateRound
#audit_axioms ProtogaLattice.Exec.gateRound_eq_generic
#audit_axioms ProtogaLattice.Exec.gateRound_fq2_extend
#audit_axioms ProtogaLattice.Exec.gateRound_differences
#audit_axioms ProtogaLattice.Exec.gateRound_recover_eq_extendAt

/-! ## Axiom audit: targets and every library theorem of the lane kernels -/

#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneCoeffRounds
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneClaimsByElement
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneTwistedReads
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.lanePositionRounds
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneEqPrefix
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneRangeExtend
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneRowElements
#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneEncodeCount

-- Implementation.Folding.Lane.Computation.Rounds
#audit_axioms ProtogaLattice.Exec.tabPoly_add
#audit_axioms ProtogaLattice.Exec.tabPoly_sub
#audit_axioms ProtogaLattice.Exec.tabPoly_C_mul
#audit_axioms ProtogaLattice.Exec.tabPoly_sum
#audit_axioms ProtogaLattice.Exec.cubeGet_eqVec_append
#audit_axioms ProtogaLattice.Exec.cubeGet_eqVec_prefix
#audit_axioms ProtogaLattice.Exec.cubeGet_foldVec_eqVec
#audit_axioms ProtogaLattice.Exec.aeval_append_C_tabPoly
#audit_axioms ProtogaLattice.Exec.honest_msgs_natAdd
#audit_axioms ProtogaLattice.Exec.ofBase_add_fq2
#audit_axioms ProtogaLattice.Exec.ofBase_mul_fq2
#audit_axioms ProtogaLattice.Exec.ofBase_ofNat_fq2
#audit_axioms ProtogaLattice.Exec.eCoordC_append
#audit_axioms ProtogaLattice.Exec.toMv_laneAccVPoly
#audit_axioms ProtogaLattice.Exec.sum_laneVTab_tabPoly
#audit_axioms ProtogaLattice.Exec.toMv_laneVPoly_split
#audit_axioms ProtogaLattice.Exec.sum_aeval_laneAccVPoly
#audit_axioms ProtogaLattice.Exec.toSpec_run_laneScC
#audit_axioms ProtogaLattice.Exec.msgs_laneScC_coeff
#audit_axioms ProtogaLattice.Exec.aeval_tabPoly_boundLo
#audit_axioms ProtogaLattice.Exec.eCoordC_eq_conj
#audit_axioms ProtogaLattice.Exec.aeval_laneAccVPoly_positions
#audit_axioms ProtogaLattice.Exec.msgs_laneScC_pos
#audit_axioms ProtogaLattice.Exec.inv_two_mul_u_v1
-- Implementation.Folding.Lane.Computation.Claims
#audit_axioms ProtogaLattice.Exec.RqC.scale_scale
#audit_axioms ProtogaLattice.Exec.RqC.mul_scale
#audit_axioms ProtogaLattice.Exec.negaTwRC_twReadC
#audit_axioms ProtogaLattice.Exec.toZ_coeff_zero_negaTwRC_mul
#audit_axioms ProtogaLattice.Exec.toZ_coeff_zero_mul
#audit_axioms ProtogaLattice.Exec.coeff_zero_mul_monoInvC
#audit_axioms ProtogaLattice.Exec.ctAtC_eq_entryC
#audit_axioms ProtogaLattice.Exec.ctAtC_add
#audit_axioms ProtogaLattice.Exec.ctAtC_scale
#audit_axioms ProtogaLattice.Exec.ctAtC_sum
#audit_axioms ProtogaLattice.Exec.ctAtC_eq_coeff_zero
#audit_axioms ProtogaLattice.Exec.ctAtC_mul_monoInvC_mul
#audit_axioms ProtogaLattice.Exec.ctAtC_mul_mul_dot
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.sum_sigma_eq_sum_lanesOf
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.pieceC_of_not_onC
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.blockC_eq_sum_pieceC
#audit_axioms ProtogaLattice.Exec.laneValC_succ_eq_sum_col
#audit_axioms ProtogaLattice.Exec.sum_col_eq_blocks
#audit_axioms ProtogaLattice.Exec.sum_blocks_pieces
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colDigC_pieces
#audit_axioms ProtogaLattice.Exec.ctAtC_mul_colDigC
#audit_axioms ProtogaLattice.Exec.mul_mulVecRing
#audit_axioms ProtogaLattice.Exec.laneVTab_eq_mulVecE
#audit_axioms ProtogaLattice.Exec.mulVecE_eq_zero
-- Implementation.Folding.Lane.Computation.Extend
#audit_axioms ProtogaLattice.Exec.eval_eq_extendAt
#audit_axioms ProtogaLattice.Exec.natDegree_lin_le
#audit_axioms ProtogaLattice.Exec.natDegree_rangeRoundPoly
#audit_axioms ProtogaLattice.Exec.natCast_injOn_fq2
#audit_axioms ProtogaLattice.Exec.eval_rangeRoundPoly_eq_extendAt
#audit_axioms ProtogaLattice.Exec.fAtE_zero
#audit_axioms ProtogaLattice.Exec.sum_fAtE_subset
#audit_axioms ProtogaLattice.Exec.mulVecTab_eq_zero
-- Implementation.Folding.Lane.Computation.Encode
#audit_axioms ProtogaLattice.Exec.ternaryStep_eq
#audit_axioms ProtogaLattice.Exec.multipleOf3_word
#audit_axioms ProtogaLattice.Exec.divThree_word
#audit_axioms ProtogaLattice.Exec.ternaryRounds_succ
#audit_axioms ProtogaLattice.Exec.balReach_three_succ
#audit_axioms ProtogaLattice.Exec.ternaryRounds_of_le
#audit_axioms ProtogaLattice.Exec.ternaryRounds_zero
#audit_axioms ProtogaLattice.Exec.ternaryRounds_add
#audit_axioms ProtogaLattice.Exec.abs_le_of_ternaryRounds
#audit_axioms ProtogaLattice.Exec.balReach_three_mono
#audit_axioms ProtogaLattice.Exec.abs_centre_le_balReach41_of_le
#audit_axioms ProtogaLattice.Exec.getD_ternaryRounds_add
#audit_axioms ProtogaLattice.Exec.rest_ternaryRounds_min
#audit_axioms ProtogaLattice.Exec.laneDigitsR_of_fits
#audit_axioms ProtogaLattice.Exec.laneDigitsR_outside_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.encodeLaneR_eq
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.outsideCountR_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.add_count_round_iff


/-! ## Chunked digits and outside count -/

/-- The chunked balanced digits and reach-table test equal the prior encoder at every width. -/
def LaneChunkDigits : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (_hq : q ≤ 2 ^ 64) (w : ℕ) (z : Fin q),
    laneDigitsFast w z = laneDigitsR w z ∧ outsideFast w z = (laneDigitsR w z).2

theorem laneChunkDigits : LaneChunkDigits := by
  intro q _ hq w z
  exact ⟨laneDigitsFast_eq hq w z, outsideFast_eq hq w z⟩

#guard outsideFast 0 (0 : Fin 17) == 0
#guard outsideFast 0 (1 : Fin 17) == 1
#guard outsideFast 1 (15 : Fin 17) == 1
#guard outsideFast 40 (16 : Fin 17) == 0
#guard (laneDigitsFast 40 (15 : Fin 17)).1 0 == 1
#guard (laneDigitsFast 100 (16 : Fin 17)).1 0 == -1
#guard (laneDigitsFast 41 (16 : Fin 17)).1 0 == -1
#guard (laneDigitsFast 41 (16 : Fin 17)).1 40 == 0
#guard reachFast 40 == 6078832729528464400
#guard signedWord64 (centreWord 0) == 0
#guard signedWord64 (centreWord 9223372036854775778) == 9223372036854775778
#guard signedWord64 (centreWord 9223372036854775779) == -9223372036854775778
#guard signedWord64 (centreWord 18446744073709551556) == -1

#audit_axioms ProtogaLattice.Tests.ExecLaneKernels.laneChunkDigits
#audit_axioms ProtogaLattice.Exec.offsetRounds_eq
#audit_axioms ProtogaLattice.Exec.ternaryRounds_neg
#audit_axioms ProtogaLattice.Exec.chunk8_global
#audit_axioms ProtogaLattice.Exec.chunk4_global
#audit_axioms ProtogaLattice.Exec.chunk40_four_eq_eight
#audit_axioms ProtogaLattice.Exec.chunk40_low
#audit_axioms ProtogaLattice.Exec.chunk41_high
#audit_axioms ProtogaLattice.Exec.chunkWide_eq
#audit_axioms ProtogaLattice.Exec.xorSign_chunk
#audit_axioms ProtogaLattice.Exec.signShift_word
#audit_axioms ProtogaLattice.Exec.chunkQuotient_eq
#audit_axioms ProtogaLattice.Exec.chunk8_fits_u16
#audit_axioms ProtogaLattice.Exec.reachFast_word
#audit_axioms ProtogaLattice.Exec.offset40_word
#audit_axioms ProtogaLattice.Exec.centreAboveWord_eq
#audit_axioms ProtogaLattice.Exec.centreWord_correct
#audit_axioms ProtogaLattice.Exec.absMaskWord
#audit_axioms ProtogaLattice.Exec.absCentreWord_correct
#audit_axioms ProtogaLattice.Exec.centre_v1_natAbs_lt
#audit_axioms ProtogaLattice.Exec.outsideFast_eq
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.outsideCountFast_eq
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.retainedEncoding_eq_iff


end ProtogaLattice.Tests.ExecLaneKernels

#audit_axioms ProtogaLattice.Exec.colWeightC_prefix
