import ProtogaLattice.Proofs.Folding.Lane.TwoSlotChain
import ProtogaLattice.Proofs.Folding.Lane.TwoSlotChainHonest
import ProtogaLattice.Foundations.Norms.BasisDigits
import tests.Meta.AxiomAudit
import tests.V1.LaneRun

/-!
# The two-slot run on v1's lane cube: extraction, norms, the honest run and non-vacuity

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, on DR-030's lane cube. A
two-slot run folds onto the slot the schedule selects, by a light fold below the cap of `64` and by
a refresh fold with `K` children at radix `3` at the cap
(`Proofs.Folding.Lane.TwoSlotChain`). Each `def … : Prop` states one claim, and the `theorem`
after it proves it from the library.

* `TwoSlotRunExtraction`: extraction backwards over a two-slot run, `TwoSlotChain.extract` over
  any ring setting. With `γ(d) = γ_max + (cap − d) T (b − 1)`, a light node that folds a slot at
  depth `d` needs `MSIS_{6Tγ(d + 1)}` and a refresh node `MSIS_{8Tγ(0)}`; with no break, each slot
  at every node opens with bound `γ` of its depth and every fresh opening is valid. The final
  check's bound is at most `γ(d)` at the depths `d ≤ cap`.
* `V1TwoSlotRun`: `TwoSlotChain.extract` at v1, `T = 128`, `b = 2`, radix `3`, cap `64`,
  `γ_max = ∑_{j < K} 3^j`, `γ(d) = γ_max + (64 − d) · 128` and any final check's bound at most
  `γ(d)` up to the cap. Every break is `0` or a solution of `MSIS` at
  `4 · 128 (3^K − 1) + 8 · 64 · 128²`.
* `V1TwoSlotNorms`: the numbers at `K = 9` and `K = 10`. A refresh node needs `18465792` and
  `38621184`; the largest light node `13751040` and `28867584`. v1's chain bound is `16777216`: at
  `K = 9` every light node is within it and the refresh node exceeds it, and at `K = 10` every node
  exceeds it. The honest bound at the cap, `(K + 1 + 64) · 128`, is within `∑_{j < K} 3^j` at
  `K = 9` and `K = 10` and not at `K = 8`, and the honest bound `(K + 1 + d) · 128` is within
  `γ(d)` at every depth up to the cap.
* `TwoSlotHonestAccepts`: the honest prover's tree is accepted at every node, from slots within
  `(K + 1 + d) T (b − 1)` at depth `d`.
* `TwoSlotRunNonVacuous`: `TwoSlotRunExtraction`'s hypotheses hold together at v1's instance for
  every key, at `K = 9` and at `K = 10`, with the honest bound `(K + 1 + d) · 128` as the final
  check's, on the honest run of `4291` folds from the all-zero accumulators. It meets a refresh
  fold of the light slot after `64` light folds and a refresh fold of the refresh slot as fold
  `4290`. The `example` after it feeds the hypotheses to `twoSlotRunExtraction` and
  `v1TwoSlotRun`; v1's challenge set meets the premises on the challenge set.
* `TwoSlotHonestOpens`: on that run, for a key with no Module-SIS solution at the run's norm,
  every slot at every node opens and every fresh opening is valid. The identity key is such a
  key. No such claim is made for a key with fewer rows than columns.
-/

namespace ProtogaLattice.Tests.TwoSlotChain

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params ProtogaLattice.Tests.StackRun
  ProtogaLattice.Tests.LaneRun
open ProtogaLattice.Protocols.TwoSlot (CircuitKind Schedule)
open scoped Matrix

universe u

/-! ## The run's extraction -/

/-- Extraction backwards over a two-slot run on the lane cube, over any ring with a coefficient
representation and a norm that is the largest centred coefficient. Setting: a two-slot run
(`TwoSlotChain`), `1 ≤ b`, `D ≤ M`, `K ≥ 1` children, `ν ≤ 2^t` stacked rows, the grid inside the
challenge set `C` with at least `ν` and `t + 1` elements, `S` with at least `3` and `K + 1`
elements and more than `max(2b, deg + 1)`, the refresh's recovered bound
`(b − 1) ∑_{j < K} radix^j` at most `γ_max`, the final check's bound at most
`γ(d) = γ_max + (cap − d) T (b − 1)` at every depth `d ≤ cap`, and a valid strategy. A tree is
accepted (`TwoSlotChain.Accepts`) on the scheme's schedule: a light node below the cap, a refresh
node at the cap alone, both depths within the cap at the end. For every tree accepted from a
schedule state and two slots: at every node whose subtrees have only zero breaks,
every break is `0` or a solution of `MSIS_{6Tγ(d + 1)}` at a light node that folds a slot at depth
`d`, and of `MSIS_{8Tγ(0)}` at a refresh node; and if every break is `0`, at every node each
slot's extracted witness is in `LaneAccRel` at the slot's instance with bound `γ` of its depth
(`AccOK`), and every fresh opening is in `CCSFreshRelLane` with bound `b − 1` for its node's
commitment and public values (`FreshOK`). -/
def TwoSlotRunExtraction : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ)
    (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ) (Ch : ChallengeSet C.N)
    (st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    0 < K → ν ≤ 2 ^ t → C.grid ⊆ Ch.C → ν ≤ #C.grid → t + 1 ≤ #C.grid → 3 ≤ #C.S →
    K + 1 ≤ #C.S → max (2 * C.b) (C.cs.degree + 1) < #C.S →
    (C.b - 1) * ∑ j ∈ range K, C.radix ^ j ≤ C.γmax →
    (∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) → C.ValidStrategy st →
    ∀ (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
      (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Schedule)
      (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t), C.Accepts sch insts tr →
      C.CollOK st (fun d => 6 * Ch.T * (C.γmax + (C.cap - (d + 1)) * Ch.T * (C.b - 1)))
          (8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1))) h sch insts tr ∧
        (C.AllZero st h sch insts tr →
          C.AccOK st (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) h sch insts tr ∧
            C.FreshOK st h sch insts tr)

theorem twoSlotRunExtraction : TwoSlotRunExtraction.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K C Ch st hN hb hDM hK hn hgrid hσ hα hS3 hSK
    hSd hR hfin hst tr h sch insts hA
  exact C.extract hN hb hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hR hfin hst tr h sch insts hA

/-- v1's two-slot runs on the lane cube, `TwoSlotChain.extract` at `t = 1`. At v1's instance with
any layout and any readings' points: the ring `F_q[X]/(X^64 + 1)` over any prime `q`, the twists,
`64` coefficient slots, `b = 2`, `ν = 2` rows and `t = 1`, a refresh with `K ≥ 1` children at
radix `3`, the cap `64`, `γ_max = ∑_{j < K} 3^j`, a final check's bound `γ_fin` at most
`γ(d) = γ_max + (64 − d) · 128` at every depth `d ≤ 64` and a challenge set with `T = 128`, over any extension `E` with a
basis of size `2`, a CCS on the lane cube with `s` matrices, public columns `P` and key `A`, a
grid inside `C`, at least `5`, `K + 1` and `deg + 2` elements of `S`, and a valid strategy. For
every tree accepted from a schedule state and two slots: a light node that folds a slot at depth
`d` has every break `0` or a solution of `MSIS` with bound `6 · 128 · γ(d + 1)`, and a refresh
node with bound `8 · 128 · γ(0)`; so every break is `0` or a solution of `MSIS` with bound
`4 · 128 (3^K − 1) + 8 · 64 · 128²`; and if every break is `0`, each slot at every node opens in
`LaneAccRel` with bound `γ` of its depth, with every fresh opening valid. -/
def V1TwoSlotRun : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (idx : (Fin 6 → Bool) ≃ Fin 64) (K ℓ₁ ℓz ℓ₂ m s κ : ℕ)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Layout q ℓz m 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin m) (NegaQ q 64))
    (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool)) (S : Finset E)
    (Ch : ChallengeSet (negaNorm q 64)) (grid : Finset (NegaQ q 64))
    (st : TwoSlotStrategy (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂ K)
    (tr : TwoSlotTree q (NegaQ q 64) E κ 6 ℓ₁ ℓz ℓ₂ m (s + 2) 2 1 K)
    (h : List (TwoSlotTuple (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂ K)) (sch : Schedule)
    (insts : CircuitKind → StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1) (γfin : ℕ → ℕ),
    let C : TwoSlotChain q (NegaQ q 64) E 64 6 64 2 ℓ₁ ℓz ℓ₂ m s κ :=
      { toLaneChain := ⟨negaCoeffRep q 64, negaCtTwist E 64, idx, bE, negaRingTwist q 64, pos,
          lay, bits, negaNorm q 64, A, cs, P, 2, S, grid, ∑ j ∈ range K, 3 ^ j⟩
        cap := 64
        radix := 3
        γfin := γfin }
    Ch.T = 128 → 0 < K → grid ⊆ Ch.C → 5 ≤ #S → K + 1 ≤ #S → cs.degree + 2 ≤ #S →
    (∀ d ≤ 64, γfin d ≤ ∑ j ∈ range K, 3 ^ j + (64 - d) * 128) →
    C.ValidStrategy st → C.Accepts sch insts tr →
    C.CollOK st (fun d => 6 * 128 * (∑ j ∈ range K, 3 ^ j + (64 - (d + 1)) * 128))
        (8 * 128 * (∑ j ∈ range K, 3 ^ j + 64 * 128)) h sch insts tr ∧
      C.CollOK st (fun _ => 4 * 128 * (3 ^ K - 1) + 8 * 64 * 128 ^ 2)
        (4 * 128 * (3 ^ K - 1) + 8 * 64 * 128 ^ 2) h sch insts tr ∧
      (C.AllZero st h sch insts tr →
        C.AccOK st (fun d => ∑ j ∈ range K, 3 ^ j + (64 - d) * 128) h sch insts tr ∧
          C.FreshOK st h sch insts tr)

theorem v1TwoSlotRun : V1TwoSlotRun.{u} := by
  intro q _ E _ _ bE idx K ℓ₁ ℓz ℓ₂ m s κ pos lay bits A cs P S Ch grid st tr h sch insts γfin C hT
    hK hgrid hS5 hSK hSd hγfin hst hA
  obtain ⟨-, -, hne, -, -⟩ := hst []
  have hg2 : 2 ≤ #grid := one_lt_card.mpr ⟨_, (hst []).1.2.2.2.2, _, (hst []).2.1.2.2.2.2, hne⟩
  have hR : (C.b - 1) * ∑ j ∈ range K, C.radix ^ j ≤ C.γmax := (one_mul _).le
  have hfin : ∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1) := fun d hd => by
    show γfin d ≤ ∑ j ∈ range K, 3 ^ j + (64 - d) * Ch.T * (2 - 1)
    simp only [hT, Nat.reduceSub, mul_one]
    exact hγfin d hd
  have hS : max (2 * 2) (cs.degree + 1) < #S := max_lt (by omega) (by omega)
  obtain ⟨hcoll, hvalid⟩ := C.extract negaNorm_norm_le_iff (by norm_num) le_rfl hK
    (show 2 ≤ 2 ^ 1 by norm_num) Ch hgrid hg2 (show 1 + 1 ≤ #grid from hg2)
    (show 3 ≤ #S by omega) hSK hS hR hfin hst tr h sch insts hA
  have huni := C.extract_uniform negaNorm_norm_le_iff (by norm_num) le_rfl hK
    (show 2 ≤ 2 ^ 1 by norm_num) Ch hgrid hg2 (show 1 + 1 ≤ #grid from hg2)
    (show 3 ≤ #S by omega) hSK hS hR hfin hst tr h sch insts hA
  have hr : 8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1)) =
      8 * 128 * (∑ j ∈ range K, 3 ^ j + 64 * 128) := by
    show 8 * Ch.T * (∑ j ∈ range K, 3 ^ j + 64 * Ch.T * (2 - 1)) = _
    simp only [hT, Nat.reduceSub, mul_one]
  have hc : 8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1)) =
      4 * 128 * (3 ^ K - 1) + 8 * 64 * 128 ^ 2 := by
    rw [hr, twoSlotNorm_closed]
  refine ⟨TwoSlotChain.CollOK.mono C (fun d => le_of_eq ?_) hr.le tr h sch insts hcoll,
    TwoSlotChain.CollOK.mono C (fun _ => hc.le) hc.le tr h sch insts huni, fun hz => ?_⟩
  · show 6 * Ch.T * (∑ j ∈ range K, 3 ^ j + (64 - (d + 1)) * Ch.T * (2 - 1)) = _
    simp only [hT, Nat.reduceSub, mul_one]
  · obtain ⟨hacc, hfr⟩ := hvalid hz
    refine ⟨?_, hfr⟩
    have e : (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) =
        fun d => ∑ j ∈ range K, 3 ^ j + (64 - d) * 128 := funext fun d => by
      show ∑ j ∈ range K, 3 ^ j + (64 - d) * Ch.T * (2 - 1) = _
      simp only [hT, Nat.reduceSub, mul_one]
    rw [← e]
    exact hacc

/-- The two-slot run's numbers at v1, `T = 128`, `b = 2`, radix `3` and cap `64`, for `K = 9` and
`K = 10` children. The parent's bound is `γ_max = ∑_{j < K} 3^j`: `9841` and `29524`. A slot at
depth `d` is recovered at `γ(d) = γ_max + (64 − d) · 128`, at most `γ(0)`: `18033` and `37716`.
A refresh node needs `MSIS` at `8 · 128 · γ(0)`: `18465792` and `38621184`, the closed form
`4 · 128 (3^K − 1) + 8 · 64 · 128²`. A light node into depth `d + 1` needs `6 · 128 · γ(d + 1)`,
the largest at `d = 0`: `13751040` and `28867584`; the smallest, into depth `64`, is
`6 · 128 · γ_max`: `7557888` and `22674432`. v1's chain bound is `chainMSIS = 16777216`. At
`K = 9` every light node is within it and the refresh node exceeds it. At `K = 10` every node
exceeds it. Twice each norm is below `q`. The honest bound at the cap, `(K + 1 + 64) · 128`, is
`9472` and `9600`, each within its `γ_max`; at `K = 8` it is `9344`, above `∑_{j < 8} 3^j = 3280`,
so `9` is the least number of children at which a refresh applies. At `K = 9` and `K = 10` the
honest bound `(K + 1 + d) · 128` of a slot at depth `d ≤ 64` is within `γ(d)`, so it can be the
final check's bound. -/
def V1TwoSlotNorms : Prop :=
  Params.nega64ChallengeSet.T = 128 ∧ Params.v1.L = 64 ∧
    ∑ j ∈ range 9, 3 ^ j = 9841 ∧ ∑ j ∈ range 10, 3 ^ j = 29524 ∧
    9841 + 64 * 128 = 18033 ∧ 29524 + 64 * 128 = 37716 ∧
    8 * 128 * (9841 + 64 * 128) = 18465792 ∧ 8 * 128 * (29524 + 64 * 128) = 38621184 ∧
    4 * 128 * (3 ^ 9 - 1) + 8 * 64 * 128 ^ 2 = 18465792 ∧
    4 * 128 * (3 ^ 10 - 1) + 8 * 64 * 128 ^ 2 = 38621184 ∧
    (∀ d < 64, 6 * 128 * (9841 + (64 - (d + 1)) * 128) ≤ 13751040) ∧
    6 * 128 * (9841 + (64 - (0 + 1)) * 128) = 13751040 ∧
    (∀ d < 64, 6 * 128 * (29524 + (64 - (d + 1)) * 128) ≤ 28867584) ∧
    6 * 128 * (29524 + (64 - (0 + 1)) * 128) = 28867584 ∧
    6 * 128 * 9841 = 7557888 ∧ 6 * 128 * 29524 = 22674432 ∧
    Params.v1.chainMSIS = 16777216 ∧
    13751040 ≤ Params.v1.chainMSIS ∧ Params.v1.chainMSIS < 18465792 ∧
    Params.v1.chainMSIS < 22674432 ∧
    2 * 18465792 < Params.v1.q ∧ 2 * 38621184 < Params.v1.q ∧
    (9 + 1 + 64) * 128 = 9472 ∧ 9472 ≤ 9841 ∧ (10 + 1 + 64) * 128 = 9600 ∧ 9600 ≤ 29524 ∧
    ∑ j ∈ range 8, 3 ^ j = 3280 ∧ (8 + 1 + 64) * 128 = 9344 ∧ 3280 < 9344 ∧
    (∀ d ≤ 64, (9 + 1 + d) * 128 ≤ 9841 + (64 - d) * 128) ∧
    (∀ d ≤ 64, (10 + 1 + d) * 128 ≤ 29524 + (64 - d) * 128)

theorem v1TwoSlotNorms : V1TwoSlotNorms := by
  refine ⟨nega64ChallengeSet_T, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, fun d _ => by omega, by decide, fun d _ => by omega,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    fun d _ => by omega, fun d _ => by omega⟩

/-! ## The honest run -/

/-- The honest prover's tree of a two-slot run is accepted at every node (the premise of
`TwoSlotRunExtraction` about the transcripts), over any ring setting. For a norm that is the
largest centred coefficient, `1 ≤ b`, `D ≤ M`, `K ≥ 1` children and the grid inside `C`, write
`limit(d) = (K + 1 + d) T (b − 1)`. Let `split` give, for every witness of norm at most
`(b − 1) ∑_{j < K} radix^j`, children of norm at most `b − 1` that recombine to it; let
`limit(cap)` be at most that bound; and let the final check's bound be at least `limit(d)` up to
the cap. A tree is accepted on the scheme's schedule, with a refresh node at the cap alone and
both depths within the cap at the end. From a schedule state within the cap and two slots whose witnesses are in `LaneAccRel`
with bound `limit` of their depths, every list of fresh inputs in `CCSFreshRelLane` with bound
`b − 1` is accepted. -/
def TwoSlotHonestAccepts : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ)
    (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ) (Ch : ChallengeSet C.N)
    (split : (Fin m → R) → Fin K → Fin m → R),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    0 < K → C.grid ⊆ Ch.C →
    (∀ w, C.N.vecNorm w ≤ (C.b - 1) * ∑ j ∈ range K, C.radix ^ j →
      recomb C.radix (split w) = w ∧ ∀ j, C.N.vecNorm (split w j) ≤ C.b - 1) →
    (K + 1 + C.cap) * Ch.T * (C.b - 1) ≤ (C.b - 1) * ∑ j ∈ range K, C.radix ^ j →
    (∀ d ≤ C.cap, (K + 1 + d) * Ch.T * (C.b - 1) ≤ C.γfin d) →
    ∀ (fr : List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R))) (sch : Schedule)
      (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
      (ws : CircuitKind → Fin m → R), sch.within C.cap →
      (∀ k, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
        ((K + 1 + sch.depths.get k) * Ch.T * (C.b - 1)) (insts k) (ws k)) →
      (∀ f ∈ fr, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.1 (C.b - 1) (C.A *ᵥ f.2) f.2) →
      C.Accepts sch insts (C.honestTree (t := t) split fr sch insts ws)

theorem twoSlotHonestAccepts : TwoSlotHonestAccepts.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K C Ch split hN hb hDM hK hgrid hsplit hlim hfin
    fr sch insts ws hw hacc hfr
  exact C.honestTree_accepts hN hb hDM hK Ch hgrid hsplit hlim hfin fr sch insts ws hw hacc hfr

/-! ## v1's instance -/

local instance : Fact (Exec.NonSquare v1Modulus 2) := ⟨Exec.nonSquare_v1⟩

/-- v1's `E = F_q[u]/(u² − 2)`. -/
local notation "E₂" => Exec.Fq2 v1Modulus 2

/-- v1's ring `F_q[X]/(X^64 + 1)`. -/
local notation "Rq" => NegaQ v1Modulus 64

/-- The refresh path on the lane cube whose every coordinate, `λ⃗` included, is `0`. -/
def refreshZeroPath : RefreshPath E₂ 6 (6 + 19) 3 :=
  ((fun _ => 0, fun _ => 0, 0, 0, fun _ => 0), fun _ => 0)

theorem refreshZeroPath_mem : refreshZeroPath ∈ refreshPaths univE 6 (6 + 19) 3 := by
  simp only [refreshZeroPath, refreshPaths, refreshFrontPaths, mem_product, Fintype.mem_piFinset]
  exact ⟨⟨fun _ => mem_univE _, fun _ => mem_univE _, mem_univE _, mem_univE _,
    fun _ => mem_univE _⟩, fun _ => mem_univE _⟩

/-- Balanced ternary children over v1's ring: a function that gives, for every witness of norm at
most `∑_{j < K} 3^j`, `K` children of norm at most `1` that recombine to it at radix `3`. -/
theorem exists_ternarySplit (K m : ℕ) :
    ∃ split : (Fin m → Rq) → Fin K → Fin m → Rq,
      ∀ w, (negaNorm v1Modulus 64).vecNorm w ≤ (2 - 1) * ∑ j ∈ range K, 3 ^ j →
        recomb 3 (split w) = w ∧ ∀ j, (negaNorm v1Modulus 64).vecNorm (split w j) ≤ 2 - 1 := by
  have hex : ∀ w : Fin m → Rq, ∃ ws : Fin K → Fin m → Rq,
      (negaNorm v1Modulus 64).vecNorm w ≤ (2 - 1) * ∑ j ∈ range K, 3 ^ j →
        recomb 3 ws = w ∧ ∀ j, (negaNorm v1Modulus 64).vecNorm (ws j) ≤ 2 - 1 := fun w => by
    by_cases hw : (negaNorm v1Modulus 64).vecNorm w ≤ (2 - 1) * ∑ j ∈ range K, 3 ^ j
    · obtain ⟨ws, hrec, hn⟩ := exists_vec_balancedDigits_basis
        (b := Nega.basis (ZMod v1Modulus) 64) (Bs := 3) (Bd := 1) (s := K) (by decide)
        (by decide) hw le_rfl
      exact ⟨ws, fun _ => ⟨hrec, hn⟩⟩
    · exact ⟨fun _ => 0, fun h => absurd h hw⟩
  choose split hsplit using hex
  exact ⟨split, hsplit⟩

/-! ## Non-vacuity of the run's extraction -/

/-- `n` steps of the schedule from `s`, with each state's kind evaluated before the next step. -/
def stepsFrom (cap : ℕ) : ℕ → Schedule → Schedule
  | 0, s => s
  | n + 1, s =>
    if s.kind cap = .refresh then stepsFrom cap n (s.advance cap)
    else stepsFrom cap n (s.advance cap)

theorem stepsFrom_afterFolds (cap : ℕ) :
    ∀ n k, stepsFrom cap n (TwoSlot.afterFolds cap k) = TwoSlot.afterFolds cap (k + n)
  | 0, _ => rfl
  | n + 1, k => by
    rw [stepsFrom, ite_self,
      show (TwoSlot.afterFolds cap k).advance cap = TwoSlot.afterFolds cap (k + 1) from rfl,
      stepsFrom_afterFolds cap n (k + 1)]
    congr 1
    omega

/-- After `4289` folds at cap `64` the schedule selects the refresh slot at depth `64`, so fold
`4290` is a refresh of the refresh slot. -/
theorem afterFolds_4289 : TwoSlot.afterFolds 64 4289 = ⟨.refresh, ⟨0, 64⟩⟩ := by
  have h := stepsFrom_afterFolds 64 4289 0
  rw [Nat.zero_add] at h
  rw [← h]
  decide +kernel

/-- `TwoSlotRunExtraction`'s hypotheses hold together at v1's instance at `2^19` positions, with
`K = 9` children and with `K = 10`, for every key `A` of `κ` rows and `2^19` columns and every
challenge set with `T = 128` and `5^64` elements: the ring `F_q[X]/(X^64 + 1)` over
`q = 2^64 − 59` with its coefficients, its norm and the ring twist, `E = F_q[u]/(u² − 2)` with its
basis and all `q²` of its elements as the front ends' grid, `64` coefficient slots, the twist
`negaCtTwist E 64`, the layout `bitLayout`, the `6` readings at `bits₆`, `b = 2`, radix `3`, the
cap `64`, `γ_max = ∑_{j < K} 3^j`, the honest bound `(K + 1 + d) · 128` as the final check's, the
challenge set as the grid of `σ`, `δ`, `α_f` and `c`, `ν = 2` stacked rows with `t = 1`, a CCS of
degree `7` on the lane cube with `4` matrices, a valid strategy, and a tree that the verifier
accepts from the schedule's base. The tree is the honest prover's on `4291` copies of the encoded
fresh input from the all-zero accumulators, with balanced ternary children. Its first `64` nodes
are light folds onto the light slot and the next is a refresh fold of it, since the schedule's
kind after `64` folds is `refresh`. Its node `4290` is a refresh fold of the refresh slot, since
after `4289` folds the schedule selects the refresh slot at depth `64`. The `example` after it
feeds the hypotheses to `twoSlotRunExtraction` and `v1TwoSlotRun`, and the one after that shows
that v1's challenge set has `T = 128` and `5^64` elements. -/
def TwoSlotRunNonVacuous : Prop :=
  ∀ (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 19)) Rq)
    (Ch : ChallengeSet (negaNorm v1Modulus 64)), Ch.T = 128 → #Ch.C = 5 ^ 64 →
    ∀ K : ℕ, K = 9 ∨ K = 10 →
    let C : TwoSlotChain v1Modulus Rq E₂ 64 6 64 2 19 (6 + 19) 3 (2 ^ 19) 4 κ :=
      { toLaneChain := ⟨negaCoeffRep v1Modulus 64, negaCtTwist E₂ 64, idx₆, Exec.Fq2.basis,
          negaRingTwist v1Modulus 64, pos₁₉, bitLayout.toLayout v1Modulus, bits₆,
          negaNorm v1Modulus 64, A, laneBoolCCS, ∅, 2, univE, Ch.C, ∑ j ∈ range K, 3 ^ j⟩
        cap := 64
        radix := 3
        γfin := fun d => (K + 1 + d) * 128 }
    let insts : CircuitKind → StackAccInst Rq E₂ κ (6 + 19) 4 64 2 1 :=
      fun _ => ⟨0, 0, 0, 0, 0, 0, 0⟩
    ∃ (st : TwoSlotStrategy Rq E₂ 6 (6 + 19) 3 K)
      (split : (Fin (2 ^ 19) → Rq) → Fin K → Fin (2 ^ 19) → Rq)
      (fr : List (((Fin (6 + 19) → Bool) → ZMod v1Modulus) × (Fin (2 ^ 19) → Rq)))
      (tr : TwoSlotTree v1Modulus Rq E₂ κ 6 19 (6 + 19) 3 (2 ^ 19) (4 + 2) 2 1 K),
      fr.length = 4291 ∧ tr = C.honestTree split fr TwoSlot.base insts (fun _ => 0) ∧
      (TwoSlot.afterFolds 64 64).kind 64 = .refresh ∧
      TwoSlot.afterFolds 64 4289 = ⟨.refresh, ⟨0, 64⟩⟩ ∧
      C.cs.degree = 7 ∧ #C.S = (2 ^ 64 - 59) ^ 2 ∧
      (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin 64, cabs ((C.cr.rep x).coeff i) ≤ B) ∧ 1 ≤ C.b ∧
      64 ≤ 64 ∧ 0 < K ∧ 2 ≤ 2 ^ 1 ∧ C.grid ⊆ Ch.C ∧ 2 ≤ #C.grid ∧ 1 + 1 ≤ #C.grid ∧ 3 ≤ #C.S ∧
      K + 1 ≤ #C.S ∧ max (2 * C.b) (C.cs.degree + 1) < #C.S ∧
      (C.b - 1) * ∑ j ∈ range K, C.radix ^ j ≤ C.γmax ∧
      (∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) ∧ C.ValidStrategy st ∧
      C.Accepts TwoSlot.base insts tr

theorem twoSlotRunNonVacuous : TwoSlotRunNonVacuous := by
  intro κ A Ch hT hC K hK C insts
  obtain ⟨w1, hw1⟩ := exists_laneBoolFresh κ A
  obtain ⟨c₀, hc₀, c₁, hc₁, hne⟩ := one_lt_card.mp (show 1 < #Ch.C by rw [hC]; norm_num)
  obtain ⟨split, hsplit⟩ := exists_ternarySplit K (2 ^ 19)
  have hcardS : #univE = (2 ^ 64 - 59) ^ 2 := card_univE
  have hK0 : 0 < K := by omega
  have hlim : (K + 1 + 64) * 128 ≤ ∑ j ∈ range K, 3 ^ j := by
    rcases hK with rfl | rfl <;> decide
  have hfin : ∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1) := fun d hd => by
    show (K + 1 + d) * 128 ≤ ∑ j ∈ range K, 3 ^ j + (64 - d) * Ch.T * (2 - 1)
    have hd' : d ≤ 64 := hd
    simp only [hT, Nat.reduceSub, mul_one]
    omega
  have hacc := C.honestTree_accepts_zero (t := 1) negaNorm_norm_le_iff (by norm_num)
    (by norm_num) hK0 Ch (subset_refl _) hsplit
    (by
      show (K + 1 + 64) * Ch.T * (2 - 1) ≤ (2 - 1) * ∑ j ∈ range K, 3 ^ j
      simp only [hT, Nat.reduceSub, mul_one, one_mul]
      exact hlim)
    (fun d _ => by
      show (K + 1 + d) * Ch.T * (2 - 1) ≤ (K + 1 + d) * 128
      simp only [hT, Nat.reduceSub, mul_one, le_refl])
    (fun _ => 0) (fun _ => 0) (List.replicate 4291 (0, w1))
    (fun f hf => by
      rw [List.eq_of_mem_replicate hf]
      exact hw1)
  refine ⟨fun _ => ⟨⟨(laneZeroPath, c₀), c₀, c₀, c₀, c₁⟩, ⟨((refreshZeroPath, c₀), c₀, c₀),
      fun _ => c₀, fun _ => c₁⟩⟩, split, List.replicate 4291 (0, w1), _, List.length_replicate ..,
    rfl, by decide +kernel, afterFolds_4289, laneBoolCCS_degree, hcardS, negaNorm_norm_le_iff,
    by norm_num, le_rfl, hK0, by norm_num, subset_refl _, by show 2 ≤ #Ch.C; rw [hC]; norm_num,
    by show 1 + 1 ≤ #Ch.C; rw [hC]; norm_num, by show 3 ≤ #univE; rw [hcardS]; norm_num,
    by show K + 1 ≤ #univE; rw [hcardS]; omega, ?_, (one_mul _).le, hfin,
    fun _ => ⟨⟨laneZeroPath_mem, hc₀, hc₀, hc₀, hc₀⟩, ⟨laneZeroPath_mem, hc₀, hc₀, hc₀, hc₁⟩,
      hne, ⟨refreshZeroPath_mem, hc₀, hc₀, hc₀⟩, fun _ => ⟨hc₀, hc₁, hne⟩⟩, hacc⟩
  show max (2 * 2) (laneBoolCCS.degree + 1) < #univE
  rw [laneBoolCCS_degree, hcardS]
  norm_num

example (h : TwoSlotRunNonVacuous) (Ch : ChallengeSet (negaNorm v1Modulus 64))
    (hT : Ch.T = 128) (hC : #Ch.C = 5 ^ 64) : True := by
  rcases h 17 0 Ch hT hC 9 (Or.inl rfl) with ⟨st, split, fr, tr, -, -, -, -, -, hS, hN, hb, hDM,
    hK, hn, hgrid, hσ, hα, hS3, hSK, hSd, hR, hfin, hst, hA⟩
  have general := twoSlotRunExtraction.{0} v1Modulus Rq E₂ 64 6 64 2 19 (6 + 19) 3 (2 ^ 19) 4 17
    1 9 _ Ch st hN hb hDM hK hn hgrid hσ hα hS3 hSK hSd hR hfin hst tr [] TwoSlot.base _ hA
  have v1 := v1TwoSlotRun.{0} v1Modulus E₂ Exec.Fq2.basis idx₆ 9 19 (6 + 19) 3 (2 ^ 19) 4 17
    pos₁₉ (bitLayout.toLayout v1Modulus) bits₆ 0 laneBoolCCS ∅ univE Ch Ch.C st tr []
    TwoSlot.base (fun _ => ⟨0, 0, 0, 0, 0, 0, 0⟩) (fun d => (9 + 1 + d) * 128) hT hK hgrid
    (by rw [hS]; norm_num) hSK (by rw [hS, laneBoolCCS_degree]; norm_num)
    (fun d hd => by decide +revert) hst hA
  trivial

example : nega64ChallengeSet.T = 128 ∧ #nega64ChallengeSet.C = 5 ^ 64 :=
  ⟨nega64ChallengeSet_T, by rw [nega64ChallengeSet_C, card_nega64Challenges]⟩

/-! ## The opening branch on the honest run -/

/-- The opening branch of `TwoSlotRunExtraction` is reached on a run with a refresh of each slot.
At `TwoSlotRunNonVacuous`'s instance, for a key `A` that has no Module-SIS solution at the run's
largest norm `8 · 128 (∑_{j < K} 3^j + 64 · 128)`, with `K = 9` children and with `K = 10`: there
are a valid strategy and the honest prover's tree on `4291` fresh inputs from the all-zero
accumulators, accepted from the schedule's base, such that at every node, on every branch, each
slot's extracted witness is in `LaneAccRel` with bound `∑_{j < K} 3^j + (64 − d) · 128` at depth
`d` (`AccOK`) and every fresh opening is in `CCSFreshRelLane` with bound `1` (`FreshOK`). The
identity key of `2^19` rows has no Module-SIS solution at any norm, and v1's challenge set has
`T = 128` and `5^64` elements, so the premises hold together.

The premise on the key is shown for the identity key alone, which is injective. A key with fewer
rows than columns, as v1's commitment key has, can have a solution at this norm, and this target
claims nothing for it. -/
def TwoSlotHonestOpens : Prop :=
  (∀ β v, ¬ IsMSISSolution (negaNorm v1Modulus 64) (1 : Matrix (Fin (2 ^ 19)) (Fin (2 ^ 19)) Rq)
    β v) ∧
  Params.nega64ChallengeSet.T = 128 ∧ #Params.nega64ChallengeSet.C = 5 ^ 64 ∧
  ∀ (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 19)) Rq)
    (Ch : ChallengeSet (negaNorm v1Modulus 64)), Ch.T = 128 → #Ch.C = 5 ^ 64 →
    ∀ K : ℕ, K = 9 ∨ K = 10 →
    (∀ v, ¬ IsMSISSolution (negaNorm v1Modulus 64) A
      (8 * 128 * (∑ j ∈ range K, 3 ^ j + 64 * 128)) v) →
    let C : TwoSlotChain v1Modulus Rq E₂ 64 6 64 2 19 (6 + 19) 3 (2 ^ 19) 4 κ :=
      { toLaneChain := ⟨negaCoeffRep v1Modulus 64, negaCtTwist E₂ 64, idx₆, Exec.Fq2.basis,
          negaRingTwist v1Modulus 64, pos₁₉, bitLayout.toLayout v1Modulus, bits₆,
          negaNorm v1Modulus 64, A, laneBoolCCS, ∅, 2, univE, Ch.C, ∑ j ∈ range K, 3 ^ j⟩
        cap := 64
        radix := 3
        γfin := fun d => (K + 1 + d) * 128 }
    let insts : CircuitKind → StackAccInst Rq E₂ κ (6 + 19) 4 64 2 1 :=
      fun _ => ⟨0, 0, 0, 0, 0, 0, 0⟩
    ∃ (st : TwoSlotStrategy Rq E₂ 6 (6 + 19) 3 K)
      (split : (Fin (2 ^ 19) → Rq) → Fin K → Fin (2 ^ 19) → Rq)
      (fr : List (((Fin (6 + 19) → Bool) → ZMod v1Modulus) × (Fin (2 ^ 19) → Rq)))
      (tr : TwoSlotTree v1Modulus Rq E₂ κ 6 19 (6 + 19) 3 (2 ^ 19) (4 + 2) 2 1 K),
      fr.length = 4291 ∧ tr = C.honestTree split fr TwoSlot.base insts (fun _ => 0) ∧
      C.ValidStrategy st ∧ C.Accepts TwoSlot.base insts tr ∧
      C.AccOK st (fun d => ∑ j ∈ range K, 3 ^ j + (64 - d) * 128) [] TwoSlot.base insts tr ∧
      C.FreshOK st [] TwoSlot.base insts tr

theorem twoSlotHonestOpens : TwoSlotHonestOpens := by
  refine ⟨fun β v hv => hv.1 (by simpa using hv.2.1), nega64ChallengeSet_T,
    by rw [nega64ChallengeSet_C, card_nega64Challenges], ?_⟩
  intro κ A Ch hT hC K hK hker C insts
  obtain ⟨st, split, fr, tr, hlen, htr, -, -, -, -, hN, hb, hDM, hK0, hn, hgrid, hσ, hα, hS3, hSK,
    hSd, hR, hfin, hst, hA⟩ := twoSlotRunNonVacuous κ A Ch hT hC K hK
  refine ⟨st, split, fr, tr, hlen, htr, hst, hA, ?_⟩
  have hβ : 8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1)) =
      8 * 128 * (∑ j ∈ range K, 3 ^ j + 64 * 128) := by
    show 8 * Ch.T * (∑ j ∈ range K, 3 ^ j + 64 * Ch.T * (2 - 1)) = _
    simp only [hT, Nat.reduceSub, mul_one]
  have hγ : (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) =
      fun d => ∑ j ∈ range K, 3 ^ j + (64 - d) * 128 := funext fun d => by
    show ∑ j ∈ range K, 3 ^ j + (64 - d) * Ch.T * (2 - 1) = _
    simp only [hT, Nat.reduceSub, mul_one]
  rcases C.extract_dichotomy hN hb hDM hK0 hn Ch hgrid hσ hα hS3 hSK hSd hR hfin hst tr []
    TwoSlot.base insts hA with hs | ho
  · obtain ⟨v, hv⟩ := TwoSlotChain.SomeMSIS.exists_solution C tr _ _ _ hs
    rw [hβ] at hv
    exact (hker v hv).elim
  · rw [hγ] at ho
    exact ho

end ProtogaLattice.Tests.TwoSlotChain
