import ProtogaLattice.Foundations.Ring.Rq.Ring
import ProtogaLattice.Spec.Parameters.V1

/-!
# Norms and challenges of the executable ring

Decision record: `paper/decisions/DR-022-field-ring.md`. Paper: Sections 2.1 and 2.4 (the
norms), Section 6.1 and Table 3 (the challenge set, lines 727–763) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

The executable norms of `Foundations.Ring.Rq.Basic` are the specification norms through `toRq`:
`infNorm x = negaInfNorm (toRq x)` and `oneNorm x = negaOneNorm (toRq x)`
(`infNorm_eq_negaInfNorm`, `oneNorm_eq_negaOneNorm`). `rqcNorm q N` is the `NormModel` of
`RqC q N` whose norm is the computable `infNorm` and whose operator norm is `negaNorm`'s exact one
through `toRq`, with the laws transported from `Math.negaNorm`.

`challengeSetC` transports a strong sampling set of the specification ring to `RqC q N` along
`equivRq`, with the same bound `T` and as many elements. At v1 (`q = 2^64 − 59`, `N = 64`),
`v1ChallengeSet` is the challenge set `[−2, 2]^64` of `Params.nega64ChallengeSet`: membership
is the computable test `isChallenge` (`mem_v1ChallengeSet`), `T = 128` and `|C| = 5^64`.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math ProtogaLattice.Params Finset

/-- `Fin.foldl` of `max` is the `Finset` supremum. -/
theorem foldl_max_eq_sup {n : ℕ} (f : Fin n → ℕ) :
    Fin.foldl n (fun m i => max m (f i)) 0 = univ.sup f := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Fin.foldl_succ_last, Fin.univ_castSuccEmb, Finset.sup_cons, Finset.sup_map, ← ih]
    exact max_comm _ _

namespace RqC

variable {q N : ℕ}

section Norms

variable [NeZero q]

theorem infNorm_eq (x : RqC q N) : infNorm x = univ.sup fun i => cabs (zcoeff x i) := by
  rw [infNorm, foldl_max_eq_sup]
  simp only [centre_eq_valMinAbs]
  rfl

theorem oneNorm_eq (x : RqC q N) : oneNorm x = ∑ i, cabs (zcoeff x i) := by
  rw [oneNorm, foldl_add_eq_sum]
  simp only [centre_eq_valMinAbs]
  rfl

theorem cabs_zcoeff_le_infNorm (x : RqC q N) (i : Fin N) :
    cabs (zcoeff x i) ≤ infNorm x := by
  rw [infNorm_eq]
  exact Finset.le_sup (f := fun i => cabs (zcoeff x i)) (Finset.mem_univ i)

theorem isChallenge_iff (x : RqC q N) :
    isChallenge x = true ↔ ∀ i, -2 ≤ (zcoeff x i).valMinAbs ∧ (zcoeff x i).valMinAbs ≤ 2 := by
  simp only [isChallenge, decide_eq_true_eq, centre_eq_valMinAbs]
  rfl

end Norms

variable [Fact (1 < q)] [NeZero N]

theorem infNorm_eq_negaInfNorm (x : RqC q N) : infNorm x = negaInfNorm (toRq x) := by
  rw [infNorm_eq, toRq, negaInfNorm_cf_symm]

theorem oneNorm_eq_negaOneNorm (x : RqC q N) : oneNorm x = negaOneNorm (toRq x) := by
  rw [oneNorm_eq, toRq, negaOneNorm_cf_symm]

theorem isChallenge_iff_mem (hq : 5 ≤ q) (x : RqC q N) :
    isChallenge x = true ↔ toRq x ∈ negaChallenges q N 2 := by
  rw [isChallenge_iff, mem_negaChallenges_iff hq, cf_toRq]
  rfl

end RqC

open RqC

variable {q N : ℕ} [Fact (1 < q)] [NeZero N]

/-- The norm model of `RqC q N`: `‖·‖ = infNorm`, Section 2.1's centred `ℓ∞` norm, and `‖·‖_op`
the exact ℓ∞ operator norm of `Math.negaNorm` through `toRq`. -/
noncomputable def rqcNorm (q N : ℕ) [Fact (1 < q)] [NeZero N] : NormModel (RqC q N) where
  norm := infNorm
  opNorm x := (negaNorm q N).opNorm (toRq x)
  norm_zero := by
    rw [infNorm_eq_negaInfNorm, toRq_zero, ← negaNorm_norm]
    exact (negaNorm q N).norm_zero
  norm_neg x := by
    rw [infNorm_eq_negaInfNorm, infNorm_eq_negaInfNorm, toRq_neg, ← negaNorm_norm, ← negaNorm_norm]
    exact (negaNorm q N).norm_neg _
  norm_add_le x y := by
    rw [infNorm_eq_negaInfNorm, infNorm_eq_negaInfNorm, infNorm_eq_negaInfNorm, toRq_add,
      ← negaNorm_norm, ← negaNorm_norm, ← negaNorm_norm]
    exact (negaNorm q N).norm_add_le _ _
  norm_mul_le c x := by
    rw [infNorm_eq_negaInfNorm, infNorm_eq_negaInfNorm, toRq_mul, ← negaNorm_norm, ← negaNorm_norm]
    exact (negaNorm q N).norm_mul_le _ _
  opNorm_one_le := by
    rw [toRq_one]
    exact (negaNorm q N).opNorm_one_le
  opNorm_add_le a b := by
    rw [toRq_add]
    exact (negaNorm q N).opNorm_add_le _ _
  opNorm_neg a := by
    rw [toRq_neg]
    exact (negaNorm q N).opNorm_neg _
  opNorm_mul_le a b := by
    rw [toRq_mul]
    exact (negaNorm q N).opNorm_mul_le _ _

theorem rqcNorm_norm (x : RqC q N) : (rqcNorm q N).norm x = infNorm x :=
  rfl

theorem rqcNorm_opNorm (x : RqC q N) : (rqcNorm q N).opNorm x = (negaNorm q N).opNorm (toRq x) :=
  rfl

/-- A strong sampling set of `NegaQ q N`, transported to `RqC q N` along `equivRq`. -/
noncomputable def challengeSetC (Ch : ChallengeSet (negaNorm q N)) :
    ChallengeSet (rqcNorm q N) where
  C := Ch.C.map equivRq.symm.toEquiv.toEmbedding
  T := Ch.T
  opNorm_le c hc := by
    obtain ⟨c', hc', rfl⟩ := Finset.mem_map.mp hc
    rw [rqcNorm_opNorm]
    have h : toRq (equivRq.symm c') = c' := equivRq.apply_symm_apply c'
    rw [show (equivRq.symm.toEquiv.toEmbedding c' : RqC q N) = equivRq.symm c' from rfl, h]
    exact Ch.opNorm_le c' hc'
  isUnit_sub c hc c'' hc'' hne := by
    obtain ⟨a, ha, rfl⟩ := Finset.mem_map.mp hc
    obtain ⟨b, hb, rfl⟩ := Finset.mem_map.mp hc''
    have hab : a ≠ b := fun h => hne (by rw [h])
    have hu := (Ch.isUnit_sub a ha b hb hab).map equivRq.symm.toRingHom
    rwa [map_sub] at hu

theorem mem_challengeSetC (Ch : ChallengeSet (negaNorm q N)) (x : RqC q N) :
    x ∈ (challengeSetC Ch).C ↔ toRq x ∈ Ch.C := by
  constructor
  · intro hx
    obtain ⟨c, hc, rfl⟩ := Finset.mem_map.mp hx
    rw [show (equivRq.symm.toEquiv.toEmbedding c : RqC q N) = equivRq.symm c from rfl,
      ← equivRq_apply, RingEquiv.apply_symm_apply]
    exact hc
  · intro hx
    exact Finset.mem_map.mpr ⟨toRq x, hx, equivRq.symm_apply_apply x⟩

theorem challengeSetC_T (Ch : ChallengeSet (negaNorm q N)) : (challengeSetC Ch).T = Ch.T :=
  rfl

theorem card_challengeSetC (Ch : ChallengeSet (negaNorm q N)) :
    (challengeSetC Ch).C.card = Ch.C.card :=
  Finset.card_map _

instance fact_one_lt_v1Modulus : Fact (1 < v1Modulus) :=
  ⟨v1_prime.one_lt⟩

/-- v1's challenge set `[−2, 2]^64`, as a strong sampling set of `RqC q 64` for `q = 2^64 − 59`,
with `T = 128`. -/
noncomputable def v1ChallengeSet : ChallengeSet (rqcNorm v1Modulus 64) :=
  challengeSetC nega64ChallengeSet

theorem mem_v1ChallengeSet (x : RqC v1Modulus 64) :
    x ∈ v1ChallengeSet.C ↔ isChallenge x = true := by
  rw [v1ChallengeSet, mem_challengeSetC, nega64ChallengeSet_C,
    isChallenge_iff_mem (by norm_num [v1Modulus])]

theorem v1ChallengeSet_T : v1ChallengeSet.T = 128 :=
  rfl

theorem card_v1ChallengeSet : v1ChallengeSet.C.card = 5 ^ 64 :=
  (card_challengeSetC _).trans (nega64ChallengeSet_C ▸ card_nega64Challenges)

end ProtogaLattice.Exec
