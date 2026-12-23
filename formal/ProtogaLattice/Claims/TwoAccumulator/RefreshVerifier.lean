import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStepSpec

/-! # The executable refresh verifier: its specification, the honest step and proofs of the other kind -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols ProtogaLattice.Exec ProtogaLattice.Math

/-- For a layout of `M ≥ N` slots, `laneRefreshFsVerify` accepts with an output whose read over
`R_q` is in `LaneAccRel` at `w` exactly when the fold index is below `L`, the proof bytes
decode, and `LaneRefreshStepAccepts` holds at the tuple of challenges that the transcript
derives, for the prover that the proof denotes with the recovered round polynomials and the
output witness `w`. -/
theorem refresh_verifier_iff {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    [NeZero q] [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N] (hM : N ≤ M) {b : ℕ}
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ Fin ℓ₂ → Bool) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (Nm : NormModel (NegaQ q N))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N)) (γ : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q N) :
    (∃ out,
        laneRefreshFsVerify xof cs d K b L idx bits st bs = some out ∧
          LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁)
            (lay.span.toLayout q) Nm A (cs.toSpec.priv cs.pubSet) γ
            (toLaneAcc idx bits out.1) w) ↔
      st.index < L ∧
        ∃ π,
          decodeLaneRefreshProof N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs =
              some π ∧
            LaneRefreshStepAccepts (negaCoeffRep q N)
              (negaCtTwist (Fq2 q r) N) idx Fq2.basis
              (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits d Nm A b
              γ cs.toSpec cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
              (fun i => (st.fresh i).toRq)
              (π.toSpec
                (laneRefreshRoundPolys idx bits st.acc (laneRefreshChallenges xof st π)
                  π)
                w)
              (laneRefreshTuple (laneRefreshChallenges xof st π)) :=
  Exec.laneRefreshFsVerify_laneRefreshStepAccepts hM lay xof cs d K L idx bits st bs Nm A γ w

/-- For at least one child, take children of norm at most `b − 1` that open the commitments `cms`
and whose parent `∑_j d^j w_j` is in `LaneAccRel` at the statement's accumulator, and a fresh
witness in `CCSFreshRelLane` with bound `b − 1` at the statement's public state. With a layout
of `M ≥ N` slots and a challenge set that contains every sampled challenge,
`laneRefreshFsVerify` accepts the honest proof with output `laneRefreshOut`.
`LaneRefreshStepAccepts` holds for `laneRefreshStepHonest` at the derived tuple with bound `(K +
1) T (b − 1)`, the output read over `R_q` is in `LaneAccRel` with that bound at `∑_i c_i w_i`,
and its `e` is `0`. -/
theorem refresh_verifier_honest {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t K : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N] (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q)
    (hM : N ≤ M) {b : ℕ} (hb : 1 ≤ b) (hK : 0 < K) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d L : ℕ)
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ Fin ℓ₂ → Bool) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (hL : st.index < L)
    (wf : Fin (2 ^ ℓ₁) → RqC q N) (ws : Fin K → Fin (2 ^ ℓ₁) → RqC q N)
    (cms : Fin K → Fin κ → RqC q N) {γ : ℕ}
    (hcms : ∀ (j : Fin K), (A.mulVec fun i => (ws j i).toRq) = fun i => (cms j i).toRq)
    (hws : ∀ (j : Fin K), ((negaNorm q N).vecNorm fun i => (ws j i).toRq) ≤ b - 1)
    (hwf :
      CCSFreshRelLane (negaCoeffRep q N) (negaNorm q N) A
        (lay.span.toLayout q) cs.toSpec cs.pubSet (cs.pubVals st.state) (b - 1)
        (fun i => (st.fresh i).toRq) fun i => (wf i).toRq)
    (hacc :
      LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁)
        (lay.span.toLayout q) (negaNorm q N) A (cs.toSpec.priv cs.pubSet) γ
        (toLaneAcc idx bits st.acc) (recomb d fun j i => (ws j i).toRq)) :
    have P := laneRefreshHonestC d b lay idx bits cs st.state st.acc wf ws;
    have π := laneRefreshFsProof xof b cs.degree st cms P;
    have ch := laneRefreshChallenges xof st π;
    laneRefreshFsVerify xof cs d K b L idx bits st
          (laneRefreshFsProve xof b cs.degree st cms P) =
        some (laneRefreshOut idx bits st ch π, st.index + 1) ∧
      LaneRefreshStepAccepts (negaCoeffRep q N)
          (negaCtTwist (Fq2 q r) N) idx Fq2.basis
          (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits d
          (negaNorm q N) A b ((K + 1) * Ch.T * (b - 1)) cs.toSpec cs.pubSet
          (cs.pubVals st.state) (toLaneAcc idx bits st.acc) (fun i => (st.fresh i).toRq)
          (laneRefreshStepHonest (negaCoeffRep q N)
            (negaCtTwist (Fq2 q r) N) idx Fq2.basis
            (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits d b A
            cs.toSpec cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
            (fun i => (st.fresh i).toRq) (fun i => (wf i).toRq) fun j i => (ws j i).toRq)
          (laneRefreshTuple ch) ∧
        (LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁)
            (lay.span.toLayout q) (negaNorm q N) A (cs.toSpec.priv cs.pubSet)
            ((K + 1) * Ch.T * (b - 1))
            (toLaneAcc idx bits (laneRefreshOut idx bits st ch π)) fun i =>
            (laneRefreshWit ch.c wf ws i).toRq) ∧
          (laneRefreshOut idx bits st ch π).e = 0 :=
  Exec.laneRefreshFsVerify_honest hq h5 hM hb hK Ch hC xof cs d L lay idx bits A st hL wf ws cms
    hcms hws hwf hacc

/-- The light step's verifier rejects every byte string that the refresh step's verifier accepts,
for at least one child and a commitment of positive rank, with any hashes, statements and fold
limits. The two proofs have different lengths. -/
theorem light_rejects_refresh_proof
    {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t K : ℕ} [NeZero q] [Fact (Nat.Prime q)] [Fact (NonSquare q r)]
    [NeZero N] (hK : 0 < K) (hκ : 0 < κ) {b : ℕ} (xof xof' : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d L L' : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ Fin ℓ₂ → Bool) (st st' : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    {bs : List UInt8} {out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ}
    (h : laneRefreshFsVerify xof cs d K b L idx bits st bs = some out) :
    laneFsVerify xof' cs b L' idx bits st' bs = none :=
  Exec.laneFsVerify_eq_none_of_laneRefreshFsVerify hK hκ xof xof' cs d L L' idx bits st st' h

end ProtogaLattice.Claims.TwoAccumulator
