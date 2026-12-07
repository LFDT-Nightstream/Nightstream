import ProtogaLattice.Implementation.Transcript.FiatShamir.Seeded
import ProtogaLattice.Implementation.Machines.Cost.Lane
import ProtogaLattice.Spec.Parameters.LaneSecurity

/-! # Deployed verifier and fold bindings -/

namespace ProtogaLattice.Claims.Deployed

section

universe v

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.IVC

/-- A decoded fold message has this exact byte length at every iteration of the same circuit. -/
theorem fold_message_size {q r D ℓ₀ ℓ₁ kl kh J t : ℕ} (π : StackProof q r D ℓ₀ ℓ₁ kl kh J t) :
    (encodeStackProof π).length = stackProofLen D ℓ₀ ℓ₁ kl kh J t :=
  length_encodeStackProof π

/-- Every v1 lane fold message for a fitting application occupies 5,952 bytes. -/
theorem v1_fold_message_size (s : LaneCost.KeyInput) (π : s.lane.types.Proof) :
    (encodeStackProof π).length = 5952 :=
  LaneCost.message_length s π

/-- For two 32-byte seeds and canonical setup words, a common parameter digest identifies the
seed, shape, CCS and layout, or gives distinct logical frames with the same composite setup digest. -/
theorem setup_binding {q : ℕ} [NeZero q] {n M s n' M' s' : ℕ} (hq : 2 ^ 32 ≤ q) (S : Duplex.Sponge q)
    (params : List ℕ) {seed seed' : List UInt8} (hs : seed.length = 32) (hs' : seed'.length = 32)
    {κ κ' m m' : ℕ} {C : FqCCS q n M s} {C' : FqCCS q n' M' s'} {layout layout' : List ℕ}
    (hκ : κ < q) (hκ' : κ' < q) (hm : m < q) (hm' : m' < q) (hC : ∀ w ∈ ccsWords C, w < q)
    (hC' : ∀ w ∈ ccsWords C', w < q) (hL : ∀ w ∈ layout, w < q) (hL' : ∀ w ∈ layout', w < q)
    (h : ppDigest q S params seed κ m C layout = ppDigest q S params seed' κ' m' C' layout') :
    (seed = seed' ∧ κ = κ' ∧ m = m' ∧ n = n' ∧ M = M' ∧ s = s' ∧ HEq C C' ∧ layout = layout') ∨
      (¬ (ppInput seed κ m C layout = ppInput seed' κ' m' C' layout' ∧
          layout.length = layout'.length) ∧
        Duplex.bytesOfElems (Duplex.hash S
            (Duplex.tag (q := q) ppDomainLabel params (ppPattern C layout))
            (ppInput seed κ m C layout) 4) =
          Duplex.bytesOfElems (Duplex.hash S
            (Duplex.tag (q := q) ppDomainLabel params (ppPattern C' layout'))
            (ppInput seed' κ' m' C' layout') 4)) :=
  ppDigest_binds hq S params hs hs' hκ hκ' hm hm' hC hC' hL hL' h

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
  (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- A collision below the iteration modulus gives a sponge collision or an accumulator digest collision. -/
theorem state_hash_binding (a b : HashInput X.types) (hab : a ≠ b) (ha : a.iteration < q)
    (hb : b.iteration < q) (h : X.stateHash a = X.stateHash b) :
    (X.stateElems a ≠ X.stateElems b ∧
      Duplex.hash X.sponge X.stateTag (X.stateElems a) X.dk.cs.w =
        Duplex.hash X.sponge X.stateTag (X.stateElems b) X.dk.cs.w) ∨
      (a.running ≠ b.running ∧ X.xof.digest a.running = X.xof.digest b.running) :=
  X.stateHash_binds a b hab ha hb h

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- The executable verifier accepts exactly the statements accepted with the clear final check. -/
theorem verifier_correspondence : X.VerifyAccepts :=
  X.verifyAccepts

/-- The byte verifier accepts a canonical fold message below the cap exactly when replaying its
transcript satisfies the lane check and produces the claimed output. -/
theorem fold_bytes_accept (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :
    laneFsVerify xof cs b L idx bits st bs = some out ↔
      st.index < L ∧ ∃ π : StackProof q r N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t,
        decodeStackProof N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t bs = some π ∧
        laneHolds idx bits b cs st.state st.acc (laneChallenges xof st π).α
          (laneChallenges xof st π).βlo (laneChallenges xof st π).γ
          (laneChallenges xof st π).ρ (laneChallenges xof st π).lam π.msgs π.v1 π.v0 π.Y1
          π.Y0 = true ∧
        out = (laneOut idx bits st (laneChallenges xof st π) π, st.index + 1) :=
  laneFsVerify_eq_some_iff_holds xof cs b L idx bits st bs out

/-- Valid running and fresh openings give an accepted honest proof at the transcript-derived challenges. -/
theorem honest_fiat_shamir (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) {b : ℕ} (hb : 1 ≤ b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C)
    (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (L : ℕ)
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q N))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (hL : st.index < L)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) {γ : ℕ}
    (hw1 : CCSFreshRelLane (negaCoeffRep q N) (negaNorm q N) A (lay.span.toLayout q) cs.toSpec cs.pubSet
      (cs.pubVals st.state) (b - 1) (fun i => RqC.toRq (st.fresh i)) fun i => RqC.toRq (w1 i))
    (hw0 : LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) A
      (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc) fun i => RqC.toRq (w0 i)) :
    let P := laneHonestClaimsC b lay idx bits cs st.state st.acc w0 w1
    let π := laneFsProof xof b cs.degree idx bits st P
    let ch := laneChallenges xof st π
    laneFsVerify xof cs b L idx bits st (laneFsProve xof b cs.degree idx bits st P) =
        some (laneOut idx bits st ch π, st.index + 1) ∧
      LaneStepAccepts (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits (negaNorm q N)
        A b (γ + Ch.T * (b - 1)) cs.toSpec cs.pubSet (cs.pubVals st.state)
        (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (st.fresh i))
        (laneStepHonest (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) bits b cs.toSpec
          cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
          (fun i => RqC.toRq (st.fresh i)) (fun i => RqC.toRq (w0 i)) fun i => RqC.toRq (w1 i))
        (stackTuple ch) ∧
      LaneAccRel Fq2.basis (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) A
        (cs.toSpec.priv cs.pubSet) (γ + Ch.T * (b - 1))
        (toLaneAcc idx bits (laneOut idx bits st ch π))
        ((fun i => RqC.toRq (w0 i)) + RqC.toRq ch.c • fun i => RqC.toRq (w1 i)) ∧
      (laneOut idx bits st ch π).e = 0 :=
  laneFsVerify_honest hq h5 hM hb Ch hC xof cs L lay idx bits A st hL w0 w1 hw1 hw0

end

section

universe v

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.IVC

/-- At the v1 profile the uniform interactive rounds have knowledge error below 2⁻¹²⁰. -/
theorem interactive_round_errors : Params.LaneSecurity.V1LaneKnowledgeErrors :=
  Params.LaneSecurity.v1LaneKnowledgeErrors

/-- The capped interactive binding extractor returns input openings or a short Module-SIS solution.
Above its success threshold the extractor needs at most five expected prover calls. -/
theorem interactive_binding : Params.LaneSecurity.V1LaneBindKnowledge.{v} :=
  Params.LaneSecurity.v1LaneBindKnowledge

end

end ProtogaLattice.Claims.Deployed
