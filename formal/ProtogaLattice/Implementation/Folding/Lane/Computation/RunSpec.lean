import ProtogaLattice.Implementation.Folding.Lane.Computation.Run
import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec
import ProtogaLattice.Proofs.Folding.Lane.Chain

/-!
# DR-030: the honest run on the lane cube is accepted and passes the final check

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, unit H3. Over the executable ring
`RqC q N`, read over `R_q` through `RqC.toRq`, with a coefficient layout of `M ≥ N` slots, a lane
layout `lay`, any transcript hashes (`LaneHash`) and a challenge set `Ch` of `R_q` that contains
every challenge the sampler can draw:

* `freshRelLane_of_honest`: a fresh witness of norm below `b` whose decoding, with its public
  columns set to `x`, satisfies the CCS (`pubZC`) is in `CCSFreshRelLane` with bound `b − 1`, for
  the commitment `A w` and the state `x`.
* `laneHonestStep_complete`: from an accumulator in `LaneAccRel` with bound `γ` and such a fresh
  witness, the verifier accepts the honest step's proof with the next state's accumulator and fold
  index, the next state is in the relation with bound `γ + T (b − 1)`, and its `e` is `0`
  (`laneFsVerify_honest`, from the spec's `lane_step_complete`).
* `laneHonestRun_complete`: for a list of such inputs and a run that stays within `L` folds, every
  step is accepted, and the last state is in the relation with bound `γ + k T (b − 1)` after `k`
  steps.
* `laneHonestRun_decide`: from `laneInitState`, every step is accepted and the final check
  (`laneDecide`) accepts the last state with any bound of at least `k T (b − 1)`.
-/

namespace ProtogaLattice.Exec

variable (radix : ℕ)

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

omit [Fact (NonSquare q r)] in
theorem freshRelLane_of_honestBase (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
    (x : Fin (cs.w + cs.w) → Fin q) {b : ℕ} {w : Fin (2 ^ ℓ₁) → RqC q N}
    (hw : ∀ j, RqC.infNorm (w j) ≤ b - 1) (hsat : cs.satC (pubZCBase radix lay cs x w) = true) :
    CCSFreshRelLane crT (negaNorm q N) (A.map RqC.toRq) (lay.span.toLayoutBase radix q) cs.toSpec
      cs.pubSet (cs.pubVals x) (b - 1) (fun i => RqC.toRq ((A *ᵥ w) i))
      fun j => RqC.toRq (w j) := by
  refine ⟨funext fun i => ?_, (negaNorm q N).vecNorm_le_iff.mpr fun j => ?_, ?_⟩
  · rw [← RqC.toRq_commit, RqC.commit_eq_mulVec]
  · rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
    exact hw j
  · rw [← toZ_pubZCBase]
    exact (FqCCS.satC_iff cs _).mp hsat

omit [Fact (NonSquare q r)] in
/-- A fresh witness of norm below `b` whose decoding, with its public columns set to `x`,
satisfies the CCS is in `CCSFreshRelLane` with bound `b − 1`, for the commitment `A w`. -/
theorem freshRelLane_of_honest (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
    (x : Fin (cs.w + cs.w) → Fin q) {b : ℕ} {w : Fin (2 ^ ℓ₁) → RqC q N}
    (hw : ∀ j, RqC.infNorm (w j) ≤ b - 1) (hsat : cs.satC (pubZC lay cs x w) = true) :
    CCSFreshRelLane crT (negaNorm q N) (A.map RqC.toRq) (lay.span.toLayout q) cs.toSpec
      cs.pubSet (cs.pubVals x) (b - 1) (fun i => RqC.toRq ((A *ᵥ w) i))
      fun j => RqC.toRq (w j) :=
  freshRelLane_of_honestBase 3 lay cs A x hw hsat

variable (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) {b : ℕ} (hb : 1 ≤ b)
  (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C)
  (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
  (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
  (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
  (pp : List UInt8) (L : ℕ)

include hq h5 hM hb hC in
/-- One honest step is accepted, with the next state's accumulator and fold index; it keeps the
accumulator in DR-030's relation with bound `γ + T (b − 1)`, and its output has `e = 0`. -/
theorem laneHonestStep_complete {γ : ℕ}
    (st : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)) (x : Fin (cs.w + cs.w) → Fin q)
    (w₁ : Fin (2 ^ ℓ₁) → RqC q N)
    (hacc : LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N)
      (A.map RqC.toRq) (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc)
      fun j => RqC.toRq (st.w j))
    (hw : ∀ j, RqC.infNorm (w₁ j) ≤ b - 1) (hsat : cs.satC (pubZC lay cs x w₁) = true)
    (hL : st.index < L) :
    let step := laneHonestStep xof cs b lay idx bits A pp st x w₁
    laneFsVerify xof cs b L idx bits step.1 step.2.1 = some (step.2.2.acc, step.2.2.index) ∧
      LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) (A.map RqC.toRq)
        (cs.toSpec.priv cs.pubSet) (γ + Ch.T * (b - 1)) (toLaneAcc idx bits step.2.2.acc)
        (fun j => RqC.toRq (step.2.2.w j)) ∧
      step.2.2.acc.e = 0 := by
  intro step
  let stmt : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w := ⟨pp, st.index, st.acc, A *ᵥ w₁, x⟩
  let π := laneFsProof xof b cs.degree idx bits stmt
    (laneHonestClaimsC b lay idx bits cs x st.acc st.w w₁)
  let ch := laneChallenges xof stmt π
  have hstep : step = (stmt, encodeStackProof π,
      ⟨laneOut idx bits stmt ch π, st.w + ch.c • w₁, st.index + 1⟩) := rfl
  obtain ⟨hv, -, hrel, he⟩ := laneFsVerify_honest hq h5 hM hb Ch hC xof cs L lay idx bits
    (A.map RqC.toRq) stmt hL st.w w₁ (freshRelLane_of_honest lay cs A x hw hsat) hacc
  have hw' : (fun j => RqC.toRq ((st.w + ch.c • w₁) j)) =
      (fun j => RqC.toRq (st.w j)) + RqC.toRq ch.c • fun j => RqC.toRq (w₁ j) :=
    funext fun j => by
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, RqC.toRq_add, RqC.toRq_mul]
  rw [hstep]
  refine ⟨hv, ?_, he⟩
  show LaneAccRel _ _ _ _ _ _ _ _ (toLaneAcc idx bits (laneOut idx bits stmt ch π))
    (fun j => RqC.toRq ((st.w + ch.c • w₁) j))
  rw [hw']
  exact hrel

include hq h5 hM hb hC in
/-- Every honest step of a run is accepted, and the last state is in DR-030's relation with bound
`γ + k T (b − 1)` after `k` steps. -/
theorem laneHonestRun_complete
    (ws : List ((Fin (cs.w + cs.w) → Fin q) × (Fin (2 ^ ℓ₁) → RqC q N)))
    (hws : ∀ p ∈ ws, (∀ j, RqC.infNorm (p.2 j) ≤ b - 1) ∧
      cs.satC (pubZC lay cs p.1 p.2) = true) :
    ∀ (st : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)) (γ : ℕ),
      LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) (A.map RqC.toRq)
        (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc)
        (fun j => RqC.toRq (st.w j)) →
      st.index + ws.length ≤ L →
      let run := laneHonestRun xof cs b lay idx bits A pp st ws
      (∀ p ∈ run.1, (laneFsVerify xof cs b L idx bits p.1 p.2).isSome) ∧
        LaneAccRel bF rtT (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N) (A.map RqC.toRq)
          (cs.toSpec.priv cs.pubSet) (γ + ws.length * (Ch.T * (b - 1)))
          (toLaneAcc idx bits run.2.acc) (fun j => RqC.toRq (run.2.w j)) ∧
        run.2.index = st.index + ws.length := by
  induction ws with
  | nil => intro st γ hacc _; simpa [laneHonestRun] using hacc
  | cons p ws ih =>
    obtain ⟨x, w₁⟩ := p
    intro st γ hacc hlen
    obtain ⟨hw, hf⟩ := hws (x, w₁) List.mem_cons_self
    obtain ⟨hv, hacc', -⟩ := laneHonestStep_complete hq h5 hM hb Ch hC xof cs lay idx bits A pp L
      st x w₁ hacc hw hf (by simp at hlen; omega)
    obtain ⟨hall, hrel, hidx⟩ := ih (fun p hp => hws p (List.mem_cons_of_mem _ hp)) _ _ hacc'
      (by simp only [laneHonestStep, withTab, withTab₂, List.length_cons] at hlen ⊢; omega)
    refine ⟨?_, ?_, ?_⟩
    · intro p hp
      simp only [laneHonestRun, List.mem_cons] at hp
      rcases hp with rfl | hp
      · rw [hv]; rfl
      · exact hall p hp
    · simp only [laneHonestRun, List.length_cons]
      rw [show γ + (ws.length + 1) * (Ch.T * (b - 1)) =
        γ + Ch.T * (b - 1) + ws.length * (Ch.T * (b - 1)) by ring]
      exact hrel
    · simp only [laneHonestRun, List.length_cons]
      rw [hidx]
      simp only [laneHonestStep, withTab, withTab₂]
      omega

include hq h5 hM hb hC in
/-- From the starting state, every honest step is accepted and the final check accepts the last
state with any bound of at least `k T (b − 1)`. -/
theorem laneHonestRun_decide
    (ws : List ((Fin (cs.w + cs.w) → Fin q) × (Fin (2 ^ ℓ₁) → RqC q N)))
    (hws : ∀ p ∈ ws, (∀ j, RqC.infNorm (p.2 j) ≤ b - 1) ∧
      cs.satC (pubZC lay cs p.1 p.2) = true)
    (hlen : ws.length ≤ L) {bound : ℕ} (hbound : ws.length * (Ch.T * (b - 1)) ≤ bound) :
    let run := laneHonestRun xof cs b lay idx bits A pp laneInitState ws
    (∀ p ∈ run.1, (laneFsVerify xof cs b L idx bits p.1 p.2).isSome) ∧
      laneDecide lay idx bits cs A bound run.2.acc run.2.w = true := by
  obtain ⟨hall, hrel, -⟩ := laneHonestRun_complete hq h5 hM hb Ch hC xof cs lay idx bits A pp L
    ws hws laneInitState 0 (laneInitAcc_valid lay idx bits cs A)
    (by simpa [laneInitState] using hlen)
  refine ⟨hall, (laneDecide_iff lay idx bits cs A bound _ _).mpr (LaneAccRel.mono hrel ?_)⟩
  omega

end ProtogaLattice.Exec
