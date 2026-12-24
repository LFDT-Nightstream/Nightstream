import ProtogaLattice.Proofs.Folding.Sumcheck
import ProtogaLattice.Implementation.Folding.Lane.Computation.RunSpec

/-! # DR-030 steps with alternative sum-check messages -/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

namespace StackClaimsProverC

variable {ℓ n : ℕ} (P : StackClaimsProverC q r N ℓ₀ ℓ ℓ₂ n t)

/-- A choice of sum-check for each initial transcript draw. -/
abbrev Rounds :=
  ∀ α β γ, SumcheckProverC.Replacement (P.sc α β γ).run

def replace (S : P.Rounds) : StackClaimsProverC q r N ℓ₀ ℓ ℓ₂ n t :=
  { P with sc := fun α β γ => (S α β γ).toSumcheckBox }

end StackClaimsProverC

/-- Equality covers the prover's internal challenge loop and its serialization of the
messages on the resulting path. -/
theorem laneFsProof_replace {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (P : StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t) (S : P.Rounds) :
    laneFsProof xof b deg idx bits st (P.replace S) = laneFsProof xof b deg idx bits st P := by
  simp only [laneFsProof, StackClaimsProverC.replace, SumcheckProverC.Replacement.rounds,
    withTabBy, SumcheckProverC.Replacement.path]

namespace LaneRounds

variable (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
  (b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
  (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
  (pp : List UInt8)

local notation "State" => LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)
local notation "Witness" => Fin (2 ^ ℓ₁) → RqC q N

abbrev Strategy :=
  ∀ (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Witness),
    (laneHonestClaimsC b lay idx bits cs x a w0 w1).Rounds

theorem stored (x : Fin (cs.w + cs.w) → Fin q)
    (lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Witness)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    (laneTExpr b cs γ).Stored (laneScC b lay idx cs x lin w0 w1 α βlo γ) := by
  simp only [laneScC, withTab, withTab₂]
  exact ⟨_, rfl⟩

/-- Reuse `laneScC`'s honest tables for every transcript draw. -/
def ofLine (L : ∀ γ : Fq2 q r, TExpr.Line (laneTExpr b cs γ)) :
    Strategy (κ := κ) (t := t) (r := r) cs b lay idx bits :=
  fun x a w0 w1 α β γ =>
    (stored cs b lay idx x (laneToLinC idx bits a) w0 w1 α β γ).replace (L γ)

variable (S : Strategy (κ := κ) (t := t) (r := r) cs b lay idx bits)

def step (st : State) (x : Fin (cs.w + cs.w) → Fin q) (w₁ : Witness) :
    LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w × List UInt8 × State :=
  withTab w₁ fun w₁ =>
  withTab (A *ᵥ w₁) fun fresh =>
  let stmt : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w := ⟨pp, st.index, st.acc, fresh, x⟩
  let P := laneHonestClaimsC b lay idx bits cs x st.acc st.w w₁
  let π := laneFsProof xof b cs.degree idx bits stmt (P.replace (S x st.acc st.w w₁))
  let ch := laneChallenges xof stmt π
  let acc := laneOut idx bits stmt ch π
  withTab acc.cm fun cm => withTab acc.r fun rc => withTab acc.lam fun lam =>
  withTab₂ acc.K fun K => withTab acc.Y fun Y => withTab acc.β fun β =>
  withTab (st.w + ch.c • w₁) fun w =>
  (stmt, encodeStackProof π, ⟨{ acc with cm, r := rc, lam, K, Y, β }, w, st.index + 1⟩)

theorem step_eq : step xof cs b lay idx bits A pp S = laneHonestStep xof cs b lay idx bits A pp := by
  funext st x w₁
  simp only [step, laneFsProof_replace, laneHonestStep]

def run : State → List ((Fin (cs.w + cs.w) → Fin q) × Witness) →
    List (LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w × List UInt8) × State
  | st, [] => ([], st)
  | st, (x, w₁) :: ws =>
    let (stmt, bs, st') := step xof cs b lay idx bits A pp S st x w₁
    let (steps, last) := run st' ws
    ((stmt, bs) :: steps, last)

theorem run_eq : run xof cs b lay idx bits A pp S = laneHonestRun xof cs b lay idx bits A pp := by
  funext st ws
  induction ws generalizing st with
  | nil => rfl
  | cons pair ws ih =>
    rcases pair with ⟨x, w₁⟩
    simp only [run, step_eq, laneHonestRun, ih]

variable (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 1 ≤ b)
  (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C)
  (L : ℕ)

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

include hq h5 hM hb hC in
theorem step_complete {γ : ℕ} (st : State) (x : Fin (cs.w + cs.w) → Fin q) (w₁ : Witness)
    (hacc : LaneAccRel bF (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N)
      (A.map RqC.toRq) (cs.toSpec.priv cs.pubSet) γ (toLaneAcc idx bits st.acc)
      fun j => RqC.toRq (st.w j))
    (hw : ∀ j, RqC.infNorm (w₁ j) ≤ b - 1) (hsat : cs.satC (pubZC lay cs x w₁) = true)
    (hL : st.index < L) :
    let out := step xof cs b lay idx bits A pp S st x w₁
    laneFsVerify xof cs b L idx bits out.1 out.2.1 = some (out.2.2.acc, out.2.2.index) ∧
      LaneAccRel bF (negaRingTwist q N) (binEquiv ℓ₁) (lay.span.toLayout q) (negaNorm q N)
        (A.map RqC.toRq) (cs.toSpec.priv cs.pubSet) (γ + Ch.T * (b - 1))
        (toLaneAcc idx bits out.2.2.acc) (fun j => RqC.toRq (out.2.2.w j)) ∧
      out.2.2.acc.e = 0 := by
  rw [step_eq]
  exact laneHonestStep_complete hq h5 hM hb Ch hC xof cs lay idx bits A pp L st x w₁ hacc hw hsat hL

include hq h5 hM hb hC in
theorem run_decide (ws : List ((Fin (cs.w + cs.w) → Fin q) × Witness))
    (hws : ∀ p ∈ ws, (∀ j, RqC.infNorm (p.2 j) ≤ b - 1) ∧
      cs.satC (pubZC lay cs p.1 p.2) = true)
    (hlen : ws.length ≤ L) {bound : ℕ} (hbound : ws.length * (Ch.T * (b - 1)) ≤ bound) :
    let out := run xof cs b lay idx bits A pp S laneInitState ws
    (∀ p ∈ out.1, (laneFsVerify xof cs b L idx bits p.1 p.2).isSome) ∧
      laneDecide lay idx bits cs A bound out.2.acc out.2.w = true := by
  rw [run_eq]
  exact laneHonestRun_decide hq h5 hM hb Ch hC xof cs lay idx bits A pp L ws hws hlen hbound

end LaneRounds
end ProtogaLattice.Exec
