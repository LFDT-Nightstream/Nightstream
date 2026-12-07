import ProtogaLattice.Implementation.Folding.Lane.Computation.Decide
import ProtogaLattice.Implementation.Folding.Lane.Computation.Step

/-!
# DR-030: the honest run on the lane cube, steps through DR-008's transcript

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, unit H3, on DR-002's run of at most
`L = 64` folds per accumulator from the starting accumulator (`laneInitAcc`). Each step proves one
public state `x` and one fresh witness `w₁`, a lane encoding whose decoding `z = G · cf(w₁)`, with
its public columns set to `x`, satisfies the CCS:

* `LaneRunState`: the accumulator, its witness and the fold index.
* `laneHonestStep`: the statement with the commitment `A w₁` and the state `x`; the honest prover by
  its claims (`laneHonestClaimsC`) on the accumulator's witness `w₀` and `w₁` through the transcript
  (`laneFsProof`); the proof's bytes; and the next state: the verifier's output accumulator
  (`laneOut` at the derived challenges), its witness `w₀ + c w₁` and the next fold index. The fresh
  witness, the commitment and the next state's vectors are tabulated (`withTab`).
* `laneHonestRun`: the steps for a list of states and fresh witnesses, from a state.
  `laneInitState`: `laneInitAcc` with the witness `0` at fold index `0`.

`Implementation.Folding.Lane.Computation.RunSpec` proves that every honest step is accepted and keeps the accumulator in
`LaneAccRel`, and that the final check accepts an honest run.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

/-- The state of a run on the lane cube: the accumulator, its witness and the fold index. -/
structure LaneRunState (q r D κ ℓ₀ ℓ₁ s ℓ₂ t m : ℕ) where
  acc : LaneAccC (RqC q D) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t D
  w : Fin m → RqC q D
  index : ℕ

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- One honest step on the public state `x` and the fresh witness `w₁`: the statement, the proof's
bytes and the next state. -/
def laneHonestStep (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
    (pp : List UInt8) (st : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁))
    (x : Fin (cs.w + cs.w) → Fin q) (w₁ : Fin (2 ^ ℓ₁) → RqC q N) :
    LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w × List UInt8 ×
      LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁) :=
  withTab w₁ fun w₁ =>
  withTab (A *ᵥ w₁) fun fresh =>
  let stmt : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w := ⟨pp, st.index, st.acc, fresh, x⟩
  let π := laneFsProof xof b cs.degree idx bits stmt
    (laneHonestClaimsC b lay idx bits cs x st.acc st.w w₁)
  let ch := laneChallenges xof stmt π
  let acc := laneOut idx bits stmt ch π
  withTab acc.cm fun cm => withTab acc.r fun rc => withTab acc.lam fun lam =>
  withTab₂ acc.K fun K => withTab acc.Y fun Y => withTab acc.β fun β =>
  withTab (st.w + ch.c • w₁) fun w =>
  (stmt, encodeStackProof π, ⟨{ acc with cm, r := rc, lam, K, Y, β }, w, st.index + 1⟩)

/-- The starting state: `laneInitAcc` with witness `0` at fold index `0`. -/
def laneInitState : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁) :=
  ⟨laneInitAcc, 0, 0⟩

/-- The honest steps for the public states and fresh witnesses `ws`, from `st`: each step's
statement and proof, and the last state. -/
def laneHonestRun (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
    (pp : List UInt8) :
    LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁) →
      List ((Fin (cs.w + cs.w) → Fin q) × (Fin (2 ^ ℓ₁) → RqC q N)) →
      List (LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w × List UInt8) ×
        LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)
  | st, [] => ([], st)
  | st, (x, w₁) :: ws =>
    let (stmt, bs, st') := laneHonestStep xof cs b lay idx bits A pp st x w₁
    let (steps, last) := laneHonestRun xof cs b lay idx bits A pp st' ws
    ((stmt, bs) :: steps, last)

end ProtogaLattice.Exec
