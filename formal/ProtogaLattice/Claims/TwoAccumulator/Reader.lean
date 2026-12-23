import ProtogaLattice.Implementation.Folding.TwoSlot.Capture
import ProtogaLattice.Proofs.Folding.TwoSlot.Bound

/-! # Two-slot reader: inversion, acceptance, round trip and the lane decision -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Exec ProtogaLattice.Exec.TwoSlot ProtogaLattice.Params
  ProtogaLattice.Protocols ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Relations
open scoped Matrix

/-- For a nonzero v1 word that passes the challenge check, the executable reciprocal is a left
inverse. -/
theorem reciprocal_mul (c : Word) (short : c.isChallenge = true) (nz : c ≠ 0) :
    reciprocal c * c = 1 :=
  Exec.TwoSlot.reciprocal_mul c short nz

/-- For any key, cap, terminal state, frames and mixed openings, the reader returns the fresh
openings `ws` exactly when they form a checked history from the initial cursor: every frame names
the scheduled slot and fold kind, passes the input and output checks, satisfies its opening
equation, and the last cursor commits to the terminal state. -/
theorem extract_iff {m κ : ℕ} (A : Key κ m) (cap : ℕ) (last : Terminal κ) (fs : List (Frame κ))
    (os ws : List (Block m)) :
    extract A cap last fs os = some ws ↔ History A cap last (initial m) fs os ws :=
  Exec.TwoSlot.extract_iff A cap last fs os ws

/-- If the reader accepts, the terminal schedule is the schedule after as many folds as there are
frames, and both of its depths are at most the cap. -/
theorem accepted_depths {m κ : ℕ} (A : Key κ m) (cap : ℕ) (last : Terminal κ)
    (fs : List (Frame κ)) (os ws : List (Block m))
    (accepted : extract A cap last fs os = some ws) :
    last.schedule = afterFolds cap fs.length ∧ last.schedule.within cap :=
  Exec.TwoSlot.accepted_depths A cap last fs os ws accepted

/-- At a cap of at most 64, for any list of inputs with a ternary fresh opening, a nonzero short
challenge and short reset coins, the reader recovers every fresh opening from the recorder's
frames, mixed openings and terminal state. -/
theorem roundtrip {m κ : ℕ} (A : Key κ m) {cap : ℕ} (fits : cap ≤ 64)
    (xs : List (Input m)) (valid : ∀ x ∈ xs, x.Valid) :
    let t := record A cap (initial m) xs
    extract A cap t.last t.frames t.mixed = some (xs.map Input.fresh) :=
  Exec.TwoSlot.roundtrip A fits xs valid

/-- If the reader accepts frames and mixed openings and returns fresh openings, replaying the
frames on those fresh openings regenerates the same mixed openings. -/
theorem mixed_of_extracted {m κ : ℕ} {A : Key κ m} {cap : ℕ} {last : Terminal κ}
    {fs : List (Frame κ)} {os ws : List (Block m)}
    (ok : extract A cap last fs os = some ws) :
    regenerate cap (initial m) fs ws = some os :=
  Exec.TwoSlot.mixed_of_extracted ok

/-- If the lane decision accepts an accumulator and its opening at bound 29,524 and the ten reset
coins pass the challenge check, it accepts the reset accumulator and the rebased opening at bound
1,280. -/
theorem rebase_decides {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M r : ℕ} [Fact (NonSquare v1Modulus r)]
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) 64) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS v1Modulus (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) Word)
    (a : LaneAccC Word (Fq2 v1Modulus r) κ ℓ₀ ℓ₁ s ℓ₂ t 64)
    (parent : Block (2 ^ ℓ₁)) (coins : Block 10)
    (valid : (Mode.refresh coins).valid = true)
    (before : laneDecide lay idx bits cs A 29524 a (fun j => parent.get j) = true) :
    laneDecide lay idx bits cs A 1280
      (DigitReset.nextAcc lay idx bits cs A a (columns parent) (spec coins))
      (fun j => (rebase coins parent).get j) = true :=
  Exec.TwoSlot.rebase_decides lay idx bits cs A a parent coins valid before

/-- For one honest lane step, if its derived fold challenge is short and nonzero, the reader's
recovery applied to the input and output openings returns the fresh witness. -/
theorem recover_lane_step {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M r : ℕ} [Fact (NonSquare v1Modulus r)]
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) 64) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS v1Modulus (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) Word)
    (xof : LaneHash v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t)
    (pp : List UInt8) (st : LaneRunState v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁))
    (x : Fin (cs.w + cs.w) → Fin v1Modulus) (w : Fin (2 ^ ℓ₁) → Word) :
    let stmt : LaneStatement v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t cs.w := ⟨pp, st.index, st.acc, A *ᵥ w, x⟩
    let π := laneFsProof xof 2 cs.degree idx bits stmt
      (laneHonestClaimsC 2 lay idx bits cs x st.acc st.w w)
    let c := (laneChallenges xof stmt π).c
    c.isChallenge = true → c ≠ 0 →
    recover (Vector.ofFn st.w) c
      (Vector.ofFn (laneHonestStep xof cs 2 lay idx bits A pp st x w).2.2.w) = Vector.ofFn w :=
  Exec.TwoSlot.recover_lane_step lay idx bits cs A xof pp st x w

end ProtogaLattice.Claims.TwoAccumulator
