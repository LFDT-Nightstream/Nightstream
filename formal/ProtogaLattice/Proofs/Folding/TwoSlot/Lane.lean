import ProtogaLattice.Implementation.Folding.TwoSlot.Step
import ProtogaLattice.Implementation.Folding.Lane.Computation.Run
import ProtogaLattice.Proofs.Folding.DigitReset.Decider

/-! # Connection to the executable lane step and checked lane reset -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params
open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix
set_option maxRecDepth 6000

theorem valid_coins (coins : Block 10) (valid : (Mode.refresh coins).valid = true) :
    Protocols.DigitReset.Short (spec coins) := by
  have h : ∀ i : Fin 10, coins[i].isChallenge = true := by
    simpa only [Mode.valid, List.all_eq_true, List.mem_finRange, forall_true_left] using valid
  intro i
  rw [nega64ChallengeSet_C]
  unfold spec
  rw [← RqC.isChallenge_iff_mem (by decide : 5 ≤ v1Modulus)]
  exact h i

theorem bounded_iff {m limit : ℕ} (w : Block m) :
    bounded w limit = true ↔ Protocols.DigitReset.N.vecNorm (spec w) ≤ limit := by
  rw [bounded, decide_eq_true_eq, Protocols.DigitReset.N.vecNorm_le_iff]
  apply forall_congr'
  intro i
  rw [RqC.infNorm_eq_negaInfNorm]
  rfl

variable {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M r : ℕ} [Fact (NonSquare v1Modulus r)]
  (lay : LaneLayoutC ℓz (2 ^ ℓ₁) 64)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
  (cs : FqCCS v1Modulus (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) Word)

theorem rebase_decides (a : LaneAccC Word (Fq2 v1Modulus r) κ ℓ₀ ℓ₁ s ℓ₂ t 64)
    (parent : Block (2 ^ ℓ₁)) (coins : Block 10)
    (valid : (Mode.refresh coins).valid = true)
    (before : laneDecide lay idx bits cs A 29524 a (fun j => parent[j]) = true) :
    laneDecide lay idx bits cs A 1280
      (DigitReset.nextAcc lay idx bits cs A a (columns parent) (spec coins))
      (fun j => (rebase coins parent)[j]) = true := by
  have h := (laneDecide_iff lay idx bits cs A 29524 a _).mp before
  have small : bounded parent 29524 = true := (bounded_iff parent).mpr h.2.1
  have checked := DigitReset.checked_reset lay idx bits cs A a (fun j => parent[j])
    (columns parent) (spec coins) before (split parent small) (valid_coins coins valid)
  rw [← spec_rebase] at checked
  simpa only [spec, RqC.ofRq_toRq] using checked

theorem recover_lane_step (xof : LaneHash v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t)
    (pp : List UInt8) (st : LaneRunState v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁))
    (x : Fin (cs.w + cs.w) → Fin v1Modulus) (w : Fin (2 ^ ℓ₁) → Word) :
    let stmt : LaneStatement v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t cs.w := ⟨pp, st.index, st.acc, A *ᵥ w, x⟩
    let π := laneFsProof xof 2 cs.degree idx bits stmt
      (laneHonestClaimsC 2 lay idx bits cs x st.acc st.w w)
    let c := (laneChallenges xof stmt π).c
    let step := laneHonestStep xof cs 2 lay idx bits A pp st x w
    c.isChallenge = true → c ≠ 0 →
    recover (Vector.ofFn st.w) c (Vector.ofFn step.2.2.w) = Vector.ofFn w := by
  intro stmt π c step short nz
  have h : Vector.ofFn step.2.2.w = combine (Vector.ofFn st.w) c (Vector.ofFn w) := by
    change Vector.ofFn (st.w + c • w) = _
    apply Vector.ext
    intro i hi
    simp only [combine, Vector.getElem_ofFn, Fin.getElem_fin, Pi.add_apply, Pi.smul_apply,
      smul_eq_mul]
  rw [h, recover_combine _ _ _ short nz]

end ProtogaLattice.Exec.TwoSlot
