import ProtogaLattice.Proofs.Folding.DigitReset.Decider
import ProtogaLattice.Spec.IVC.Scheme.Construction2

/-! # Application continuity and refresh counts for host-checked histories -/

set_option maxRecDepth 6000

namespace ProtogaLattice.Research.SingleRefresh
open ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols ProtogaLattice.Params
  ProtogaLattice.Protocols.DigitReset ProtogaLattice.Exec.DigitReset ProtogaLattice.Exec
  ProtogaLattice.Math ProtogaLattice.Relations
noncomputable section

variable {T : Types} {m : ℕ}
  (checked : T.State → T.Witness → T.State → Prop)
  (S : Scheme T) (initial : T.State)

inductive History : List T.Witness → T.State → ℕ → ℕ → Vec m → Prop where
  | start : History [] initial 0 0 0
  | step {rows : List T.Witness} {state next : T.State} {epochs k : ℕ} {w : Vec m}
      (prior : History rows state epochs k w)
      (room : k < 64) (input : T.Witness) (ok : checked state input next)
      (fresh : Vec m) (small : N.vecNorm fresh ≤ 1) (coin : R)
      (hc : coin ∈ nega64ChallengeSet.C) :
      History (rows ++ [input]) next epochs (k+1) (w + coin • fresh)
  | refresh {rows : List T.Witness} {state : T.State} {epochs : ℕ} {w : Vec m}
      (prior : History rows state epochs 64 w)
      (d : Fin 10 → Vec m) (hd : Split w d) (c : Coins) (hc : Short c) :
      History rows state (epochs+1) 0 (mix c d)

theorem valid_snoc {rows : List T.Witness} {x : T.Witness} {start : T.State}
    (valid : S.ValidRun start rows) (last : S.valid (rows.foldl S.step start) x) :
    S.ValidRun start (rows ++ [x]) := by
  induction rows generalizing start with
  | nil => exact ⟨last, trivial⟩
  | cons a l ih => exact ⟨valid.1, ih valid.2 last⟩

theorem history_sound
    (block : ∀ z x y, checked z x y → S.valid z x ∧ S.step z x = y)
    {rows : List T.Witness} {state : T.State} {epochs k : ℕ} {w : Vec m}
    (h : History checked initial rows state epochs k w) :
    S.ValidRun initial rows ∧ rows.foldl S.step initial = state ∧
    rows.length = 64 * epochs + k ∧ k ≤ 64 ∧ N.vecNorm w ≤ 1280 + k * 128 := by
  induction h with
  | start =>
    refine ⟨trivial, rfl, rfl, by decide, N.vecNorm_le_iff.mpr fun j => ?_⟩
    rw [Pi.zero_apply, N.norm_zero]
    exact Nat.zero_le _
  | step prior room input ok fresh small coin hc ih =>
    obtain ⟨valid, endAt, count, _, bound⟩ := ih
    obtain ⟨app, next⟩ := block _ _ _ ok
    refine ⟨valid_snoc S valid (by rwa [endAt]), ?_, ?_, room, ?_⟩
    · rw [List.foldl_append, endAt]
      exact next
    · simp [count, Nat.add_assoc]
    · have bump : N.vecNorm (coin • fresh) ≤ 128 :=
        (N.vecNorm_smul_le _ _).trans ((Nat.mul_le_mul
          (nega64ChallengeSet.opNorm_le _ hc) small).trans (by rw [nega64ChallengeSet_T]))
      exact (vecNorm_add_le _ _).trans ((Nat.add_le_add bound bump).trans (by omega))
  | refresh prior d hd c hc ih =>
    obtain ⟨valid, endAt, count, _, _⟩ := ih
    exact ⟨valid, endAt, by omega, by decide, short_seed hd hc⟩

theorem terminal
    (block : ∀ z x y, checked z x y → S.valid z x ∧ S.step z x = y)
    {rows : List T.Witness} {state : T.State} {epochs k : ℕ} {w : Vec m}
    (h : History checked initial rows state epochs k w) (settled : 0 < k) :
    S.ValidRun initial rows ∧ rows.foldl S.step initial = state ∧
    (rows.length - 1) / 64 = epochs ∧ N.vecNorm w ≤ 9472 ∧ ∃ d, Split w d := by
  obtain ⟨valid, endAt, count, localCount, bound⟩ := history_sound checked S initial block h
  exact ⟨valid, endAt, by omega, by omega, splittable w (by omega)⟩

variable {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M r : ℕ} [Fact (NonSquare v1Modulus r)]
  (L : LaneLayoutC ℓz (2 ^ ℓ₁) 64)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
  (cs : FqCCS v1Modulus (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) Word)
  (a : LaneAccC Word (Fq2 v1Modulus r) κ ℓ₀ ℓ₁ s ℓ₂ t 64)

theorem continue_checked {T : Types} (checked : T.State → T.Witness → T.State → Prop)
    {initial state : T.State} {rows : List T.Witness} {epochs : ℕ}
    (w : Fin (2 ^ ℓ₁) → Word) (c : Coins)
    (run : History checked initial rows state epochs 64 (fun i => RqC.toRq (w i)))
    (before : laneDecide L idx bits cs A 29524 a w = true) (hc : Short c) :
    ∃ d, History checked initial rows state (epochs+1) 0 (mix c d) ∧
      laneDecide L idx bits cs A 1280 (nextAcc L idx bits cs A a d c)
        (fun j => RqC.ofRq (mix c d j)) = true := by
  obtain ⟨d, split, accepted⟩ := checkable L idx bits cs A a w c before hc
  exact ⟨d, run.refresh d split c hc, accepted⟩

end
end ProtogaLattice.Research.SingleRefresh
