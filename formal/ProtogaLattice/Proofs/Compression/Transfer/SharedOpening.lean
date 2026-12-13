import ProtogaLattice.Proofs.Compression.Transfer.BatchLoss

/-! # One shared opening and compression error for a batch of histories -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory
open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame SeededCheckpointTransfer
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

theorem prob_draws {α : Type} (s : Strategy α) (g : Game α) (E : α → Prop) :
    prob s g E = chance (fun d => E (play s g d)) := by
  rw [chance, Fintype.expect_eq_sum_div_card, Finset.sum_boole, card_filter_play]
  exact (mul_div_cancel_right₀ _ (by exact_mod_cast Fintype.card_ne_zero)).symm

theorem split_event {α : Type} (s : Strategy α) (g : Game α) (E C : α → Prop) :
    prob s g E ≤ prob s g (fun r => E r ∧ C r) + prob s g (fun r => ¬ C r) := by
  simp only [prob_draws,chance]
  rw [← expect_add_distrib]
  refine expect_le_expect fun d _ => ?_
  by_cases e : E (play s g d) <;> by_cases c : C (play s g d) <;> simp [e,c]

theorem prob_batch {α : Type} {k : ℕ} (s : Strategy α) (g : Game α)
    (E : Fin k → α → Prop) (C : α → Prop) {a b : ℝ}
    (common : prob s g (fun r => ¬ C r) ≤ a)
    (each : ∀ c, prob s g (fun r => E c r ∧ C r) ≤ b) :
    prob s g (fun r => ∃ c, E c r) ≤ k * b + a := by
  refine (split_event s g _ C).trans (add_le_add ?_ common)
  simp only [prob_draws,← exists_and_right] at each ⊢
  exact whole (fun c d => E c (play s g d) ∧ C (play s g d)) each

variable {e k : ℕ} (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
local notation "lanes" => v1Runs h8 seed B spans

def allClear (S : CompressSetup lanes) (res : Result lanes) : Prop :=
  ∀ a, res = some a → ∀ o, a = some o → S.Clear o

noncomputable def sharedLoss (k Q : ℕ) (fold miss digest cap msis hash kernel : ℝ) :=
  k * (63 * fold + hash + kernel) + Q * (1/2^120) + (miss + digest + cap + msis)

theorem shared_ten {k Q : ℕ} (runs : k ≤ 32) (queries : Q ≤ 2^100) :
    sharedLoss k Q (1/2^22) (1/2^19) (1/2^19) (1/2^19) (1/2^19) (1/2^19) (1/2^19) ≤
      641/2^20 := by
  have h : (Q:ℝ) ≤ 2^100 := by exact_mod_cast queries
  have n : (k:ℝ) ≤ 32 := by exact_mod_cast runs
  unfold sharedLoss
  linarith

def clearDecide (S : CompressSetup (v1Runs h8 seed B spans)) (c : Fin k) :
    ℕ → ((lanes) c).types.Running → ((lanes) c).types.Fresh → Result lanes → Prop :=
  fun _ _ _ res => ∃ o, res = some (some o) ∧ S.Clear o

variable (hB : ∀ c, V1LaneFits h8 (B c) (spans c)) (S : CompressSetup (v1Runs h8 seed B spans)) (c : Fin k)
local notation "V" => v1LaneIVC h8 seed (B c) (spans c)
local notation "R" => v1LaneRelations h8 seed (B c) (spans c)

theorem prob_false {α : Type} (s : Strategy α) (g : Game α) :
    prob s g (fun _ => False) = 0 := by
  induction g with
  | pure => simp [prob]
  | draw _ _ _ ih => simp [prob, ih]
  | recv _ _ ih => simp [prob, ih]

theorem clear_sound (st : Strategy (Result lanes)) (Q : ℕ) :
    DeciderSoundSplit (V).scheme R (clearDecide h8 seed B spans S c)
      (S.extractOf c) (S.adversary st Q c) 0 := by
  refine (deciderSoundSplit_ofGame st (restore S.game Q []) (claimOf c)
    (fun _ => False) fun res acc no => ?_).mono (prob_false _ _).le
  apply no
  match res with
  | none | some none => exact ⟨rfl, rfl⟩
  | some (some o) =>
    obtain ⟨_, _, o', same, clear⟩ := acc
    have eq : o = o' := Option.some.inj (Option.some.inj same)
    subst o'
    exact CompressSetup.accepts_extract (X := lanes) (S := S) (c := c)
      (v1LaneLayout h8 seed (B c) (spans c)) v1LaneGamma (v1LaneGamma_ge h8 seed (B c) (spans c))
      1 Params.v1.chainMSIS le_rfl clear

include hB in
theorem clear_chain
    {Admitted : NifsAdversary (V).types → Prop}
    {StageAdmitted : Stage (V).types (Result lanes) → Prop}
    {Efficient : (A : NifsAdversary (V).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (V).scheme R Admitted Efficient ε)
    (hcl : Closed (V).scheme R Admitted StageAdmitted Efficient)
    (st : Strategy (Result lanes)) (Q : ℕ)
    (hs : StageAdmitted ((S.adversary st Q c).stageSplit (V).scheme R (S.extractOf c))) :
    ∃ ch : Chain (V).scheme R
        ((S.adversary st Q c).stageSplit (V).scheme R (S.extractOf c)) 63,
      ch.Efficient Efficient ∧
        ((ch.last.failuresOf (V).scheme R
          ((V).scheme.AcceptsSplit (clearDecide h8 seed B spans S c))).card : ℝ) ≤
          63 * ε * Fintype.card ch.last.Tape := by
  have sound := (V).circuitSound (v1LaneLayout h8 seed (B c) (spans c))
    v1LaneGamma 1 Params.v1.chainMSIS (laneFprime_v1_sound h8 seed (B c) (spans c) (hB c))
  obtain ⟨ch, eff, bound⟩ := Scheme.knowledgeSoundSplit _ _ hA sound hcl _ 63
    (clear_sound h8 seed B spans S c st Q) hs (S.adversary_steps st Q c)
  rw [add_zero, Nat.cast_ofNat] at bound
  exact ⟨ch, eff, bound⟩

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
