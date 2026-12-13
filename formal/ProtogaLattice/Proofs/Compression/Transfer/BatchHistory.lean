import ProtogaLattice.Proofs.Compression.Transfer.BatchLoss

/-! # Transport of verified statements to the recursive fold chain -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory
open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame SeededCheckpointTransfer
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096
attribute [local irreducible] v1LaneIVC

section
variable {T : Types} {P : Type} (S : Scheme T) (R : Relations T) (st : Stage T P)

def collision (d : st.Tape) : Prop :=
  ∃ a b, st.pending d = Pending.done (Extraction.collision a b) ∧ a ≠ b ∧ S.hash a = S.hash b

def broken (d : st.Tape) : Prop :=
  ∃ b, st.pending d = Pending.done (Extraction.broken b) ∧ R.breaks b

theorem reached (acc p : Claim T P → Prop)
    (hp : ∀ c, p c → acc c ∧ ¬ ∃ ws, (Extraction.history ws).Valid S R c) :
    (univ.filter fun t => p (st.claim t)).card ≤
      (st.failuresOf S R acc).card + (univ.filter fun t => collision S st t ∨ broken R st t).card := by
  refine (card_le_card fun t ht => ?_).trans (card_union_le _ _)
  obtain ⟨hacc,hno⟩ := hp _ (mem_filter.mp ht).2
  by_cases valid : (st.pending t).Valid S R (st.claim t)
  · refine mem_union_right _ (mem_filter.mpr ⟨mem_univ _,?_⟩)
    unfold collision broken
    generalize st.pending t = v at valid ⊢
    rcases v with ⟨_,_,_,_,_⟩|(_|⟨a,b⟩|b)
    · exact False.elim valid
    · exact absurd ⟨_,valid⟩ hno
    · exact Or.inl ⟨a,b,rfl,valid⟩
    · exact Or.inr ⟨b,rfl,valid⟩
  · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,hacc,valid⟩)

end

variable {e k : ℕ} (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
local notation "lanes" => v1Runs h8 seed B spans

def statements (res : Result lanes) : Option (Runs lanes) :=
  res.join.map Sigma.fst

def falseAt (c : Fin k) (view : Option (Runs lanes)) : Prop :=
  ∃ runs, view = some runs ∧ ¬ ∃ ws,
    ws.length = (runs c).steps ∧ ((lanes) c).scheme.ValidRun (runs c).z0 ws ∧
      ws.foldl ((lanes) c).scheme.step (runs c).z0 = (runs c).zn

theorem same_event (c : Fin k) (res : Result lanes) :
    falseAt h8 seed B spans c (statements h8 seed B spans res) ↔ FalseHistory c res := by
  rcases res with _|(_|o) <;> simp [statements,falseAt,FalseHistory]

variable (S : CompressSetup (v1Runs h8 seed B spans)) {Cert : Type} (Q : ℕ)
  (cp : CheckpointOpening S.game Q Cert AkitaKey30Break) (c : Fin k)

noncomputable def opening : Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Result lanes) :=
  (S.adversary cp.strategy Q c).stageSplit ((lanes) c).scheme
    (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)

local notation "V" => v1LaneIVC h8 seed (B c) (spans c)
local notation "R" => v1LaneRelations h8 seed (B c) (spans c)
local notation "start" => opening h8 seed B spans S Q cp c

attribute [local irreducible] chance Finset.expect

theorem lane {Ω : Type} [Fintype Ω]
    (hB : ∀ j, V1LaneFits h8 (B j) (spans j)) (prem : S.Premises (1 / 2 ^ 120))
    (real : Ω → Option (Runs lanes))
    (law : ∀ event : Option (Runs lanes) → Prop, chance (fun r => event (real r)) =
      @chance _ cp.finite (fun ω => event (statements h8 seed B spans (cp.actual ω))))
    {Admitted : NifsAdversary (V).types → Prop}
    {StageAdmitted : Stage (V).types (Result lanes) → Prop}
    {Efficient : (A : NifsAdversary (V).types) → NifsExtractor A → Prop}
    {ε m d a s h l : ℝ}
    (fold : Assumption1 (V).scheme R Admitted Efficient ε)
    (closed : Closed (V).scheme R Admitted StageAdmitted Efficient)
    (initial : StageAdmitted start)
    (miss : @chance _ cp.finite cp.Miss ≤ m)
    (digest : @chance _ cp.finite (DigestBreak cp) ≤ d)
    (cap : @chance _ cp.finite (CapacityBreak cp) ≤ a)
    (msis : @chance _ cp.finite (MsisBreak cp) ≤ s)
    (reports : ∀ ch : Chain (V).scheme R start 63, ch.Efficient Efficient →
      chance (collision (V).scheme ch.last) ≤ h ∧ chance (broken R ch.last) ≤ l) :
    chance (fun r => falseAt h8 seed B spans c (real r)) ≤ laneLoss Q ε m d a s h l := by
  rw [law (falseAt h8 seed B spans c)]
  simp only [same_event]
  have transfer := win_le_split cp (FalseHistory c) (falseHistory_reject c)
  obtain ⟨ch,eff,cost⟩ := v1Lane_knowledgeSound_compressed h8 seed B spans hB S prem c
    fold closed cp.strategy Q initial
  obtain ⟨hash,kernel⟩ := reports ch eff
  obtain ⟨p, hp⟩ : ∃ p : Claim (V).types (Result lanes) → Prop, p = fun cl =>
      (V).scheme.AcceptsSplit (accepted (X := lanes) c) cl ∧
        ¬ ∃ ws, (Extraction.history ws).Valid (V).scheme R cl :=
    ⟨_, rfl⟩
  have hends := play_ends cp.strategy _ (restore_ends S.game S.game_ends Q [])
  have hc : (univ.filter fun t : Draws cp.strategy (restore S.game Q []) =>
      FalseHistory c (play cp.strategy (restore S.game Q []) t)) ⊆
      univ.filter fun t : (S.adversary cp.strategy Q c).Tape => p ((S.adversary cp.strategy Q c).claim t) :=
    fun t ht => by
      obtain ⟨-, o, ho, hno⟩ := mem_filter.mp ht
      refine mem_filter.mpr ⟨mem_univ _, ?_⟩
      change p (claimOf c (play cp.strategy (restore S.game Q []) t))
      have hchk := hends t
      rw [ho] at hchk ⊢
      obtain ⟨pre, -, -⟩ := hchk (some o) rfl o rfl
      rw [hp]
      exact ⟨⟨(pre c).1, (pre c).2.2.1, o, rfl⟩, fun ⟨ws, hws⟩ => hno ⟨ws, hws⟩⟩
  have hprob : prob cp.strategy (restore S.game Q []) (FalseHistory c) *
      Fintype.card (S.adversary cp.strategy Q c).Tape ≤
      ((univ.filter fun t => p ((S.adversary cp.strategy Q c).claim t)).card : ℝ) :=
    calc _ = _ := (card_filter_play cp.strategy (restore S.game Q []) (FalseHistory c)).symm
      _ ≤ _ := by exact_mod_cast card_le_card hc
  have hlast : ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) *
      Fintype.card (S.adversary cp.strategy Q c).Tape =
      ((univ.filter fun t => p ((S.adversary cp.strategy Q c).claim t)).card : ℝ) *
        Fintype.card ch.last.Tape :=
    ch.card_claim p
  have hun := reached (V).scheme R ch.last ((V).scheme.AcceptsSplit (accepted (X := lanes) c)) p
    (fun cl h => by rw [hp] at h; exact h)
  have split := terminal _ _ hash kernel
  have hA0 : (0 : ℝ) < Fintype.card (S.adversary cp.strategy Q c).Tape := by
    exact_mod_cast Fintype.card_pos
  have hL0 : (0 : ℝ) < Fintype.card ch.last.Tape := by exact_mod_cast Fintype.card_pos
  have key : prob cp.strategy (restore S.game Q []) (FalseHistory c) * Fintype.card ch.last.Tape ≤
      ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) := by
    refine le_of_mul_le_mul_right ?_ hA0
    calc prob cp.strategy (restore S.game Q []) (FalseHistory c) * Fintype.card ch.last.Tape *
          Fintype.card (S.adversary cp.strategy Q c).Tape
        = prob cp.strategy (restore S.game Q []) (FalseHistory c) *
            Fintype.card (S.adversary cp.strategy Q c).Tape * Fintype.card ch.last.Tape := by ring
      _ ≤ ((univ.filter fun t => p ((S.adversary cp.strategy Q c).claim t)).card : ℝ) *
            Fintype.card ch.last.Tape :=
          mul_le_mul_of_nonneg_right hprob (Nat.cast_nonneg _)
      _ = _ := hlast.symm
  have bound : prob cp.strategy (restore S.game Q []) (FalseHistory c) ≤
      63 * ε + Q * (1/2^120) + (h + l) := by
    apply le_of_mul_le_mul_right _ hL0
    rw [add_mul]
    exact key.trans ((Nat.cast_le.mpr hun).trans (by
      rw [Nat.cast_add]
      exact add_le_add cost ((div_le_iff₀ hL0).mp split)))
  unfold laneLoss
  linarith only [transfer,bound,miss,digest,cap,msis]

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
