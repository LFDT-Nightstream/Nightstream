import ProtogaLattice.Proofs.Compression.Transfer.Direct.FoldChain
import ProtogaLattice.Proofs.Compression.Transfer.BatchHistory

/-! # Lane extraction on the original attacker tape -/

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

theorem selected_event {T : Types} {P : Type} {S : Scheme T} {R : Relations T}
    {st : Stage T P} {n : ℕ} (ch : Chain S R st n)
    (acc : Claim T P → Prop) (event : st.Tape → Prop)
    (won : ∀ t, event t → acc (st.claim t) ∧
      ¬ ∃ ws, (Extraction.history ws).Valid S R (st.claim t))
    {δ h l : ℝ}
    (cost : ((ch.last.failuresOf S R acc).card : ℝ) ≤ δ * Fintype.card ch.last.Tape)
    (hash : chance (collision S ch.last) ≤ h)
    (kernel : chance (broken R ch.last) ≤ l) :
    chance event ≤ δ + h + l := by
  obtain ⟨p,hp⟩ : ∃ p : Claim T P → Prop, p = fun cl =>
      acc cl ∧ ¬ ∃ ws, (Extraction.history ws).Valid S R cl := ⟨_, rfl⟩
  have hs : (0 : ℝ) < Fintype.card st.Tape := by exact_mod_cast Fintype.card_pos
  have hl : (0 : ℝ) < Fintype.card ch.last.Tape := by exact_mod_cast Fintype.card_pos
  unfold chance
  rw [Fintype.expect_eq_sum_div_card, sum_boole]
  have sub : (univ.filter event).card ≤ (univ.filter fun t => p (st.claim t)).card := by
    refine card_le_card fun t ht => mem_filter.mpr ⟨mem_univ _, ?_⟩
    rw [hp]
    exact won t (mem_filter.mp ht).2
  refine (div_le_div_of_nonneg_right (Nat.cast_le.mpr sub) hs.le).trans ?_
  refine ((div_eq_div_iff hl.ne' hs.ne').mpr (ch.card_claim p)).symm.trans_le ?_
  rw [div_le_iff₀ hl, add_assoc, add_mul]
  refine (Nat.cast_le.mpr (reached S R ch.last acc p (fun _ h => by rw [hp] at h; exact h))).trans ?_
  rw [Nat.cast_add]
  exact add_le_add cost ((div_le_iff₀ hl).mp (terminal _ _ hash kernel))

variable {e k : ℕ} (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
  (S : CompressSetup (v1Runs h8 seed B spans)) (c : Fin k)
local notation "lanes" => v1Runs h8 seed B spans
local notation "V" => v1LaneIVC h8 seed (B c) (spans c)
local notation "R" => v1LaneRelations h8 seed (B c) (spans c)
variable {Ω : Type} [Fintype Ω] [Nonempty Ω] (out : Ω → Result (v1Runs h8 seed B spans))

noncomputable def directAdv : Adversary (V).types (Result lanes) where
  Tape := Ω
  claim t := claimOf c (out t)

noncomputable def fromResults : Stage (V).types (Result lanes) :=
  (directAdv h8 seed B spans c out).stageSplit (V).scheme R (S.extractOf c)

attribute [local semireducible] v1LaneIVC

theorem direct_sound :
    DeciderSoundSplit (V).scheme R (clearDecide h8 seed B spans S c)
      (S.extractOf c) (directAdv h8 seed B spans c out) 0 := by
  unfold DeciderSoundSplit
  rw [zero_mul, ← Nat.cast_zero, Nat.cast_le, Nat.le_zero, card_eq_zero]
  refine filter_false_of_mem fun t _ h => h.2 ?_
  have acc := h.1
  unfold directAdv at acc ⊢
  dsimp only at acc ⊢
  generalize out t = res at acc ⊢
  match res with
  | none | some none => exact ⟨rfl, rfl⟩
  | some (some o) =>
    obtain ⟨_, _, o', same, clear⟩ := acc
    have eq : o = o' := Option.some.inj (Option.some.inj same)
    subst o'
    exact CompressSetup.accepts_extract (X := lanes) (S := S) (c := c)
      (v1LaneLayout h8 seed (B c) (spans c)) v1LaneGamma (v1LaneGamma_ge h8 seed (B c) (spans c))
      1 Params.v1.chainMSIS le_rfl clear

theorem direct_lane (pre : ∀ t o, out t = some (some o) → (o.1 c).Pre)
    (hB : V1LaneFits h8 (B c) (spans c))
    {q m n : ℕ} (path : FoldInput.Route ⟨e,h8,B c,spans c,hB⟩ seed q m n
      (fromResults h8 seed B spans S c out) 63) :
    chance (fun d => FalseHistory c (out d) ∧ allClear h8 seed B spans S (out d)) ≤
      63 * InteractiveGame.Checkpoint.Adaptive.lossBound q m n + path.mismatchSum +
        chance (collision (V).scheme path.chain.last) + chance (broken R path.chain.last) := by
  have sound := (V).circuitSound (v1LaneLayout h8 seed (B c) (spans c))
    v1LaneGamma 1 Params.v1.chainMSIS (laneFprime_v1_sound h8 seed (B c) (spans c) hB)
  have cap : ∀ t, ((directAdv h8 seed B spans c out).claim t).steps ≤ 63 + 1 := by
    intro t
    change (claimOf c (out t)).steps ≤ _
    rcases he : out t with _|(_|o)
    · exact Nat.zero_le _
    · exact Nat.zero_le _
    · exact (pre t o he).2.1
  let acc := (V).scheme.AcceptsSplit (clearDecide h8 seed B spans S c)
  have initial : (((fromResults h8 seed B spans S c out).bad (V).scheme R acc 63).card : ℝ) ≤
      0 * Fintype.card (fromResults h8 seed B spans S c out).Tape := by
    refine le_trans (Nat.cast_le.mpr (card_le_card fun t ht => ?_))
      (direct_sound h8 seed B spans S c out)
    obtain ⟨_,accepted,bad⟩ := mem_filter.mp ht
    exact mem_filter.mpr ⟨mem_univ _,accepted,fun valid =>
      bad (Pending.good_startSplit sound valid (cap t))⟩
  have bound := path.failures acc sound initial
  rw [zero_add,Nat.cast_ofNat] at bound
  refine selected_event path.chain acc (fun t => FalseHistory c (out t) ∧
    allClear h8 seed B spans S (out t)) ?_ bound le_rfl le_rfl
  rintro t ⟨⟨o,ho,hno⟩,good⟩
  have hp := pre t o ho
  change (V).scheme.AcceptsSplit (clearDecide h8 seed B spans S c) (claimOf c (out t)) ∧
    ¬ ∃ ws, (Extraction.history ws).Valid (V).scheme R (claimOf c (out t))
  rw [ho]
  exact ⟨⟨hp.1, hp.2.2.1, o, rfl, good _ ho o rfl⟩, fun ⟨ws, hws⟩ => hno ⟨ws, hws⟩⟩

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
