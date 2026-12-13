import ProtogaLattice.Proofs.Compression.Akita.Registered.HonestGame
import ProtogaLattice.Proofs.Compression.Transcript.QueryFloor

/-! # Exact restoration threshold for one registered tuple of runs -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Finset Circuit CompressedSchedule Compression Compression.Lib Compression.Verifier
  Compression.Game Compression.Algebra Compress Compress.Lane CompressSetup BatchHistory
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC
set_option maxRecDepth 4096

theorem complement {α : Type} (s : Strategy α) (g : Game α) (E : α → Prop) :
    prob s g E + prob s g (fun a => ¬ E a) = 1 := by
  induction g with
  | pure a => by_cases h : E a <;> simp [prob,h]
  | recv M next ih => exact ih _
  | draw C bad next ih =>
    rw [prob,prob,← expect_add_distrib]
    simp only [ih,Fintype.expect_const]

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (setup h8 B spans)
local notation "view" => statements h8 seed B spans

def Openable (r : Runs lanes) : Prop :=
  ∀ c, (r c).Pre ∧ ∃ W w, laneDecide ((lanes) c).lay ((lanes) c).idx ((lanes) c).bits
    ((lanes) c).dk.cs ((lanes) c).key (runBound lanes (stepsOf r) c)
    (r c).running W = true ∧ FreshOK ((lanes) c) (r c).fresh w

theorem below_count (r : Runs lanes) (s : Strategy (Result lanes)) {Q : ℕ}
    (short : Q < drawCount (stepsOf r)) :
    prob s (restore (cfg).game Q []) (fun out => view out = some r) = 0 := by
  let event := fun o : Option (Outcome lanes) => o.map Sigma.fst = some r
  have minimum := (cfg).query_floor_for event (by simp [event]) ((layout (stepsOf r)).witnessVars + 19)
    (by
      intro o _ hit
      change some o.1 = some r at hit
      rw [Option.some.inj hit]
      exact le_rfl)
  have eq : (fun out => view out = some r) = fun out => ∃ x, out = some x ∧ event x := by
    funext out
    cases out <;> simp [event,statements]
  rw [eq]
  refine restore_zero_of_lt _ _ _ _ _ minimum ?_
  unfold drawCount at short
  omega

theorem no_opening (hk : k ≤ 64) (r : Runs lanes) (bad : ¬ Openable h8 B spans r)
    (s : Strategy (Result lanes)) (Q : ℕ) :
    prob s (restore (cfg).game Q []) (fun out => view out = some r) ≤ Q * (1/2^120) := by
  refine le_trans (prob_mono s _ ?_) ((cfg).sound_wins (premises h8 B spans hk) s Q)
  rintro (_|(_|o)) same
  · contradiction
  · contradiction
  change some o.1 = some r at same
  rw [← Option.some.inj same] at bad
  exact fun yes => bad (yes _ rfl _ rfl)

theorem match_clear (hk : k ≤ 64) (r : Runs lanes) (valid : Openable h8 B spans r)
    {Q : ℕ} (room : drawCount (stepsOf r) ≤ Q) :
    ∃ s, prob s (restore (cfg).game Q [])
      (fun out => ∃ o, out = some (some o) ∧ o.1 = r ∧ (cfg).Clear o) ≥ 1-1/2^47 := by
  choose wr wf run fresh using fun c => (valid c).2
  have h := honest_game h8 B spans hk r (fun c => (valid c).1) wr wf run fresh
  have restored := h.restored (by positivity) room
  let E := fun out => ∃ o, out = some (some o) ∧ o.1 = r ∧ (cfg).Clear o
  have hit := restored.mono (S:=E) (by rintro _ ⟨_,rfl,o,rfl,ok⟩; exact ⟨o,rfl,ok⟩)
  let s := Reach.select (1/2^48) E
  refine ⟨s,?_⟩
  have eq := complement s (restore (cfg).game Q []) E
  exact sub_le_iff_le_add.mpr (eq.ge.trans (add_le_add le_rfl
    ((hit.failure (by positivity)).trans (by norm_num))))

theorem match_runs (hk : k ≤ 64) (r : Runs lanes) (valid : Openable h8 B spans r)
    {Q : ℕ} (room : drawCount (stepsOf r) ≤ Q) :
    ∃ s, prob s (restore (cfg).game Q []) (fun out => view out ≠ some r) ≤ 1/2^47 := by
  obtain ⟨s,high⟩ := match_clear h8 B spans hk r valid room
  have mass : 1-1/2^47 ≤ prob s (restore (cfg).game Q []) (fun out => view out = some r) := by
    refine high.trans (prob_mono _ _ ?_)
    rintro _ ⟨o,rfl,eq,_⟩
    exact congrArg some eq
  refine ⟨s,?_⟩
  have eq := complement s (restore (cfg).game Q []) (fun out => view out = some r)
  exact le_of_add_le_add_left (eq.le.trans (sub_le_iff_le_add.mp mass))

theorem threshold (hk : k ≤ 64) (r : Runs lanes) (Q : ℕ) (limit : Q ≤ 2^100) :
    (∃ s, prob s (restore (cfg).game Q []) (fun out => view out = some r) ≥ 1-1/2^47) ↔
      drawCount (stepsOf r) ≤ Q ∧ Openable h8 B spans r := by
  constructor
  · rintro ⟨s,hit⟩
    constructor
    · by_contra! short
      rw [below_count h8 B spans r s short] at hit
      norm_num at hit
    · by_contra bad
      have charge := hit.trans (no_opening h8 B spans hk r bad s Q)
      have le : (Q:ℝ) ≤ 2^100 := by exact_mod_cast limit
      linarith
  · rintro ⟨room,valid⟩
    obtain ⟨s,small⟩ := match_runs h8 B spans hk r valid room
    refine ⟨s,?_⟩
    have eq := complement s (restore (cfg).game Q []) (fun out => view out = some r)
    exact sub_le_iff_le_add.mpr (eq.ge.trans (add_le_add le_rfl small))

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
