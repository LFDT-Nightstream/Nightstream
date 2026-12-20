import ProtogaLattice.Proofs.Compression.Akita.Registered.Submission
import ProtogaLattice.Proofs.Compression.Transfer.Published
import ProtogaLattice.Proofs.Compression.Transfer.Cutoff

/-! # The exact opening obligation on a resubmitted registered file -/

namespace ProtogaLattice.Exec.IVC.Lane

open Circuit Compression Compression.Game BatchHistory AkitaRegisteredJoin AdaptiveFoldGame
  Protocols.IVC RegisteredLayout
open scoped Classical

namespace JointOpening

variable {Ω α β : Type} [Fintype Ω] [Nonempty Ω] {game : Game α} {Q : ℕ}
  (real : Ω → Option β) (view : Option α → Option β) (b : β) (fixed : ∀ r, real r = some b)

include fixed in
theorem fixed_miss (p : JointOpening Ω game Q) :
    chance (p.unmatched real view) = prob p.strategy (restore game Q []) (fun a => view a ≠ some b) := by
  rw [← p.ideal]
  congr 1; ext t; simp [unmatched,fixed]

include fixed in
theorem fixed_iff (ε : ℝ) :
    (∃ p : JointOpening Ω game Q, chance (p.unmatched real view) ≤ ε) ↔
      ∃ s, prob s (restore game Q []) (fun a => view a = some b) ≥ 1-ε := by
  constructor
  · rintro ⟨p,h⟩
    rw [fixed_miss real view b fixed] at h
    refine ⟨p.strategy,?_⟩
    have eq := complement p.strategy (restore game Q []) (fun a => view a = some b)
    exact sub_le_iff_le_add.mpr (eq.ge.trans (add_le_add le_rfl h))
  · rintro ⟨s,h⟩
    let p : JointOpening Ω game Q := ⟨s,Equiv.refl _⟩
    refine ⟨p,?_⟩
    rw [fixed_miss real view b fixed]
    have eq := complement s (restore game Q []) (fun a => view a = some b)
    exact le_of_add_le_add_left (eq.le.trans (sub_le_iff_le_add.mp h))

end JointOpening

namespace ReplayWork

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC verifyRegisteredBits
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (setup h8 B spans)
local notation "view" => statements h8 seed B spans
local notation "verify" => verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
  (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget

theorem resubmission_iff (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (f : CompressedVerifiedFile.File st)
    (accepted : RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f)
    {H Q : ℕ} (kept : 2835340 ≤ H) (limit : Q ≤ 2^100) :
    let A := resubmit (seedBits bs)
    (∃ p : JointOpening A.Coins (cfg).game Q, chance (p.unmatched (A.cut H verify) view) ≤ 1/2^47) ↔
      drawCount (CompressedPrefix.Statement.steps ∘ st) ≤ Q ∧
      HasWitnesses h8 B spans (f.runs st h8 seed B spans) := by
  let A := resubmit (seedBits bs)
  let r := f.runs st h8 seed B spans
  have check := (verify_iff h8 B spans st key budget bs r).mpr ⟨f,accepted,rfl⟩
  have fixed : ∀ t, A.cut H verify t = some r := by
    intro t
    have cost : A.cost t = 2835340 := by rw [resubmit_cost,seedBits_length,size]
    rw [Solver.cut,cost,ite_eq_left kept,resubmit_output,check]
  obtain ⟨pre,_,runs,_⟩ := admitted_runs h8 B spans st key budget check
  dsimp only
  rw [JointOpening.fixed_iff _ _ r fixed,threshold h8 B spans (by omega) r Q limit]
  exact and_congr_right' (show Openable h8 B spans r ↔ HasWitnesses h8 B spans r from
    ⟨fun h c => (h c).2,fun h c => ⟨pre c,h c⟩⟩)

end ReplayWork

end ProtogaLattice.Exec.IVC.Lane
