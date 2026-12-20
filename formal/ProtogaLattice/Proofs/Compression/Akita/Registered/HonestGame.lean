import ProtogaLattice.Proofs.Compression.Akita.Registered.HonestFresh
import ProtogaLattice.Proofs.Compression.Akita.Registered.HonestParameters
import ProtogaLattice.Proofs.Compression.Verifier.HonestGame
import ProtogaLattice.Proofs.Compression.Game.ReachRestoration

/-! # An honest restoration strategy for a fixed registered tuple of runs -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Finset Circuit CompressedSchedule Compression Compression.Lib Compression.Verifier
  Compression.Game Compression.Algebra Compress Compress.Lane CompressSetup
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (setup h8 B spans)

def drawCount (steps : Fin k → ℕ) : ℕ :=
  k*27 + ((layout steps).witnessVars + 28)

theorem honest_game (hk : k ≤ 64) (r : Runs lanes)
    (pre : ∀ c, (r c).Pre)
    (wr wf : Fin k → Fin (2^19) → RqC Params.v1Modulus (2^6))
    (run : ∀ c, laneDecide ((lanes) c).lay ((lanes) c).idx ((lanes) c).bits
      ((lanes) c).dk.cs ((lanes) c).key (runBound lanes (stepsOf r) c)
      (r c).running (wr c) = true)
    (fresh : ∀ c, FreshOK ((lanes) c) (r c).fresh (wf c)) :
    Reach (1/2^48) (cfg).game (fun out => ∃ o, out = some o ∧ o.1 = r ∧ (cfg).Clear o)
      (drawCount (stepsOf r)) 2 := by
  let steps := stepsOf r
  let cells := fun i => witnessCell (claimWit wr wf (claimAt steps i))
  obtain ⟨W,holds,counts⟩ := exists_honest_table steps h8 B spans cells
  have room : ∀ i, 2^6 * 2^19 ≤ 2^(((cfg).layout steps).witness i).vars := fun _ => le_rfl
  have legal := legal_steps h8 B spans r pre
  have ok := (premises h8 B spans hk).2 steps (fun c => ⟨(pre c).1,(pre c).2.1⟩)
  have pos : 0 ≤ (1:ℝ)/2^48 := by positivity
  have available := (cfg).reach_fresh_runs r wr wf W fresh room holds (positive_base h8 B spans) pos
  refine ⟨r,?_⟩
  dsimp only
  rw [ite_eq_left pre]
  refine ⟨W,?_⟩
  let P := (cfg).argParams steps
  refine Reach.bind (m:=P.witnessVars+(P.laneVars+P.keyBlockVars)+3) (l:=2) available pos _ ?_
  rintro _ ⟨f,rfl,final⟩
  let st : Statement P := honestClaims r wr wf f
  obtain ⟨_,relation,checks⟩ := (cfg).complete r wr wf W f
    (positive_base h8 B spans) run fresh room holds final
  refine ⟨st,?_⟩
  have path := afterTables_reach ((cfg).vf steps) st W ok.wf relation
    (shaped_honest h8 B spans r wr wf f) counts (distinct_entries h8 B spans steps legal)
    (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) ok.rows ok.key_fits pos
    (lookup_loss h8 B spans steps legal) (key_loss h8 B spans steps)
  refine Reach.bind (m:=0) (l:=0) path pos _ ?_
  rintro _ rfl
  dsimp only [Option.bind]
  erw [ite_eq_left (show Checks r f st ∧ (st,W) = (st,W) from ⟨checks,rfl⟩)]
  refine ⟨⟨r,f,st,W⟩,rfl,rfl,?_⟩
  refine (cfg).clear_of_layout ok.wf pre relation checks ?_ (fun c => (final c).1)
  intro c _
  rw [(cfg).honest_fresh_slice r wr wf W room holds c]
  obtain ⟨_,norm,sat⟩ := freshOK_spec (fresh c)
  exact fresh_zero _ _ _ _ (positive_base h8 B spans c) _ norm sat

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
