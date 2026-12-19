import ProtogaLattice.Proofs.Compression.Akita.Registered.HonestState
import ProtogaLattice.Proofs.Compression.Akita.Registered.ReferenceRun
import ProtogaLattice.Proofs.Compression.Akita.Registered.ExactRestoration

/-! # Clear witnesses for the reference hash chain at the exact draw count -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit Compression.Game
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

variable {k : ℕ}

section
local notation "h8" => (by decide : 4+4 < 2^17)
local notation "blocks" => (fun _ : Fin k => chainApp.block)
local notation "fields" => (fun _ : Fin k => chainApp.block.fields)
local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => (v1Runs h8 seed blocks fields)
local notation "cfg" => (setup h8 blocks fields)

theorem reference_opening (z : Fin k → Fin 4 → Fin Params.v1Modulus)
    (steps : Fin k → ℕ) (legal : ∀ c, 0 < steps c ∧ steps c ≤ 64) :
    ∃ r : Runs lanes, stepsOf r = steps ∧ (∀ c, (r c).z0 = z c ∧ (r c).zn = chainF^[steps c] (z c)) ∧
      Openable h8 blocks fields r := by
  choose ws len valid final using fun c => reference_run h8 seed (z c) (steps c)
  have state := fun c => v1_honest_run h8 seed chainApp.block chainApp.block.fields
    (laneFprimeOn_v1_fits h8 le_rfl) chainApp.block.fitsSpans_fields (z c) (ws c) (valid c)
    (by rw [len]; exact (legal c).1) (by rw [len]; exact (legal c).2)
  choose r hr start stop pre wit using state
  exact ⟨r,funext fun c => (hr c).trans (len c),
    fun c => ⟨start c,(stop c).trans (final c)⟩,fun c => ⟨pre c,wit c⟩⟩

theorem reference_restored (hk : k ≤ 64) (z : Fin k → Fin 4 → Fin Params.v1Modulus)
    (steps : Fin k → ℕ) (legal : ∀ c, 0 < steps c ∧ steps c ≤ 64)
    {Q : ℕ} (room : drawCount steps ≤ Q) :
    ∃ (r : Runs lanes) (s : Strategy (Result lanes)),
      stepsOf r = steps ∧ (∀ c, (r c).z0 = z c ∧ (r c).zn = chainF^[steps c] (z c)) ∧
      prob s (restore (cfg).game Q [])
        (fun out => ∃ o, out = some (some o) ∧ o.1 = r ∧ (cfg).Clear o) ≥ 1-1/2^47 := by
  obtain ⟨r,eq,states,ok⟩ := reference_opening z steps legal
  obtain ⟨s,hit⟩ := match_clear h8 blocks fields hk r ok (Q:=Q) (by rw [eq]; exact room)
  exact ⟨r,s,eq,states,hit⟩

end

theorem draw_examples :
    drawCount (fun _ : Fin 1 => 64) = 82 ∧
    drawCount (fun _ : Fin 3 => 64) = 137 ∧
    drawCount (fun _ : Fin 32 => 1) = 922 ∧
    CompressedSchedule.pick (List.replicate 32 1) = some (30,30) := by
  decide

theorem reference_restoration (z : Fin 4 → Fin Params.v1Modulus) :
    let h := (by decide : 4+4 < 2^17)
    let blocks := fun _ : Fin 1 => chainApp.block
    let spans := fun _ : Fin 1 => chainApp.block.fields
    let chain := v1Runs h ScheduledFile.pinnedSeed blocks spans
    let setup17 := setup h blocks spans
    ∃ (r : Runs chain) (s : Strategy (Result chain)),
      stepsOf r = (fun _ => 64) ∧ (∀ c, (r c).z0 = z ∧ (r c).zn = chainF^[64] z) ∧
      prob s (restore (setup17).game 82 [])
        (fun out => ∃ o, out = some (some o) ∧ o.1 = r ∧ (setup17).Clear o) ≥ 1-1/2^47 :=
  reference_restored (k:=1) (by decide) (fun _ => z) (fun _ => 64)
    (fun _ => by decide) draw_examples.1.le

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
