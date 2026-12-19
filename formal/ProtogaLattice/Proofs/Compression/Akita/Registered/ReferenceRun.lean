import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # Witnesses for every length of the reference hash chain -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit Protocols.IVC
attribute [local instance] fact_nonSquare_v1

private theorem iterate_run {T : Types} (S : Scheme T) (next : T.State → T.State)
    (witness : T.State → T.Witness)
    (complete : ∀ z, S.valid z (witness z) ∧ S.step z (witness z) = next z)
    (z0 : T.State) (n : ℕ) :
    ∃ ws, ws.length = n ∧ S.ValidRun z0 ws ∧ ws.foldl S.step z0 = next^[n] z0 := by
  induction n generalizing z0 with
  | zero => exact ⟨[], rfl, trivial, rfl⟩
  | succ n ih =>
    obtain ⟨ws, len, valid, endState⟩ := ih (next z0)
    obtain ⟨start, step⟩ := complete z0
    refine ⟨witness z0 :: ws, congrArg Nat.succ len, ⟨start, ?_⟩, ?_⟩
    · rwa [step]
    · rw [List.foldl_cons, step, Function.iterate_succ_apply, endState]

variable {e : ℕ} (h8 : 4 + 4 < 2^e) (seed : List UInt8)

local notation "X" => v1LaneIVC h8 seed chainApp.block chainApp.block.fields

set_option maxRecDepth 4096 in
theorem reference_run (z0 : Fin 4 → Fin Params.v1Modulus) (n : ℕ) :
    ∃ ws : List (Fin (X).ww → Fin Params.v1Modulus),
      ws.length = n ∧ (X).scheme.ValidRun z0 ws ∧ ws.foldl (X).F z0 = chainF^[n] z0 :=
  iterate_run (X).scheme chainF chainApp.witness chainApp.block_complete z0 n

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
