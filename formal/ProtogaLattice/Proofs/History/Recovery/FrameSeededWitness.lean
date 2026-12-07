import ProtogaLattice.Spec.Security.ModuleSIS.FramedMSIS
import ProtogaLattice.Implementation.Machines.Bytecode.PrefixOutput
import ProtogaLattice.Proofs.Cost.SeededWork

/-! # A fixed application frame for the direct DR-011 seeded witness game -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS
open Protocols.IVC FoldProjectionMachine

theorem fixed_frame (base : Wire) (app : Encoding Application) (a : Application) (seed : List UInt8) (out : List Bool) :
    solutionWins (wire base app) seed (frame (app.encode a) out) ↔ keySolutionWins 17 (2^19) Params.v1.chainMSIS seed out := by
  constructor
  · intro hit
    simpa only [project_frame] using projected_wins base app seed _ hit
  · rintro ⟨v,read,valid⟩
    obtain ⟨bytes,octets,vec⟩ := Option.bind_eq_some_iff.mp read
    refine ⟨a,v,?_,valid⟩
    change decodeAt (2^19) app (frame (app.encode a) out) = _
    simp only [decodeAt,StageProjection.unframe_frame,Option.bind_eq_bind,Option.bind_some,
      (app.canonical _ _).mpr rfl,octets,vec,pure]

private theorem frame_append (head tail : List Bool) : frame head tail = frame head [] ++ tail := by
  induction head with
  | nil => rfl
  | cons x xs ih => simp [frame,ih]

private theorem frame_length (head : List Bool) : (frame head []).length = 2*head.length+1 := by
  induction head with
  | nil => rfl
  | cons x xs ih => simp [frame,ih]; omega

private theorem add_frame (base : Wire) (app : Encoding Application) (a : Application) (p : MachineProfile)
    (bits : ℕ → ℕ) (A : Run bits) (admits : p.Admits bits A) :
    ∃ B : Run bits, (PrefixOutput.profile p (2*(app.encode a).length+1)).Admits bits B ∧
      evidenceChance 32 A (keySolutionWins 17 (2^19) Params.v1.chainMSIS) ≤
        evidenceChance 32 B (solutionWins (wire base app)) := by
  let header := frame (app.encode a) []
  let framed : Run bits := fun x r => header ++ A x r
  have cost := PrefixOutput.admits admits header
  rw [show header.length = 2*(app.encode a).length+1 from frame_length _] at cost
  have chance := projectedChance 32 A (fun _ xs => header++xs) _ (solutionWins (wire base app))
    (fun seed out h => frame_append (app.encode a) out ▸ (fixed_frame base app a seed out).2 h)
  exact ⟨framed,cost,chance⟩

theorem primitive_bound (base : Wire) (app : Encoding Application) (a : Application) (p : MachineProfile) (δ : ℚ)
    (hard : BoundedSuccess (solutionWins (wire base app))
      (PrefixOutput.profile p (2*(app.encode a).length+1)) δ) :
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) p δ := by
  intro bits A admits
  obtain ⟨B,cost,chance⟩ := add_frame base app a p bits A admits
  exact chance.trans (hard bits B cost)

theorem framed_work (base : Wire) (app : Encoding Application) (a : Application)
    (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    SeededWork.minimum (solutionWins (wire base app)) fits target ≤
      SeededWork.minimum (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
        (fun w p => fits w (PrefixOutput.profile p (2*(app.encode a).length+1))) target :=
  SeededWork.transfer _ (add_frame base app a) fits target

theorem primitive_work (base : Wire) (app : Encoding Application)
    (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    SeededWork.minimum (keySolutionWins 17 (2^19) Params.v1.chainMSIS) fits target ≤
      SeededWork.minimum (solutionWins (wire base app)) (fun w p => fits w (profileWithTape p p.tape)) target := by
  apply SeededWork.transfer (fun p => profileWithTape p p.tape)
  intro p bits A adm
  exact ⟨_,admits_with_tape adm adm.1,projectedChance 32 A (fun _ => project) _ _ (projected_wins base app)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedMSIS
