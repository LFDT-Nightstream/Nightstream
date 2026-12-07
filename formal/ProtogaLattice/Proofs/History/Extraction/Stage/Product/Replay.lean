import ProtogaLattice.Proofs.History.Extraction.Stage.Product.Machine

/-!
# Canonical product tapes and parent-stage replay
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct

open Protocols.IVC
open FoldProjectionMachine (project frame)
open StageProjection (unframe unframe_frame frame_of_unframe)

/-- The product tape stores the extractor coins in the framed prefix and the parent tape in its original encoding. -/
def product {α β : Type} (parent : Encoding α) (coins : Encoding β) : Encoding (α × β) where
  encode t := frame (coins.encode t.2) (parent.encode t.1)
  decode bits := do
    let (c,t) ← StageProjection.unframe bits
    return (← parent.decode t, ← coins.decode c)
  canonical bits p := by
    rcases p with ⟨t,c⟩
    constructor
    · intro eq
      simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at eq
      obtain ⟨⟨cs,ts⟩,both,a,pa,b,pb,eq⟩ := eq
      cases eq
      rw [(parent.canonical _ _).mp pa,(coins.canonical _ _).mp pb]
      exact frame_of_unframe _ _ _ both
    · rintro rfl
      simp only [StageProjection.unframe_frame,Option.bind_eq_bind,Option.bind_some,(parent.canonical _ _).mpr rfl,
        (coins.canonical _ _).mpr rfl,Option.pure_def]

def coinEncoding {β : Type} (k : ℕ) (e : (Fin k → Bool) ≃ β) : Encoding β where
  encode b := List.ofFn (e.symm b)
  decode bs := if h : bs.length=k then some (e fun i => bs[i.val]'(by rw [h]; exact i.isLt)) else none
  canonical bs b := by
    constructor
    · intro ok
      split at ok
      next h =>
        have eq := congrArg e.symm (Option.some.inj ok)
        simp only [Equiv.symm_apply_apply] at eq
        rw [← eq]; apply List.ext_getElem
        · exact List.length_ofFn.trans h.symm
        · intro i hi _; rw [List.getElem_ofFn]
      next => contradiction
    · rintro rfl
      rw [dite_eq_left List.length_ofFn]
      apply congrArg some
      apply e.symm.injective
      simp only [Equiv.symm_apply_apply,List.getElem_ofFn]

theorem parent_run {α β γ : Type} {p : MachineProfile} {parent : Encoding α} (coins : Encoding β)
    {out : Encoding γ} {f : α → γ} (admitted : realizes p parent out f) :
    realizes (parentProfile p) (product parent coins) out (fun d => f d.1) := by
  obtain ⟨run,ok,correct⟩ := admitted
  refine ⟨fun x r => run (project x) r, admits ok, ?_⟩
  rintro ⟨t,c⟩
  change run (project (frame (coins.encode c) (parent.encode t))) Fin.elim0 = _
  rw [FoldProjectionMachine.project_frame,correct]

theorem parent_stage {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (st : Stage T T.RunningWitness) (E : NifsExtractor st.nifs) (k : ℕ) (coins : (Fin k → Bool) ≃ E.Coins)
    (p : MachineProfile) (admitted : stageAdmitted p wire st)
    (framed : ∀ t : (st.next S R E).Tape,
      ((wire.tape (st.next S R E).Tape).encode t) = (product (wire.tape st.Tape) (coinEncoding k coins)).encode t) :
    realizes (parentProfile p) (wire.tape (st.next S R E).Tape) wire.stage
      (fun t => (st.claim t.1,st.pending t.1)) := by
  obtain ⟨run,ok,correct⟩ := parent_run (coinEncoding k coins) admitted
  exact ⟨run,ok,fun t => (congrArg (fun x => run x Fin.elim0) (framed t)).trans (correct t)⟩

theorem stage_steps {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (st : Stage T T.RunningWitness) (E : NifsExtractor st.nifs) (k : ℕ) (coins : (Fin k → Bool) ≃ E.Coins)
    (d : (st.next S R E).Tape) :
    scanSteps ((product (wire.tape st.Tape) (coinEncoding k coins)).encode d) = k+1 := by
  change scanSteps (frame (List.ofFn (coins.symm d.2)) _) = k+1
  rw [frame_steps,List.length_ofFn]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct
