import ProtogaLattice.Proofs.History.Extraction.Chain.Loss

/-! # Reading canonical witness histories from final extraction records -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryOutput

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
open HistoryChainLoss InitialHistoryRecord CompactRecursiveChain

attribute [local instance] Circuit.fact_nonSquare_v1

def wire (base : Wire) : Wire := {base with history := fun seed a => CanonicalStageWire.history a seed}

def extract := Expr.input.snd.fst.fst.tail.tail

def output (r : Record) := extract.eval (bits r)

theorem history {r : Record} {ws : List r.1.lane.types.Witness} (done : r.2.2 = .done (.history ws)) :
    output r = (CanonicalStageWire.history r.1.app (List.ofFn r.1.seed)).encode ws := by
  obtain ⟨s,c,p⟩ := r
  change List s.lane.types.Witness at ws
  change p = .done (.history ws) at done
  subst p
  simp only [output,extract,Expr.eval,bits,CanonicalStageWire.stage,StageProjection.encode,
    StageProjection.split,Split.fst_frame,Split.snd_frame]
  rw [CanonicalStageWire.metadata_encode_done s.app (List.ofFn s.seed) c (.history ws), Split.fst_frame]
  rfl

noncomputable def profile (p : MachineProfile) :=
  PhysicalTapeUpdate.profile p extract.cost.control extract.cost.slope extract.cost.fixed

/-- The history reader charges the same affine scan on every record, including unfinished ones. -/
theorem producer {τ : Type} [Fintype τ] {enc : Encoding τ} {r : τ → Record} {p : MachineProfile}
    (records : TapeMachine p enc raw (bits ∘ r)) :
    Nonempty (TapeMachine (profile p) enc raw (output ∘ r)) := by
  obtain ⟨reader⟩ := extract.compileAtCost
  exact (PhysicalTapeUpdate.thenRun (f := bits ∘ r) (g := extract.eval) records reader)

def Evidence (r : Record) : Prop :=
  ∃ result, r.2.2 = .done result ∧ Reached r.1.app (List.ofFn r.1.seed) r.2.1 (.done result) ∧
    result.Valid r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed)) r.2.1 ∧
    (match result with | .history _ => False | _ => True)

theorem missing (base : Wire) (r : Record) (n : ℕ) (raw : List Bool)
    (dec : decodedStatement (wire base) (statement r) raw)
    (miss : missingHistory (wire base) n (List.ofFn r.1.seed) raw (output r)) :
    accepted n (statement r) ∧ (¬ ValidTerminal r ∨ Evidence r) := by
  obtain ⟨a,c,read,cap,accept,absent⟩ := miss
  cases dec _ read
  refine ⟨⟨cap,accept⟩, ?_⟩
  by_cases valid : ValidTerminal r
  · obtain ⟨e,done,reach,ok⟩ := valid
    cases e with
    | history ws =>
      exact False.elim (absent ⟨ws, ((wire base).history _ _).canonical _ _ |>.mpr (history done).symm,ok⟩)
    | broken b => exact Or.inr ⟨_,done,reach,ok,trivial⟩
    | collision x y => exact Or.inr ⟨_,done,reach,ok,trivial⟩
  · exact Or.inl valid

theorem loss (base : Wire) {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ)
    (claim : τ → Input) (raw : τ → List Bool)
    (dec : ∀ u, decodedStatement (wire base) (claim u) (raw u))
    {n : ℕ} (ch : Chain (InitialHistoryChain.initialState enc claim) n) :
    let eligible := fun u => accepted n (claim u)
    mass (fun t => let u := origin ch t
      missingHistory (wire base) n (List.ofFn (claim u).1.seed) (raw u) (output (ch.finalState.record t))) ≤
      firstFailureSum ch eligible +
        mass (fun t => eligible (origin ch t) ∧ Evidence (ch.finalState.record t)) := by
  intro eligible
  let miss := fun t => let u := origin ch t
    missingHistory (wire base) n (List.ofFn (claim u).1.seed) (raw u) (output (ch.finalState.record t))
  have split := mass_partition miss (fun t => ValidTerminal (ch.finalState.record t))
  have cover (t) (bad : miss t) :
      eligible (origin ch t) ∧ (¬ ValidTerminal (ch.finalState.record t) ∨ Evidence (ch.finalState.record t)) := by
    let r := ch.finalState.record t
    have eqn : statement r = claim (origin ch t) := final_statement ch t
    have seed := congrArg (fun x : Input => List.ofFn x.1.seed) eqn
    change missingHistory (wire base) n (List.ofFn (claim (origin ch t)).1.seed) _ (output r) at bad
    rw [← seed] at bad
    have h := missing base r n _ (eqn.symm ▸ dec _) bad
    exact ⟨(congrArg (accepted n) eqn).mp h.1,h.2⟩
  change mass miss ≤ _
  rw [split,add_comm]
  apply add_le_add
  · exact (mass_mono (fun t h => And.intro (cover t h.1).1 h.2)).trans (terminal_loss enc claim ch)
  · exact mass_mono (fun t h => ⟨(cover t h.1).1,(cover t h.1).2.resolve_left (fun no => no h.2)⟩)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryOutput
