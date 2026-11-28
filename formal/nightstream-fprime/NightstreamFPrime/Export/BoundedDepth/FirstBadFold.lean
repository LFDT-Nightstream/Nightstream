import NightstreamFPrime.Spec.RingRelation.PiRLCAlgebra.Binding
import NightstreamFPrime.Export.BoundedDepth.SecondFold

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FirstBadFold

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd (MemoryStatement)
open IvcWalk NebulaSecurity PublicReverseHistory StepRelation TerminalBridge
open Classical

variable {lw w : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  {relation : ProductionKey.LogicalRelation lw fits}
  (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := fits)) (keys : Fin 2 → CircuitKey lw fits)
  {step : AppState → AppWitness → AppState} {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)
  (input : MemoryStatement w × IvcSecurity.Output lw fits)

theorem first_fault {s : Nat → Sample w lw fits} (path : Path input s)
    (shaped : ∀ k, (keys k).digest.length = 4) (light : LightVisit.Light (initial input.2))
    (control : AppState → AppWitness → Fin 2) (wrong : IvcSecurity.FalseAcceptance ajtai keys exports control input.2) :
    ∃ j < input.2.1.iteration, FirstCollision ajtai keys exports s j ∨ FirstFoldLoss ajtai keys exports input.2 s j := by
  let d := input.2.1.iteration
  have orig := (path.initial_data d).2.1
  have len := (path.initial_data d).2.2
  have failed : Failure ajtai keys exports (s d).2.1 (s d).2.2 := by
    rw [orig]
    apply covered ajtai keys exports shaped control input.2 _ len.ge wrong.1
    intro leads
    exact wrong.2 (reaches_of_leads exports.program _ _ leads (trail_lengths ajtai keys exports _ _))
  have relaxed := initial_relaxed ajtai keys control input.2 wrong.1
  obtain ⟨j,inside,first⟩ := firstFault_exists ajtai keys exports s (path.failure_at ajtai keys exports shaped light relaxed failed)
  refine ⟨j,inside,?_⟩
  by_cases hit : WalkCollision ajtai keys exports (cursor ajtai keys exports (s j))
  · exact Or.inl ⟨first.1,hit⟩
  · have lost := first.2.resolve_left hit
    have hasTarget := lost
    obtain ⟨a,_,atTarget,_,_,_⟩ := hasTarget
    have active := (path.target_on_clear ajtai keys exports shaped light relaxed j first.1 hit).mp
      (by rw [atTarget]; rfl)
    exact Or.inr ⟨first.1,hit,active,lost⟩

noncomputable def opening (a : WalkAttempt lw fits) : Answer lw fits :=
  if h : ∃ z, WalkExtracted ajtai a z then h.choose else (0,0)

noncomputable def semanticWalk : Nat → Sample w lw fits
  | 0 => start input
  | j+1 => let s := semanticWalk j
           advance s ((target ajtai keys exports s).map (opening ajtai) |>.getD (0,0))

theorem semantic_path : Path input (semanticWalk ajtai keys exports input) :=
  ⟨rfl, fun _ => ⟨_,rfl⟩⟩

def NoOpening (a : WalkAttempt lw fits) : Prop := ∀ z, ¬ WalkExtracted ajtai a z

def InvalidAt (s : Nat → Sample w lw fits) (j : Nat) : Prop :=
  ∃ a, target ajtai keys exports (s j) = some a ∧ WalkSucceeds ajtai a ∧ NoOpening ajtai a

private theorem semantic_loss (j : Nat)
    (fail : FirstFoldLoss ajtai keys exports input.2 (semanticWalk ajtai keys exports input) j) :
    let s := semanticWalk ajtai keys exports input
    Clear ajtai keys exports s j ∧ j < input.2.1.iteration - 1 ∧ InvalidAt ajtai keys exports s j := by
  intro s
  obtain ⟨clear,_,active,a,z,atTarget,adv,accepted,missed⟩ := fail
  refine ⟨clear,active,a,atTarget,accepted,?_⟩
  intro witness valid
  have eq : opening ajtai a = z := by
    have hist := congrArg (fun t : Sample w lw fits => t.2.2) adv
    simpa only [semanticWalk,atTarget,Option.map_some,Option.getD_some,advance,List.append_cancel_left_eq,
      List.cons.injEq,and_true] using hist
  have has : ∃ z, WalkExtracted ajtai a z := ⟨witness,valid⟩
  have found : WalkExtracted ajtai a (opening ajtai a) := by
    rw [opening,dite_eq_left has]
    exact has.choose_spec
  exact missed (eq ▸ found)

theorem false_first (shaped : ∀ k, (keys k).digest.length = 4) (light : LightVisit.Light (initial input.2))
    (control : AppState → AppWitness → Fin 2) (wrong : IvcSecurity.FalseAcceptance ajtai keys exports control input.2) :
    let s := semanticWalk ajtai keys exports input
    ∃ j < input.2.1.iteration, Clear ajtai keys exports s j ∧
      ((visitCollision ajtai keys exports (cursor ajtai keys exports (s j))).isSome ∨
        (j < input.2.1.iteration - 1 ∧ ∃ a, target ajtai keys exports (s j) = some a ∧
          WalkSucceeds ajtai a ∧ NoOpening ajtai a)) := by
  intro s
  obtain ⟨j,h,collision | fail⟩ := first_fault ajtai keys exports input (semantic_path ajtai keys exports input)
    shaped light control wrong
  · exact ⟨j,h,collision.1,Or.inl (visitCollision_isSome ajtai keys exports collision.2)⟩
  · obtain ⟨clear,active,invalid⟩ := semantic_loss ajtai keys exports input j fail
    exact ⟨j,h,clear,Or.inr ⟨active,invalid⟩⟩

theorem no_second {a : WalkAttempt lw fits} (impossible : NoOpening ajtai a) (source : SecondFold.Prover lw fits)
    (n : Nat) (words : Fin n → Lifecycle.RandomOracle.Test.Answer) :
    Spec.RandomOracle.tryWords (SecondFold.trial ajtai a source) n words = none := by
  cases h : Spec.RandomOracle.tryWords (SecondFold.trial ajtai a source) n words with
  | none => rfl
  | some pair =>
    obtain ⟨_,valid⟩ := SecondFold.found_sound ajtai a source n words pair h
    exact (impossible pair.2 valid.2.2.2.2.2.2.2).elim

open PublicFoldOracle Lifecycle.BoundedDepth.RandomOracle RingRelation.PiRLCAlgebra

private def kernelOfOpenings {shape : RingRelation.Shape} {rows a b : Nat}
    (key : Commitment.Key shape rows) (x y : RingRelation.Assignment shape) (diff : x ≠ y)
    (hx : RingRelation.assignmentNormBounded a x) (hy : RingRelation.assignmentNormBounded b y)
    (eq : Commitment.commit key x = Commitment.commit key y) : Binding.ShortKernelVector key (a + b) :=
  Binding.liftKernel key (Binding.difference x y) (Binding.difference_nonzero x y diff)
    (Binding.difference_bounded x y hx hy) (Binding.equal_commitments_difference_kernel key x y eq)

theorem second_or_kernel {a b : WalkAttempt lw fits} (o : LightFork.Oracle lw fits)
    (changed : rhoAt Fidelity.spongeOracle a ≠ rhoAt o b)
    (light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai a) (other : (LightFork.game ajtai b.link.fold.key).Succeeds o b)
    (running : b.link.fold.input = a.link.fold.input) (fresh : b.link.fold.fresh = a.link.fold.fresh)
    (z : Terminal.Witness (logicalWidth := lw) (publicFits := fits))
    (opens : (semantics ajtai).commit z = a.link.fold.fresh.commitments ⟨0,by decide⟩)
    (short : (semantics ajtai).normBounded 2 z)
    (rows : (semantics ajtai).ccsSatisfied (freshStatement a.link.fold.key.relation a.link.fold.fresh).constraintSystem z)
    (evals : (semantics ajtai).evaluations (a.link.fold.key.system ajtai)
      (runningFromFreshAt ajtai b (o (rhoAddress b)) z) a.link.fold.input.point = #[a.link.fold.input.evaluations]) :
    let candidate := freshFromPair ajtai a b o changed
    WalkExtracted ajtai a (runningFromFresh ajtai a candidate, candidate) ∨
      ∃ kernel : Binding.ShortKernelVector ajtai ((a.bound + 128) + (b.bound + 128)),
        kernel.vector = fun i => ZMod.valMinAbs (n := fieldModulus)
          (runningFromFresh ajtai a z i - runningFromFreshAt ajtai b (o (rhoAddress b)) z i) := by
  intro candidate
  let x := runningFromFresh ajtai a z
  let y := runningFromFreshAt ajtai b (o (rhoAddress b)) z
  by_cases same : x = y
  · left
    apply (pair_extract_iff ajtai a b o changed light accepted other running fresh).mpr
    have eq := freshFromPair_of_common_running ajtai a b o changed z same
    rw [eq]
    refine ⟨short,rows,?_⟩
    change (semantics ajtai).evaluations _ x _ = _
    rw [same]
    exact evals
  · right
    have xOp := peeled_opening ajtai (light_succeeds_deployed ajtai a light accepted) z opens short
    have yOp := peeled_opening ajtai other z (fresh ▸ opens) short
    have starts : b.link.start.1 = a.link.start.1 := other.2.2.1.symm.trans (running.trans accepted.2.1)
    have eq : Commitment.commit ajtai x = Commitment.commit ajtai y :=
      xOp.1.trans ((congrArg (fun s => s.commitment) starts.symm).trans yOp.1.symm)
    exact ⟨kernelOfOpenings ajtai x y same xOp.2 yOp.2 eq, rfl⟩

private theorem back_bound (v : Visit lw fits) (answer : Answer lw fits) (j : Nat)
    (prev : ∀ k, v.bounds k ≤ 16384 + j * 128) (k : Fin 2) :
    (back ajtai keys exports v answer).bounds k ≤ 16384 + (j+1)*128 := by
  rcases v with ⟨st,p,bounds⟩
  cases p with
  | bottom => exact (prev k).trans (by omega)
  | recursive payload =>
    dsimp only [back]
    split
    · dsimp only
      by_cases h : k = circuitOf (exports.last payload).input.priorPc
      · subst k
        rw [Function.update_self]
        cases HyperNova.Construction2.BoundedDepth.circuitStep (circuitOf payload.pc) with
        | refresh => change 16384 ≤ _; omega
        | light =>
          change bounds _ + 128 ≤ _
          have h := prev (circuitOf (exports.last payload).input.priorPc)
          dsimp only at h
          omega
      · rw [Function.update_of_ne h]
        exact (prev k).trans (by omega)
    · exact (prev k).trans (by omega)

theorem target_bound {s : Nat → Sample w lw fits} (path : Path input s) (j : Nat) {a : WalkAttempt lw fits}
    (hit : target ajtai keys exports (s j) = some a) : a.bound ≤ 16384 + j * 128 := by
  have stage (n : Nat) : ∀ k, (cursor ajtai keys exports (s n)).bounds k ≤ 16384 + n * 128 := by
    induction n with
    | zero => rw [path.origin]; intro k; exact Nat.le_refl _
    | succ n ih =>
      obtain ⟨z,h⟩ := path.next n
      rw [h,cursor_advance]
      exact back_bound ajtai keys exports _ _ n ih
  obtain ⟨found,_⟩ := Option.filter_eq_some_iff.mp hit
  generalize hv : cursor ajtai keys exports (s j) = v at found
  have bound := stage j
  rw [hv] at bound
  rcases v with ⟨st,p,bounds⟩
  cases p with
  | bottom => contradiction
  | recursive payload =>
    unfold attemptOf at found
    dsimp only at found
    split at found
    · cases found
      exact bound _
    · contradiction

open Nebula Lifecycle.Nebula Lifecycle.Nebula.EndToEnd

theorem memory_first {p : Plan} (app : PortApp p.toGeometry)
    (sample : MemoryStatement app.width × IvcSecurity.Output lw fits) (valid : p.Valid)
    (keysShaped : ∀ k, (keys k).digest.length = 4) (program : exports.program = MemoryApp.program p.toGeometry app)
    (control : AppState → AppWitness → Fin 2) (light : LightVisit.Light (initial sample.2)) :
    let s := semanticWalk ajtai keys exports sample
    let x := experiment app ajtai keys exports
    let d := p.sMax * p.n
    x.Bad app (Checked app ajtai keys (step := step) control) (s d) →
      (∃ j < d, FirstCollision ajtai keys exports s j ∨ (Clear ajtai keys exports s j ∧
        j < sample.2.1.iteration - 1 ∧ InvalidAt ajtai keys exports s j)) ∨
      (Clear ajtai keys exports s d ∧
        (x.StateLinkCollision app (s d) ∨ x.ChainCollision app (s d) ∨ x.Unbalanced app (s d))) := by
  intro s x d bad
  rcases checked_first ajtai keys exports app (semantic_path ajtai keys exports sample) valid keysShaped
    program control light bad with ⟨j,h,coll | loss⟩ | memory
  · exact Or.inl ⟨j,h,Or.inl coll⟩
  · exact Or.inl ⟨j,h,Or.inr (semantic_loss ajtai keys exports sample j loss)⟩
  · exact Or.inr memory

theorem matched_kernel_bound {s : Nat → Sample w lw fits} (path : Path input s)
    {j limit : Nat} {a b : WalkAttempt lw fits} (hit : target ajtai keys exports (s j) = some a)
    (live : j < limit) (matched : b.bound ≤ a.bound) :
    (a.bound + 128) + (b.bound + 128) ≤ 2 * (16384 + limit * 128) := by
  have bound := target_bound ajtai keys exports input path j hit
  omega

end NightstreamFPrime.Export.BoundedDepth.FirstBadFold
