import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.BlockComplete
import ProtogaLattice.Proofs.Nebula.Circuit.WholeRun.HonestStep

/-!
# A block of `n` honest whole-run calls

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. `RunBlock.honest_block`
chains `n` calls that `WholeRun.invoke` accepts in turn, each with one application step: their step
words (`RunApp.complete`), assembled into block words (`RunBlock.assemble`), are the words of a block
witness whose rows hold from the state digest of the first carry, with the last carry's state digest
the block's next state, and the witness reads as the `n` calls.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun.RunBlock

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Call RunStep)
open Fin.CommRing

/-- Steps that each read as one call, each from the words the one before it ends at, read in turn
as the calls. -/
theorem chain_calls {σ W D : Type} (f : ℕ → RunStep σ W D) (call : ℕ → Call σ D) (state : ℕ → σ)
    (words : ℕ → W) :
    ∀ m, (∀ k ≤ m, f k = ⟨state k, words k, [call k], state (k + 1), words (k + 1)⟩) →
      RunStep.chain f m = ⟨state 0, words 0, (List.range (m + 1)).map call, state (m + 1),
        words (m + 1)⟩
  | 0, each => each 0 le_rfl
  | m + 1, each => by
    show (RunStep.chain f m).append (f (m + 1)) = _
    rw [chain_calls f call state words m fun k hk => each k (by omega), each (m + 1) le_rfl]
    show (⟨state 0, words 0, (List.range (m + 1)).map call ++ [call (m + 1)], state (m + 1 + 1),
      words (m + 1 + 1)⟩ : RunStep σ W D) = _
    rw [show List.range (m + 1 + 1) = List.range (m + 1) ++ [m + 1] from List.range_succ,
      List.map_append]
    rfl

theorem ofFn_getD (zs : List F) (length : zs.length = 4) :
    List.ofFn (fun j : Fin 4 => zs.getD j 0) = zs :=
  List.ext_getElem (by rw [List.length_ofFn, length]) fun i _ h => by
    rw [List.getElem_ofFn, List.getD_eq_getElem _ _ h]

variable {p : Geometry} {app : PortApp p} {n : ℕ}

/-- Completeness of the whole-run block: `n ≥ 1` calls that `WholeRun.invoke` accepts in turn from
carries whose index and segment are below `q`, each with one application step on its ports to the next state,
have a block witness whose rows hold from the state digest of the first state and carry; the
block's next state is the state digest of the last state and carry, and the witness reads as the
`n` calls. -/
theorem honest_block (valid : p.FieldValid) (hn : 0 < n) {carry : ℕ → RunCarry}
    {state : ℕ → app.State} {call : ℕ → Call app.State Digest}
    (idx : ∀ k < n, (carry k).idx < fieldModulus)
    (segment : ∀ k < n, (carry k).segment < fieldModulus)
    (accepts : ∀ k < n,
      Protocols.Memory.WholeRun.invoke (setup p) (carry k) (call k) = some (carry (k + 1)))
    (next : ∀ k < n, (call k).next = state (k + 1))
    (step : ∀ k < n, app.model.Step (state k) (call k).toInvocation.ports (state (k + 1))) :
    ∃ ω, (block p app n).valid ((blockBinding p app).digest (state 0) (runVector (carry 0))) ω ∧
      (block p app n).step ((blockBinding p app).digest (state 0) (runVector (carry 0))) ω =
        (blockBinding p app).digest (state n) (runVector (carry n)) ∧
      blockRead p app n ω =
        ⟨state 0, runVector (carry 0), (List.range n).map call, state n, runVector (carry n)⟩ := by
  have each : ∀ k, ∃ w : List F, k < n → w.length = RunWords.count p app.toAppShape ∧
      RunApp.valid p app (runStateWords (List.ofFn (state k)) (List.ofFn (runVector (carry k)))) w ∧
      RunApp.step p app (runStateWords (List.ofFn (state k)) (List.ofFn (runVector (carry k)))) w =
        runStateWords (List.ofFn (state (k + 1))) (List.ofFn (runVector (carry (k + 1)))) ∧
      RunApp.read p app w = ⟨state k, runVector (carry k), [call k], state (k + 1),
        runVector (carry (k + 1))⟩ := by
    intro k
    by_cases hk : k < n
    · have stepped : app.model.Step (state k) (call k).toInvocation.ports (call k).next := by
        rw [next k hk]
        exact step k hk
      obtain ⟨w, h⟩ := RunApp.complete valid (idx k hk) (segment k hk) (accepts k hk) stepped
      rw [next k hk] at h
      exact ⟨w, fun _ => h⟩
    · exact ⟨[], fun h => absurd h hk⟩
  choose wit hwit using each
  have stepAny : ∀ (input : List F) k, k < n → RunApp.step p app input (wit k) =
      runStateWords (List.ofFn (state (k + 1))) (List.ofFn (runVector (carry (k + 1)))) :=
    fun _ k hk => (hwit k hk).2.2.1
  have link : ∀ k, k + 1 ≤ n - 1 →
      (∀ i < 28, MemoryApp.wordOf (wit (k + 1)) (RunWords.carryIn i) =
        MemoryApp.wordOf (wit k) (RunWords.carryOut i)) ∧
      ∀ i < app.width, MemoryApp.wordOf (wit (k + 1)) (RunWords.appIn p i) =
        MemoryApp.wordOf (wit k) (RunWords.appOut p app.toAppShape i) := by
    intro k hk
    have carryOut := congrArg RunStep.carryOut (hwit k (by omega)).2.2.2
    have carryIn := congrArg RunStep.carryIn (hwit (k + 1) (by omega)).2.2.2
    have appOut := congrArg RunStep.appOut (hwit k (by omega)).2.2.2
    have appIn := congrArg RunStep.appIn (hwit (k + 1) (by omega)).2.2.2
    change RunView.runOut (RunApp.decode p app (wit k)) = _ at carryOut
    change RunView.runIn (RunApp.decode p app (wit (k + 1))) = _ at carryIn
    change (RunApp.decode p app (wit k)).appOut = _ at appOut
    change (RunApp.decode p app (wit (k + 1))).appIn = _ at appIn
    rw [RunApp.runOut_eq] at carryOut
    rw [RunApp.runIn_eq] at carryIn
    rw [RunApp.appOut_eq] at appOut
    rw [RunApp.appIn_eq] at appIn
    exact ⟨fun i hi => congrFun (carryIn.trans carryOut.symm) ⟨i, hi⟩,
      fun i hi => congrFun (appIn.trans appOut.symm) ⟨i, hi⟩⟩
  have stepOf_eq : ∀ k ≤ n - 1, stepOf p app n (assemble p app n wit) k = wit k := fun k hk =>
    stepOf_assemble p app n wit (fun k hk => (hwit k (by omega)).1) link hk
  have opens : List.ofFn ((blockBinding p app).digest (state 0) (runVector (carry 0))) =
      runStateWords (List.ofFn (state 0)) (List.ofFn (runVector (carry 0))) :=
    ofFn_getD _ (runStateWords_length _ _)
  obtain ⟨blockValid, words_eq, blockStep⟩ := block_complete p app n hn
    ((blockBinding p app).digest (state 0) (runVector (carry 0)))
    (ws := assemble p app n wit) List.length_ofFn fun k hk => by
      rw [stepOf_eq k (by omega)]
      cases k with
      | zero =>
        show RunApp.valid p app (List.ofFn _) _
        rw [opens]
        exact (hwit 0 hn).2.1
      | succ k =>
        show RunApp.valid p app (RunApp.step p app [] (stepOf p app n (assemble p app n wit) k)) _
        rw [stepOf_eq k (by omega), stepAny _ k (by omega)]
        exact (hwit (k + 1) hk).2.1
  have last : n - 1 + 1 = n := Nat.sub_add_cancel hn
  refine ⟨_, blockValid, funext fun j => ?_, ?_⟩
  · rw [blockStep j, stepOf_eq _ le_rfl]
    rw [stepAny _ _ (by omega), last]
    rfl
  · have chain := chain_calls (fun k => RunApp.read p app (stepWords p app n
      (blockWitness p app n ((blockBinding p app).digest (state 0) (runVector (carry 0)))
        (assemble p app n wit)) k)) call state (fun k => runVector (carry k)) (n - 1)
      fun k hk => by
        show RunApp.read p app (stepOf p app n (words p app n _) k) = _
        rw [words_eq, stepOf_eq k hk]
        exact (hwit k (by omega)).2.2.2
    rw [last] at chain
    exact chain

end ProtogaLattice.Exec.Memory.WholeRun.RunBlock
