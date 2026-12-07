import ProtogaLattice.Proofs.History.Extraction.Adaptive.HistorySelection
import ProtogaLattice.Proofs.Compiler.Lane.Block

/-!
# Private-advice source executions for the v1 history experiment

HyperNova Definition 12 and Lemma 18. For a program compiled by
`LaneBlockCompiler.block`, each valid block witness recovers advice for one
source evaluation, and each successful evaluation supplies a valid block witness.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SourceHistory

open Protocols.IVC CompilerModel
attribute [local instance] Circuit.fact_nonSquare_v1

def Executes (p : Source) : ℕ → State → State → Prop
  | 0, x, y => x = y
  | n+1, x, y => ∃ (advice : Fin p.val.advice → F) (next : State),
    p.val.eval x advice = some (List.ofFn next) ∧ Executes p n next y

theorem history_iff (a : Application) (p : Source) (same : a.block = LaneBlockCompiler.block p.val)
    (seed : List UInt8) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) :
    (∃ ws, (Extraction.history ws).Valid (a.lane seed).scheme (a.relation seed) c) ↔
      Executes p c.steps c.z0 c.zn := by
  obtain ⟨l,room,block,spans,fits⟩ := a
  change block = LaneBlockCompiler.block p.val at same
  subst block
  let a : Application := ⟨l,room,LaneBlockCompiler.block p.val,spans,fits⟩
  let S := (a.lane seed).scheme
  have runs (n : ℕ) (x y : State) :
      (∃ ws, ws.length = n ∧ S.ValidRun x ws ∧ ws.foldl S.step x = y) ↔ Executes p n x y := by
    induction n generalizing x with
    | zero =>
      constructor
      · rintro ⟨ws,len,_,last⟩
        cases List.length_eq_zero_iff.mp len
        exact last
      · intro eq
        exact ⟨[],rfl,trivial,eq⟩
    | succ n ih =>
      constructor
      · rintro ⟨ws,len,valid,last⟩
        cases ws with
        | nil => simp at len
        | cons w rest =>
          obtain ⟨step,more⟩ := valid
          exact ⟨LaneBlockCompiler.extract p.val w,S.step x w,LaneBlockCompiler.extract_sound p x w step,
            (ih (S.step x w)).mp ⟨rest,by simpa using len,more,last⟩⟩
      · rintro ⟨advice,next,eval,more⟩
        let trace : Trace := ⟨p,x,next,advice⟩
        let w : (a.lane seed).types.Witness := LaneBlockCompiler.write trace
        obtain ⟨valid,step⟩ := LaneBlockCompiler.write_complete trace eval
        change S.step x w = next at step
        obtain ⟨rest,len,tail,last⟩ := (ih next).mpr more
        refine ⟨w :: rest,congrArg Nat.succ len,⟨valid,step ▸ tail⟩,?_⟩
        change rest.foldl S.step (S.step x w) = y
        rwa [step]
  exact runs c.steps c.z0 c.zn

theorem unattainable_iff (a : Application) (p : Source) (same : a.block = LaneBlockCompiler.block p.val)
    (seed : List UInt8) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (depth : ℕ) (wire : Wire) (raw : List Bool) (decoded : (wire.statement seed).decode raw = some ⟨a,c⟩) :
    HistorySelection.unattainable depth wire seed raw ↔
      c.steps ≤ depth ∧ (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧
      ¬ Executes p c.steps c.z0 c.zn := by
  constructor
  · rintro ⟨b,d,read,within,ok,missing⟩
    cases Option.some.inj (decoded.symm.trans read)
    exact ⟨within,ok,fun run => missing ((history_iff a p same seed c).mpr run)⟩
  · rintro ⟨within,ok,missing⟩
    exact ⟨a,c,decoded,within,ok,fun ws => missing ((history_iff a p same seed c).mp ws)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SourceHistory
