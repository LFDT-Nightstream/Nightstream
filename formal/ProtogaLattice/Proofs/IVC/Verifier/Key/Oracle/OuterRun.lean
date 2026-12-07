import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterCall
import ProtogaLattice.Spec.Security.ModuleSIS.Read

/-! # Physical execution of a terminating adaptive matrix-query run -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterRun

open Turing Protocols.IVC Params.ModuleSISWire KeyOracleOuterCall
open BytePipeline.BlockMap (Runs runs_join)

variable {n bits : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule n Q) (io query : Fin n) (start resume : Q)
    (P : TM2ComputableAux (Option Bool) Bool) (w : ℕ)
    (reply : List Bool → (Fin bits → Bool) → List Bool) (cost : List Bool → (Fin bits → Bool) → ℕ)


theorem execute
    (call : ∀ (p : Fin n → TapePair) heads (pool : List Bool), bits ≤ pool.length →
      (∃ a, queryStackPrefix (p query).2 = matrix a) →
      let s := queryStackPrefix (p query).2
      let r := solverCoinBlock bits pool
      let answer := reply s r
      ∃ t ≤ cost s r + replyTransferSteps (p query).1 ((p query).2.dropWhile Option.isSome).tail answer + 2,
        Runs (matrixMachine bits rule io query start resume P) (atState bits rule io query start resume P w (.inr false) p heads pool)
          (atState bits rule io query start resume P w (.inl resume) (Function.update p query ([],answer.map some))
            (fun _ => none) (pool.drop bits)) t)
    (fuel : ℕ) (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool) (pool log out)
    (enough : fuel * bits ≤ pool.length)
    (done : (playStacks rule io query resume reply fuel (s,p) pool log).1 = some out)
    (valid : ∀ e ∈ (playStacks rule io query resume reply fuel (s,p) pool log).2, ∃ a, e.1 = matrix a) :
    ∃ tapes last remaining t, queryStackPrefix (tapes io).2 = out ∧ t ≤ playCost rule query resume reply cost fuel (s,p) pool ∧
      Runs (matrixMachine bits rule io query start resume P) (atState bits rule io query start resume P w s p heads pool)
        (atState bits rule io query start resume P w (.inr true) tapes last remaining) t := by
  induction fuel generalizing s p heads pool log with
  | zero =>
    rcases s with q|(_|_) <;> simp [playStacks] at done
    exact ⟨p,heads,pool,0,done,le_rfl,rfl⟩
  | succ k ih =>
    rw [Nat.succ_mul] at enough
    rcases s with q|(_|_)
    · let after := outerStep rule q p
      obtain ⟨tapes,last,remaining,t,output,bound,ran⟩ := ih after.1 after.2 (fun i => tapeHead (p i))
        pool log (by omega) done valid
      exact ⟨tapes,last,remaining,_,output,Nat.add_le_add_left bound _,
        runs_join (matrixOrdinary bits rule io query start resume P w q p heads pool) ran⟩
    · let str := queryStackPrefix (p query).2
      let ans := reply str (solverCoinBlock bits pool)
      let next := Function.update p query ([],ans.map some)
      have mem := log_mem_playStacks rule io query resume reply k (.inl resume,next) (pool.drop bits)
        ((str,ans)::log) (List.mem_cons_self ..)
      obtain ⟨u,ub,step⟩ := call p heads pool (by omega) (valid _ mem)
      obtain ⟨tapes,last,remaining,t,output,bound,ran⟩ := ih (.inl resume) next (fun _ => none)
        (pool.drop bits) ((str,ans)::log) (by rw [List.length_drop]; omega) done valid
      exact ⟨tapes,last,remaining,_,output,Nat.add_le_add ub bound,runs_join step ran⟩
    · exact ⟨p,heads,pool,0,Option.some.inj done,le_rfl,rfl⟩

open AdaptiveFoldGame

def matrixCost (work : Params.ModuleSISGame.Input → (Fin bits → Bool) → ℕ)
    (str : List Bool) (r : Fin bits → Bool) := ((readMatrix str).map (fun x => work x.1 r)).getD 0

structure Realizes (profile : MachineProfile) (bits : ℕ) (rule : TapeRule n Q) (io query : Fin n) (start resume : Q)
    (encoded : List Bool → (Fin bits → Bool) → List Bool) (P : TM2ComputableAux (Option Bool) Bool)
    (work : Params.ModuleSISGame.Input → (Fin bits → Bool) → ℕ) : Prop where
  alphabet : ∀ k, Finite ((matrixMachine bits rule io query start resume P).Γ k)
  control : controlSize (matrixMachine bits rule io query start resume P) ≤
    KeyOracleOuterStep.controlBound n (Fintype.card Q) + (profile.control + 4*bits + 3473)
  mean : ∀ a, ∑ r, work a r ≤
    (KeyOracleUniformCall.meanBound profile bits + KeyOracleInvocation.overhead bits (matrix a).length)*2^bits
  run : ∀ (w : ℕ) (reply : List Bool → (Fin bits → Bool) → List Bool),
    (∀ a r, reply (matrix a) r = replyString w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) →
    ∀ fuel s p heads pool log out, fuel*bits ≤ List.length pool →
      (playStacks rule io query resume reply fuel (s,p) pool log).1 = some out →
      (∀ e ∈ (playStacks rule io query resume reply fuel (s,p) pool log).2, ∃ a, e.1 = matrix a) →
      ∃ tapes last remaining t, queryStackPrefix (tapes io).2 = out ∧
        t ≤ playCost rule query resume reply (matrixCost work) fuel (s,p) pool ∧
        Runs (matrixMachine bits rule io query start resume P) (atState bits rule io query start resume P w s p heads pool)
          (atState bits rule io query start resume P w (.inr true) tapes last remaining) t

theorem admitted (profile : MachineProfile) (encoded : List Bool → (Fin bits → Bool) → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P work, Realizes profile bits rule io query start resume encoded P work := by
  classical
  obtain ⟨P,finite,control,calls⟩ := KeyOracleTapeReturn.admittedReturn profile bits encoded admits
  choose work run mean using calls
  refine ⟨P,work,?_,?_,mean,?_⟩
  · rintro ((k|k)|k)
    · exact inferInstanceAs (Finite (Option Bool))
    · exact inferInstanceAs (Finite (Option Bool))
    · exact finite (.inl (.inr k))
  · exact (KeyOracleOuterCall.control ..).le.trans
      (Nat.add_le_add (KeyOracleOuterStep.control rule io start) control)
  intro w reply agrees
  apply execute rule io query start resume P w reply (matrixCost work)
  rintro p heads pool enough ⟨a,valid⟩
  obtain ⟨t,bound,ran⟩ := run a w (p query) pool valid enough
  dsimp only
  rw [valid,agrees]
  have parse : readMatrix (matrix a) = some (a,[]) := by simpa using matrix_tail a []
  exact ⟨t+2,Nat.add_le_add_right (by simpa [matrixCost,parse] using bound) 2,
    matrixOracle bits rule io query start resume P w p heads pool _ t ran⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterRun
