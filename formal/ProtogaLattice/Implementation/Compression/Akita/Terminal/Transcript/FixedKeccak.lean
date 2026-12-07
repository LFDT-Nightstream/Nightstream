import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Grinding

/-!
# A public fixed Keccak permutation and a uniformly sampled permutation
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFixedKeccak

open AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding RoK Equiv Finset

theorem one_reply {S : Type*} [Fintype S] [DecidableEq S] (x y : S) :
    Fintype.card S * Nat.card {p : Perm S // p x = y} = Nat.card (Perm S) := by
  have ok : Agrees (Equiv.swap x y) [(x,y)] := by simp [Agrees]
  have mass := card_agrees ok
  classical
  simp only [Agrees,List.mem_singleton,forall_eq,dom,List.map_cons,List.map_nil,List.toFinset_cons,
    List.toFinset_nil,insert_empty_eq,card_singleton] at mass
  rw [Nat.card_eq_fintype_card,Fintype.card_subtype,mass,Nat.card_eq_fintype_card,Fintype.card_perm]
  exact Nat.mul_factorial_pred (Fintype.card_pos_iff.mpr ⟨x⟩).ne'

def zeroState := Array.replicate 25 (0 : UInt64)

def native (a : Array UInt64) := stateBytes (Keccak.keccakF a)

def probe : OracleComp (Array UInt64) State Bool :=
  .query zeroState fun answer => .pure (decide (answer = native zeroState))

set_option exponentiation.threshold 1600 in
set_option maxRecDepth 8192 in
theorem fixed_probe :
    probe.QueryBound 1 ∧ probe.run native = true ∧
      2^1600 * Nat.card {p : World // probe.run (fun a => p (stateBytes a)) = true} = Nat.card World := by
  refine ⟨.query fun _ => .pure _ _,?_,?_⟩
  · simp [probe,OracleComp.run]
  · simp only [probe,OracleComp.run,decide_eq_true_eq]
    simpa only [state_dimensions.2] using one_reply (stateBytes zeroState) (native zeroState)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFixedKeccak
