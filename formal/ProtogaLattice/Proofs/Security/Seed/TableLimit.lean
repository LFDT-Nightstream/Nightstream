import ProtogaLattice.Proofs.Security.StateHash.Framing.KeyCoverage
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Chain
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupEvidenceLimit

/-!
# Primitive hardness at the finite-table history budget

DR-018 A2 and A3 use a 256-bit public seed. The history reporter charges every prefix
over a three-symbol alphabet. A table indexed by the binary seed fits within that control
budget even when each row stores a complete v1 Module-SIS vector.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeedTableLimit

open Protocols.IVC OutputSupport FiniteStageAdvance FoldProjectionMachine

set_option maxRecDepth 5000 in
theorem ternary_prefixes (n : ℕ) (room : 256 ≤ n) :
    3^256 ≤ Fintype.card (TapeTable.Prefix n) := by
  let embed (s : Fin 256 → Option Bool) : TapeTable.Prefix n := ⟨List.ofFn s, by simpa using room⟩
  have inj : Function.Injective embed := fun _ _ h => List.ofFn_injective (congrArg Subtype.val h)
  simpa only [Fintype.card_fun,Fintype.card_option,Fintype.card_bool,Fintype.card_fin] using Fintype.card_le_of_injective embed inj

set_option exponentiation.threshold 258 in
theorem room (depth : ℕ) (wire : Wire) (attack : MachineProfile) :
    let p := TerminalReduction.jointProfile depth wire attack
    (boundedProfile 256 2147483648).control ≤ (profileWithTape p p.tape).control := by
  let n := 256 + 1 + attack.tape.eval 256 + 0 + 1
  have large := ternary_prefixes n (by dsimp [n]; omega)
  have scaled : Fintype.card (TapeTable.Prefix n) ≤
      (TerminalReduction.bound depth wire attack + 5) * Fintype.card (TapeTable.Prefix n) :=
    Nat.le_mul_of_pos_left _ (by omega)
  have count := FiniteStageChain.prefix_count 256
  have fits : 10+(2147483648+5)*(2^257-1) ≤ 3^256 := by decide
  change 10+(2147483648+5)*Fintype.card (Prefix 256) ≤
    2*(11+(TerminalReduction.bound depth wire attack+5)*Fintype.card (TapeTable.Prefix n))+6
  rw [show Fintype.card (Prefix 256) = 2^257-1 by omega]
  omega

theorem floor (p : MachineProfile) (m : ℕ) (event : List UInt8 → List Bool → Prop) (δ : ℚ)
    (size : (boundedProfile 256 m).control ≤ p.control) (time : ∀ n, n+1 ≤ p.time.eval n)
    (rows : ∀ z : Seed, ∃ out, out.length ≤ m ∧ event (List.ofFn z) out)
    (hard : BoundedSuccess event p δ) : 1 ≤ δ := by
  classical
  choose output width valid using rows
  let t (x : Prefix 256) : List Bool :=
    if h : ∃ z : Seed, seedBits (List.ofFn z) = x.val then output h.choose else []
  have bounded (x : Prefix 256) : (t x).length ≤ m := by
    dsimp [t]; split
    · exact width _
    · exact Nat.zero_le _
  let A : Run (fun _ => 0) := fun x _ => t (take 256 x)
  obtain ⟨_,cert,cost⟩ := table_admitted t
  have admitted : p.Admits (fun _ => 0) A := by
    refine ⟨fun _ => Nat.zero_le _,⟨{cert with expected := ?_},cost.trans ((control_bound t m bounded).trans size)⟩⟩
    intro x
    apply (cert.expected x).trans
    simpa only [FiniteStageAdvance.profile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_one,pow_zero,mul_one] using time x.length
  have atSeed (z : Seed) (r : Fin 0 → Bool) : event (List.ofFn z) (A (seedBits (List.ofFn z)) r) := by
    let x := take 256 (seedBits (List.ofFn z))
    have eqn : x.val = seedBits (List.ofFn z) := List.take_of_length_le (by simp [seedBits_length])
    have hit : ∃ y : Seed, seedBits (List.ofFn y) = x.val := ⟨z,eqn.symm⟩
    change event _ (t x)
    simp only [t,dite_eq_left hit,FixedSetupEvidenceLimit.public_injective (hit.choose_spec.trans eqn),valid]
  have all (z : Seed) : (Finset.univ.filter fun r : Fin 0 → Bool => event (List.ofFn z)
      (A (seedBits (List.ofFn z)) r)) = Finset.univ := Finset.filter_true_of_mem fun r _ => atSeed z r
  have one : evidenceChance 32 A event = 1 := by
    simp only [evidenceChance,all,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,
      pow_zero,Nat.cast_one,div_one,Finset.sum_const,nsmul_eq_mul,mul_one]
    exact div_self (by positivity)
  exact one.symm.le.trans (hard _ A admitted)

theorem primitive_limits (depth : ℕ) (wire : Wire) (attack : MachineProfile) (a : Application) (δhash δsis : ℚ) :
    let p := TerminalReduction.jointProfile depth wire attack
    let q := profileWithTape p p.tape
    (BoundedSuccess FramedStateHash.keyedStructuredCollision q δhash → 1 ≤ δhash) ∧
    (BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) q δsis → 1 ≤ δsis) := by
  intro p q
  have bound := room depth wire attack
  have time (n : ℕ) : n+1 ≤ q.time.eval n :=
    (Nat.le_succ _).trans ((FramedStateHash.projected_constant_budget depth wire attack).2 n)
  constructor
  · apply floor q 2147483648 _ δhash bound time
    intro z
    obtain ⟨raw,h,law⟩ := FramedHashKeyCoverage.payload_for_key a ((a.scheme (List.ofFn z)).key)
    exact ⟨raw,by omega,(law _).mpr ⟨a,rfl⟩⟩
  · apply floor q 2147483648 _ δsis bound time
    intro z
    obtain ⟨v,valid⟩ := SeededKernelCoverage.exists_for_seed z
    exact ⟨seedBits (RqC.encodeVec v),by rw [seedBits_length,RqC.length_encodeVec]; decide,
      v,vectorRoundtrip (by decide) v,valid⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeedTableLimit
