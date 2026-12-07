import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Constant
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Chain

/-!
# Seed-prefix storage and the v1 Module-SIS advantage

DR-011 and DR-018 A3. One short solution is stored for each byte prefix.
The table guarantees success on the seed extending that prefix with zeros.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededPrefixLimit

open Protocols.IVC OutputSupport FiniteStageAdvance SeededKernelConstant

attribute [local irreducible] deriveKey

def padded {n : ℕ} (h : n ≤ 32) (x : Fin n → UInt8) : Seed :=
  let xs := List.ofFn x ++ List.replicate (32-n) 0
  fun i => xs[i.val]'(by simp [xs,Nat.add_sub_of_le h])

theorem padded_list {n : ℕ} (h : n ≤ 32) (x : Fin n → UInt8) :
    List.ofFn (padded h x) = List.ofFn x ++ List.replicate (32-n) 0 := by
  apply List.ext_getElem
  · simp [Nat.add_sub_of_le h]
  · intro i hi hj
    rw [List.getElem_ofFn]
    rfl

theorem padded_bits {n : ℕ} (h : n ≤ 32) (x : Fin n → UInt8) :
    (take (8*n) (seedBits (List.ofFn (padded h x)))).val = seedBits (List.ofFn x) := by
  rw [padded_list, take,seedBits,List.flatMap_append]
  apply List.take_left'
  change (seedBits (List.ofFn x)).length = _
  rw [seedBits_length,List.length_ofFn,Nat.mul_comm]

noncomputable def entries (app : Encoding Application) (a : Application) {n : ℕ} (h : n ≤ 32)
    (p : Prefix (8*n)) : List Bool :=
  if ok : ∃ x : Fin n → UInt8, seedBits (List.ofFn x) = p.val then
    output app a (SeededKernelCoverage.exists_for_seed (padded h ok.choose)).choose else []

noncomputable def budget (m n : ℕ) : MachineProfile := ⟨10+(m+5)*(2^(8*n+1)-1),0,Polynomial.X+1⟩

set_option maxRecDepth 5000 in
theorem bound (base : Wire) (app : Encoding Application) (a : Application) (n : ℕ) (h : n ≤ 32) (δ : ℚ)
    (hard : BoundedSuccess (solutionWins (FramedMSIS.wire base app)) (budget (width app a) n) δ) :
    (256 : ℚ)^n / 2^256 ≤ δ := by
  classical
  let t := entries app a h
  let A : Run (fun _ => 0) := fun xs _ => t (take (8*n) xs)
  have charge := table_admitted t
  have room := control_bound t (width app a) (by
    intro p
    dsimp [t,entries]
    split
    · exact (length_output ..).le
    · exact Nat.zero_le _)
  have count := FiniteStageChain.prefix_count (8*n)
  have control : controlSize (machine t) ≤ (budget (width app a) n).control := by
    rw [show Fintype.card (Prefix (8*n)) = 2^(8*n+1)-1 by omega] at room
    exact room
  obtain ⟨tapes,cert,fit⟩ := charge
  have upper := hard _ A ⟨tapes,cert,fit.trans control⟩
  let win (z : Seed) := solutionWins (FramedMSIS.wire base app) (List.ofFn z) (t (take (8*n) (seedBits (List.ofFn z))))
  have success (x : Fin n → UInt8) : win (padded h x) := by
    let p := take (8*n) (seedBits (List.ofFn (padded h x)))
    have ok : ∃ y : Fin n → UInt8, seedBits (List.ofFn y) = p.val := ⟨x,(padded_bits h x).symm⟩
    have eqn := congrArg readOctets (ok.choose_spec.trans (padded_bits h x))
    rw [readOctets_seedBits,readOctets_seedBits] at eqn
    have same := List.ofFn_injective (Option.some.inj eqn)
    change solutionWins _ _ (entries app a h p)
    unfold entries
    rw [dite_eq_left ok]
    apply (wins_iff base app a _ _).mpr
    exact same ▸ (SeededKernelCoverage.exists_for_seed (padded h ok.choose)).choose_spec
  let good := Finset.univ.filter win
  have sized : Fintype.card (Fin n → UInt8) ≤ good.card := by
    apply (Fintype.card_le_of_injective (fun x => (⟨padded h x, Finset.mem_filter.mpr ⟨Finset.mem_univ _,success x⟩⟩ : good)) ?_).trans_eq (Fintype.card_coe good)
    intro x y eq
    have same := congrArg (fun z : good => (take (8*n) (seedBits (List.ofFn z.val))).val) eq
    change (take _ (seedBits (List.ofFn (padded h x)))).val = (take _ (seedBits (List.ofFn (padded h y)))).val at same
    rw [padded_bits,padded_bits] at same
    have same' := congrArg readOctets same
    simpa [readOctets_seedBits] using same'
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp,fun y => ⟨UInt8.ofFin y,rfl⟩⟩)
  rw [Fintype.card_fun,Fintype.card_fin,bytes] at sized
  have mass : evidenceChance 32 A (solutionWins (FramedMSIS.wire base app)) = (good.card : ℚ) / 2^256 := by
    simp only [evidenceChance,A,pow_zero,div_one]
    change (∑ z : Seed, ((Finset.univ.filter (fun _ : Fin 0 → Bool => win z)).card : ℚ)) / _ = _
    have row (z : Seed) : ((Finset.univ.filter (fun _ : Fin 0 → Bool => win z)).card : ℚ) =
        if win z then 1 else 0 := by
      by_cases w : win z <;> simp [w]
    simp only [row,Finset.sum_boole,good]
    rw [show Fintype.card (Fin 32 → UInt8) = 2^256 from SeededKernelCoverage.seedCount]
    norm_num
  rw [mass] at upper
  exact (div_le_div_of_nonneg_right (by exact_mod_cast sized) (by positivity)).trans upper

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededPrefixLimit
