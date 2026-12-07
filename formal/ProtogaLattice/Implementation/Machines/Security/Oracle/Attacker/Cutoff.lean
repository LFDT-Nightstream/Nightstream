import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Implementation.Machines.Bytecode.ClockedOutput

/-! # Finite cutoffs for every profile-admitted attacker on the deployed seed distribution -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AttackerCutoff

open Protocols.IVC
open scoped BigOperators

open Classical in
private theorem evidence_mean {bits : ℕ → ℕ} (A : Run bits) (event : List UInt8 → List Bool → Prop) :
    evidenceChance 32 A event = 𝔼 s : Fin 32 → UInt8, 𝔼 r,
      if event (List.ofFn s) (A (seedBits (List.ofFn s)) r) then (1:ℚ) else 0 := by
  simp only [evidenceChance,Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_fun,
    Fintype.card_fin,Fintype.card_bool,Nat.cast_pow,Nat.cast_ofNat]

def run {bits : ℕ → ℕ} (M : Turing.TM2ComputableAux (Option Bool) Bool) (fuel : ℕ) : Run bits :=
  fun x r => ClockedOutput.output M fuel (machineInput x (List.ofFn r))

private theorem mean_time {bits : ℕ → ℕ} {A : Run bits} {time : Polynomial ℕ}
    (S : ExpectedTime time bits A) (x : List Bool) : (𝔼 r, (S.steps x r:ℚ)) ≤ time.eval x.length := by
  rw [Fintype.expect_eq_sum_div_card,div_le_iff₀ (by positivity)]
  simpa only [Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,Nat.cast_pow,Nat.cast_ofNat,
    Nat.cast_sum,Nat.cast_mul] using (Nat.cast_le (α := ℚ)).mpr (S.expected x)

open Classical in
theorem replacement_loss {bits : ℕ → ℕ} {time : Polynomial ℕ} {A : Run bits}
    (S : ExpectedTime time bits A) (replacement : Run bits) (fuel : ℕ)
    (agrees : ∀ (s : Fin 32 → UInt8) r, let x := seedBits (List.ofFn s)
      S.steps x r ≤ fuel → replacement x r = A x r) (event : List UInt8 → List Bool → Prop) :
    |evidenceChance 32 A event - evidenceChance 32 replacement event| ≤
      ((time.eval 256 : ℕ) : ℚ)/(fuel+1) := by
  let indicator (B : Run bits) (s : Fin 32 → UInt8) (r : Fin (bits (seedBits (List.ofFn s)).length) → Bool) : ℚ :=
    if event (List.ofFn s) (B (seedBits (List.ofFn s)) r) then 1 else 0
  have point (s : Fin 32 → UInt8) (r) : |indicator A s r - indicator replacement s r| ≤
      (S.steps (seedBits (List.ofFn s)) r : ℚ)/(fuel+1) := by
    by_cases early : S.steps (seedBits (List.ofFn s)) r ≤ fuel
    · simp only [indicator,agrees s r early,sub_self,abs_zero]
      positivity
    · have enough : (1:ℚ) ≤ (S.steps (seedBits (List.ofFn s)) r : ℚ)/(fuel+1) := by
        rw [le_div_iff₀ (by positivity),one_mul]
        exact_mod_cast Nat.lt_of_not_ge early
      apply le_trans _ enough
      unfold indicator
      split_ifs <;> norm_num
  have rate (s : Fin 32 → UInt8) : (𝔼 r, (S.steps (seedBits (List.ofFn s)) r : ℚ)/(fuel+1)) ≤
      ((time.eval 256 : ℕ) : ℚ)/(fuel+1) := by
    simp only [div_eq_mul_inv,← Finset.expect_mul]
    apply mul_le_mul_of_nonneg_right _ (by positivity)
    simpa only [seedBits_length,List.length_ofFn] using mean_time S (seedBits (List.ofFn s))
  rw [evidence_mean,evidence_mean]
  change |(𝔼 s, 𝔼 r, indicator A s r) - (𝔼 s, 𝔼 r, indicator replacement s r)| ≤ _
  rw [← Finset.expect_sub_distrib]
  simp only [← Finset.expect_sub_distrib]
  apply abs_le.mpr
  constructor
  · have lower := Finset.expect_le_expect (s := Finset.univ) (fun s _ =>
      Finset.expect_le_expect (s := Finset.univ) (fun r _ => (abs_le.mp (point s r)).1))
    simp only [Finset.expect_neg_distrib] at lower
    refine le_trans ?_ lower
    apply neg_le_neg
    exact Finset.expect_le Finset.univ_nonempty (fun s _ => rate s)
  · have upper := Finset.expect_le_expect (s := Finset.univ) (fun s _ =>
      Finset.expect_le_expect (s := Finset.univ) (fun r _ => (abs_le.mp (point s r)).2))
    exact upper.trans (Finset.expect_le Finset.univ_nonempty (fun s _ => rate s))

open Classical in
theorem coverage (profile : MachineProfile) (bits : ℕ → ℕ) (A : Run bits) (admits : profile.Admits bits A) :
    ∃ S : ExpectedTime profile.time bits A, controlSize S.machine.tm ≤ profile.control ∧
      (∀ fuel, (ClockedOutput.profile profile.control fuel profile.tape).Admits bits (run S.machine fuel)) ∧
      (∀ event fuel, |evidenceChance 32 A event - evidenceChance 32 (run (bits := bits) S.machine fuel) event| ≤
        ((profile.time.eval 256 : ℕ) : ℚ)/(fuel+1)) ∧
      ∀ (seed : Fin 32 → UInt8) r,
        let x := seedBits (List.ofFn seed)
        run S.machine (profile.time.eval 256 * 2^bits 256) x r = A x r := by
  obtain ⟨tape,S,size⟩ := admits
  refine ⟨S,size,fun fuel => ClockedOutput.admits S.machine _ fuel _ bits size S.finiteAlphabet tape,?_,?_⟩
  · intro event fuel
    apply replacement_loss S
    intro seed r x early
    obtain ⟨h⟩ := S.computes x r
    exact ClockedOutput.agrees S.machine h early
  · intro seed r x
    obtain ⟨h⟩ := S.computes x r
    apply ClockedOutput.agrees S.machine h
    have cap := (Finset.single_le_sum (f := S.steps x) (fun _ _ => Nat.zero_le _) (Finset.mem_univ r)).trans (S.expected x)
    simpa only [x,seedBits_length,List.length_ofFn] using cap

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AttackerCutoff
