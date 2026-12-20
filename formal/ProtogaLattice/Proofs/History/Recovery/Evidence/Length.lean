import ProtogaLattice.Spec.Security.ModuleSIS.FramedMSIS
import ProtogaLattice.Proofs.Cost.SeededWork
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Output-length bounds for finite-time adversaries in DR-018 evidence games
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Protocols.IVC

theorem seedBits_length (seed : List UInt8) : (seedBits seed).length = seed.length * 8 := by
  simp [seedBits, List.length_flatMap]

def meanOutputBudget (p : MachineProfile) (n : ℕ) : ℕ :=
  p.control * p.time.eval n

theorem output_sum_le {bits : ℕ → ℕ} {A : Run bits} {p : MachineProfile}
    (admitted : p.Admits bits A) (x : List Bool) :
    ∑ r, (A x r).length ≤ meanOutputBudget p x.length * 2 ^ bits x.length := by
  obtain ⟨_, cert, cost⟩ := admitted
  have each (r : Fin (bits x.length) → Bool) : (A x r).length ≤ p.control * cert.steps x r := by
    obtain ⟨run⟩ := cert.computes x r
    have size := binary_output_length_le cert.machine run
    simpa [Nat.mul_comm] using size.trans (Nat.mul_le_mul_left _ cost)
  refine (Finset.sum_le_sum fun r _ => each r).trans ?_
  rw [meanOutputBudget, ← Finset.mul_sum, Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ (cert.expected x)

theorem evidence_of_output_capacity (wins : List UInt8 → List Bool → Prop) (width : ℕ)
    (positive : 0 < width) (size : ∀ seed out, wins seed out → width ≤ out.length)
    {bits : ℕ → ℕ} (A : Run bits) (limit : ℕ)
    (capacity : ∀ x : List Bool, x.length = 256 → ∑ r, (A x r).length ≤ limit * 2 ^ bits x.length) :
    evidenceChance 32 A wins ≤ (limit : ℚ) / width := by
  classical
  let bound : ℚ := (limit : ℚ) / width
  have each (z : Fin 32 → UInt8) :
      let seed := List.ofFn z
      let x := seedBits seed
      ((Finset.univ.filter fun r => wins seed (A x r)).card : ℚ) / 2 ^ bits x.length ≤ bound := by
    let seed := List.ofFn z
    let x := seedBits seed
    let good := Finset.univ.filter fun r => wins seed (A x r)
    have len : x.length = 256 := by simp [x, seed, seedBits_length]
    have total : good.card * width ≤ ∑ r, (A x r).length := calc
      _ = ∑ _ ∈ good, width := by simp
      _ ≤ ∑ r ∈ good, (A x r).length := Finset.sum_le_sum fun r hr => size seed _ (Finset.mem_filter.mp hr).2
      _ ≤ _ := Finset.sum_le_univ_sum_of_nonneg fun _ => Nat.zero_le _
    have h := total.trans (capacity x len)
    change (good.card : ℚ) / 2 ^ bits x.length ≤ (limit : ℚ) / width
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    exact_mod_cast h
  change (∑ z : Fin 32 → UInt8, _) / _ ≤ bound
  apply (div_le_iff₀ (by positivity)).mpr
  calc
    _ ≤ ∑ _ : Fin 32 → UInt8, bound := Finset.sum_le_sum fun z _ => each z
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]

theorem evidence_of_output_length (wins : List UInt8 → List Bool → Prop) (width : ℕ)
    (positive : 0 < width) (size : ∀ seed out, wins seed out → width ≤ out.length)
    (p : MachineProfile) : BoundedSuccess wins p ((meanOutputBudget p 256 : ℚ) / width) := by
  intro bits A adm
  apply evidence_of_output_capacity wins width positive size A
  intro x len
  exact (output_sum_le adm x).trans (le_of_eq (by rw [len]))

theorem seeded_solution_length (seed : List UInt8) (out : List Bool) (wins : keySolutionWins 17 (2^19) Params.v1.chainMSIS seed out) :
    out.length = 2^31 := by
  obtain ⟨v,read,_⟩ := wins
  obtain ⟨bytes,octets,decoded⟩ := Option.bind_eq_some_iff.mp read
  have eqBytes := (RqC.decodeVec_eq_some_iff (by decide) _ _).mp decoded
  rw [← seedBits_readOctets octets, ← eqBytes, seedBits_length, RqC.length_encodeVec]
  decide

theorem output_work_floor (wins : List UInt8 → List Bool → Prop) (width : ℕ)
    (positive : 0 < width) (size : ∀ seed out, wins seed out → width ≤ out.length)
    (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    (⨅ w : {w : ℕ // ∃ p, fits w p ∧ target * width ≤ (meanOutputBudget p 256 : ℚ)}, (w.val : ℕ∞)) ≤
      SeededWork.minimum wins fits target := by
  apply le_iInf
  rintro ⟨w,p,bits,A,allowed,admitted,hit⟩
  have bound := evidence_of_output_length wins width positive size p bits A admitted
  have capacity := (le_div_iff₀ (by exact_mod_cast positive)).mp (hit.trans bound)
  apply iInf_le_of_le ⟨w,p,allowed,capacity⟩
  exact le_rfl

theorem seeded_work_floor (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    (⨅ w : {w : ℕ // ∃ p, fits w p ∧ target * 2^31 ≤ (meanOutputBudget p 256 : ℚ)}, (w.val : ℕ∞)) ≤
      SeededWork.minimum (keySolutionWins 17 (2^19) Params.v1.chainMSIS) fits target :=
  output_work_floor _ (2^31) (by decide) (fun seed out valid => (seeded_solution_length seed out valid).ge) fits target

namespace FramedMSIS

theorem frame_length (h t : List Bool) :
    (FoldProjectionMachine.frame h t).length = 2 * h.length + 1 + t.length := by
  induction h with
  | nil => simp [FoldProjectionMachine.frame, Nat.add_comm]
  | cons b xs ih => simp only [FoldProjectionMachine.frame, List.length_cons, ih]; omega

theorem solution_length (base : Wire) (app : Encoding Application) (seed : List UInt8) (out : List Bool)
    (valid : solutionWins (wire base app) seed out) : 2147483649 ≤ out.length := by
  obtain ⟨a, v, read, _⟩ := valid
  rw [← (canonical seed app out ⟨a,v⟩).mp read, encode, encodeAt, frame_length, seedBits_length, RqC.length_encodeVec]
  omega

theorem output_budget (base : Wire) (app : Encoding Application) (p : MachineProfile) :
    BoundedSuccess (solutionWins (wire base app)) p ((meanOutputBudget p 256 : ℚ) / 2147483649) :=
  evidence_of_output_length _ 2147483649 (by decide) (solution_length base app) p

end FramedMSIS
end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
