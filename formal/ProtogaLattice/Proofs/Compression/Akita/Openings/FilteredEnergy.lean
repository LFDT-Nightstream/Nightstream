import ProtogaLattice.Proofs.Compression.Akita.Frequency.Product
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.Energy

/-!
# Terminal energy bound from the frequency test on the decoded challenge
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFilteredEnergy

open AkitaFrequencyTable AkitaIntegerFrame AkitaFrequencyProduct AkitaTerminalEnergy
open AkitaRecursiveGroups AkitaTerminalCheck AkitaTerminalChallengeBounds AkitaRecursiveNorm
open ProtogaLattice.Math Finset

theorem sparse_dot (xs : Support) (w : Nat → ℤ) (inside : ∀ e ∈ xs, e.1 < 64) :
    ∑ i : Index, w i * coefficient xs i.val = (xs.map fun e => e.2*w e.1).sum := by
  induction xs with
  | nil => simp [coefficient]
  | cons e xs ih =>
    have step (i : Index) : coefficient (e::xs) i.val = (if i.val=e.1 then e.2 else 0) + coefficient xs i.val := by
      by_cases h : i.val=e.1 <;> simp [coefficient,h]
    let j : Index := ⟨e.1,inside e (List.mem_cons_self ..)⟩
    simp only [step,mul_add,sum_add_distrib,ih (fun _ h => inside _ (List.mem_cons_of_mem _ h)),List.map_cons,List.sum_cons]
    congr 1
    rw [sum_eq_single j]
    · simp [j,mul_comm]
    · intro i _ hi
      simp [show i.val ≠ e.1 from fun h => hi (Fin.ext h)]
    · simp

def accumulate (w : Nat → ℤ × ℤ) (s : ℤ × ℤ) (e : Nat × ℤ) :=
  (s.1+e.2*(w e.1).1,s.2+e.2*(w e.1).2)

theorem sample_sum (w : Nat → ℤ × ℤ) (xs : Support) (s : ℤ × ℤ) :
    xs.foldl (accumulate w) s = (s.1+(xs.map fun e => e.2*(w e.1).1).sum,
      s.2+(xs.map fun e => e.2*(w e.1).2).sum) := by
  induction xs generalizing s with
  | nil => simp
  | cons e xs ih => simp only [List.foldl_cons,ih,accumulate,List.map_cons,List.sum_cons,add_assoc]

theorem frequency_ok (xs : Support) (inside : ∀ e ∈ xs, e.1 < 64)
    (accepted : accepts (table 64) 18 xs = true) (k : Fin 32) :
    let c : Coordinates := fun i => coefficient xs i.val
    (applyMatrix frame c (k,false))^2+(applyMatrix frame c (k,true))^2 ≤ 18^2*P^2 := by
  have size : (table 64).roots.size = 128 := by decide +kernel
  have h := of_decide_eq_true (List.all_eq_true.mp accepted k.val (List.mem_range.mpr (by rw [size]; exact k.isLt)))
  simp only [size] at h
  let w := atRoot (table 64).roots k.val
  let z := xs.foldl (accumulate w) (0,0)
  have kept (t : ℤ) (ht : 0 ≤ t) (a b : ℤ) (bound : a^2+b^2+2*t*(a.natAbs+b.natAbs : Nat)+2*t^2 ≤ (18:ℤ)^2*2^96) :
      a^2+b^2 ≤ 18^2*P^2 := by
    change a^2+b^2 ≤ (18:ℤ)^2*2^96
    have nonneg : 0 ≤ 2*t*(a.natAbs+b.natAbs : Nat) := by positivity
    linarith [sq_nonneg t]
  have val : z.1^2+z.2^2 ≤ (18:ℤ)^2*P^2 := kept _ (by positivity) _ _ h
  dsimp only [z] at val
  rw [sample_sum] at val
  simp only [zero_add] at val
  change (∑ i : Index, (w i).1*coefficient xs i.val)^2 + (∑ i : Index, (w i).2*coefficient xs i.val)^2 ≤ _
  rw [sparse_dot xs (fun j => (w j).1) inside,sparse_dot xs (fun j => (w j).2) inside]
  exact val

def centered (x : Ring) (j : Index) : ℤ := (x.zcoeff j).valMinAbs

theorem centered_power (x : Ring) : power (centered x) = (energy x : ℤ) := by
  simp only [power,energy,magnitude,centered,cabs,Nat.cast_sum,Nat.cast_pow,Int.natCast_natAbs,sq_abs]

theorem dense_product_cast (xs : Support) (x : Ring) (k : Index) :
    ((AkitaFrequencyProduct.product (fun i => coefficient xs i.val) (centered x) k : ℤ) : ZMod Params.v1Modulus) =
      ((denseChallenge xs*x).zcoeff k) := by
  rw [← RqC.cf_toRq, RqC.toRq_mul,Nega.cf_mul_eq_sum_negaSign,RqC.cf_toRq,RqC.cf_toRq]
  simp only [AkitaFrequencyProduct.product,Int.cast_sum,Int.cast_mul,centered,ZMod.coe_valMinAbs,coefficient,denseChallenge,RqC.zcoeff_ofFn,toZ_ofInt]

theorem reduction_energy (xs : Support) (x : Ring) :
    (energy (denseChallenge xs*x) : ℤ) ≤ power (AkitaFrequencyProduct.product (fun i => coefficient xs i.val) (centered x)) := by
  unfold energy power
  rw [Nat.cast_sum]
  simp only [Nat.cast_pow]
  apply sum_le_sum
  intro k _
  have bound := cabs_le_natAbs (dense_product_cast xs x k)
  have sq := Nat.pow_le_pow_left bound 2
  have cast : ((magnitude (denseChallenge xs*x) k : ℤ)^2) ≤
      (((AkitaFrequencyProduct.product (fun i => coefficient xs i.val) (centered x) k).natAbs : ℤ)^2) := by exact_mod_cast sq
  simpa only [Int.natCast_natAbs,sq_abs] using cast

theorem filtered_mul (gram : GramBound) (cells : CellBound) (code : ℕ) (xs : Support)
    (parsed : candidate .selective64 code=some xs) (accepted : accepts (table 64) 18 xs=true) (x : Ring) :
    energy (denseChallenge xs*x) ≤ 20^2*energy x := by
  have mass := (AkitaSupportMass.coefficients_mass xs).trans (AkitaSupportMass.candidate_mass _ code xs parsed)
  have massInt : ∑ i : Index, |coefficient xs i.val| ≤ (53:ℤ) := by
    have cast : ((∑ i : Index, (coefficient xs i.val).natAbs : ℕ) : ℤ) ≤ 53 := by exact_mod_cast mass
    simpa only [Nat.cast_sum,Int.natCast_natAbs] using cast
  have bound := product_power gram cells (fun i => coefficient xs i.val) (centered x) massInt
    (frequency_ok xs (AkitaCandidateBounds.candidate_inside _ _ _ parsed) accepted)
  rw [centered_power] at bound
  exact_mod_cast (reduction_energy xs x).trans bound

theorem response_mul (gram : GramBound) (cells : CellBound) (row : Nat × Nat) (p : Prepared) (r : Response)
    (ok : readResponse row p = some r) (k : Fin 5) (x : Ring) :
    energy (r.challenges k*x) ≤ 20^2*energy x := by
  obtain ⟨code,xs,parsed,accepted,wire⟩ := response_filtered row p r ok k
  rw [wire]
  exact filtered_mul gram cells code xs parsed accepted x

open AkitaTerminalComparison

theorem response_vector (gram : GramBound) (cells : CellBound) (u : Child) (budget : Nat)
    (ok : u.Checked budget) (k : Fin 5) (x : Z) :
    vectorEnergy (fun j => u.reply.challenges k*x j) ≤ 20^2*vectorEnergy x := by
  rw [vectorEnergy,vectorEnergy,mul_sum]
  exact sum_le_sum fun j _ => response_mul gram cells _ _ _ (u.checked_facts budget ok).1 k (x j)

theorem delta_vector (gram : GramBound) (cells : CellBound) (f : Siblings) (budget : Nat) (k : Fin 5)
    (ok : f.Checked budget k) (v : Z) : vectorEnergy (fun j => f.delta k*v j) ≤ 40^2*vectorEnergy v := by
  have l := response_vector gram cells _ budget ok.left k v
  have r := response_vector gram cells _ budget ok.right k v
  have sub := vector_sub (fun j => f.left.reply.challenges k*v j) (fun j => f.right.reply.challenges k*v j)
  simp only [Siblings.delta,sub_mul]
  exact sub.trans (by omega)

theorem cleared_energy (a b : Ring) (x y u v : Z)
    (first : ∀ t : Z, vectorEnergy (fun j => a*t j) ≤ 40^2*vectorEnergy t)
    (second : ∀ t : Z, vectorEnergy (fun j => b*t j) ≤ 40^2*vectorEnergy t)
    (hx : vectorEnergy x ≤ normLimit) (hy : vectorEnergy y ≤ normLimit)
    (hu : vectorEnergy u ≤ normLimit) (hv : vectorEnergy v ≤ normLimit) :
    vectorEnergy (cross a b (x-y) (u-v)) ≤ 61877599001600 := by
  have side (c : Ring) (l r : Z) (bound : ∀ t : Z, vectorEnergy (fun j => c*t j) ≤ 40^2*vectorEnergy t)
      (hl : vectorEnergy l ≤ normLimit) (hr : vectorEnergy r ≤ normLimit) :
      vectorEnergy (fun j => c*(l-r) j) ≤ 40^2*(4*normLimit) := by
    apply (bound _).trans (Nat.mul_le_mul_left _ _)
    exact (vector_sub ..).trans (by omega)
  have l := side b x y second hx hy
  have r := side a u v first hu hv
  exact (vector_sub (fun j => b*(x-y) j) (fun j => a*(u-v) j)).trans (by
    change _ ≤ 15469399750400 at l r
    omega)

theorem selected_energy (gram : GramBound) (cells : CellBound) (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k) :
    vectorEnergy (f.cleared g k) ≤ 61877599001600 :=
  cleared_energy _ _ _ _ _ _ (delta_vector gram cells f budget k first) (delta_vector gram cells g budget k second)
    (payload_energy _ _ first.left.2.2) (payload_energy _ _ first.right.2.2)
    (payload_energy _ _ second.left.2.2) (payload_energy _ _ second.right.2.2)

end ProtogaLattice.Exec.IVC.Lane.AkitaFilteredEnergy
