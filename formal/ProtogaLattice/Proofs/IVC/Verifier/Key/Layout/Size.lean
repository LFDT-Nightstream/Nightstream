import ProtogaLattice.Implementation.Machines.Cost.Lane
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput
import Mathlib.Analysis.SpecificLimits.Normed

/-!
# Key preparation on applications with unbounded column exponents

HyperNova Definition 7 gives key preparation the two structures as inputs. In the v1 cost
experiment the input stores the column exponent, while the serialized key stores the dimension.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost

open CompilerModel Circuit

def wideKey (n : ℕ) : KeyInput := by
  have e : 17 ≤ 2 ^ (n + 5) := by
    have h := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 5 ≤ n + 5)
    omega
  have room := Nat.pow_le_pow_right (by decide : 0 < 2) e
  exact ⟨fun _ => 0, ⟨2 ^ (n + 5), by omega, ⟨0, []⟩, [],
    (v1LaneFits_room _ _ _).mpr ⟨by decide, by change 97635 + 0 ≤ _; omega, rfl, by decide⟩⟩⟩

theorem digits_two_pow (k : ℕ) : (Nat.toDigits 2 (2 ^ k)).length = k + 1 := by
  have hi := (Nat.length_toDigits_le_iff (by decide : 1 < 2) (by omega : 0 < k + 1)).mpr
    (Nat.pow_lt_pow_right (by decide : 1 < 2) (by omega : k < k + 1))
  by_cases hk : k = 0
  · subst k
    rfl
  · have lo := (Nat.length_toDigits_le_iff (n := 2 ^ k) (by decide : 1 < 2) (by omega : 0 < k)).not.mpr
        (Nat.lt_irrefl _)
    omega

theorem wideKey_bytes_length (n : ℕ) : (wideKey n).bytes.length = n + 45 := by
  change ((List.ofFn fun _ : Fin 32 => (0 : UInt8)) ++ bits [2 ^ (n + 5), 0, 0, 0]).length = _
  simp only [bits, List.flatMap_cons, List.length_append, List.length_map, List.length_ofFn,
    List.flatMap_nil, List.length_nil, List.length_cons, digits_two_pow]
  rw [show (Nat.toDigits 2 0).length = 1 from rfl]
  omega

set_option maxRecDepth 100000 in
theorem keyBytes_dimension (s : KeyInput) : s.app.logCols < s.keyBytes.length := by
  let C := s.lane.dk.cs
  have hmem : 2 ^ s.app.logCols ∈ ccsWords C ++ s.lane.layWords := by
    apply List.mem_append_left
    unfold ccsWords
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false]
    tauto
  have sub := (List.singleton_sublist.mpr hmem).flatMap
    (fun k => (Nat.toDigits 2 k).map (fun c => c.toNat.toUInt8) ++ [44])
  have h := sub.length_le
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.length_append,
    List.length_map, List.length_singleton, digits_two_pow] at h
  change s.app.logCols < (_ ++ bits (ccsWords C ++ s.lane.layWords) ++ _).length
  unfold bits
  simp only [List.length_append]
  omega

open Filter Topology

theorem exists_polynomial_lt_exp (p : Polynomial ℕ) : ∃ n : ℕ, p.eval n < 2 ^ n := by
  have small : Tendsto (fun n : ℕ => (↑(p.eval n) : ℝ) / 2 ^ n) atTop (𝓝 0) := by
    induction p using Polynomial.induction_on' with
    | add p q hp hq =>
      simpa only [Polynomial.eval_add, Nat.cast_add, add_div, zero_add] using hp.add hq
    | monomial k a =>
      simpa only [Polynomial.eval_monomial, Nat.cast_mul, Nat.cast_pow, mul_div_assoc, mul_zero] using
        (tendsto_pow_const_div_const_pow_of_one_lt k (by norm_num : (1 : ℝ) < 2)).const_mul (a : ℝ)
  obtain ⟨n, hn⟩ := (small.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1))).exists
  have h : (↑(p.eval n) : ℝ) < 2 ^ n := by simpa [div_lt_one (by positivity : (0 : ℝ) < 2 ^ n)] using hn
  exact ⟨n, by exact_mod_cast h⟩

/-- No polynomial measured in the compact request length covers the full key for every fitting
application. The empty block with column exponent `2^(n+5)` already separates the sizes. -/
theorem key_preparation_impossible (control : ℕ) (time : Polynomial ℕ) :
    ¬ computesWithin control KeyInput.bytes KeyInput.keyBytes (fun s => time.eval s.bytes.length) := by
  rintro ⟨m, _, hm, outputs⟩
  let size : Polynomial ℕ := Polynomial.X + Polynomial.C 45
  obtain ⟨n, hn⟩ := exists_polynomial_lt_exp (size + Polynomial.C control * time.comp size)
  have limit : n + 45 + control * time.eval (n + 45) < 2 ^ n := by
    simpa [size, Polynomial.eval_comp] using hn
  let s := wideKey n
  obtain ⟨run⟩ := outputs s
  have bound := Protocols.IVC.outputs_length_le m.tm run
  simp only [List.length_map] at bound
  have hlen : s.bytes.length = n + 45 := wideKey_bytes_length n
  rw [hlen] at bound
  have wide := keyBytes_dimension s
  change 2 ^ (n + 5) < s.keyBytes.length at wide
  have hi := Nat.mul_le_mul_left (time.eval (n + 45)) hm
  rw [Nat.mul_comm control] at limit
  have hexp := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_add_right n 5)
  omega

end ProtogaLattice.Exec.IVC.LaneCost
