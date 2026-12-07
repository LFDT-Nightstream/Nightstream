import ProtogaLattice.Proofs.Compression.Akita.Terminal.Transcript.ChallengeBounds
import ProtogaLattice.Foundations.Ring.Rq.Norm

/-!
# Coefficient-route expansion factor for the recursive Akita shells
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSupportMass

open AkitaTerminalCheck AkitaRecursiveGroups AkitaCandidateBounds AkitaTerminalChallengeBounds
open ProtogaLattice.Math

def mass (xs : Support) : ℕ := (xs.map fun e => e.2.natAbs).sum

theorem index_mass (ps : List ℕ) (start a code : Nat) :
    mass (ps.zipIdx start |>.map fun (p,i) =>
      let mag : ℤ := if i < a then 1 else 2
      (p,if code.testBit i then -mag else mag)) =
    ps.length + (ps.length - (a-start)) := by
  induction ps generalizing start with
  | nil => simp [mass]
  | cons p ps ih =>
    simp only [List.zipIdx_cons,List.map_cons,mass,List.sum_cons,List.length_cons] at *
    rw [ih]
    split <;> split <;> simp <;> omega

theorem candidate_mass (shell : Shell) (code : Nat) (xs : Support) (decoded : candidate shell code = some xs) :
    mass xs ≤ 53 := by
  simp only [candidate,guard] at decoded
  split at decoded
  next h =>
    cases decoded
    rw [index_mass]
    let d := shell.dimension
    let a := shell.countOne
    let b := shell.countTwo
    let r := code >>> (a+b)
    have hpos : 0 < d.choose a := Nat.pos_of_ne_zero (fun z => by
      change r < d.choose a * (d-a).choose b at h; simp_all)
    have ho := (AkitaSparseGroup.unrank_spec d a _ (Nat.mod_lt r hpos)).1
    have hs := (AkitaSparseGroup.unrank_spec (d-a) b _ ((Nat.div_lt_iff_lt_mul hpos).mpr (by simpa [Nat.mul_comm] using h))).1
    dsimp only [r,a,b,d] at ho hs
    simp only [List.length_append,List.length_map,List.length_reverse,ho,hs,Nat.sub_zero]
    have bound : a+2*b ≤ 53 := by cases shell <;> decide
    omega
  next => contradiction

theorem coefficients_mass (xs : Support) : (∑ i : Fin 64, (coefficient xs i.val).natAbs) ≤ mass xs := by
  induction xs with
  | nil => simp [mass,coefficient]
  | cons e xs ih =>
    have single (i : Fin 64) : (coefficient (e::xs) i.val).natAbs ≤
        (if i.val = e.1 then e.2.natAbs else 0) + (coefficient xs i.val).natAbs := by
      by_cases hit : i.val = e.1
      · simpa [coefficient,hit] using (Int.natAbs_add_le e.2 (coefficient xs i.val))
      · simp [coefficient,hit]
    have sum_one : (∑ i : Fin 64, if i.val = e.1 then e.2.natAbs else 0) ≤ e.2.natAbs := by
      by_cases inside : e.1 < 64
      · let k : Fin 64 := ⟨e.1,inside⟩
        have eqn (i : Fin 64) : i.val = e.1 ↔ i = k := ⟨fun h => Fin.ext h,fun h => congrArg Fin.val h⟩
        simp [eqn]
      · simp [show ∀ i : Fin 64, i.val ≠ e.1 from fun i => by have := i.isLt; omega]
    exact (Finset.sum_le_sum fun i _ => single i).trans (by rw [Finset.sum_add_distrib]; exact Nat.add_le_add sum_one ih)

theorem op_bound (shell : Shell) (code : Nat) (xs : Support) (sampled : candidate shell code = some xs) :
    (rqcNorm Params.v1Modulus 64).opNorm (denseChallenge xs) ≤ 53 := by
  refine (negaOpNorm_le _).trans ?_
  rw [← RqC.oneNorm_eq_negaOneNorm,RqC.oneNorm_eq]
  apply le_trans _ ((coefficients_mass xs).trans (candidate_mass shell code xs sampled))
  apply Finset.sum_le_sum
  intro i _
  simp only [denseChallenge,RqC.zcoeff_ofFn,toZ_ofInt]
  exact cabs_intCast_le _

theorem response_op_bound (row : Nat × Nat) (p : Prepared) (r : Response)
    (read : readResponse row p = some r) (k : Fin 5) :
    (rqcNorm Params.v1Modulus 64).opNorm (r.challenges k) ≤ 53 := by
  obtain ⟨shell,code,xs,parsed,wire⟩ := response_sampled row p r read k
  rw [wire]
  exact op_bound shell code xs parsed

end ProtogaLattice.Exec.IVC.Lane.AkitaSupportMass
