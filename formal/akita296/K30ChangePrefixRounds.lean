import K30ChangePrefixDrive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Compression.Lib

variable {a : Input} {k i l j : ℕ} {α : Type} {x : α}

theorem Drives.takes {C : Type} [Fintype C] [Nonempty C] {c : C} {bad : Finset C}
    {next : C → Game α} (eq : a.draw C k = c) (rest : Drives a (k+1) 0 (next c) l j x) :
    Drives a k i (.draw C bad next) l j x := by
  subst c
  exact .draw rest

theorem Drives.gets {M : Type} [Nonempty M] {m : M} {next : M → Game α}
    (eq : a.recv M k i = m) (rest : Drives a k (i+1) (next m) l j x) :
    Drives a k i (.recv M next) l j x := by
  subst m
  exact .recv rest

theorem rounds {n d : ℕ} (m : Fin n → Chunk (d+1)) (r : Fin n → E)
    (round : List E → Polynomial E) (pt : List E) (start out : E)
    (ok : checkRounds m r start = some out)
    (gets : ∀ i : Fin n, a.recv (Chunk (d+1)) (k+i.val) 0 = m i)
    (draws : ∀ i : Fin n, a.draw E (k+i.val) = r i) :
    Drives a k 0 (Game.sumcheck d round n pt start) (k+n) 0
      (some (pt ++ List.ofFn r, out)) := by
  induction n generalizing k pt start with
  | zero =>
    simp only [checkRounds, Option.some.injEq] at ok
    subst start
    simp only [Game.sumcheck, List.ofFn_zero, List.append_nil]
    exact .done
  | succ n ih =>
    rw [checkRounds] at ok
    split at ok
    · rename_i passed
      rw [Game.sumcheck]
      refine .gets (gets 0) ?_
      have eq : (coeffPoly (m 0)).eval 0 + (coeffPoly (m 0)).eval 1 = start := by
        simpa only [coeffPoly_check, List.sum_ofFn] using passed
      rw [ite_eq_left eq]
      refine .takes (draws 0) ?_
      rw [List.ofFn_succ (f := r), ← roundValue_eq, show k+(n+1) = k+1+n by omega]
      have tail := ih (k := k+1) _ _ (pt ++ [r 0]) _ ok
        (fun i => by simpa only [Fin.val_succ, Nat.add_right_comm k 1, ← Nat.add_assoc] using gets i.succ)
        (fun i => by simpa only [Fin.val_succ, Nat.add_right_comm k 1, ← Nat.add_assoc] using draws i.succ)
      simpa only [List.append_assoc, List.singleton_append] using tail
    · contradiction

theorem batch {n : ℕ} (g : Fin n → Game (Option α)) (v : Fin n → α)
    (each : ∀ c : Fin n, Drives a (k+27*c.val) 0 (g c) (k+27*c.val+27) 0 (some (v c))) :
    Drives a k 0 (Exec.Compress.Lane.allOf n g) (k+27*n) 0 (some v) := by
  induction n generalizing k with
  | zero =>
    rw [Exec.Compress.Lane.allOf, Nat.mul_zero, show v = Fin.elim0 by funext c; exact c.elim0]
    exact .done
  | succ n ih =>
    rw [Exec.Compress.Lane.allOf]
    refine Drives.bind (each 0) ?_
    have tail := ih (k := k+27) (fun i => g i.succ) (fun i => v i.succ)
      (fun i => by
        simpa only [Fin.val_succ, Nat.mul_succ, Nat.add_right_comm k 27, ← Nat.add_assoc] using each i.succ)
    refine Drives.bind tail ?_
    rw [show k+27*(n+1) = k+27+27*n by omega]
    have cons : Fin.cons (α := fun _ => α) (v 0) (fun i : Fin n => v i.succ) = v := by
      funext i
      refine Fin.cases ?_ (fun j => ?_) i <;> simp
    simp only [Option.map_some, cons]
    exact .done

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.Drives.takes
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.Drives.gets
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.rounds
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.batch
