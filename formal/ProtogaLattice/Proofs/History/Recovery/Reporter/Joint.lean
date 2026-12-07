import ProtogaLattice.Proofs.History.Recovery.Reporter.RepackRun
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Uniform machine budgets for the randomized evidence reporter
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack

open Turing Protocols.IVC

def frame {k : ℕ} (head x : List Bool) (r : Coins k) := head++x++List.ofFn r

theorem size {k : ℕ} (head x : List Bool) (r : Coins k) : (frame head x r).length = head.length+x.length+k := by
  simp only [frame,List.length_append,List.length_ofFn]

def privateTape {k : ℕ} (e : ℕ → ℕ) (head x : List Bool) (r : Coins k) :
    Coins (e (head.length+x.length+k)) ≃ Coins (e (frame head x r).length) :=
  Equiv.cast (congrArg (fun n => Coins (e n)) (size head x r).symm)

def run {e : ℕ → ℕ} (head : List Bool) (k : ℕ) (E : Run e) : Run (fun n => k + e (head.length+n+k)) :=
  fun x t =>
    let (r,v) := splitCoins k (e (head.length+x.length+k)) t
    E (frame head x r) (privateTape e head x r v)

noncomputable def profile (p : MachineProfile) (w k : ℕ) : MachineProfile :=
  let length := Polynomial.C (w+k) + Polynomial.X
  ⟨p.control+2*k+w+17,Polynomial.C k + p.tape.comp length,
    p.time.comp length + Polynomial.X + Polynomial.X + Polynomial.C (k+2)⟩

theorem split_list {k j : ℕ} (t : Coins (k+j)) :
    List.ofFn t = List.ofFn ((splitCoins k j t).1) ++ List.ofFn ((splitCoins k j t).2) := by
  rw [← List.ofFn_fin_append]
  exact congrArg List.ofFn ((splitCoins k j).left_inv t).symm

theorem computed {e : ℕ → ℕ} (head x : List Bool) (k : ℕ) (E : Run e) {budget : Polynomial ℕ}
    (cert : ExpectedTime budget e E) (t : Coins (k+e (head.length+x.length+k))) :
    let rv := splitCoins k (e (head.length+x.length+k)) t
    let steps := cert.steps (frame head x rv.1) (privateTape e head x rv.1 rv.2)
    Nonempty (TM2OutputsInTime (machine cert.machine head k).tm ((machineInput x (List.ofFn t)).map cert.machine.inputAlphabet.symm)
      (some ((run head k E x t).map cert.machine.outputAlphabet.symm)) (steps + overhead x.length k)) := by
  let rv := splitCoins k (e (head.length+x.length+k)) t
  let v := privateTape e head x rv.1 rv.2
  obtain ⟨base⟩ := cert.computes (frame head x rv.1) v
  have same : List.ofFn v = List.ofFn rv.2 := CompactReporter.cast_tape (congrArg e (size head x rv.1).symm) rv.2
  rw [same] at base
  have output := outputs cert.machine head x (List.ofFn rv.1) (List.ofFn rv.2) _ base
  rw [List.length_ofFn] at output
  change Nonempty (TM2OutputsInTime _ ((machineInput x (List.ofFn t)).map _) _ _)
  rw [split_list t]
  exact output

theorem expected {e : ℕ → ℕ} (head x : List Bool) (k : ℕ) (E : Run e) {budget : Polynomial ℕ}
    (cert : ExpectedTime budget e E) :
    (∑ t : Coins (k+e (head.length+x.length+k)),
      let rv := splitCoins k (e (head.length+x.length+k)) t
      cert.steps (frame head x rv.1) (privateTape e head x rv.1 rv.2)) ≤
      budget.eval (head.length+x.length+k) * 2^(k+e (head.length+x.length+k)) := by
  let j := e (head.length+x.length+k)
  let steps (rv : Coins k × Coins j) := cert.steps (frame head x rv.1) (privateTape e head x rv.1 rv.2)
  change (∑ t, steps ((splitCoins k j) t)) ≤ _
  rw [Equiv.sum_comp (splitCoins k j) steps,Fintype.sum_prod_type]
  have row (r : Coins k) : (∑ v : Coins j, steps (r,v)) ≤ budget.eval (head.length+x.length+k)*2^j := by
    dsimp only [steps]
    rw [Equiv.sum_comp]
    exact (cert.expected (frame head x r)).trans_eq (by rw [size])
  refine (Finset.sum_le_sum fun r _ => row r).trans_eq ?_
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,nsmul_eq_mul,pow_add]
  change 2^k * (budget.eval _ * 2^j) = budget.eval _ * (2^k * 2^j)
  ring

/-- Every input is repacked, including inputs outside the 32-byte setup distribution. The
budget can reserve an upper bound for the attacker's tape at setup length. -/
theorem admitted {p : MachineProfile} {e : ℕ → ℕ} {E : Run e} (adm : p.Admits e E)
    (head : List Bool) (k limit : ℕ) (fit : k ≤ limit) :
    (profile p head.length limit).Admits (fun n => k+e (head.length+n+k)) (run head k E) := by
  obtain ⟨tape,⟨cert,cost⟩⟩ := adm
  have shift (n : ℕ) : head.length+n+k ≤ head.length+limit+n := by omega
  refine ⟨fun n => ?_,⟨{
    machine := machine cert.machine head k
    finiteAlphabet := cert.finiteAlphabet
    steps := fun x t =>
      let rv := splitCoins k (e (head.length+x.length+k)) t
      cert.steps (frame head x rv.1) (privateTape e head x rv.1 rv.2) + overhead x.length k
    computes := fun x t => computed head x k E cert t
    expected := ?_}, (control ..).le.trans (by dsimp [profile]; omega)⟩⟩
  · simp only [profile,Polynomial.eval_add,Polynomial.eval_C,Polynomial.eval_comp,Polynomial.eval_X]
    exact Nat.add_le_add fit ((tape _).trans (BytePipeline.monotone_eval _ (shift n)))
  · intro x
    let count := 2^(k+e (head.length+x.length+k))
    have time := expected head x k E cert
    have overheadBound : overhead x.length k ≤ x.length+x.length+(limit+2) := by unfold overhead; omega
    have growth := Nat.mul_le_mul_right count (BytePipeline.monotone_eval p.time (shift x.length))
    have extra := Nat.mul_le_mul_right count overheadBound
    calc
      _ = (∑ t : Coins (k+e (head.length+x.length+k)),
            let rv := splitCoins k (e (head.length+x.length+k)) t
            cert.steps (frame head x rv.1) (privateTape e head x rv.1 rv.2)) + overhead x.length k * count := by
          simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,
            Fintype.card_fin,nsmul_eq_mul,Nat.cast_id,count,Nat.mul_comm (overhead x.length k)]
      _ ≤ p.time.eval (head.length+limit+x.length) * count + (x.length+x.length+(limit+2))*count := Nat.add_le_add (time.trans growth) extra
      _ = _ := by
        simp only [profile,Polynomial.eval_comp,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_C,count]
        ring

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack
