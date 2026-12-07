import ProtogaLattice.Proofs.History.Extraction.Physical.Output

/-! # Charging a finite-tape reader in the private-coin machine model -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryAdmission

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram Turing
open Polynomial (C X)
open CompactReporter

noncomputable def profile (p : MachineProfile) (c : Cost) (width k : ℕ) (readerTime : Polynomial ℕ) :
    MachineProfile :=
  ⟨c.control + p.control + 43 + 2*k + 17, C k,
    readerTime + C c.slope * (X + C k) + C c.fixed + C (2*width+4) + 2*X + C (k+2)⟩

def run {τ : Type} (select : List Bool → τ) (out : τ → List Bool) (k : ℕ) : Run (fun _ => k) :=
  fun x coins => out (select (x ++ List.ofFn coins))

/-- The supplied per-input mean bounds only reader transitions. The profile adds tape
repacking, the affine encoder, and the transfer of its output to the reader. -/
theorem admitted {τ : Type} [Fintype τ] {enc : Encoding τ} {p : MachineProfile} {out : τ → List Bool}
    (reader : TapeMachine p enc raw out) (build : Expr) (select : List Bool → τ)
    (canonical : ∀ xs, build.eval xs = enc.encode (select xs))
    (width k : ℕ) (fits : ∀ t, (enc.encode t).length ≤ width) (time : Polynomial ℕ)
    (mean : ∀ x : List Bool, (∑ v : Coins k, reader.steps (select (x ++ List.ofFn v))) ≤
      time.eval x.length * 2^k) :
    (profile p build.cost width k time).Admits (fun _ => k) (run select out k) := by
  obtain ⟨prep⟩ := build.compileAtCost
  let seq := PhysicalTapeSequence.machine prep.machine reader.machine
  let machine := Repack.machine seq [] k
  let extra (n : ℕ) := build.cost.slope*(n+k) + build.cost.fixed + 2*width+4 + Repack.overhead n k
  refine ⟨fun _ => by simp [profile], ⟨{
    machine := machine
    finiteAlphabet := ?_
    steps := fun x v => reader.steps (select (x ++ List.ofFn v)) + extra x.length
    computes := ?_
    expected := ?_ }, ?_⟩⟩
  · intro j
    rcases j with j | (j|j)
    · exact prep.finiteAlphabet j
    · exact reader.finiteAlphabet j
    · change Finite (if (j : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · intro x v
    let xs := x ++ List.ofFn v
    obtain ⟨l⟩ := prep.computes xs
    obtain ⟨r⟩ := reader.computes (select xs)
    change TM2OutputsInTime _ _ (some ((build.eval xs).map _)) _ at l
    rw [canonical] at l
    obtain ⟨both⟩ := PhysicalTapeSequence.outputs prep.machine reader.machine l r
    change TM2OutputsInTime seq.tm ((machineInput xs []).map seq.inputAlphabet.symm) (some ((out (select xs)).map seq.outputAlphabet.symm)) _ at both
    have joined := Repack.outputs seq [] x (List.ofFn v) [] (out (select xs)) (by rw [List.nil_append]; exact both)
    rw [List.length_ofFn, List.append_nil] at joined
    obtain ⟨done⟩ := joined
    refine ⟨{done with steps_le_m := done.steps_le_m.trans ?_}⟩
    have w := fits (select (x ++ List.ofFn v))
    change build.cost.slope * xs.length + build.cost.fixed + reader.steps (select xs) +
      2*(enc.encode (select xs)).length + 4 + Repack.overhead x.length k ≤ _
    simp only [extra,xs,List.length_append,List.length_ofFn]
    omega
  · intro x
    rw [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fun,Fintype.card_fin,
      Fintype.card_bool, nsmul_eq_mul]
    have h := Nat.add_le_add_right (mean x) (2^k * extra x.length)
    refine h.trans_eq ?_
    simp only [extra,Repack.overhead,profile,Polynomial.eval_add,Polynomial.eval_C,Polynomial.eval_X,
      Polynomial.eval_mul,Polynomial.eval_ofNat]
    ring
  · rw [show controlSize machine.tm = controlSize seq.tm + 2*k + 0 + 17 from Repack.control ..,
      PhysicalTapeSequence.control]
    have h := prep.controlBound
    have g := reader.control
    dsimp only [profile]
    omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryAdmission
