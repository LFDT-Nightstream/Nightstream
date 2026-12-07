import ProtogaLattice.Proofs.History.Recovery.RawWork

/-! # Charging the conversion from kind-14 file bytes to full verifier arguments -/

namespace ProtogaLattice.Exec.IVC.Kind14RawSubmission
open Protocols.IVC AdaptiveFoldGame PhysicalBitProgram Kind14Arguments Kind14History

def wrap (v : Arguments) : Expr :=
  let payload := Expr.tag true .input
  let last := Expr.frame payload (.const ((CanonicalStageWire.list field).encode v.finish))
  let first := Expr.frame last (.const ((CanonicalStageWire.list field).encode v.start))
  let steps := Expr.frame first (.const (count.encode v.steps))
  let layout := Expr.frame steps (.const ((CanonicalStageWire.list span).encode v.spans))
  Expr.frame layout (.const (cells.encode v.block))

theorem wrap_file (v : Arguments) (bytes : List UInt8) :
    (wrap v).eval (seedBits bytes) = encoding.encode {v with file := some bytes} := rfl

noncomputable def postProfile (p : MachineProfile) (c : Cost) : MachineProfile where
  control := p.control + c.control + 43
  tape := p.tape
  time := Polynomial.C (1+(c.slope+2)*p.control) * p.time + Polynomial.C (c.fixed+4)

theorem post_admits (expr : Expr) {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (admitted : p.Admits bits A) :
    (postProfile p expr.cost).Admits bits (fun x r => expr.eval (A x r)) := by
  obtain ⟨Q⟩ := expr.compileAtCost
  obtain ⟨tape,S,size⟩ := admitted
  let M := PhysicalTapeSequence.machine S.machine Q.machine
  let t := fun (x : List Bool) (r : Fin (bits x.length) → Bool) =>
    S.steps x r + (expr.cost.slope * (A x r).length + expr.cost.fixed) + 2*(A x r).length + 4
  refine ⟨tape,⟨{machine := M, finiteAlphabet := ?_, steps := t, computes := ?_, expected := ?_},?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact S.finiteAlphabet k
    · exact Q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · intro x r
    obtain ⟨left⟩ := S.computes x r
    obtain ⟨right⟩ := Q.computes (A x r)
    exact PhysicalTapeSequence.outputs S.machine Q.machine left right
  · intro x
    have point (r : Fin (bits x.length) → Bool) :
        t x r ≤ (1+(expr.cost.slope+2)*p.control)*S.steps x r + (expr.cost.fixed+4) := by
      obtain ⟨left⟩ := S.computes x r
      have length := (binary_output_length_le S.machine left).trans (Nat.mul_le_mul_left _ size)
      simp only [List.length_map,Nat.mul_comm (S.steps x r)] at length
      have bound := Nat.mul_le_mul_left (expr.cost.slope+2) length
      dsimp [t]
      simp only [Nat.add_mul,Nat.one_mul,Nat.mul_assoc] at bound ⊢
      omega
    refine (Finset.sum_le_sum fun r _ => point r).trans ?_
    simp only [Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_const,Finset.card_univ,Fintype.card_fun,
      Fintype.card_fin,Fintype.card_bool,nsmul_eq_mul,postProfile,Polynomial.eval_add,Polynomial.eval_C,Polynomial.eval_mul]
    have h := Nat.mul_le_mul_left (1+(expr.cost.slope+2)*p.control) (S.expected x)
    refine (Nat.add_le_add_right h _).trans (le_of_eq ?_)
    push_cast
    ring
  · exact (PhysicalTapeSequence.control S.machine Q.machine).le.trans (Nat.add_le_add_right (Nat.add_le_add size Q.controlBound) _)

theorem wrap_wins (v : Arguments) (s : Submission) (valid : v.check = some s)
    (seed : List UInt8) (bits : List Bool)
    (bad : Kind14RawWork.falseFile s.app s.steps s.start s.finish seed bits) :
    Kind14Work.falseFile seed ((wrap v).eval bits) := by
  obtain ⟨z,rfl,accepted,absent⟩ := bad
  let original := Kind14RawWork.caller s.app s.steps s.start s.finish (List.ofFn z) bits
  obtain ⟨file,read⟩ := Option.isSome_iff_exists.mp (Kind14Work.file_present original z accepted absent)
  change readOctets bits = some file at read
  have checked := (check_iff v s).mp valid
  let updated := {s with file := some file}
  have check : ({v with file := some file} : Arguments).check = some updated :=
    (check_iff ..).mpr ⟨checked.1,checked.2.1,checked.2.2.1,checked.2.2.2.1,checked.2.2.2.2.1,
      checked.2.2.2.2.2.1,checked.2.2.2.2.2.2.1,checked.2.2.2.2.2.2.2.1,rfl⟩
  have same : original = updated := by
    change ({s with file := readOctets bits} : Submission) = _
    rw [read]
  refine ⟨z,updated,rfl,(decode_iff ..).mpr ⟨_,?_,check⟩,?_,?_⟩
  · rw [← seedBits_readOctets read, wrap_file]
  · change Kind14Verifier.verifyV1 (original.key z) original.steps original.start original.finish original.file = some () at accepted
    exact same ▸ accepted
  · exact same ▸ absent

theorem work_transfer (v : Arguments) (s : Submission) (valid : v.check = some s)
    (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    Kind14Work.workFactor fits target ≤ SeededWork.minimum (Kind14RawWork.falseFile s.app s.steps s.start s.finish)
      (fun w p => fits w (postProfile p (wrap v).cost)) target := by
  apply SeededWork.transfer (fun p => postProfile p (wrap v).cost)
  intro p bits A admitted
  exact ⟨_,post_admits (wrap v) admitted,projectedChance 32 A (fun _ => (wrap v).eval) _ _ (wrap_wins v s valid)⟩

end ProtogaLattice.Exec.IVC.Kind14RawSubmission
