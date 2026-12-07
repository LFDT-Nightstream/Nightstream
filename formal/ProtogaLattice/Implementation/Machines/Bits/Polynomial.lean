import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.RecordAssembly
import ProtogaLattice.Implementation.Machines.Bytecode.BytePolynomial

/-! # Polynomial-time composition on the canonical physical bit tapes
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalPolynomial
open Turing Protocols.IVC PhysicalBitProgram PhysicalTapeUpdate
open Polynomial (X C)
abbrev Machine := TM2ComputableAux (Option Bool) Bool

def Runs (m : Machine) (src dst : List Bool) (t : ℕ) :=
  Nonempty (TM2OutputsInTime m.tm ((machineInput src []).map m.inputAlphabet.symm)
    (some (dst.map m.outputAlphabet.symm)) t)

def Computes {α : Type} (src dst : α → List Bool) : Prop :=
  ∃ (m : Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧ ∀ x, Runs m (src x) (dst x) (p.eval (src x).length)

noncomputable def size (m : Machine) (p : Polynomial ℕ) := X + 1 + p*C (controlSize m.tm)

theorem length_le {m : Machine} {src dst : List Bool} {p : Polynomial ℕ} (h : Runs m src dst (p.eval src.length)) :
    dst.length ≤ (size m p).eval src.length := by
  obtain ⟨r⟩ := h
  have bound := outputs_length_le m.tm r
  simpa only [size,Polynomial.eval_add,Polynomial.eval_one,Polynomial.eval_X,Polynomial.eval_mul,Polynomial.eval_C,
    List.length_map,machineInput,List.map_nil,List.append_nil,List.length_append,List.length_singleton] using bound

theorem affine {α β γ : Type} {input : Encoding β} {output : Encoding γ} {f : β → γ} {c : Cost}
    (h : At c input output f) (g : α → β) :
    Computes (fun x => input.encode (g x)) (fun x => output.encode (f (g x))) := by
  obtain ⟨m⟩ := h
  refine ⟨m.machine,C c.slope * X + C c.fixed,m.finiteAlphabet,fun x => ?_⟩
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_C]
  exact m.computes (g x)

variable {α : Type} {src mid dst other : α → List Bool}

theorem Computes.on (h : Computes src dst) {β : Type} (f : β → α) : Computes (src ∘ f) (dst ∘ f) := by
  obtain ⟨m,p,fin,run⟩ := h
  exact ⟨m,p,fin,fun x => run (f x)⟩

theorem Computes.follow (a : Computes src mid) (b : Computes mid dst) : Computes src dst := by
  obtain ⟨m,p,fin,first⟩ := a
  obtain ⟨n,q,more,second⟩ := b
  refine ⟨PhysicalTapeSequence.machine m n,p + q.comp (size m p) + 2*size m p + 4,?_,fun x => ?_⟩
  · intro k
    rcases k with k | (k|k)
    · exact fin k
    · exact more k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · have len := length_le (first x)
    have time : q.eval (mid x).length ≤ q.eval ((size m p).eval (src x).length) := BytePipeline.monotone_eval q len
    obtain ⟨r⟩ := first x
    obtain ⟨s⟩ := second x
    obtain ⟨run⟩ := PhysicalTapeSequence.outputs m n r s
    exact ⟨{run with steps_le_m := run.steps_le_m.trans (by
      simp only [Polynomial.eval_add,Polynomial.eval_comp,Polynomial.eval_mul,Polynomial.eval_ofNat]; omega)}⟩

theorem Computes.frame (a : Computes src mid) (b : Computes src other) :
    Computes src (fun x => FoldProjectionMachine.frame (mid x) (other x)) := by
  obtain ⟨m,p,fin,first⟩ := a
  obtain ⟨n,q,more,second⟩ := b
  refine ⟨PhysicalTapeFanout.machine m n,p+q+2*X+2*size m p+2*size n q+9,?_,fun x => ?_⟩
  · intro k
    rcases k with k | (k|k)
    · exact fin k
    · exact more k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · have l := length_le (first x)
    have r := length_le (second x)
    obtain ⟨u⟩ := first x
    obtain ⟨v⟩ := second x
    obtain ⟨out⟩ := PhysicalTapeFanout.outputs m n u v
    change Nonempty (TM2OutputsInTime (PhysicalTapeFanout.machine m n).tm ((machineInput (src x) []).map id)
      (some ((FoldProjectionMachine.frame (mid x) (other x)).map id)) _)
    rw [List.map_id,List.map_id]
    exact ⟨{out with steps_le_m := out.steps_le_m.trans (by
      simp only [machineInput,List.map_nil,List.append_nil,List.length_append,List.length_map,List.length_singleton,
        Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_ofNat]; omega)}⟩

theorem from_bytes {input : α → List UInt8} (h : LaneCost.BytePolynomial.Computes input (fun x => (dst x).map CompilerAig.ascii)) :
    Computes (fun x => seedBits (input x)) dst := by
  obtain ⟨r,p,run⟩ := h
  let := r.kDec
  let := r.kFin
  let := r.lFin
  let := r.vFin
  refine ⟨BitByteCall.machine r.program,11*X+p+2*(p*C (controlSize r.machine))+4,?_,fun x => ?_⟩
  · intro k
    cases k with
    | inl => exact (inferInstance : Finite UInt8)
    | inr j => cases j <;> first | exact (inferInstance : Finite (Option Bool)) | exact (inferInstance : Finite Bool)
  · obtain ⟨rr⟩ := run x
    have len := outputs_length_le r.machine rr
    change ((dst x).map CompilerAig.ascii).length ≤ _ at len
    rw [List.length_map] at len
    change (dst x).length ≤ (input x).length + p.eval (input x).length * controlSize r.machine at len
    have longer : (input x).length ≤ (seedBits (input x)).length := by rw [seedBits_length]; omega
    have mono : p.eval (input x).length ≤ p.eval (seedBits (input x)).length := BytePipeline.monotone_eval p longer
    have scaled := Nat.mul_le_mul_right (controlSize r.machine) mono
    obtain ⟨out⟩ := BitByteCall.outputs r.program _ _ _ ⟨rr⟩
    change Nonempty (TM2OutputsInTime (BitByteCall.machine r.program).tm ((machineInput (seedBits (input x)) []).map id) (some ((dst x).map id)) _)
    erw [List.map_id (machineInput (seedBits (input x)) []),List.map_id (dst x)]
    refine ⟨{out with steps_le_m := out.steps_le_m.trans ?_}⟩
    simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_ofNat]
    simp only [seedBits_length] at *
    omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalPolynomial
