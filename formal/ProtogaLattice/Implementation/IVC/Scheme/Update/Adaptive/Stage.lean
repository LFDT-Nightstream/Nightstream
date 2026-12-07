import ProtogaLattice.Implementation.IVC.Scheme.Update.Adaptive.Machine

/-! # Expected time for a recursive update after a finite-tape record producer
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveUpdateStage
open Protocols.IVC PhysicalRecursiveStage Turing PhysicalPolynomial
open PhysicalBitProgram (raw)
open Polynomial (C X)

noncomputable def inputLimit (p : MachineProfile) (tapes : ℕ) :=
  X + 1 + C (p.control*tapes)*p.time

/-- Expected-time profile using a deterministic polynomial bound `bound` on intermediate input length,
independent of the tape cardinality `Fintype.card τ` and fresh coin count `2^k`. -/
noncomputable def boundedProfile (p : MachineProfile) (bound : Polynomial ℕ) (control : ℕ) (time : Polynomial ℕ) :
    MachineProfile :=
  ⟨p.control+control+43,0,p.time+time.comp bound+2*bound+4⟩

noncomputable def profile (p : MachineProfile) (tapes control : ℕ) (time : Polynomial ℕ) : MachineProfile :=
  boundedProfile p (inputLimit p tapes) control time

theorem compose_uniform {α τ : Type} [Fintype τ] {p : MachineProfile} {enc : Encoding τ}
    {src dst : α → List Bool} {choose : τ → α} {m : Machine} {q : Polynomial ℕ}
    (fin : ∀ k, Finite (m.tm.Γ k)) (run : ∀ x, Runs m (src x) (dst x) (q.eval (src x).length))
    (bound : Polynomial ℕ)
    (sized : ∀ n, (∀ t, (enc.encode t).length ≤ n) → ∀ t, (src (choose t)).length ≤ bound.eval n)
    (parent : TapeMachine p enc raw (src ∘ choose)) :
    Nonempty (TapeMachine (boundedProfile p bound (controlSize m.tm) q) enc raw (dst ∘ choose)) := by
  let width (t : τ) := (src (choose t)).length
  let cost (t : τ) := parent.steps t + q.eval (width t) + 2*width t + 4
  refine ⟨⟨PhysicalTapeSequence.machine parent.machine m,?_,?_,cost,?_,?_⟩⟩
  · intro k
    rcases k with k | (k|k)
    · exact parent.finiteAlphabet k
    · exact fin k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add_right parent.control _) _
  · intro t
    obtain ⟨l⟩ := parent.computes t
    obtain ⟨r⟩ := run (choose t)
    exact PhysicalTapeSequence.outputs parent.machine m l r
  · intro n fits
    have mean := parent.expected n fits
    let limit := bound.eval n
    have room (t : τ) : width t ≤ limit := sized n fits t
    have boundStep (t : τ) : cost t ≤ parent.steps t + (q.eval limit + 2*limit + 4) := by
      have h : q.eval (width t) ≤ q.eval limit := BytePipeline.monotone_eval q (room t)
      have w := room t
      dsimp only [cost]
      omega
    calc
      _ ≤ ∑ t : τ, (parent.steps t + (q.eval limit+2*limit+4)) := Finset.sum_le_sum fun t _ => boundStep t
      _ = (∑ t, parent.steps t) + Fintype.card τ*(q.eval limit+2*limit+4) := by simp [Finset.sum_add_distrib]
      _ ≤ p.time.eval n*Fintype.card τ + Fintype.card τ*(q.eval limit+2*limit+4) := Nat.add_le_add_right mean _
      _ = _ := by
        simp only [boundedProfile,Polynomial.eval_add,Polynomial.eval_comp,Polynomial.eval_mul,Polynomial.eval_ofNat,limit]
        ring

/-- Width-bounded expected-time composition with no exponential factor in tape cardinality. -/
theorem compose_bounded {α τ : Type} [Fintype τ] {p : MachineProfile} {enc : Encoding τ}
    {src dst : α → List Bool} {choose : τ → α} {m : Machine} {q : Polynomial ℕ}
    (fin : ∀ k, Finite (m.tm.Γ k)) (run : ∀ x, Runs m (src x) (dst x) (q.eval (src x).length))
    (bound : Polynomial ℕ) (sized : ∀ t, (src (choose t)).length ≤ bound.eval (enc.encode t).length)
    (parent : TapeMachine p enc raw (src ∘ choose)) :
    Nonempty (TapeMachine (boundedProfile p bound (controlSize m.tm) q) enc raw (dst ∘ choose)) :=
  compose_uniform fin run bound (fun _ fits t => (sized t).trans (BytePipeline.monotone_eval bound (fits t))) parent

theorem compose {α τ : Type} [Fintype τ] {p : MachineProfile} {enc : Encoding τ}
    {src dst : α → List Bool} {choose : τ → α} {m : Machine} {q : Polynomial ℕ}
    (fin : ∀ k, Finite (m.tm.Γ k)) (run : ∀ x, Runs m (src x) (dst x) (q.eval (src x).length))
    (tapes : ℕ) (count : Fintype.card τ ≤ tapes) (parent : TapeMachine p enc raw (src ∘ choose)) :
    Nonempty (TapeMachine (profile p tapes (controlSize m.tm) q) enc raw (dst ∘ choose)) := by
  refine compose_uniform fin run (inputLimit p tapes) (fun n fits t => ?_) parent
  have mean := parent.expected n fits
  have one : parent.steps t ≤ ∑ i, parent.steps i :=
    Finset.single_le_sum (fun i _ => Nat.zero_le (parent.steps i)) (Finset.mem_univ t)
  have each := Nat.mul_le_mul_left p.control ((one.trans mean).trans (Nat.mul_le_mul_left _ count))
  have size := PhysicalTapeFanoutCost.output_length parent t
  change (src (choose t)).length ≤ (enc.encode t).length+1+p.control*parent.steps t at size
  have h := fits t
  simp only [inputLimit,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_one,Polynomial.eval_mul,Polynomial.eval_C]
  rw [Nat.mul_comm (p.time.eval n) tapes,←Nat.mul_assoc] at each
  omega

open AdaptiveUpdateMachine in
theorem expected_bounded : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ] (p : MachineProfile)
    (bound : Polynomial ℕ) (enc : Encoding τ) (choose : τ → Input),
    (∀ t, (source (choose t)).length ≤ bound.eval (enc.encode t).length) →
    TapeMachine p enc raw (source ∘ choose) →
      Nonempty (TapeMachine (boundedProfile p bound control time) enc raw (result ∘ choose)) := by
  obtain ⟨m,q,fin,run⟩ := AdaptiveUpdateMachine.computes
  exact ⟨_,q,fun p bound enc choose sized parent => compose_bounded fin run bound sized parent⟩

open AdaptiveUpdateMachine in
theorem expected : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ] (p : MachineProfile)
    (tapes : ℕ) (_ : Fintype.card τ ≤ tapes) (enc : Encoding τ) (choose : τ → Input),
    TapeMachine p enc raw (source ∘ choose) →
      Nonempty (TapeMachine (profile p tapes control time) enc raw (result ∘ choose)) := by
  obtain ⟨m,q,fin,run⟩ := AdaptiveUpdateMachine.computes
  exact ⟨_,q,fun p tapes count enc choose parent => compose fin run tapes count parent⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveUpdateStage
