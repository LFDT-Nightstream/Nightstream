import ProtogaLattice.Proofs.IVC.Scheme.WitnessKnowledge
import Mathlib.Data.FinEnum

/-!
# Zero-step adaptive extraction for the v1 clear verifier

HyperNova Definition 29. The empty history has the same wire representation for every
application and setup. Its extractor takes no randomness and discards the framed input.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ZeroDepth

open Protocols.IVC Turing

attribute [local instance] Circuit.fact_nonSquare_v1

def historyCodec {α : Type} (base : Encoding (List α)) : Encoding (List α) where
  encode
    | [] => []
    | x :: xs => true :: base.encode (x :: xs)
  decode
    | [] => some []
    | false :: _ => none
    | true :: bs => (base.decode bs).filter fun xs => !xs.isEmpty
  canonical bs xs := by
    cases bs with
    | nil => cases xs <;> simp
    | cons b bs =>
      cases b <;> cases xs <;> simp [base.canonical]

def wire (base : Wire) : Wire :=
  { base with history := fun seed a => historyCodec (base.history seed a) }

def eraseMachine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := true
  Γ b := bif b then Bool else Option Bool
  Γk₀Fin := (inferInstance : Fintype (Option Bool))
  Λ := Unit
  main := ()
  σ := Bool
  initialState := false
  m _ := .pop false (fun _ s => s.isSome) (.branch id (.goto fun _ => ()) .halt)

def erasing (s : List (Option Bool)) (state : Bool) : eraseMachine.Cfg :=
  ⟨some (), state, fun b => match b with | false => s | true => []⟩

theorem erase_steps (s : List (Option Bool)) (state : Bool) :
    (flip bind eraseMachine.step)^[s.length + 1] (some (erasing s state)) =
      some (haltList eraseMachine []) := by
  induction s generalizing state with
  | nil =>
    change eraseMachine.step (erasing [] state) = _
    simp [erasing, eraseMachine, FinTM2.step, TM2.step, TM2.stepAux, haltList]
    congr 2
    funext b
    cases b <;> rfl
  | cons x xs ih =>
    have step : eraseMachine.step (erasing (x :: xs) state) = some (erasing xs true) := by
      simp [erasing, eraseMachine, FinTM2.step, TM2.step, TM2.stepAux]
      congr 2
      funext b
      cases b <;> rfl
    rw [List.length_cons, Function.iterate_succ_apply]
    change (flip bind eraseMachine.step)^[xs.length + 1] (eraseMachine.step (erasing (x :: xs) state)) = _
    rw [step, ih]

def extractor : Run (fun _ => 0) := fun _ _ => []

theorem erase_control : controlSize eraseMachine = 14 := by
  change Nat.card Bool + Nat.card Unit + Nat.card Bool +
    (∑ b : Bool, Nat.card (bif b then Bool else Option Bool)) +
    (∑ l : Unit, statementSize eraseMachine (eraseMachine.m l)) = _
  simp [eraseMachine, statementSize]

noncomputable def profile : MachineProfile := ⟨14, 0, Polynomial.X + 2⟩

theorem extractor_admitted : profile.Admits (fun _ => 0) extractor := by
  refine ⟨fun _ => Nat.zero_le _, ?_⟩
  refine ⟨{ machine := ⟨eraseMachine, Equiv.refl _, Equiv.refl _⟩
            finiteAlphabet := fun k => ?_
            steps := fun x _ => x.length + 2
            computes := fun x r => ?_
            expected := fun x => ?_ }, erase_control.le⟩
  · cases k
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · let s := machineInput x (List.ofFn r)
    have start : initList eraseMachine s = erasing s false := by
      unfold initList erasing
      congr 1
      funext b
      cases b <;> rfl
    refine ⟨{ steps := s.length + 1, evals_in_steps := ?_, steps_le_m := ?_ }⟩
    · change (flip bind eraseMachine.step)^[s.length + 1]
        (some (initList eraseMachine (s.map (id : Option Bool → Option Bool)))) = some (haltList eraseMachine [])
      erw [List.map_id, start]
      exact erase_steps s false
    · simp [s, machineInput]
  · simp [profile, Polynomial.eval_add]

theorem no_miss (base : Wire) (seed : List UInt8) (out : List Bool) :
    ¬ missingHistory (wire base) 0 seed out [] := by
  rintro ⟨a, c, _, steps, accepted, no⟩
  have n := Nat.eq_zero_of_le_zero steps
  have same : c.zn = c.z0 := by
    rw [n] at accepted
    cases eqn : c.proof with
    | none =>
      simp only [eqn, LaneIVC.verify, true_and, ite_eq_left_iff] at accepted
      by_contra h
      cases accepted h
    | some p => simp [eqn, LaneIVC.verify] at accepted
  exact no ⟨[], rfl, n.symm, trivial, same.symm⟩

theorem zero_advantage (base : Wire) (n : ℕ) {b : ℕ → ℕ} (A : Run b) :
    advantage n (missingHistory (wire base) 0) A extractor = 0 := by
  classical
  simp [advantage, loss, extractor, no_miss]

theorem history (base : Wire) (attack : MachineProfile) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A →
      ∃ (e : ℕ → ℕ) (E : Run e), profile.Admits e E ∧
        advantage 32 (missingHistory (wire base) 0) A E ≤ 0 := by
  intro b A _
  exact ⟨fun _ => 0, extractor, extractor_admitted, (zero_advantage base 32 A).le⟩

theorem evidence (base : Wire) (attack : MachineProfile) :
    EvidenceReduction 0 (wire base) attack profile profile profile 0 := by
  intro b A _
  refine ⟨fun _ => 0, fun _ => 0, fun _ => 0, extractor, extractor, extractor,
    extractor_admitted, extractor_admitted, extractor_admitted, ?_⟩
  rw [zero_advantage]
  unfold evidenceChance
  positivity

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ZeroDepth
