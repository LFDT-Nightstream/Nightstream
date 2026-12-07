import ProtogaLattice.Implementation.Machines.Cost.Lane

/-!
# Reading a deployed CCS column exponent

`CcsSummary::unpadded` in `crates/protogalattice/src/circuit/ccs/mod.rs` accepts column exponents from 1
through `MAX_LOG_SIZE = 30`. In the Lean cost model, `KeyInput.bytes` encodes the exponent and
`KeyInput.keyBytes` encodes the dimension using comma-terminated binary numerals.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost

open CompilerModel Protocols.IVC Turing

abbrev ColumnExponent := Fin 31

def dimensionMachine : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ _ := UInt8
  Λ := Unit
  main := ()
  σ := Fin 32 × Bool
  initialState := (0, false)
  m _ := .branch Prod.snd
    (.branch (fun st => st.1 == 0)
      (.push () (fun _ => 49) (.load (fun _ => (0, false)) .halt))
      (.push () (fun _ => 48) (.load (fun st => (st.1 - 1, true)) (.goto fun _ => ()))))
    (.pop () (fun st c =>
      if c == some 44 then (st.1, true)
      else (2 * st.1 + (if c == some 49 then 1 else 0), false))
      (.branch Prod.snd (.push () (fun _ => 44) (.goto fun _ => ())) (.goto fun _ => ())))

def dimensionSteps (e : ColumnExponent) := (Nat.toDigits 2 e.val).length + e.val + 2

set_option maxRecDepth 20000 in
theorem dimensionMachine_runs (e : ColumnExponent) (tail : List UInt8) :
    (flip bind dimensionMachine.step)^[dimensionSteps e]
      (some (Turing.initList dimensionMachine (bits [e.val] ++ tail))) =
        some (Turing.haltList dimensionMachine (bits [2 ^ e.val] ++ tail)) := by
  fin_cases e <;> rfl

theorem dimensionSteps_le (e : ColumnExponent) : dimensionSteps e ≤ 37 := by
  have bound := (Nat.length_toDigits_le_iff (n := e.val) (by decide : 1 < 2) (by decide : 0 < 5)).mpr
    (show e.val < 2 ^ 5 by omega)
  unfold dimensionSteps
  omega

set_option maxRecDepth 20000 in
theorem dimensionMachine_controlSize : controlSize dimensionMachine = 335 := by
  change Nat.card (Fin 32 × Bool) + Nat.card Unit + Nat.card Unit +
    (∑ _k : Unit, Nat.card UInt8) + (∑ l : Unit, statementSize dimensionMachine (dimensionMachine.m l)) = _
  simp
  decide

theorem dimensionMachine_cost :
    computesWithin 335 (fun p : ColumnExponent × List UInt8 => bits [p.1.val] ++ p.2)
      (fun p => bits [2 ^ p.1.val] ++ p.2) (fun _ => 37) := by
  refine ⟨⟨dimensionMachine, Equiv.refl _, Equiv.refl _⟩, fun _ => (inferInstance : Finite UInt8),
    dimensionMachine_controlSize.le, fun ⟨e, tail⟩ =>
      ⟨{ steps := dimensionSteps e, evals_in_steps := ?_, steps_le_m := dimensionSteps_le e }⟩⟩
  change (flip bind dimensionMachine.step)^[dimensionSteps e]
    (some (initList dimensionMachine ((bits [e.val] ++ tail).map (id : UInt8 → UInt8)))) =
      some (haltList dimensionMachine ((bits [2 ^ e.val] ++ tail).map (id : UInt8 → UInt8)))
  erw [List.map_id, List.map_id]
  exact dimensionMachine_runs e tail

def KeyInput.blockDescription (s : KeyInput) : List UInt8 :=
  let b := s.app.block
  bits ([b.k, b.rows.length] ++ b.rows.flatMap rowWords ++ s.app.spans.length :: s.app.spans.map Span.word)

theorem KeyInput.request_after_seed (s : KeyInput) :
    s.bytes.drop 32 = bits [s.app.logCols] ++ s.blockDescription := by
  rw [KeyInput.bytes, List.drop_left' (show (List.ofFn s.seed).length = 32 from List.length_ofFn)]
  simp [bits, KeyInput.blockDescription]

theorem dimensionMachine_key_input :
    computesWithin 335 (fun s : BoundedKeyInput => s.val.bytes.drop 32)
      (fun s => bits [2 ^ s.val.app.logCols] ++ s.val.blockDescription) (fun _ => 37) := by
  obtain ⟨m, hfin, hcontrol, hrun⟩ := dimensionMachine_cost
  refine ⟨m, hfin, hcontrol, fun ⟨s, h⟩ => ?_⟩
  dsimp only
  rw [KeyInput.request_after_seed]
  exact hrun (⟨s.app.logCols, by omega⟩, s.blockDescription)

end ProtogaLattice.Exec.IVC.LaneCost
