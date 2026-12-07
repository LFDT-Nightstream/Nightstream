import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthSymbols
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.TapeLoader
import ProtogaLattice.Implementation.Machines.Bytecode.StackRouting

/-! # Physical preparation of the reduction input, coin tapes and reply width -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)

inductive Extra | raw | scratch | solver | ticks | outer deriving DecidableEq
instance : Fintype Extra := ⟨{.raw,.scratch,.solver,.ticks,.outer}, by intro k; cases k <;> decide⟩

private abbrev W := KeyOracleWidthLoader.Stack
private abbrev T := KeyOracleTapeLoader.Stack
abbrev Port := W ⊕ Extra
abbrev Symbol : Port → Type | .inl k => KeyOracleWidthSymbols.Symbol k | .inr _ => Option Bool
private abbrev Stage (e : ℕ) := Fin 4 ⊕ Option (KeyOracleWidthSymbols.physical e).Λ

private def route : T → Port
  | .input => .inl .input | .raw => .inr .raw | .scratch => .inr .scratch
  | .solver => .inr .solver | .ticks => .inr .ticks | .outer => .inr .outer

private def tape (e : ℕ) : Call T Symbol (Fin 4) (Option Bool) (Stage e) (Option Bool) where
  stack := route
  label := .inl
  resume := .inr (some (KeyOracleWidthSymbols.physical e).main)
  state := id
  localState := id
  local_state _ := rfl

private def width (e : ℕ) : Call W Symbol (KeyOracleWidthSymbols.physical e).Λ (Option Bool) (Stage e) (Option Bool) where
  stack := .inl
  label := .inr ∘ some
  resume := .inr none
  state := id
  localState := id
  local_state _ := rfl

private theorem symbols : (fun _ : T => Option Bool) = Symbol ∘ route := by funext k; cases k <;> rfl

private def code (bits e : ℕ) : Stage e → TM2.Stmt Symbol (Stage e) (Option Bool)
  | .inl l => (tape e).code (cast (congrArg (fun a => TM2.Stmt a _ _) symbols) ((KeyOracleTapeLoader.machine bits).m l))
  | .inr (some l) => (width e).code ((KeyOracleWidthSymbols.physical e).m l)
  | .inr none => .pop (.inl .base) (fun _ x => some x.isSome)
      (.branch (fun v => v.getD false) (.goto fun _ => .inr none) (.load (fun _ => none) .halt))

abbrev machine (bits e : ℕ) : FinTM2 where
  K := Port
  k₀ := .inr .raw
  k₁ := .inl .width
  Γ := Symbol
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := Stage e
  main := .inl 0
  σ := Option Bool
  initialState := none
  m := code bits e

theorem control (bits e : ℕ) : controlSize (machine bits e) = 2*bits+e+539 := by
  let tm := machine bits e
  let A := KeyOracleTapeLoader.machine bits
  let B := KeyOracleWidthSymbols.physical e
  let size (l : Stage e) := statementSize tm (tm.m l)
  have left (l : Fin 4) : size (.inl l) = statementSize A (A.m l) :=
    (nodes_eq ..).trans (((tape e).nodes_code _).trans ((nodes_cast symbols _).trans (nodes_eq ..).symm))
  have right (l : B.Λ) : size (.inr (some l)) = statementSize B (B.m l) :=
    (nodes_eq ..).trans (((width e).nodes_code _).trans (nodes_eq ..).symm)
  have stop : size (.inr none) = 5 := rfl
  have ha := KeyOracleTapeLoader.control bits
  have hb := KeyOracleWidthSymbols.control e
  have cardT : Fintype.card T = 6 := by decide
  have cardW : Fintype.card W = 6 := by decide
  have cardE : Fintype.card Extra = 5 := by decide
  have ws : (∑ k : W, Nat.card (KeyOracleWidthSymbols.Symbol k)) = 13 := by
    rw [show (Finset.univ : Finset W) = {.input,.saved,.base,.width,.product,.exponent} by rfl]
    simp [KeyOracleWidthSymbols.Symbol,Nat.card_eq_fintype_card]
  have a : 31 + (∑ l : Fin 4, statementSize A (A.m l)) = 2*bits+56 := by
    simpa [controlSize,A,KeyOracleTapeLoader.machine,Nat.card_eq_fintype_card,cardT] using ha
  have b : 33 + (∑ l : B.Λ, statementSize B (B.m l)) = e+484 := by
    change _ + _ + _ + (∑ k : W, Nat.card (KeyOracleWidthSymbols.Symbol k)) + _ = _ at hb
    rw [ws] at hb
    simpa [B,KeyOracleWidthSymbols.physical,KeyOracleWidthLoader.machine,Nat.card_eq_fintype_card,cardW] using hb
  unfold controlSize
  change Nat.card (Option Bool) + Nat.card (Stage e) + Nat.card Port + (∑ k : Port, Nat.card (Symbol k)) + (∑ l, size l) = _
  rw [Fintype.sum_sum_type size,Fintype.sum_option,Fintype.sum_sum_type (fun k : Port => Nat.card (Symbol k))]
  change _ + _ + _ + ((∑ k : W, Nat.card (KeyOracleWidthSymbols.Symbol k)) + (∑ _ : Extra, Nat.card (Option Bool))) + _ = _
  rw [ws]
  simp only [left,right,stop]
  have labels : Nat.card (Stage e) = 16 := by simp [Nat.card_eq_fintype_card,Stage]
  have ports : Nat.card Port = 11 := by simp [Port,Nat.card_eq_fintype_card,cardW,cardE]
  have bitSymbol : Nat.card (Option Bool) = 3 := by simp [Nat.card_eq_fintype_card]
  rw [labels,ports,bitSymbol,Finset.sum_const,Finset.card_univ,cardE]
  change 58 + ((∑ l : Fin 4, statementSize A (A.m l)) + (5 + ∑ l : B.Λ, statementSize B (B.m l))) = _
  omega

private def tapeMemory (e : ℕ) : (tape e).Memory where
  extend st
    | .inl .input => st .input
    | .inl _ => []
    | .inr .raw => st .raw | .inr .scratch => st .scratch
    | .inr .solver => st .solver | .inr .ticks => st .ticks | .inr .outer => st .outer
  stack_eq st k := by cases k <;> rfl
  update_eq st k w := by funext j; rcases j with j|j <;> cases j <;> cases k <;> rfl

private def extras (outer pool : List Bool) : Extra → List (Option Bool)
  | .outer => outer.map some | .solver => pool.map some | _ => []

private def widthMemory (e : ℕ) (outer pool : List Bool) : (width e).Memory where
  extend st | .inl k => st k | .inr k => extras outer pool k
  stack_eq _ _ := rfl
  update_eq st k w := by funext j; rcases j with j|j <;> cases j <;> cases k <;> rfl

def memory (input outer pool : List Bool) (base w : ℕ) : ∀ k, List (Symbol k)
  | .inl .input => input.map some
  | .inl .base => List.replicate base false
  | .inl .width => List.replicate w false
  | .inl _ => []
  | .inr k => extras outer pool k

def ready (bits e : ℕ) (input outer pool : List Bool) (w : ℕ) : (machine bits e).Cfg :=
  ⟨none,none,memory input outer pool 0 w⟩

private theorem finish (bits e : ℕ) (input outer pool : List Bool) (b w : ℕ) (v : Option Bool) :
    Runs (machine bits e) ⟨some (.inr none),v,memory input outer pool b w⟩ (ready bits e input outer pool w) (b+1) := by
  induction b generalizing v with
  | zero =>
    apply runs_step
    change some (TM2.stepAux (code bits e (.inr none)) _ _) = _
    simp [code,TM2.stepAux,ready,memory]
    congr 2
    funext j; rcases j with j|j <;> cases j <;> rfl
  | succ b ih =>
    have one : Runs (machine bits e) ⟨some (.inr none),v,memory input outer pool (b+1) w⟩
        ⟨some (.inr none),some true,memory input outer pool b w⟩ 1 := by
      apply runs_step
      change some (TM2.stepAux (code bits e (.inr none)) _ _) = _
      simp [code,TM2.stepAux,memory,List.replicate_succ]
      congr 2
      funext j; rcases j with j|j <;> cases j <;> rfl
    simpa [Nat.add_comm 1] using runs_join one (ih (some true))

private theorem tapeCfg (e : ℕ) (pc : Option (Fin 4)) (v : Option Bool) (st : T → List (Option Bool)) :
    (tape e).config (tapeMemory e) ((tape e).reindex symbols ⟨pc,v,st⟩) =
      ⟨some (pc.elim (tape e).resume Sum.inl),v,fun j => match j with
        | .inl .input => st .input | .inl _ => []
        | .inr .raw => st .raw | .inr .scratch => st .scratch | .inr .solver => st .solver
        | .inr .ticks => st .ticks | .inr .outer => st .outer⟩ := by
  let c := tape e
  let m := tapeMemory e
  let x : TM2.Cfg (fun _ : T => Option Bool) (Fin 4) (Option Bool) := ⟨pc,v,st⟩
  have h (k : T) := c.config_on symbols m x k
  dsimp only [x] at h
  simp only [c.reindex_cfg symbols pc v st] at h
  rw [c.reindex_cfg symbols pc v st]
  unfold Call.config
  congr 1
  funext j
  rcases j with k|k
  · cases k
    case input => exact h .input
    all_goals rfl
  · cases k
    case raw => exact h .raw
    case scratch => exact h .scratch
    case solver => exact h .solver
    case ticks => exact h .ticks
    case outer => exact h .outer

theorem load (bits e fuel u : ℕ) (payload raw : List Bool) (size : raw.length = fuel*bits+fuel) :
    let input := reductionInput u payload
    let coins := splitMachineCoins fuel bits raw
    let b := widthBase u payload
    Runs (machine bits e) (initList (machine bits e) (machineInput input raw)) (ready bits e input coins.1 coins.2 (64*b^e))
      (2*input.length + 2*fuel + 4 + KeyOracleWidthLoader.time e u payload + b + 1) := by
  let input := reductionInput u payload
  let coins := splitMachineCoins fuel bits raw
  let b := widthBase u payload
  let A := KeyOracleTapeLoader.machine bits
  let B := KeyOracleWidthSymbols.physical e
  let tm := machine bits e
  let first := initList A (machineInput input raw)
  let second := KeyOracleTapeLoader.ready bits input coins.1 coins.2
  let third := initList B (input.map some)
  let fourth := KeyOracleWidthSymbols.ready e input b
  let before (x : A.Cfg) := (tape e).config (tapeMemory e) ((tape e).reindex symbols x)
  let after (x : B.Cfg) := (width e).config (widthMemory e coins.1 coins.2) x
  have one := (tape e).run_reindexed symbols (tapeMemory e) A.m tm.m (fun _ => rfl) _ (KeyOracleTapeLoader.load_pool bits fuel input raw size)
  have two := (width e).run (widthMemory e coins.1 coins.2) B.m tm.m (fun _ => rfl) _ (KeyOracleWidthSymbols.load e u payload)
  change Runs tm (before first) (before second) _ at one
  change Runs tm (after third) (after fourth) _ at two
  have beginEq : before first = initList tm (machineInput input raw) := by
    unfold before first initList
    erw [tapeCfg]
    congr 1
    funext j; rcases j with j|j <;> cases j <;> rfl
  have middle : before second = after third := by
    unfold before after second KeyOracleTapeLoader.ready third initList
    erw [tapeCfg]
    congr 1
    funext j; rcases j with j|j <;> cases j <;> rfl
  have endEq : after fourth = (⟨some (.inr none),none,memory input coins.1 coins.2 b (64*b^e)⟩ : tm.Cfg) := by
    unfold after fourth Call.config
    congr 1
    funext j; rcases j with j|j <;> cases j <;> first | rfl | exact List.map_id _
  rw [beginEq,middle] at one
  rw [endEq] at two
  simpa only [Nat.add_assoc] using runs_join (runs_join one two) (finish bits e input coins.1 coins.2 b (64*b^e) none)

theorem resources (bits e : ℕ) :
    controlSize (machine bits e) = 2*bits+e+539 ∧
    ∀ (fuel u : ℕ) (payload raw : List Bool), raw.length = fuel*bits+fuel →
      let input := reductionInput u payload
      let coins := splitMachineCoins fuel bits raw
      let b := widthBase u payload
      let t := 2*input.length + 2*fuel + 4 + KeyOracleWidthLoader.time e u payload + b + 1
      Runs (machine bits e) (initList (machine bits e) (machineInput input raw)) (ready bits e input coins.1 coins.2 (64*b^e)) t ∧
      t ≤ 3*input.length + 2*fuel + u + (payload.length+63)/64 + 9*(64*b^e) + 3*e + b + 12 := by
  refine ⟨control bits e,?_⟩
  intro fuel u payload raw size input coins b t
  refine ⟨load bits e fuel u payload raw size,?_⟩
  have limit := ((KeyOracleWidthLoader.resources e).2 u payload).2
  dsimp only [t,input,b] at *
  omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInputLoader
