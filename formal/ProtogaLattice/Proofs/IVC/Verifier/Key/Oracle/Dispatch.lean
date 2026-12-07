import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixReply
import ProtogaLattice.Implementation.Machines.Bytecode.ByteChoiceCost
import ProtogaLattice.Implementation.Machines.Bytecode.CountedWindow

/-! # Programmed word replies at arbitrary DR-011 addresses -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDispatch

open Turing Protocols.IVC BytePipeline IdealDR011 KeyOracleProgramming KeyOracleSimulator
open AdaptiveFoldGame.ModuleSISExperiment
open KeyOracleRawMachine (serialize)

structure Call where
  seed : SetupSeed
  address : OracleInput
  table : Table
  matrix : MatrixInput

private def request (p : Call) : KeyOracleAddress.Request := (p.seed,p.address)
private def tail (p : Call) := serialize (p.table p.address) ++ KeyOracleMatrixTape.bytes p.matrix

def input (p : Call) := KeyOracleAddress.input (request p) ++ tail p
noncomputable def output (p : Call) := serialize (embed p.table p.seed (entries p.matrix) p.address) ++ KeyOracleMatrixTape.bytes p.matrix

def transitions (p : Call) := match decode p.seed p.address with
  | none => 6
  | some e => 2*KeyOracleMatrixTape.index e+698

private def tagged (p : Call) := (KeyOracleAddress.decision (request p) ++ List.ofFn p.address) ++ tail p

private def branchTime (p : Call) := match decode p.seed p.address with
  | none => 3
  | some e => 2*KeyOracleMatrixTape.index e+695

private theorem branch : ByteTime.Timed (1373+2315367530+6) branchTime tagged output := by
  obtain ⟨right,bound,hit⟩ := KeyOracleMatrixReply.timed
  let := right.kDec
  let := right.kFin
  let := right.lFin
  let := right.vFin
  let left := CountedWindow.dropProgram 85
  refine ⟨⟨ByteChoice.program left right.program⟩,?_,fun p => ?_⟩
  · have h := ByteChoice.control left right.program
    have leftSize : controlSize left.tm = 1373 := CountedWindow.drop_control 85
    change controlSize right.program.tm ≤ _ at bound
    rw [leftSize] at h
    exact h.trans (by omega)
  · change Nonempty (TM2OutputsInTime (ByteChoice.program left right.program).tm (tagged p) (some (output p)) (branchTime p))
    cases d : decode p.seed p.address with
    | none =>
      have miss : ¬ ∃ e, oracleInput p.seed e = p.address := by
        rintro ⟨e,eqn⟩
        rw [(decode_entry ..).mpr eqn] at d
        contradiction
      have out : output p = tail p := by simp only [output,embed,KeyOracleProgramming.program,dite_eq_right miss,tail]
      have len : (List.ofFn p.address).length = 85 := (KeyOracleAddress.sizes (request p)).1
      have run := CountedWindow.drop_time 85 (List.ofFn p.address ++ tail p)
      erw [List.drop_left' len] at run
      have choice := ByteChoice.choose_left left right.program _ _ _ run
      simp only [tagged,KeyOracleAddress.decision,request,d,Option.isSome_none,KeyOracleAddress.flag,
        List.cons_append,List.nil_append,out,branchTime]
      exact choice
    | some e =>
      let canonical : KeyOracleMatrixReply.Call := ⟨p.seed,e,p.table p.address,p.matrix⟩
      have eqn := (decode_entry ..).mp d
      have bs : List.ofFn p.address = IdealDR011.query p.seed e := eqn ▸ oracleInput_bytes p.seed e
      have out : output p = KeyOracleMatrixReply.output canonical := by
        unfold output KeyOracleMatrixReply.output
        change serialize (embed p.table p.seed (entries p.matrix) p.address) ++ _ =
          serialize (replaceWords (p.table p.address) (entries p.matrix e)) ++ _
        rw [← eqn,embed_at,replace_eq]; rfl
      have choice := ByteChoice.choose_right left right.program _ _ _ (hit canonical)
      simp only [tagged,KeyOracleAddress.decision,request,d,Option.isSome_some,KeyOracleAddress.flag,
        ite_true,List.cons_append,List.nil_append,out,branchTime,bs]
      simp only [KeyOracleMatrixReply.input,canonical,List.append_assoc] at choice
      exact choice

theorem timed : ByteTime.Timed 2315401085 transitions input output := by
  have test := KeyOracleAddress.route request tail
  have run := (ByteTime.constant test).thenRun branch
  apply run.enlarge
  intro p
  cases h : decode p.seed p.address <;> simp only [branchTime,transitions,h] <;> rw [Nat.add_comm 1, Nat.add_assoc]

theorem all_addresses : computesWithin 2315401085 input output transitions := timed.realizes

open OracleComp KeyOracleGame

inductive Answered (m : TM2ComputableAux UInt8 UInt8) (seed : SetupSeed) (table : Table) (a : MatrixInput)
    {α : Type} : OracleComp Words α → α → ℕ → Prop
  | pure (v : α) : Answered m seed table a (.pure v) v 0
  | read {x : OracleInput} {next : Stream → OracleComp Words α} {w : Stream} {v : α} {t rest : ℕ}
      (run : TM2OutputsInTime m.tm ((input ⟨seed,x,table,a⟩).map m.inputAlphabet.symm)
        (some ((serialize w ++ KeyOracleMatrixTape.bytes a).map m.outputAlphabet.symm)) t)
      (tail : Answered m seed table a (next w) v rest) :
      Answered m seed table a (.queryBind x next) v (run.steps+rest)

attribute [local irreducible] embed entries transitions serialize KeyOracleMatrixTape.bytes in
theorem adaptive_calls :
    ∃ m : TM2ComputableAux UInt8 UInt8, (∀ k, Finite (m.tm.Γ k)) ∧ controlSize m.tm ≤ 2315401085 ∧
      ∀ {α : Type} (seed : SetupSeed) (table : Table) (a : MatrixInput) (B : OracleComp Words α),
        let oracle := (⟨embed table seed (entries a)⟩ : QueryImpl Words Id)
        ∃ t ≤ ((runLog oracle B).map (fun r => transitions ⟨seed,r.1,table,a⟩)).sum,
          Answered m seed table a B (evalWithAnswerFn oracle B) t := by
  obtain ⟨m,finite,hc,run⟩ := all_addresses
  refine ⟨m,finite,hc,?_⟩
  intro α seed table a B
  dsimp only
  induction B using OracleComp.inductionOn with
  | pure v => exact ⟨0,Nat.zero_le _,Answered.pure v⟩
  | query_bind x k ih =>
    obtain ⟨step⟩ := run ⟨seed,x,table,a⟩
    obtain ⟨t,le,rest⟩ := ih (embed table seed (entries a) x)
    refine ⟨step.steps+t,?_,?_⟩
    · rw [runLog_query_bind,List.map_cons,List.sum_cons]
      exact Nat.add_le_add step.steps_le_m le
    · exact Answered.read (m := m) (seed := seed) (table := table) (a := a) (x := x) (next := k)
        (t := transitions ⟨seed,x,table,a⟩) (w := embed table seed (entries a) x) step rest

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleDispatch
