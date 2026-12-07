import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStack
import ProtogaLattice.Implementation.Machines.Bytecode.TypedControl

/-! # One physical matrix solver call for all reply widths -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)
open PhysicalTapeFanout (outMem inMem)
open KeyOracleReplyStack (Stack)

variable (P : TM2ComputableAux (Option Bool) Bool)

private abbrev K := P.tm.K ⊕ Stack
private abbrev L := P.tm.Λ ⊕ (KeyOracleReplyStack.machine.Λ ⊕ Fin 3)
private abbrev V := P.tm.σ ⊕ Bool
private abbrev Γ : K P → Type | .inl k => P.tm.Γ k | .inr _ => Bool
private abbrev Code := TM2.Stmt (Γ P) (L P) (V P)
private abbrev phase (i : Fin 3) : L P := .inr (.inr i)

private def solver : Call P.tm.K (Γ P) P.tm.Λ P.tm.σ (L P) (V P) where
  stack := .inl
  label := .inl
  resume := phase P 0
  state := .inl
  localState := Sum.elim id fun _ => P.tm.initialState
  local_state _ := rfl

private def bit : V P → Bool := Sum.elim (fun _ => false) id

private def writer : Call Stack (Γ P) KeyOracleReplyStack.machine.Λ Bool (L P) (V P) where
  stack := .inr
  label := Sum.inr ∘ Sum.inl
  resume := phase P 2
  state := .inr
  localState := bit P
  local_state _ := rfl

private def transfer (src : K P) (dst : Stack) (read : Γ P src → Bool) (i : Fin 3) (done : Code P) : Code P :=
  .peek src (fun _ x => .inr x.isSome) (.branch (bit P)
    (.pop src (fun _ x => .inr ((x.map read).getD false))
      (.push (.inr dst) (bit P) (.goto fun _ => phase P i))) done)

private def code : L P → Code P
  | .inl l => (solver P).code (P.tm.m l)
  | .inr (.inl l) => (writer P).code (KeyOracleReplyStack.machine.m l)
  | .inr (.inr i) => ![
      transfer P (.inl P.tm.k₁) .saved P.outputAlphabet 0 (.goto fun _ => phase P 1),
      transfer P (.inr .saved) .raw id 1 (.goto fun _ => .inr (.inl KeyOracleReplyStack.machine.main)),
      .halt] i

abbrev machine : FinTM2 := by
  letI := P.tm.kFin
  letI := P.tm.ΛFin
  letI := P.tm.σFin
  exact {
    K := K P
    k₀ := .inl P.tm.k₀
    k₁ := .inr .out
    Γ := Γ P
    Γk₀Fin := P.tm.Γk₀Fin
    Λ := L P
    main := .inl P.tm.main
    σ := V P
    initialState := .inl P.tm.initialState
    m := code P }

theorem control : controlSize (machine P) = controlSize P.tm + 92 := by
  let _ := P.tm.kFin
  let _ := P.tm.ΛFin
  let _ := P.tm.σFin
  have left (l : P.tm.Λ) :
      statementSize (machine P) (code P (.inl l)) = statementSize P.tm (P.tm.m l) := by
    exact (nodes_eq (machine P) _).trans (((solver P).nodes_code (P.tm.m l)).trans (nodes_eq P.tm _).symm)
  have right (l : KeyOracleReplyStack.machine.Λ) :
      statementSize (machine P) (code P (.inr (.inl l))) = statementSize KeyOracleReplyStack.machine (KeyOracleReplyStack.machine.m l) := by
    exact (nodes_eq (machine P) _).trans (((writer P).nodes_code (KeyOracleReplyStack.machine.m l)).trans
      (nodes_eq KeyOracleReplyStack.machine _).symm)
  have bridgeSize : (∑ i : Fin 3, statementSize (machine P) (code P (phase P i))) = 13 := by
    simp only [Fin.sum_univ_succ, Fin.sum_univ_zero]; rfl
  unfold controlSize
  change Nat.card (V P) + Nat.card (L P) + Nat.card (K P) + (∑ k : K P, Nat.card (Γ P k)) +
    (∑ l : L P, statementSize (machine P) (code P l)) = _
  simp only [Nat.card_sum, Fintype.sum_sum_type]
  change _ + ((∑ k : P.tm.K, Nat.card (P.tm.Γ k)) + (∑ k : Stack, Nat.card Bool)) +
    ((∑ l : P.tm.Λ, statementSize (machine P) (code P (.inl l))) +
     ((∑ l : KeyOracleReplyStack.machine.Λ, statementSize (machine P) (code P (.inr (.inl l)))) +
      ∑ i : Fin 3, statementSize (machine P) (code P (phase P i)))) = _
  rw [bridgeSize]
  simp only [left,right,Nat.card_fin]
  have size : (∑ l : KeyOracleReplyStack.machine.Λ, statementSize KeyOracleReplyStack.machine (KeyOracleReplyStack.machine.m l)) = 53 := by
    rw [Fintype.sum_sum_type]
    simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fintype.sum_bool]
    rfl
  have card : Nat.card Stack = 5 := by rw [Nat.card_eq_fintype_card]; decide
  have boolCard : Nat.card Bool = 2 := by rw [Nat.card_eq_fintype_card]; decide
  simp only [size, card, Finset.sum_const, Finset.card_univ, ← Nat.card_eq_fintype_card, boolCard, smul_eq_mul]
  omega

private def store (left : ∀ k, List (P.tm.Γ k)) (right : Stack → List Bool) : ∀ k, List (Γ P k)
  | .inl k => left k | .inr k => right k

private def solverMemory (right : Stack → List Bool) : (solver P).Memory where
  extend left := store P left right
  stack_eq _ _ := rfl
  update_eq left k w := by
    funext j; cases j with
    | inr => rfl
    | inl j => by_cases h : j=k
               · subst j; simp [Function.update, solver, store]; rfl
               · simp [Function.update, solver, store, h]; rfl

private def writerMemory (left : ∀ k, List (P.tm.Γ k)) : (writer P).Memory where
  extend right := store P left right
  stack_eq _ _ := rfl
  update_eq right k w := by
    funext j; cases j with
    | inl => rfl
    | inr j => by_cases h : j=k
               · subst j; simp [Function.update, writer, store]; rfl
               · simp [Function.update, writer, store, h]; rfl

private def localStore (w : ℕ) (rev raw : List Bool) : Stack → List Bool
  | .raw => raw | .width => List.replicate w false | .slots | .out => [] | .saved => rev

private def bridge (w : ℕ) (i : Fin 3) (v : V P) (xs rev raw : List Bool) : (machine P).Cfg :=
  ⟨some (phase P i),v,store P (outMem P.tm (xs.map P.outputAlphabet.symm)) (localStore w rev raw)⟩

private theorem reverseOutput (w : ℕ) (xs rev : List Bool) (v : V P) :
    Runs (machine P) (bridge P w 0 v xs rev []) (bridge P w 1 (.inr false) [] (xs.reverse ++ rev) []) (xs.length+1) := by
  induction xs generalizing rev v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code P (phase P 0)) _ _) = _
    simp [code, phase, transfer, bridge, store, outMem, haltList, TM2.stepAux, bit]
    rfl
  | cons b xs ih =>
    have step : Runs (machine P) (bridge P w 0 v (b::xs) rev []) (bridge P w 0 (.inr b) xs (b::rev) []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code P (phase P 0)) _ _) = _
      simp [code, phase, transfer, bridge, store, localStore, outMem, haltList, TM2.stepAux, bit]
      congr 2
      funext k; cases k with
      | inl k => by_cases h : k = P.tm.k₁
                 · subst k; simp [Function.update, store]
                 · simp [Function.update, store,h]
      | inr k => cases k <;> rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::rev) (.inr b))

private theorem restore (w : ℕ) (rev raw : List Bool) (v : V P) :
    Runs (machine P) (bridge P w 1 v [] rev raw)
      ((writer P).config (writerMemory P (outMem P.tm [])) (KeyOracleReplyStack.start w (rev.reverse ++ raw))) (rev.length+1) := by
  induction rev generalizing raw v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code P (phase P 1)) _ _) = _
    simp [code, phase, transfer, bit, TM2.stepAux, store, localStore, writer, writerMemory, Call.config]
    congr 2
    funext k; cases k with
    | inl => rfl
    | inr k => cases k <;> rfl
  | cons b xs ih =>
    have step : Runs (machine P) (bridge P w 1 v [] (b::xs) raw) (bridge P w 1 (.inr b) [] xs (b::raw)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code P (phase P 1)) _ _) = _
      simp [code, phase, transfer, bridge, store, localStore, TM2.stepAux, bit]
      congr 2
      funext k; cases k with
      | inl => rfl
      | inr k => cases k <;> rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::raw) (.inr b))

def start (w : ℕ) (input : List (P.tm.Γ P.tm.k₀)) : (machine P).Cfg :=
  (solver P).config (solverMemory P (localStore w [] [])) (initList P.tm input)

theorem start_input (w : ℕ) (input : List (P.tm.Γ P.tm.k₀)) :
    Function.update (start P w []).stk (machine P).k₀ input = (start P w input).stk := by
  funext k
  rcases k with k|k
  · by_cases h : k = P.tm.k₀
    · subst k; simp [Function.update,start,solver,solverMemory,store,Call.config,initList,machine]
    · simp [Function.update,start,solver,solverMemory,store,Call.config,initList,machine,h]
  · rfl

def ready (w : ℕ) (xs : List Bool) : (machine P).Cfg :=
  ⟨none, .inr false, store P (outMem P.tm []) (KeyOracleReplyStack.ready w xs).stk⟩

theorem ready_memory (w : ℕ) (xs : List Bool) :
    (ready P w xs).stk = Function.update (start P w []).stk (machine P).k₁ xs := by
  funext k
  rcases k with k|k
  · change (haltList P.tm []).stk k = (initList P.tm []).stk k
    have nilCast {j l : P.tm.K} (eq : j=l) (h : List (P.tm.Γ j) = List (P.tm.Γ l)) :
        cast h ([] : List (P.tm.Γ j)) = [] := by cases eq; rfl
    trans ([] : List (P.tm.Γ k))
    · dsimp only [haltList]; split_ifs with h
      · exact nilCast h.symm _
      · rfl
    · symm
      dsimp only [initList]; split_ifs with h
      · exact nilCast h.symm _
      · rfl
  · cases k <;> rfl

theorem output (w : ℕ) (input : List (P.tm.Γ P.tm.k₀)) (xs : List Bool) (t : ℕ)
    (run : TM2OutputsInTime P.tm input (some (xs.map P.outputAlphabet.symm)) t) :
    ∃ steps ≤ t+5*xs.length+8, Runs (machine P) (start P w input) (ready P w (replyString w xs)) steps := by
  have left := (solver P).run (solverMemory P (localStore w [] [])) P.tm.m (code P) (fun _ => rfl) run.steps run.evals_in_steps
  change Runs (machine P) (start P w input) (bridge P w 0 (.inl P.tm.initialState) xs [] []) run.steps at left
  have rev := reverseOutput P w xs [] (.inl P.tm.initialState)
  have raw := restore P w xs.reverse [] (.inr false)
  simp only [List.append_nil, List.reverse_reverse, List.length_reverse] at rev raw
  obtain ⟨n,cost,validation⟩ := KeyOracleReplyStack.output w xs
  have right := (writer P).run (writerMemory P (outMem P.tm [])) KeyOracleReplyStack.machine.m (code P)
    (fun _ => rfl) n validation
  have stop : Runs (machine P) ((writer P).config (writerMemory P (outMem P.tm [])) (KeyOracleReplyStack.ready w (replyString w xs)))
      (ready P w (replyString w xs)) 1 := by apply runs_step; rfl
  have all := runs_join (runs_join (runs_join (runs_join left rev) raw) right) stop
  exact ⟨_, by have := run.steps_le_m; omega, all⟩

open AdaptiveFoldGame

abbrev matrixMachine := machine (KeyOraclePaperCall.machine P)
abbrev matrixStart (w : ℕ) (a : Params.ModuleSISGame.Input) (coins : List Bool) :=
  start (KeyOraclePaperCall.machine P) w (machineInput (matrix a) coins)
abbrev matrixReady (w : ℕ) (xs : List Bool) :=
  ready (KeyOraclePaperCall.machine P) w (replyString w xs)

theorem matrixCall (w : ℕ) (a : Params.ModuleSISGame.Input) (coins xs : List Bool) (t : ℕ)
    (run : TM2OutputsInTime P.tm ((machineInput (seedBits (KeyOracleMatrixTape.bytes a)) coins).map P.inputAlphabet.symm)
      (some (xs.map P.outputAlphabet.symm)) t) :
    ∃ n ≤ t+5*xs.length+2*coins.length+78801534990,
      Runs (matrixMachine P) (matrixStart P w a coins) (matrixReady P w xs) n := by
  obtain ⟨packed⟩ := KeyOraclePaperCall.solver P a [] coins xs t run
  obtain ⟨n,cost,ran⟩ := output (KeyOraclePaperCall.machine P) w (machineInput (matrix a ++ []) coins) xs _ packed
  exact ⟨n, by simp only [List.length_nil] at cost; omega, by simpa only [List.append_nil] using ran⟩

def meanBound (profile : MachineProfile) (tape : ℕ) :=
  (1+5*profile.control)*profile.time.eval 36507222016 + 5*(36507222016+1+tape)+2*tape+78801534990

private theorem finiteAlphabet (finite : ∀ k, Finite (P.tm.Γ k)) :
    ∀ k, Finite ((matrixMachine P).Γ k) := by
  change ∀ k : (PhysicalBitFilter.Stack ⊕ (P.tm.K ⊕ Fin 4)) ⊕ Stack,
    Finite (Γ (KeyOraclePaperCall.machine P) k)
  rintro ((k | k | k) | k)
  · cases k with
    | input => exact inferInstanceAs (Finite (Option Bool))
    | saved | out => exact inferInstanceAs (Finite Bool)
  · exact finite k
  · change Finite (if k.val < 2 then Option Bool else Bool)
    split <;> infer_instance
  · exact inferInstanceAs (Finite Bool)

theorem admitted (profile : MachineProfile) (tape : ℕ) (encoded : List Bool → (Fin tape → Bool) → List Bool)
    (admits : profile.Admits (fun _ => tape) encoded) :
    ∃ P : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite ((matrixMachine P).Γ k)) ∧ controlSize (matrixMachine P) ≤ profile.control+3391 ∧
      ∀ a : Params.ModuleSISGame.Input, ∃ work : (Fin tape → Bool) → ℕ,
        (∀ w r, ∃ n ≤ work r, Runs (matrixMachine P) (matrixStart P w a (List.ofFn r))
          (matrixReady P w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) n) ∧
        ∑ r, work r ≤ meanBound profile tape * 2^tape := by
  obtain ⟨cert,budget⟩ := admits.2
  refine ⟨cert.machine, finiteAlphabet cert.machine cert.finiteAlphabet, ?_, ?_⟩
  · rw [matrixMachine, control, KeyOraclePaperCall.control]
    omega
  intro a
  let raw := seedBits (KeyOracleMatrixTape.bytes a)
  let overhead := 5*(36507222016+1+tape)+2*tape+78801534990
  let work := fun r => cert.steps raw r + 5*(encoded raw r).length + 2*tape+78801534990
  refine ⟨work, ?_, ?_⟩
  · intro w r
    obtain ⟨run⟩ := cert.computes raw r
    simpa only [List.length_ofFn,raw,work] using matrixCall cert.machine w a (List.ofFn r) _ _ run
  · have width : raw.length = 36507222016 := by rw [seedBits_length, KeyOracleMatrixTape.size]
    have per (r : Fin tape → Bool) : work r ≤ (1+5*profile.control)*cert.steps raw r + overhead := by
      obtain ⟨run⟩ := cert.computes raw r
      have len := outputs_length_le _ run
      simp only [List.length_map,machineInput,List.length_append,List.length_cons,List.length_nil,
        List.length_ofFn,width] at len
      have scaled := Nat.mul_le_mul_left (cert.steps raw r) budget
      dsimp only [work,overhead]
      rw [Nat.add_mul,Nat.one_mul,Nat.mul_assoc,Nat.mul_comm profile.control]
      omega
    have sum := Finset.sum_le_sum (s := Finset.univ) (fun r _ => per r)
    have avg := cert.expected raw
    rw [width] at avg
    simp only [Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_const,Finset.card_univ,
      Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,smul_eq_mul] at sum
    apply sum.trans
    calc
      _ ≤ (1+5*profile.control)*(profile.time.eval 36507222016*2^tape) + 2^tape*overhead :=
        Nat.add_le_add_right (Nat.mul_le_mul_left _ avg) _
      _ = _ := by unfold meanBound; dsimp only [overhead]; ring

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleUniformCall
