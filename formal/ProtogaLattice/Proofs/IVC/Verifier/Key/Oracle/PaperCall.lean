import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyWord

/-! # A Paper 2 matrix call with the solver's original coin tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall

open Turing Protocols.IVC AdaptiveFoldGame Params.ModuleSISWire FanoutScan PhysicalTapeFanout
open PhysicalBitFilter (Stack)
open BytePipeline.BlockMap (Runs runs_step runs_join)
private abbrev R := KeyOracleQueryMatrix.machine
variable (Q : TM2ComputableAux (Option Bool) Bool)

private abbrev Code := Stmt R Q
private abbrev rd (k : Stack) : K R Q := .inl k
private abbrev dest : K R Q := .inr (.inl Q.tm.k₀)
private def flag (b : Bool) : V R Q := .inl b
private def value (v : V R Q) := v.elim id (fun _ => false)
private def go (i : Fin 7) : Code Q := .load (fun _ => flag Q false) (jump R Q i)

private def send (k : Stack) (s : (Γ R Q (rd Q k)) → Bool) (i : Fin 7) (done : Code Q) : Code Q :=
  .peek (rd Q k) (fun _ x => flag Q x.isSome) <|
    .branch (value Q) (.pop (rd Q k) (fun _ x => flag Q ((x.map s).getD false)) <|
      .push (dest Q) (fun v => Q.inputAlphabet.symm (some (value Q v))) (go Q i)) done

private def code : L R Q → Code Q
  | .inl l => (leftCall R Q).code (R.tm.m l)
  | .inr (.inl l) => (rightCall R Q).code (Q.tm.m l)
  | .inr (.inr i) => ![
      .peek (rd Q .input) (fun _ x => flag Q x.isSome) (.branch (value Q)
        (.pop (rd Q .input) (fun _ x => flag Q (x.join.getD false))
          (.push (rd Q .saved) (value Q) (go Q 0))) (go Q 1)),
      send Q .saved id 1 (.push (dest Q) (fun _ => Q.inputAlphabet.symm none) (go Q 4)),
      .pop (rd Q .input) (fun _ x => flag Q x.join.isSome) (.branch (value Q) (go Q 2) (go Q 0)),
      PhysicalTapeSequence.finish R Q, send Q .out id 4 (enterRight R Q), .halt, .halt] i

abbrev machine : TM2ComputableAux (Option Bool) Bool :=
  { PhysicalTapeSequence.machine R Q with tm := { (PhysicalTapeSequence.machine R Q).tm with m := code Q } }

private def stores (xs : List (Option Bool)) (coins rev : List Bool) (tape : List (Q.tm.Γ Q.tm.k₀)) :=
  mem R Q (PhysicalBitFilter.mem xs coins rev) (inMem Q.tm tape) [] [] [] []

private def stage (i : Fin 7) (xs : List (Option Bool)) (coins rev : List Bool) (tape : List (Q.tm.Γ Q.tm.k₀)) :
    (machine Q).tm.Cfg := point (phase R Q i) (flag Q false) (stores Q xs coins rev tape)

private theorem putIn (xs ys cs rev tape) :
    Function.update (stores Q xs cs rev tape) (rd Q .input) ys = stores Q ys cs rev tape := by
  funext k; rcases k with k | k
  · cases k <;> rfl
  · cases k <;> rfl

private theorem putCoins (xs cs ds rev tape) :
    Function.update (stores Q xs cs rev tape) (rd Q .saved) ds = stores Q xs ds rev tape := by
  funext k; rcases k with k | k
  · cases k <;> rfl
  · cases k <;> rfl

private theorem putRev (xs cs rev ys tape) :
    Function.update (stores Q xs cs rev tape) (rd Q .out) ys = stores Q xs cs ys tape := by
  funext k; rcases k with k | k
  · cases k <;> rfl
  · cases k <;> rfl

private theorem putTape (xs cs rev tape ys) :
    Function.update (stores Q xs cs rev tape) (dest Q) ys = stores Q xs cs rev ys := by
  funext k; rcases k with k | (k | k)
  · rfl
  · by_cases h : k = Q.tm.k₀
    · subst k; simp [stores,dest,mem,inMem,initList]
    · simp [stores,dest,mem,inMem,initList,h]
  · rfl

private theorem topIn (xs cs rev tape) : stores Q xs cs rev tape (rd Q .input) = xs := rfl
private theorem topCoin (xs cs rev tape) : stores Q xs cs rev tape (rd Q .saved) = cs := rfl
private theorem topRev (xs cs rev tape) : stores Q xs cs rev tape (rd Q .out) = rev := rfl
private theorem topTape (xs cs rev tape) : stores Q xs cs rev tape (dest Q) = tape := by
  simp [stores,dest,mem,inMem,initList]

private theorem padding (tail coins rev : List Bool) :
    Runs (machine Q).tm (stage Q 2 (machineInput tail coins) [] rev [])
      (stage Q 0 (coins.map some) [] rev []) (tail.length+1) := by
  induction tail with
  | nil =>
    apply runs_step
    change some (TM2.stepAux ((code Q) (phase R Q 2)) _ _) = _
    simp [code,phase,go,jump,TM2.stepAux,flag,value,stage,point,machineInput,topIn,putIn]
    rfl
  | cons b bs ih =>
    have h : Runs (machine Q).tm (stage Q 2 (machineInput (b::bs) coins) [] rev [])
        (stage Q 2 (machineInput bs coins) [] rev []) 1 := by
      apply runs_step
      change some (TM2.stepAux ((code Q) (phase R Q 2)) _ _) = _
      simp [code,phase,stage,point,TM2.stepAux,machineInput,flag,value,go,jump,topIn,putIn]
      rfl
    simpa only [List.length_cons,Nat.add_comm 1 (bs.length+1)] using runs_join h ih

private theorem collectCoins (coins cs rev : List Bool) :
    Runs (machine Q).tm (stage Q 0 (coins.map some) cs rev [])
      (stage Q 1 [] (coins.reverse ++ cs) rev []) (coins.length+1) := by
  induction coins generalizing cs with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code Q (phase R Q 0)) _ _) = _
    simp [code,phase,go,jump,TM2.stepAux,flag,value,stage,point,topIn]
    rfl
  | cons b bs ih =>
    have h : Runs (machine Q).tm (stage Q 0 ((b::bs).map some) cs rev [])
        (stage Q 0 (bs.map some) (b::cs) rev []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code Q (phase R Q 0)) _ _) = _
      simp [code,phase,go,jump,TM2.stepAux,flag,value,stage,point,topIn,putIn,topCoin,putCoins]
      rfl
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.add_comm 1 (bs.length+1)]
      using runs_join h (ih (b::cs))

private def symbol (b : Bool) := Q.inputAlphabet.symm (some b)

private theorem sendCoins (cs rev : List Bool) (tape : List (Q.tm.Γ Q.tm.k₀)) :
    Runs (machine Q).tm (stage Q 1 [] cs rev tape)
      (stage Q 4 [] [] rev (Q.inputAlphabet.symm none :: (cs.reverse.map (symbol Q) ++ tape))) (cs.length+1) := by
  induction cs generalizing tape with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code Q (phase R Q 1)) _ _) = _
    simp [code,phase,send,go,jump,TM2.stepAux,flag,value,stage,point,topCoin,topTape,putTape]
    rfl
  | cons b bs ih =>
    have h : Runs (machine Q).tm (stage Q 1 [] (b::bs) rev tape)
        (stage Q 1 [] bs rev (symbol Q b :: tape)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code Q (phase R Q 1)) _ _) = _
      simp [code,phase,send,go,jump,TM2.stepAux,flag,value,stage,point,topCoin,putCoins,topTape,putTape,symbol]
      rfl
    simpa only [List.reverse_cons,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.singleton_append,
      List.length_cons,Nat.add_comm 1 (bs.length+1)] using runs_join h (ih (symbol Q b :: tape))

private def ready (tape : List (Q.tm.Γ Q.tm.k₀)) : (machine Q).tm.Cfg :=
  point (.inr (.inl Q.tm.main)) (.inr (.inl Q.tm.initialState)) (stores Q [] [] [] tape)

private theorem sendMatrix (rev : List Bool) (tape : List (Q.tm.Γ Q.tm.k₀)) :
    Runs (machine Q).tm (stage Q 4 [] [] rev tape)
      (ready Q (rev.reverse.map (symbol Q) ++ tape)) (rev.length+1) := by
  induction rev generalizing tape with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code Q (phase R Q 4)) _ _) = _
    simp [code,phase,send,enterRight,TM2.stepAux,flag,value,point,topRev,ready]
    rfl
  | cons b bs ih =>
    have h : Runs (machine Q).tm (stage Q 4 [] [] (b::bs) tape)
        (stage Q 4 [] [] bs (symbol Q b :: tape)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code Q (phase R Q 4)) _ _) = _
      simp [code,phase,send,go,jump,TM2.stepAux,flag,value,stage,point,topRev,putRev,topTape,putTape,symbol]
      rfl
    simpa only [List.reverse_cons,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.singleton_append,
      List.length_cons,Nat.add_comm 1 (bs.length+1)] using runs_join h (ih (symbol Q b :: tape))

theorem control : controlSize (machine Q).tm = controlSize Q.tm + 3299 := by
  let _ := Q.tm.ΛFin
  let size := fun l => statementSize (machine Q).tm (code Q l)
  let old := fun l => statementSize (PhysicalTapeSequence.machine R Q).tm (PhysicalTapeSequence.code R Q l)
  have same (s : Code Q) : statementSize (machine Q).tm s = statementSize (PhysicalTapeSequence.machine R Q).tm s := by
    induction s <;> simp_all [statementSize]
  have left (l : R.tm.Λ) : size (.inl l) = old (.inl l) := same _
  have right (l : Q.tm.Λ) : size (.inr (.inl l)) = old (.inr (.inl l)) := same _
  have delta : (∑ l, size l) = (∑ l, old l)+17 := by
    rw [Fintype.sum_sum_type,Fintype.sum_sum_type (f := fun l : Q.tm.Λ ⊕ Fin 7 => size (.inr l)),
      Fintype.sum_sum_type (f := old),Fintype.sum_sum_type (f := fun l : Q.tm.Λ ⊕ Fin 7 => old (.inr l))]
    simp only [left,right]
    have oldCost : (∑ i : Fin 7, old (.inr (.inr i))) = 18 := by
      simp only [Fin.sum_univ_succ,Fin.sum_univ_zero]; rfl
    have newCost : (∑ i : Fin 7, size (.inr (.inr i))) = 35 := by
      simp only [Fin.sum_univ_succ,Fin.sum_univ_zero]; rfl
    rw [oldCost,newCost]; omega
  calc
    _ = controlSize (PhysicalTapeSequence.machine R Q).tm + 17 := by
      unfold controlSize
      change _ + (∑ l, size l) = (_ + (∑ l, old l))+17
      rw [delta,← Nat.add_assoc]
    _ = _ := by rw [PhysicalTapeSequence.control,KeyOracleQueryMatrix.resources.1]; omega

private theorem route (query raw tail coins : List Bool) (n : ℕ)
    (read : Runs R.tm (KeyOracleQueryMatrix.boundary (some R.tm.main) (query.map some ++ machineInput tail coins) [])
      (KeyOracleQueryMatrix.boundary none (machineInput tail coins) (raw.reverse ++ [])) n) :
    Runs (machine Q).tm (initList (machine Q).tm (machineInput (query ++ tail) coins))
      (ready Q ((machineInput raw coins).map Q.inputAlphabet.symm)) (n+tail.length+2*coins.length+raw.length+4) := by
  let suffix := machineInput tail coins
  have scan := (leftCall R Q).run (PhysicalTapeSequence.leftStorage R Q (inMem Q.tm [])) R.tm.m (code Q)
    (fun _ => rfl) _ (a := KeyOracleQueryMatrix.boundary (some R.tm.main) ((query).map some ++ suffix) [])
    (b := KeyOracleQueryMatrix.boundary none suffix (raw.reverse ++ []))
    read
  have init : initList (machine Q).tm (machineInput (query ++ tail) coins) =
      (leftCall R Q).config (PhysicalTapeSequence.leftStorage R Q (inMem Q.tm []))
        (KeyOracleQueryMatrix.boundary (some R.tm.main) ((query).map some ++ suffix) []) := by
    apply congrArg (TM2.Cfg.mk _ _)
    funext k; rcases k with k | (k | k)
    · cases k <;> simp [machineInput,suffix,List.append_assoc,PhysicalTapeSequence.leftStorage,
        leftCall,KeyOracleQueryMatrix.boundary,mem] <;> rfl
    · by_cases h : k = Q.tm.k₀
      · subst k; simp [initList,PhysicalTapeSequence.leftStorage,mem,inMem]
      · simp [initList,PhysicalTapeSequence.leftStorage,mem,inMem,h]
    · fin_cases k <;> rfl
  simp only [List.append_nil] at scan
  change Runs (machine Q).tm _ (stage Q 2 suffix [] raw.reverse []) _ at scan
  rw [init]
  have p := runs_join scan (padding Q tail coins raw.reverse)
  have c := collectCoins Q coins [] raw.reverse
  simp only [List.append_nil] at c
  have d := sendCoins Q coins.reverse raw.reverse []
  simp only [List.append_nil,List.reverse_reverse,List.length_reverse] at d
  have r := sendMatrix Q raw.reverse (Q.inputAlphabet.symm none :: coins.map (symbol Q))
  simp only [List.reverse_reverse,List.length_reverse] at r
  have run := runs_join (runs_join (runs_join p c) d) r
  simp only [machineInput,List.map_append,List.map_map,List.map_cons,List.append_assoc,
    List.singleton_append,Function.comp_def] at run ⊢
  rw [show n+tail.length+2*coins.length+raw.length+4 =
    n+(tail.length+1)+(coins.length+1)+(coins.length+1)+(raw.length+1) by omega]
  exact run

theorem handoff (a : Params.ModuleSISGame.Input) (tail coins : List Bool) :
    let raw := seedBits (KeyOracleMatrixTape.bytes a)
    Runs (machine Q).tm (initList (machine Q).tm (machineInput (matrix a ++ tail) coins))
      (ready Q ((machineInput raw coins).map Q.inputAlphabet.symm))
      (KeyOracleQueryMatrix.steps a+tail.length+2*coins.length+36507222020) := by
  have h := route Q (matrix a) (seedBits (KeyOracleMatrixTape.bytes a)) tail coins _
    ((KeyOracleQueryMatrix.resources.2 a (machineInput tail coins) []).2)
  simpa only [seedBits_length,KeyOracleMatrixTape.size,Nat.add_assoc] using h

private theorem finishStep (store : ∀ k, List (Γ R Q k)) :
    (machine Q).tm.step (point (phase R Q 3) (.inr (.inl Q.tm.initialState)) store) =
      some ⟨none, .inl false, store⟩ := rfl

private theorem terminal (out : List (Q.tm.Γ Q.tm.k₁)) :
    mem R Q (PhysicalBitFilter.mem [] [] []) (outMem Q.tm out) [] [] [] [] =
      (haltList (machine Q).tm out).stk := by
  funext k; rcases k with k | (k | k)
  · cases k <;> rfl
  · by_cases h : k = Q.tm.k₁
    · subst k; simp [mem,outMem,haltList,machine,PhysicalTapeSequence.machine]
    · simp [mem,outMem,haltList,machine,PhysicalTapeSequence.machine,h]
  · fin_cases k <;> rfl

theorem solver (a : Params.ModuleSISGame.Input) (tail coins xs : List Bool) (t : ℕ)
    (ran : TM2OutputsInTime Q.tm ((machineInput (seedBits (KeyOracleMatrixTape.bytes a)) coins).map Q.inputAlphabet.symm)
      (some (xs.map Q.outputAlphabet.symm)) t) :
    Nonempty (TM2OutputsInTime (machine Q).tm (machineInput (matrix a ++ tail) coins)
      (some (xs.map Q.outputAlphabet.symm)) (t+tail.length+2*coins.length+78801534982)) := by
  have body := (rightCall R Q).run (PhysicalTapeSequence.rightMemory R Q (PhysicalBitFilter.mem [] [] []) [] [] [] [])
    Q.tm.m (code Q) (fun _ => rfl) ran.steps ran.evals_in_steps
  change Runs (machine Q).tm (ready Q _) (cfg R Q 3 (.inr (.inl Q.tm.initialState))
    (PhysicalBitFilter.mem [] [] []) (outMem Q.tm (xs.map Q.outputAlphabet.symm)) [] [] [] []) ran.steps at body
  have last : Runs (machine Q).tm (cfg R Q 3 (.inr (.inl Q.tm.initialState))
      (PhysicalBitFilter.mem [] [] []) (outMem Q.tm (xs.map Q.outputAlphabet.symm)) [] [] [] [])
      (haltList (machine Q).tm (xs.map Q.outputAlphabet.symm)) 1 := by
    apply runs_step
    exact (finishStep Q _).trans (congrArg some (congrArg (fun st => (⟨none,flag Q false,st⟩ : (machine Q).tm.Cfg)) (terminal Q (xs.map Q.outputAlphabet.symm))))
  have run := runs_join (runs_join (handoff Q a tail coins) body) last
  refine ⟨{ steps := _, evals_in_steps := run, steps_le_m := ?_ }⟩
  have bound := (KeyOracleQueryMatrix.resources.2 a [] []).1
  have elapsed := ran.steps_le_m
  omega

abbrev framed (w : ℕ) (padded : Bool := true) := machine (KeyOracleReplyWord.afterSolver Q w padded)

theorem resources_for (w : ℕ) (padded : Bool := true) :
    controlSize (framed Q w padded).tm ≤ controlSize Q.tm + KeyOracleReplyWord.controlBound w + 3342 ∧
    ∀ (a : Params.ModuleSISGame.Input) (tail coins xs : List Bool) (t : ℕ),
      TM2OutputsInTime Q.tm ((machineInput (seedBits (KeyOracleMatrixTape.bytes a)) coins).map Q.inputAlphabet.symm)
        (some (xs.map Q.outputAlphabet.symm)) t →
      Nonempty (TM2OutputsInTime (framed Q w padded).tm (machineInput (matrix a ++ tail) coins)
        (some (KeyOracleReplyWord.reply padded w xs)) (t+4*xs.length+KeyOracleReplyWord.paddingWidth padded w+tail.length+2*coins.length+78801534989)) := by
  have writer := KeyOracleReplyWord.solver_cost_for Q w padded
  refine ⟨?_,?_⟩
  · rw [framed,control]
    have bound := writer.1
    omega
  intro a tail coins xs t ran
  obtain ⟨written⟩ := (writer.2 _ xs t ran).2
  have full := solver (KeyOracleReplyWord.afterSolver Q w padded) a tail coins (KeyOracleReplyWord.reply padded w xs) _ written
  change Nonempty (TM2OutputsInTime (framed Q w padded).tm _ (some ((KeyOracleReplyWord.reply padded w xs).map id)) _) at full
  rw [List.map_id] at full
  rw [show t+4*xs.length+KeyOracleReplyWord.paddingWidth padded w+tail.length+2*coins.length+78801534989 =
    (t+4*xs.length+KeyOracleReplyWord.paddingWidth padded w+7)+tail.length+2*coins.length+78801534982 by omega]
  exact full

theorem resources (w : ℕ) :
    controlSize (framed Q w).tm ≤ controlSize Q.tm + KeyOracleReplyWord.controlBound w + 3342 ∧
    ∀ (a : Params.ModuleSISGame.Input) (tail coins xs : List Bool) (t : ℕ),
      TM2OutputsInTime Q.tm ((machineInput (seedBits (KeyOracleMatrixTape.bytes a)) coins).map Q.inputAlphabet.symm)
        (some (xs.map Q.outputAlphabet.symm)) t →
      Nonempty (TM2OutputsInTime (framed Q w).tm (machineInput (matrix a ++ tail) coins)
        (some (replyBits w xs)) (t+4*xs.length+w+tail.length+2*coins.length+78801534989)) :=
  resources_for Q w true

def meanBound (profile : MachineProfile) (tape word padding : ℕ) :=
  (1+4*profile.control)*profile.time.eval 36507222016 +
    (4*(36507222016+1+tape)+word+padding+2*tape+78801534989)

theorem admitted_for (profile : MachineProfile) (tape w : ℕ)
    (encoded : List Bool → (Fin tape → Bool) → List Bool)
    (admits : profile.Admits (fun _ => tape) encoded) (padded : Bool := true) :
    ∃ M : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite (M.tm.Γ k)) ∧ controlSize M.tm ≤ profile.control + KeyOracleReplyWord.controlBound w + 3342 ∧
      ∀ (a : Params.ModuleSISGame.Input) (tail : List Bool), ∃ work : (Fin tape → Bool) → ℕ,
        (∀ r, Nonempty (TM2OutputsInTime M.tm ((machineInput (matrix a ++ tail) (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((KeyOracleReplyWord.reply padded w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)).map M.outputAlphabet.symm)) (work r))) ∧
        ∑ r, work r ≤ meanBound profile tape (KeyOracleReplyWord.paddingWidth padded w) tail.length * 2^tape := by
  obtain ⟨cert,budget⟩ := admits.2
  have result := resources_for cert.machine w padded
  have alphabet : ∀ k : Stack, Finite (PhysicalBitFilter.Γ k) := by
    intro k; cases k with
    | input => exact inferInstanceAs (Finite (Option Bool))
    | saved | out => exact inferInstanceAs (Finite Bool)
  refine ⟨framed cert.machine w padded,PhysicalTapeSequence.finiteAlphabet R _ alphabet
    (PhysicalTapeSequence.finiteAlphabet _ _ cert.finiteAlphabet alphabet),by have := result.1; omega,?_⟩
  intro a tail
  let raw := seedBits (KeyOracleMatrixTape.bytes a)
  let cost := fun r => cert.steps raw r+4*(encoded raw r).length+KeyOracleReplyWord.paddingWidth padded w+tail.length+2*tape+78801534989
  refine ⟨cost,?_,?_⟩
  · intro r
    obtain ⟨run⟩ := cert.computes raw r
    have h := result.2 a tail (List.ofFn r) _ _ run
    change Nonempty (TM2OutputsInTime (framed cert.machine w padded).tm ((machineInput (matrix a ++ tail) (List.ofFn r)).map id) (some ((KeyOracleReplyWord.reply padded w (encoded raw r)).map id)) (cost r))
    simpa only [List.map_id,List.length_ofFn,cost] using h
  · have width : raw.length = 36507222016 := by rw [seedBits_length,KeyOracleMatrixTape.size]
    let overhead := 4*(36507222016+1+tape)+KeyOracleReplyWord.paddingWidth padded w+tail.length+2*tape+78801534989
    have per (r : Fin tape → Bool) : cost r ≤ (1+4*profile.control)*cert.steps raw r + overhead := by
      obtain ⟨run⟩ := cert.computes raw r
      have len := outputs_length_le _ run
      simp only [List.length_map,machineInput,List.length_append,List.length_cons,List.length_nil,
        List.length_ofFn,width] at len
      have scaled := Nat.mul_le_mul_left (cert.steps raw r) budget
      dsimp only [cost,overhead]
      rw [Nat.add_mul,Nat.one_mul,Nat.mul_assoc,Nat.mul_comm profile.control]
      omega
    have sum := Finset.sum_le_sum (s := Finset.univ) (fun r _ => per r)
    have avg := cert.expected raw
    rw [width] at avg
    simp only [Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_const,Finset.card_univ,
      Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,smul_eq_mul] at sum
    apply sum.trans
    unfold meanBound
    calc
      _ ≤ (1+4*profile.control)*(profile.time.eval 36507222016*2^tape) + 2^tape*overhead :=
        Nat.add_le_add_right (Nat.mul_le_mul_left _ avg) _
      _ = _ := by dsimp only [overhead]; ring

theorem admitted (profile : MachineProfile) (tape w : ℕ)
    (encoded : List Bool → (Fin tape → Bool) → List Bool)
    (admits : profile.Admits (fun _ => tape) encoded) :
    ∃ M : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite (M.tm.Γ k)) ∧ controlSize M.tm ≤ profile.control + KeyOracleReplyWord.controlBound w + 3342 ∧
      ∀ (a : Params.ModuleSISGame.Input) (tail : List Bool), ∃ work : (Fin tape → Bool) → ℕ,
        (∀ r, Nonempty (TM2OutputsInTime M.tm ((machineInput (matrix a ++ tail) (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((replyBits w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)).map M.outputAlphabet.symm)) (work r))) ∧
        ∑ r, work r ≤ meanBound profile tape w tail.length * 2^tape :=
  admitted_for profile tape w encoded admits true

theorem string_admitted (profile : MachineProfile) (tape w : ℕ)
    (encoded : List Bool → (Fin tape → Bool) → List Bool)
    (admits : profile.Admits (fun _ => tape) encoded) :
    ∃ M : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite (M.tm.Γ k)) ∧ controlSize M.tm ≤ profile.control + KeyOracleReplyWord.controlBound w + 3342 ∧
      ∀ a : Params.ModuleSISGame.Input, ∃ work : (Fin tape → Bool) → ℕ,
        (∀ r, Nonempty (TM2OutputsInTime M.tm ((machineInput (matrix a) (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((replyString w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)).map M.outputAlphabet.symm)) (work r))) ∧
        ∑ r, work r ≤ KeyOraclePaperCall.meanBound profile tape 0 0 * 2^tape := by
  obtain ⟨M, alphabet, control, runs⟩ := admitted_for profile tape w encoded admits false
  exact ⟨M, alphabet, control, fun a => by simpa only [List.append_nil, List.length_nil, KeyOracleReplyWord.reply, KeyOracleReplyWord.paddingWidth, Bool.cond_false] using runs a []⟩

namespace QueryHandoff

inductive Stack | right | reversed | solver deriving DecidableEq
instance : Fintype Stack := ⟨{.right,.reversed,.solver}, by intro k; cases k <;> decide⟩

abbrev code : Bool → TM2.Stmt (fun _ : Stack => Option Bool) Bool (Option Bool)
  | false => .pop .right (fun _ x => x.join) <|
      .branch Option.isSome (.push .reversed id (.goto fun _ => false)) (.goto fun _ => true)
  | true => .pop .reversed (fun _ x => x.join) <|
      .branch Option.isSome (.push .solver id (.goto fun _ => true)) .halt

abbrev machine : FinTM2 where
  K := Stack
  k₀ := .right
  k₁ := .solver
  Γ := fun _ => Option Bool
  Γk₀Fin := inferInstance
  Λ := Bool
  main := false
  σ := Option Bool
  initialState := none
  m := code

theorem control : controlSize machine = 27 := by
  have stackCount : Nat.card Stack = 3 := by rw [Nat.card_eq_fintype_card]; decide
  simp [controlSize, machine, Nat.card_eq_fintype_card] at stackCount ⊢
  simp [statementSize, stackCount]

private def memory (right rev dest : List (Option Bool)) : Stack → List (Option Bool)
  | .right => right | .reversed => rev | .solver => dest

private def state (pc : Option Bool) (v : Option Bool) (right rev dest : List (Option Bool)) : machine.Cfg :=
  ⟨pc, v, memory right rev dest⟩

private theorem putRight (xs ys rs ds) :
    Function.update (memory xs rs ds) .right ys = memory ys rs ds := by funext k; cases k <;> rfl

private theorem putRev (xs rs ss ds) :
    Function.update (memory xs rs ds) .reversed ss = memory xs ss ds := by funext k; cases k <;> rfl

private theorem putDest (xs rs ds es) :
    Function.update (memory xs rs ds) .solver es = memory xs rs es := by funext k; cases k <;> rfl

private theorem scan (bits : List Bool) (suffix rev dest : List (Option Bool)) (v : Option Bool)
    (blank : suffix.head?.join = none) :
    Runs machine (state (some false) v (bits.map some ++ suffix) rev dest)
      (state (some true) none suffix.tail (bits.reverse.map some ++ rev) dest) (bits.length+1) := by
  induction bits generalizing rev v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code false) _ _) = _
    simp [TM2.stepAux, state, memory, putRight, blank]
    rfl
  | cons b bs ih =>
    have step : Runs machine (state (some false) v ((b::bs).map some ++ suffix) rev dest)
        (state (some false) (some b) (bs.map some ++ suffix) (some b :: rev) dest) 1 := by
      apply runs_step
      change some (TM2.stepAux (code false) _ _) = _
      simp [TM2.stepAux, state, memory, putRight, putRev]
      rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (some b :: rev) (some b))

private theorem drain (bits : List Bool) (suffix dest : List (Option Bool)) (v : Option Bool) :
    Runs machine (state (some true) v suffix (bits.map some) dest)
      (state none none suffix [] (bits.reverse.map some ++ dest)) (bits.length+1) := by
  induction bits generalizing dest v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code true) _ _) = _
    simp [TM2.stepAux, state, memory, putRev]
    rfl
  | cons b bs ih =>
    have step : Runs machine (state (some true) v suffix ((b::bs).map some) dest)
        (state (some true) (some b) suffix (bs.map some) (some b :: dest)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code true) _ _) = _
      simp [TM2.stepAux, state, memory, putRev, putDest]
      rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (some b :: dest) (some b))

def start (right : List (Option Bool)) (coins : List Bool) : machine.Cfg :=
  state (some false) none right [] (none :: coins.map some)

def ready (suffix : List (Option Bool)) (query coins : List Bool) : machine.Cfg :=
  state none none suffix [] (machineInput query coins)

/-- From the current head up to the first blank, copy the query onto the solver's framed coin stack. -/
theorem transfer (query coins : List Bool) (suffix : List (Option Bool)) (blank : suffix.head?.join = none) :
    Runs machine (start (query.map some ++ suffix) coins) (ready suffix.tail query coins) (queryTransferSteps query) := by
  have first := scan query suffix [] (none :: coins.map some) none blank
  simp only [List.append_nil] at first
  simpa [start, ready, queryTransferSteps, machineInput, two_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using
    runs_join first (drain query.reverse suffix.tail (none :: coins.map some) none)

/-- The right stack may end at an implicit blank or contain further cells after an explicit blank.
The prefix agrees with Paper 2's `OracleTuring.front`. -/
theorem fromRight (right : List (Option Bool)) (coins : List Bool) :
    let query := queryStackPrefix right
    let suffix := right.dropWhile Option.isSome
    Runs machine (start right coins) (ready suffix.tail query coins) (queryTransferSteps query) := by
  have decompose : ((right.takeWhile Option.isSome).filterMap id).map some ++ right.dropWhile Option.isSome = right ∧
      (right.dropWhile Option.isSome).head?.join = none := by
    induction right with
    | nil => simp
    | cons b right ih => cases b <;> simp [ih]; exact ih.1
  simpa only [queryStackPrefix, decompose.1] using transfer ((right.takeWhile Option.isSome).filterMap id) coins
    (right.dropWhile Option.isSome) decompose.2

end QueryHandoff

namespace ReplyHandoff

inductive Stack | left | right | answer deriving DecidableEq
instance : Fintype Stack := ⟨{.left,.right,.answer}, by intro k; cases k <;> decide⟩

private abbrev Code := TM2.Stmt (fun _ : Stack => Option Bool) (Fin 3) (Option Bool)

private def move (src dst : Stack) (phase : Fin 3) (done : Code) : Code :=
  .pop src (fun _ x => x.join) (.branch Option.isSome (.push dst id (.goto fun _ => phase)) done)

private def code : Fin 3 → Code := ![
  .pop .left (fun _ x => some x.isSome) <|
    .pop .right (fun v x => some (v.getD false || x.isSome)) <|
      .goto (fun v => if v.getD false then 0 else 1),
  move .answer .left 1 (.goto fun _ => 2),
  move .left .right 2 .halt]

abbrev machine : FinTM2 where
  K := Stack
  k₀ := .answer
  k₁ := .right
  Γ := fun _ => Option Bool
  Γk₀Fin := inferInstance
  Λ := Fin 3
  main := 0
  σ := Option Bool
  initialState := none
  m := code

theorem control : controlSize machine = 31 := by
  have stackCount : Nat.card Stack = 3 := by rw [Nat.card_eq_fintype_card]; decide
  simp [controlSize, machine, Nat.card_eq_fintype_card] at stackCount ⊢
  simp [Fin.sum_univ_succ, code, move, statementSize, stackCount]

private def memory (l r a : List (Option Bool)) : Stack → List (Option Bool)
  | .left => l | .right => r | .answer => a

private def state (pc : Option (Fin 3)) (v : Option Bool) (l r a : List (Option Bool)) : machine.Cfg :=
  ⟨pc, v, memory l r a⟩

private theorem putLeft (l r a xs) :
    Function.update (memory l r a) .left xs = memory xs r a := by funext k; cases k <;> rfl

private theorem putRight (l r a xs) :
    Function.update (memory l r a) .right xs = memory l xs a := by funext k; cases k <;> rfl

private theorem putAnswer (l r a xs) :
    Function.update (memory l r a) .answer xs = memory l r xs := by funext k; cases k <;> rfl

private theorem clear (l r a : List (Option Bool)) (v : Option Bool) :
    Runs machine (state (some 0) v l r a) (state (some 1) (some false) [] [] a) (max l.length r.length+1) := by
  cases l with
  | nil =>
    cases r with
    | nil =>
      apply runs_step
      change some (TM2.stepAux (code 0) _ _) = _
      simp [code, TM2.stepAux, state, memory, putLeft, putRight]
      rfl
    | cons b r =>
      have step : Runs machine (state (some 0) v [] (b::r) a) (state (some 0) (some true) [] r a) 1 := by
        apply runs_step
        change some (TM2.stepAux (code 0) _ _) = _
        simp [code, TM2.stepAux, state, memory, putLeft, putRight]
        rfl
      simpa [Nat.add_comm 1] using runs_join step (clear [] r a (some true))
  | cons b l =>
    have step : Runs machine (state (some 0) v (b::l) r a) (state (some 0) (some true) l r.tail a) 1 := by
      apply runs_step
      change some (TM2.stepAux (code 0) _ _) = _
      simp [code, TM2.stepAux, state, memory, putLeft, putRight]
      rfl
    have rest := runs_join step (clear l r.tail a (some true))
    cases r <;> simpa [Nat.add_comm 1, Nat.succ_max_succ] using rest
termination_by l.length + r.length
decreasing_by
  · simp
  · simp; omega

private theorem reverseAnswer (xs rev : List Bool) (v : Option Bool) :
    Runs machine (state (some 1) v (rev.map some) [] (xs.map some))
      (state (some 2) none ((xs.reverse ++ rev).map some) [] []) (xs.length+1) := by
  induction xs generalizing rev v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code 1) _ _) = _
    simp [code, move, TM2.stepAux, state, memory, putAnswer]
    rfl
  | cons b xs ih =>
    have step : Runs machine (state (some 1) v (rev.map some) [] ((b::xs).map some))
        (state (some 1) (some b) ((b::rev).map some) [] (xs.map some)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code 1) _ _) = _
      simp [code, move, TM2.stepAux, state, memory, putLeft, putAnswer]
      rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::rev) (some b))

private theorem install (rev bits : List Bool) (v : Option Bool) :
    Runs machine (state (some 2) v (rev.map some) (bits.map some) [])
      (state none none [] ((rev.reverse ++ bits).map some) []) (rev.length+1) := by
  induction rev generalizing bits v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code 2) _ _) = _
    simp [code, move, TM2.stepAux, state, memory, putLeft]
    rfl
  | cons b xs ih =>
    have step : Runs machine (state (some 2) v ((b::xs).map some) (bits.map some) [])
        (state (some 2) (some b) (xs.map some) ((b::bits).map some) []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code 2) _ _) = _
      simp [code, move, TM2.stepAux, state, memory, putLeft, putRight]
      rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::bits) (some b))

def start (l r : List (Option Bool)) (answer : List Bool) : machine.Cfg :=
  state (some 0) none l r (answer.map some)

def ready (answer : List Bool) : machine.Cfg :=
  state none none [] (answer.map some) []

/-- Replace both old tape halves, including interior blank cells, by the solver's answer at head zero. -/
theorem transfer (l r : List (Option Bool)) (answer : List Bool) :
    Runs machine (start l r answer) (ready answer) (replyTransferSteps l r answer) := by
  have first := clear l r (answer.map some) none
  have second := reverseAnswer answer [] (some false)
  have third := install answer.reverse [] none
  simp only [List.map_nil, List.append_nil, List.reverse_reverse, List.length_reverse] at second third
  simpa [start, ready, replyTransferSteps, two_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using
    runs_join (runs_join first second) third

end ReplyHandoff

namespace SolverCoins

inductive Stack | pool | reversed | solver deriving DecidableEq
instance : Fintype Stack := ⟨{.pool,.reversed,.solver}, by intro k; cases k <;> decide⟩

private abbrev Label (bits : ℕ) := Fin (bits+1) ⊕ Unit
private abbrev Code (bits : ℕ) := TM2.Stmt (fun _ : Stack => Option Bool) (Label bits) (Option Bool)

private def code (bits : ℕ) : Label bits → Code bits
  | .inl n => Fin.cases (.load (fun _ => none) (.goto fun _ => .inr ())) (fun i =>
      .pop .pool (fun _ x => x.join) (.push .reversed id (.goto fun _ => .inl i.castSucc))) n
  | .inr () => .pop .reversed (fun _ x => x.join) <|
      .branch Option.isSome (.push .solver id (.goto fun _ => .inr ())) (.push .solver (fun _ => none) .halt)

abbrev machine (bits : ℕ) : FinTM2 where
  K := Stack
  k₀ := .pool
  k₁ := .solver
  Γ := fun _ => Option Bool
  Γk₀Fin := inferInstance
  Λ := Label bits
  main := .inl (Fin.last bits)
  σ := Option Bool
  initialState := none
  m := code bits

theorem control (bits : ℕ) : controlSize (machine bits) = 4*bits+25 := by
  have stackCount : Nat.card Stack = 3 := by rw [Nat.card_eq_fintype_card]; decide
  simp [controlSize, machine, Nat.card_eq_fintype_card] at stackCount ⊢
  simp [Label, Fin.sum_univ_succ, code, statementSize, stackCount]
  omega

private def memory (p r s : List (Option Bool)) : Stack → List (Option Bool)
  | .pool => p | .reversed => r | .solver => s

private def state {bits : ℕ} (pc : Option (Label bits)) (v : Option Bool) (p r s : List (Option Bool)) :
    (machine bits).Cfg := ⟨pc, v, memory p r s⟩

private theorem putPool (p r s xs) :
    Function.update (memory p r s) .pool xs = memory xs r s := by funext k; cases k <;> rfl

private theorem putRev (p r s xs) :
    Function.update (memory p r s) .reversed xs = memory p xs s := by funext k; cases k <;> rfl

private theorem putSolver (p r s xs) :
    Function.update (memory p r s) .solver xs = memory p r xs := by funext k; cases k <;> rfl

private theorem collect (bits : ℕ) (block tail rev : List Bool) (fits : block.length ≤ bits) (v : Option Bool) :
    Runs (machine bits) (state (some (.inl ⟨block.length, by omega⟩)) v ((block ++ tail).map some) (rev.map some) [])
      (state (some (.inr ())) none (tail.map some) ((block.reverse ++ rev).map some) [])
      (block.length+1) := by
  induction block generalizing rev v with
  | nil =>
    apply runs_step
    rfl
  | cons b bs ih =>
    let i : Fin bits := ⟨bs.length, by simpa using fits⟩
    have step : Runs (machine bits)
        (state (some (.inl i.succ)) v (((b::bs) ++ tail).map some) (rev.map some) [])
        (state (some (.inl i.castSucc)) (some b) ((bs ++ tail).map some) ((b::rev).map some) []) 1 := by
      apply runs_step
      change some (TM2.stepAux (code bits (.inl i.succ)) _ _) = _
      simp [code, TM2.stepAux, state, memory, putPool, putRev]
      rfl
    have more := runs_join step (ih (b::rev) (by simp at fits; omega) (some b))
    simpa [i, List.append_assoc, Nat.add_comm 1] using more

private theorem frame (bits : ℕ) (p rev dest : List Bool) (v : Option Bool) :
    Runs (machine bits) (state (some (.inr ())) v (p.map some) (rev.map some) (dest.map some))
      (state none none (p.map some) [] (none :: (rev.reverse ++ dest).map some)) (rev.length+1) := by
  induction rev generalizing v dest with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code bits (.inr ())) _ _) = _
    simp [code, TM2.stepAux, state, memory, putRev, putSolver]
    rfl
  | cons b bs ih =>
    have step : Runs (machine bits)
        (state (some (.inr ())) v (p.map some) ((b::bs).map some) (dest.map some))
        (state (some (.inr ())) (some b) (p.map some) (bs.map some) ((b::dest).map some)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code bits (.inr ())) _ _) = _
      simp [code, TM2.stepAux, state, memory, putRev, putSolver]
      rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::dest) (some b))

def start (bits : ℕ) (pool : List Bool) : (machine bits).Cfg :=
  state (some (.inl (Fin.last bits))) none (pool.map some) [] []

def ready (bits : ℕ) (tail block : List Bool) : (machine bits).Cfg :=
  state none none (tail.map some) [] (none :: block.map some)

/-- Prepare exactly one framed solver coin block and preserve the remaining pool in order. -/
theorem prepare (bits : ℕ) (block tail : List Bool) (size : block.length = bits) :
    Runs (machine bits) (start bits (block ++ tail)) (ready bits tail block) (2*bits+2) := by
  subst bits
  have first := collect block.length block tail [] le_rfl none
  have second := frame block.length tail block.reverse [] none
  simp only [List.map_nil, List.append_nil, List.reverse_reverse, List.length_reverse] at first second
  simpa [start, ready, Fin.last, two_mul, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using runs_join first second

theorem prepare_pool (bits : ℕ) (pool : List Bool) (enough : bits ≤ pool.length) :
    Runs (machine bits) (start bits pool) (ready bits (pool.drop bits) (List.ofFn (solverCoinBlock bits pool))) (2*bits+2) := by
  have block : List.ofFn (solverCoinBlock bits pool) = pool.take bits := by
    apply List.ext_getElem
    · simp [Nat.min_eq_left enough]
    · intro i hi _
      simp only [List.length_ofFn] at hi
      have h := hi.trans_le enough
      simp [solverCoinBlock, List.getElem?_eq_getElem h]
  rw [block]
  simpa only [List.take_append_drop] using
    prepare bits (pool.take bits) (pool.drop bits) (by simp [Nat.min_eq_left enough])

end SolverCoins

end ProtogaLattice.Exec.IVC.LaneCost.KeyOraclePaperCall
