import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SetupTape
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinLoader

/-! # Joint initialization of the programmed Module-SIS oracle -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame BitByteCall
open BlockMap (Runs runs_join runs_step)

variable {K J L M V W : Type} [DecidableEq K] [DecidableEq J] [Fintype K] [Fintype J]
variable (a : Program K L V) (b : Program J M W)

abbrev SetupStack (K J : Type) := Stack (ByteReplyCall.Slot K J)
abbrev Slots (K J : Type) := SetupStack K J ⊕ Stack Bool
abbrev Sym {K J : Type} : Slots K J → Type := Sum.elim Alphabet Alphabet
abbrev Lab := Bool ⊕ Phase
abbrev Labels := (Lab ⊕ Lab) ⊕ Bool
abbrev Saved := BitByteCall.Reg Unit
abbrev Fresh := BitByteCall.Reg (TransferState Unit)
abbrev Registers := Saved ⊕ Fresh
private def left : TypedSubroutine.Call (SetupStack K J) (Sym (K := K) (J := J))
    Lab Saved Labels Registers where
  stack := .inl
  label l := .inl (.inl l)
  resume := .inr false
  state := .inl
  localState := Sum.elim id (fun _ => .inl ())
  local_state _ := rfl

private def right : TypedSubroutine.Call (Stack Bool) (Sym (K := K) (J := J))
    Lab Fresh Labels Registers where
  stack := .inr
  label l := .inl (.inr l)
  resume := .inr true
  state := .inr
  localState := Sum.elim (fun _ => .inr none) id
  local_state _ := rfl

private def both (s : ∀ k : SetupStack K J, List (Alphabet k)) (t : ∀ k : Stack Bool, List (Alphabet k)) :
    (j : Slots K J) → List (Sym j)
  | .inl k => s k
  | .inr k => t k

omit [Fintype K] [Fintype J] in
private theorem updateLeft (s t) (k : SetupStack K J) (w : List (Alphabet k)) :
    Function.update (both s t) (.inl k) w = both (Function.update s k w) t := by
  funext j
  rcases j with j|j
  · change Function.update (both s t) (.inl k) w (.inl j) = Function.update s k w j
    by_cases h : j = k
    · subst j; simp [Function.update]
    · simp [Function.update,h,both]
  · rfl

omit [Fintype K] [Fintype J] in
private theorem updateRight (s : ∀ k : SetupStack K J, List (Alphabet k)) (t) (k : Stack Bool) (w : List (Alphabet k)) :
    Function.update (both s t) (.inr k) w = both s (Function.update t k w) := by
  funext j
  rcases j with j|j
  · rfl
  · change Function.update (both s t) (.inr k) w (.inr j) = Function.update t k w j
    by_cases h : j = k
    · subst j; simp [Function.update]
    · simp [Function.update,h,both]

private def leftMem : (left (K := K) (J := J)).Memory where
  extend s := both s (fun _ => [])
  stack_eq _ _ := rfl
  update_eq := fun _ _ _ => updateLeft ..

private def rightMem (s : ∀ k : SetupStack K J, List (Alphabet k)) : (right (K := K) (J := J)).Memory where
  extend := both s
  stack_eq _ _ := rfl
  update_eq := fun _ _ _ => updateRight ..

private def bridge : TM2.Stmt (Sym (K := K) (J := J)) Labels Registers :=
  .pop (.inl (.inr .input)) (fun _ x => .inl (.inr (x.join.map putBit)))
    (.branch (fun v => (reg ((left (K := K) (J := J)).localState v)).isSome)
      (.push (.inr (.inr .scratch)) (fun v => (reg ((left (K := K) (J := J)).localState v)).getD 0 != 0) (.goto fun _ => .inr false))
      (.load (fun _ => .inr (.inr none)) (.goto fun _ => .inl (.inr (.inr .pack)))))

private def freshPhases (l : Phase) : BitByteCall.Code Bool Bool (TransferState Unit) :=
  match l with
  | .collect => .halt
  | _ => phaseCode KeyOracleCoinLoader.program l

private abbrev framer := withLocal KeyOracleCoinLoader.program
  (fun l => BitByteCall.code KeyOracleCoinLoader.program (.inl l)) freshPhases

def code (n : ℕ) : Labels → TM2.Stmt (Sym (K := K) (J := J)) Labels Registers
  | .inl (.inl l) => left.code ((KeyOracleSetupTape.machine (K := K) b n).tm.m l)
  | .inl (.inr l) => right.code (framer.tm.m l)
  | .inr false => bridge
  | .inr true => .halt

def machine (n : ℕ) : FinTM2 where
  K := Slots K J
  k₀ := .inl (.inr .input)
  k₁ := .inr (.inl false)
  Γ := Sym
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := Labels
  main := .inl (.inl (.inr .scan))
  σ := Registers
  initialState := .inl (.inr none)
  m := code b n

private def setupMem (key : ModuleSISExperiment.MatrixInput) (saved pending : List Bool) :=
  BitByteCall.extend (ByteReplyCall.memory a b [] (KeyOracleMatrixTape.bytes key) [] [] [])
    (pending.map some) [] saved

private def freshMem (scratch : List Bool) := BitByteCall.mem KeyOracleCoinLoader.program [] [] scratch []

private def crossing (n : ℕ) (key : ModuleSISExperiment.MatrixInput) (saved pending scratch : List Bool)
    (v : Registers) : (machine (K := K) b n).Cfg :=
  ⟨some (.inr false),v,both (setupMem a b key saved pending) (freshMem scratch)⟩

private def packedInput (bits : List Bool) :=
  BitByteCall.cfg KeyOracleCoinLoader.program .pack (.inr none) [] [] bits []

private theorem cross (n : ℕ) (key : ModuleSISExperiment.MatrixInput) (saved pending scratch : List Bool)
    (v : Registers) :
    Runs (machine (K := K) b n) (crossing a b n key saved pending scratch v)
      (right.config (rightMem (setupMem a b key saved [])) (packedInput (pending.reverse++scratch)))
      (pending.length+1) := by
  induction pending generalizing scratch v with
  | nil =>
    apply runs_step
    apply congrArg some
    change TM2.stepAux bridge v (both (setupMem a b key saved []) (freshMem scratch)) = _
    simp only [bridge,TM2.stepAux,both,setupMem,BitByteCall.extend,List.map_nil,List.head?_nil,
      Option.join_none,Option.map_none,left,reg,Sum.elim_inl,Sum.elim_inr,id_eq,Option.isSome_none,Bool.cond_false,
      List.tail_nil]
    rw [updateLeft]
    apply congrArg (TM2.Cfg.mk _ _)
    funext j; rcases j with (j|p)|(k|p) <;> first | rfl | cases p <;> rfl
  | cons x xs ih =>
    have step : (machine (K := K) b n).step (crossing a b n key saved (x::xs) scratch v) =
        some (crossing a b n key saved xs (x::scratch) (.inl (.inr (some (putBit x))))) := by
      apply congrArg some
      change TM2.stepAux bridge v (both (setupMem a b key saved (x::xs)) (freshMem scratch)) = _
      cases x <;> simp [bridge,TM2.stepAux,both,setupMem,freshMem,BitByteCall.mem,BitByteCall.extend,
        putBit,reg,left,crossing,updateLeft,updateRight] <;> apply congrArg (TM2.Cfg.mk _ _) <;> funext j <;>
        rcases j with (j|p)|(k|p) <;> first | rfl | cases p <;> rfl
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.one_add] using
      runs_join (runs_step step) (ih (x::scratch) _)

def ready (n : ℕ) (key : ModuleSISExperiment.MatrixInput) (saved : List Bool) (rs : List IdealDR011.Stream) :
    (machine (K := K) b n).Cfg :=
  ⟨none,.inr (.inl KeyOracleCoinLoader.program.init),
    both (setupMem a b key saved []) (KeyOracleCoinLoader.ready rs).stk⟩

theorem readback (n : ℕ) (key : ModuleSISExperiment.MatrixInput) (saved : List Bool) (rs : List IdealDR011.Stream) :
    let cfg := ready a b n key saved rs
    cfg.l = none ∧ cfg.stk (.inr (.inl false)) = KeyOracleCacheRead.state [] rs ∧
    cfg.stk (.inl (.inl (.inr (.inl b.io)))) = KeyOracleMatrixTape.bytes key ∧
    cfg.stk (.inl (.inr .result)) = saved := by
  refine ⟨rfl,rfl,?_,rfl⟩
  change (if b.io = b.io then KeyOracleMatrixTape.bytes key else []) = _
  simp

theorem load (key : ModuleSISExperiment.MatrixInput) (saved : List Bool) (rs : List IdealDR011.Stream) :
    let xs := rs.flatMap KeyOracleRawMachine.serialize
    Runs (machine (K := K) b saved.length)
      (initList (machine (K := K) b saved.length)
        (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (saved++seedBits xs)))
      (ready a b saved.length key saved rs) (41070624778+6050*rs.length) := by
  let xs := rs.flatMap KeyOracleRawMachine.serialize
  let n := saved.length
  let tm := machine (K := K) b n
  let m := (KeyOracleSetupTape.machine (K := K) b n).tm
  let d := KeyOracleCoinLoader.program
  let leftEnd := KeyOracleSetupTape.ready a b key saved (seedBits xs) n
  let rightStart := packedInput (seedBits xs).reverse
  let prog := code (K := K) b n
  let R := right (K := K) (J := J)
  let rm := rightMem (setupMem a b key saved [])
  have setup := KeyOracleSetupTape.load a b key saved (seedBits xs)
  have first := left.run leftMem m.m prog (fun _ => rfl) _ setup
  change Runs tm (left.config leftMem (initList m _)) (left.config leftMem leftEnd) 41070624771 at first
  have start (input : List (Option Bool)) : initList tm input = left.config leftMem (initList m input) := by
    apply congrArg (TM2.Cfg.mk _ _)
    funext j; rcases j with (k|p)|(k|p) <;> first | rfl | cases p <;> rfl
  have next : tm.step (left.config leftMem leftEnd) = some (crossing a b n key saved (seedBits xs) [] (.inl (.inl ()))) := by
    apply congrArg some
    apply congrArg (TM2.Cfg.mk _ _)
    funext j; rcases j with j|(k|p) <;> first | rfl | cases p <;> rfl | cases k <;> rfl
  have transfer := cross a b n key saved (seedBits xs) [] (.inl (.inl ()))
  rw [List.append_nil] at transfer
  have pack := pack_with_input d [] xs.reverse [] (.inr none) (fun l => BitByteCall.code d (.inl l)) freshPhases rfl
  rw [List.reverse_reverse,List.append_nil,List.length_reverse,← reversed] at pack
  have frame := (localCall d).run (memory d) d.code framer.tm.m (fun _ => rfl) _ (KeyOracleCoinLoader.framed rs)
  change Runs framer.tm ((localCall d).config (memory d) (initList d.tm xs))
    ((localCall d).config (memory d) (haltList d.tm (KeyOracleCacheRead.state [] rs))) _ at frame
  erw [local_input,local_output] at frame
  have localRun := runs_join pack frame
  change Runs framer.tm rightStart (KeyOracleCoinLoader.ready rs) _ at localRun
  have last := R.run rm framer.tm.m prog (fun _ => rfl) _ localRun
  change Runs tm (R.config rm rightStart) (R.config rm (KeyOracleCoinLoader.ready rs)) _ at last
  let exitCfg : tm.Cfg := ⟨some (.inr true),.inr (.inl d.init),(ready a b n key saved rs).stk⟩
  have exitStep : tm.step (R.config rm (KeyOracleCoinLoader.ready rs)) = some exitCfg := rfl
  have haltStep : tm.step exitCfg = some (ready a b n key saved rs) := rfl
  have ran := runs_join (runs_join (runs_join first (runs_step next)) transfer)
    (runs_join last (runs_join (runs_step exitStep) (runs_step haltStep)))
  have width : xs.length = rs.length*672 := SeededKeyMatrix.uniform_length _ _ _ KeyOracleCacheLookup.rawWidth
  rw [← start] at ran
  simp only [seedBits_length,width] at ran
  convert ran using 1; omega

private theorem left_size (n : ℕ) (q : (KeyOracleSetupTape.machine (K := K) b n).tm.Stmt) :
    statementSize (machine (K := K) b n) (left.code q) = statementSize (KeyOracleSetupTape.machine (K := K) b n).tm q := by
  induction q <;> simp_all [TypedSubroutine.Call.code,statementSize]

private theorem right_size (n : ℕ) (q : KeyOracleCoinLoader.machine.tm.Stmt) :
    statementSize (machine (K := K) b n) (right.code q) = statementSize KeyOracleCoinLoader.machine.tm q := by
  induction q <;> simp_all [TypedSubroutine.Call.code,statementSize]

theorem control (n : ℕ) :
    controlSize (machine (K := K) b n) = 257*Fintype.card (ByteReplyCall.Slot K J)+4*n+4092 := by
  let tm := machine (K := K) b n
  let first := (KeyOracleSetupTape.machine (K := K) b n).tm
  let second := KeyOracleCoinLoader.machine.tm
  have restored (l : Lab) : statementSize second (framer.tm.m l) + (if l = .inr .collect then 4 else 0) =
      statementSize second (second.m l) := by
    rcases l with l | l
    · simp only [reduceCtorEq,ite_false,Nat.add_zero]; rfl
    · cases l <;> rfl
  have delta := Finset.sum_congr (s₁ := Finset.univ) rfl (fun l _ => restored l)
  rw [Finset.sum_add_distrib] at delta
  simp only [Finset.sum_ite_eq',Finset.mem_univ,ite_true] at delta
  have labels : (∑ l : Labels, statementSize tm (tm.m l)) =
      (∑ l : Lab, statementSize first (first.m l)) + (∑ l : Lab, statementSize second (second.m l)) + 3 := by
    rw [Fintype.sum_sum_type (fun l : Labels => statementSize tm (tm.m l)),
      Fintype.sum_sum_type (fun l : Lab ⊕ Lab => statementSize tm (tm.m (.inl l))),
      Fintype.sum_bool (fun l => statementSize tm (tm.m (.inr l)))]
    change ((∑ l : Lab, statementSize tm (left.code (first.m l))) +
      ∑ l : Lab, statementSize tm (right.code (framer.tm.m l))) + 7 = _
    have hl : (∑ l : Lab, statementSize tm (left.code (first.m l))) = ∑ l : Lab, statementSize first (first.m l) :=
      Finset.sum_congr rfl (fun l _ => left_size b n (first.m l))
    have hr : (∑ l : Lab, statementSize tm (right.code (framer.tm.m l))) =
        ∑ l : Lab, statementSize second (framer.tm.m l) :=
      Finset.sum_congr rfl (fun l _ => right_size b n (framer.tm.m l))
    rw [hl,hr]
    change (∑ l : Lab, statementSize second (framer.tm.m l)) + 4 = _ at delta
    omega
  have sum : controlSize tm = controlSize first + controlSize second + 5 := by
    unfold controlSize
    change Nat.card Registers + Nat.card Labels + Nat.card (Slots K J) +
      (∑ k : Slots K J, Nat.card (Sym k)) + (∑ l : Labels, statementSize tm (tm.m l)) = _
    rw [labels]
    change Nat.card (Saved ⊕ Fresh) + Nat.card ((Lab ⊕ Lab) ⊕ Bool) +
      Nat.card (SetupStack K J ⊕ Stack Bool) + _ + _ =
      (Nat.card Saved + Nat.card Lab + Nat.card (SetupStack K J) +
        (∑ k : SetupStack K J, Nat.card (Alphabet k)) + (∑ l : Lab, statementSize first (first.m l))) +
      (Nat.card Fresh + Nat.card Lab + Nat.card (Stack Bool) +
        (∑ k : Stack Bool, Nat.card (Alphabet k)) + (∑ l : Lab, statementSize second (second.m l))) + 5
    simp only [Nat.card_sum,show Nat.card Bool = 2 by rw [Nat.card_eq_fintype_card]; decide,Fintype.sum_sum_type (fun k : Slots K J => Nat.card (Sym k)),Sym,Sum.elim_inl,Sum.elim_inr]
    omega
  rw [sum,KeyOracleSetupTape.control,KeyOracleCoinLoader.control]

open ModuleSISCoins in
theorem decoded (budget : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(budget 256+q*5376)))
    (key : ModuleSISExperiment.MatrixInput) :
    let c := decode budget q bits
    let n := 256+budget 256
    controlSize (machine (K := K) b n) = 257*Fintype.card (ByteReplyCall.Slot K J)+4*n+4092 ∧
    Runs (machine (K := K) b n)
      (initList (machine (K := K) b n) (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn bits)))
      (ready a b n key (KeyOracleSetupTape.solverInput c) (List.ofFn c.2.2)) (41070624778+6050*q) := by
  refine ⟨control b _,?_⟩
  let c := decode budget q bits
  have len : (KeyOracleSetupTape.solverInput c).length = 256+budget 256 := by
    simp [KeyOracleSetupTape.solverInput,seedBits_length]
  have wire := KeyOracleCoinBytes.decoded_bits budget q bits
  dsimp only at wire
  rw [← List.append_assoc] at wire
  have run := load a b key (KeyOracleSetupTape.solverInput c) (List.ofFn c.2.2)
  dsimp only at run
  rw [len,List.length_ofFn] at run
  change KeyOracleSetupTape.solverInput c ++ seedBits ((List.ofFn c.2.2).flatMap KeyOracleRawMachine.serialize) =
    List.ofFn bits at wire
  rw [wire] at run
  exact run

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleJointSetup
