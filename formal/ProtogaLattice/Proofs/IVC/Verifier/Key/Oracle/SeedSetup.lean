import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.JointSetup

/-! # Preserving solver coins while materializing the programmed-oracle seed -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame BitByteCall KeyOracleJointSetup
open BlockMap (Runs runs_join runs_step)

variable {K J L M V W : Type} [DecidableEq K] [DecidableEq J] [Fintype K] [Fintype J]
variable (a : Program K L V) (b : Program J M W)

private abbrev Lab := Labels ⊕ Unit
private abbrev Reg := Registers ⊕ UInt8
private abbrev Op (K J : Type) := TM2.Stmt (Sym (K := K) (J := J)) Lab Reg
private abbrev src : Slots K J := .inl (.inr .result)
private abbrev tmp : Slots K J := .inl (.inr .scratch)
private abbrev dst : Slots K J := .inr (.inl true)

private def call : TypedSubroutine.Call (Slots K J) (Sym (K := K) (J := J)) Labels Registers Lab Reg where
  stack := id
  label := .inl
  resume := .inr ()
  state := .inl
  localState := Sum.elim id (fun _ => .inl (.inr none))
  local_state _ := rfl

private def mem : (call (K := K) (J := J)).Memory where
  extend := id
  stack_eq _ _ := rfl
  update_eq _ _ _ := rfl

private def value : Reg → UInt8 := Sum.elim (fun _ => 0) id
private def shiftIn (x : UInt8) (bit : Bool) := (x >>> 1) ||| (if bit then 128 else 0)
private def top (x : UInt8) := x.toBitVec.getLsbD 7

private theorem top_shift (x : UInt8) (bit : Bool) : top (shiftIn x bit) = bit := by
  revert x bit; decide

private abbrev lowBits (x : UInt8) := List.ofFn fun i : Fin 8 => x.toBitVec.getLsbD i

private theorem octet (x : UInt8) : (lowBits x).foldl shiftIn 0 = x := by
  revert x; decide

private def readBits : ℕ → Op K J → Op K J
  | 0,k => k
  | n+1,k => .pop src (fun r x => .inr (shiftIn (value r) (x.getD false)))
      (.push tmp (fun r => top (value r)) (readBits n k))

private def bytes : ℕ → Op K J → Op K J
  | 0,k => k
  | n+1,k => .load (fun _ => .inr 0) (readBits 8 (.push dst value (bytes n k)))

private def restore : ℕ → Op K J → Op K J
  | 0,k => k
  | n+1,k => .pop tmp (fun _ x => .inr (putBit (x.getD false)))
      (.push src (fun r => value r != 0) (restore n k))

private def stop : Op K J := .load (fun _ => .inr 0) .halt

def machine (n : ℕ) : FinTM2 where
  K := Slots K J
  k₀ := .inl (.inr .input)
  k₁ := dst
  Γ := Sym
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := Lab
  main := .inl ((KeyOracleJointSetup.machine (K := K) b n).main)
  σ := Reg
  initialState := .inl (.inl (.inr none))
  m
    | .inl l => call.code ((KeyOracleJointSetup.machine (K := K) b n).m l)
    | .inr () => bytes 32 (restore 256 stop)

private def frame (base : ∀ j : Slots K J, List (Sym j)) (bits scratch : List Bool) (seed : List UInt8) :
    ∀ j : Slots K J, List (Sym j)
  | .inl (.inr .result) => bits
  | .inl (.inr .scratch) => scratch
  | .inr (.inl true) => seed
  | j => base j

omit [Fintype K] [Fintype J] in
section

private theorem putSrc (base bits scratch seed w) :
    Function.update (frame (K := K) (J := J) base bits scratch seed) src w = frame base w scratch seed := by
  funext j; rcases j with (k|p)|(k|p) <;> first | rfl | cases p <;> rfl | cases k <;> rfl

private theorem putTmp (base bits scratch seed w) :
    Function.update (frame (K := K) (J := J) base bits scratch seed) tmp w = frame base bits w seed := by
  funext j; rcases j with (k|p)|(k|p) <;> first | rfl | cases p <;> rfl | cases k <;> rfl

private theorem putDst (base bits scratch seed w) :
    Function.update (frame (K := K) (J := J) base bits scratch seed) dst w = frame base bits scratch w := by
  funext j; rcases j with (k|p)|(k|p) <;> first | rfl | cases p <;> rfl | cases k <;> rfl

private theorem read_bits (bs tail scratch : List Bool) (seed : List UInt8) (base) (x : UInt8) (k : Op K J) :
    TM2.stepAux (readBits bs.length k) (.inr x) (frame base (bs++tail) scratch seed) =
      TM2.stepAux k (.inr (bs.foldl shiftIn x)) (frame base tail (bs.reverse++scratch) seed) := by
  induction bs generalizing scratch x with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,readBits,TM2.stepAux,putSrc]
    erw [putTmp]
    change TM2.stepAux (readBits bs.length k) (.inr (shiftIn x b))
      (frame base (bs++tail) (top (shiftIn x b)::scratch) seed) = _
    rw [top_shift,ih]; simp

private theorem read_bytes (xs : List UInt8) (tail scratch : List Bool) (seed : List UInt8) (base)
    (v : Reg) (k : Op K J) (indep : ∀ r st, TM2.stepAux k r st = TM2.stepAux k (.inr 0) st) :
    TM2.stepAux (bytes xs.length k) v (frame base (seedBits xs++tail) scratch seed) =
      TM2.stepAux k (.inr 0) (frame base tail ((seedBits xs).reverse++scratch) (xs.reverse++seed)) := by
  induction xs generalizing scratch seed v with
  | nil => exact indep _ _
  | cons x xs ih =>
    change TM2.stepAux (readBits 8 (.push dst value (bytes xs.length k))) (.inr 0)
      (frame base ((lowBits x++seedBits xs)++tail) scratch seed) = _
    rw [List.append_assoc,← show (lowBits x).length = 8 from List.length_ofFn,read_bits]
    simp only [octet,TM2.stepAux,value,Sum.elim_inr,id_eq]
    erw [putDst]
    rw [ih]
    simp [seedBits,List.append_assoc]; rfl

private theorem back (xs tail bits : List Bool) (seed : List UInt8) (base) (v : Reg) :
    TM2.stepAux (restore xs.length (stop : Op K J)) v (frame base bits (xs++tail) seed) =
      TM2.stepAux stop (.inr 0) (frame base (xs.reverse++bits) tail seed) := by
  induction xs generalizing bits v with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,restore,TM2.stepAux,putTmp]
    erw [putSrc]
    cases b <;> change TM2.stepAux (restore bs.length stop) _ (frame base (_::bits) (bs++tail) seed) = _ <;>
      rw [ih] <;> simp <;> rfl

end

def ready (n : ℕ) (key : ModuleSISExperiment.MatrixInput) (seed : List UInt8) (solver : List Bool)
    (fresh : List IdealDR011.Stream) : (machine (K := K) b n).Cfg :=
  let original := KeyOracleJointSetup.ready a b n key (seedBits seed++solver) fresh
  ⟨none,.inr 0,Function.update original.stk dst seed.reverse⟩

theorem readback (n : ℕ) (key : ModuleSISExperiment.MatrixInput) (seed : List UInt8) (solver : List Bool)
    (fresh : List IdealDR011.Stream) :
    let cfg := ready a b n key seed solver fresh
    cfg.stk (.inr (.inl true)) = seed.reverse ∧ cfg.stk (.inl (.inr .result)) = seedBits seed++solver ∧
      cfg.stk (.inl (.inl (.inr (.inl b.io)))) = KeyOracleMatrixTape.bytes key ∧
      cfg.stk (.inr (.inl false)) = KeyOracleCacheRead.state [] fresh :=
  ⟨rfl,rfl,(KeyOracleJointSetup.readback a b n key (seedBits seed++solver) fresh).2.2.1,rfl⟩

private theorem seed_step (n : ℕ) (key : ModuleSISExperiment.MatrixInput) (seed : List UInt8)
    (solver : List Bool) (fresh : List IdealDR011.Stream) (width : seed.length = 32) :
    let original := KeyOracleJointSetup.ready a b n key (seedBits seed++solver) fresh
    (machine (K := K) b n).step (call.config mem original) = some (ready a b n key seed solver fresh) := by
  let original := KeyOracleJointSetup.ready a b n key (seedBits seed++solver) fresh
  have framed : original.stk = frame original.stk (seedBits seed++solver) [] [] := by
    funext j; rcases j with (k|p)|(k|p) <;> first | rfl | cases p <;> rfl | cases k <;> rfl
  apply congrArg some
  change TM2.stepAux (bytes 32 (restore 256 stop)) _ original.stk = _
  rw [framed]
  have fixedReg (r : Reg) (st : ∀ j : Slots K J, List (Sym j)) :
      TM2.stepAux (restore 256 stop) r st = TM2.stepAux (restore 256 stop) (.inr 0) st := rfl
  have h := read_bytes seed solver [] [] original.stk (.inl original.var) (restore 256 stop) fixedReg
  rw [width,List.append_nil,List.append_nil] at h
  erw [h]
  have t := back (seedBits seed).reverse [] solver seed.reverse original.stk (.inr 0)
  rw [List.length_reverse,seedBits_length,width,List.reverse_reverse,List.append_nil] at t
  change TM2.stepAux (restore (32*8) stop) _ _ = _ at t
  erw [t]
  apply congrArg (TM2.Cfg.mk _ _)
  funext j; rcases j with (k|p)|(k|p) <;> first | rfl | cases p <;> rfl | cases k <;> rfl

private theorem embedded_size (n : ℕ) (stmt : (KeyOracleJointSetup.machine (K := K) b n).Stmt) :
    statementSize (machine (K := K) b n) (call.code stmt) =
      statementSize (KeyOracleJointSetup.machine (K := K) b n) stmt := by
  induction stmt <;> simp_all [TypedSubroutine.Call.code,statementSize]

private theorem statement_size (n : ℕ) :
    statementSize (machine (K := K) b n) (bytes 32 (restore 256 stop)) = 1090 := by
  let size := statementSize (machine (K := K) b n)
  have bitsSize (i : ℕ) (k : Op K J) : size (readBits i k) = 2*i + size k := by
    induction i with
    | zero => simp [readBits]
    | succ i ih => change 1+(1+size (readBits i k)) = _; rw [ih]; omega
  have bytesSize (i : ℕ) (k : Op K J) : size (bytes i k) = 18*i + size k := by
    induction i with
    | zero => simp [bytes]
    | succ i ih =>
      change 1+size (readBits 8 (.push dst value (bytes i k))) = _
      rw [bitsSize]
      change 1+(16+(1+size (bytes i k))) = _
      rw [ih]; omega
  have backSize (i : ℕ) : size (restore i stop) = 2*i+2 := by
    induction i with
    | zero => rfl
    | succ i ih => change 1+(1+size (restore i stop)) = _; rw [ih]; omega
  change size (bytes 32 (restore 256 stop)) = _
  rw [bytesSize 32 (restore 256 stop),backSize]

theorem control (n : ℕ) : controlSize (machine (K := K) b n) =
    257*Fintype.card (ByteReplyCall.Slot K J)+4*n+5439 := by
  let tm := machine (K := K) b n
  let old := KeyOracleJointSetup.machine (K := K) b n
  have delta : controlSize tm = controlSize old + 1347 := by
    unfold controlSize
    change Nat.card (Registers ⊕ UInt8) + Nat.card (Labels ⊕ Unit) + Nat.card (Slots K J) +
      (∑ k : Slots K J, Nat.card (Sym k)) + (∑ l : Lab, statementSize tm (tm.m l)) =
      (Nat.card Registers + Nat.card Labels + Nat.card (Slots K J) +
      (∑ k : Slots K J, Nat.card (Sym k)) + (∑ l : Labels, statementSize old (old.m l))) + 1347
    rw [Fintype.sum_sum_type (fun l : Lab => statementSize tm (tm.m l))]
    have left : (∑ l : Labels, statementSize tm (tm.m (.inl l))) =
        ∑ l : Labels, statementSize old (old.m l) := Finset.sum_congr rfl (fun l _ => embedded_size b n _)
    rw [left,Fintype.sum_unique (f := fun u : Unit => statementSize tm (tm.m (.inr u)))]
    have byteCard : Nat.card UInt8 = 256 := by
      rw [Nat.card_eq_fintype_card]
      simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
        ⟨fun _ _ => UInt8.toFin_inj.mp,fun x => ⟨UInt8.ofFin x,rfl⟩⟩)
    rw [Nat.card_sum (α := Registers) (β := UInt8),Nat.card_sum (α := Labels) (β := Unit),byteCard,show Nat.card Unit = 1 from Nat.card_unique,show statementSize tm (tm.m (.inr default)) = 1090 from statement_size b n]
    omega
  rw [delta,KeyOracleJointSetup.control]

open ModuleSISCoins in
theorem decoded (budget : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(budget 256+q*5376)))
    (key : ModuleSISExperiment.MatrixInput) :
    let c := decode budget q bits
    let n := 256+budget 256
    controlSize (machine (K := K) b n) = 257*Fintype.card (ByteReplyCall.Slot K J)+4*n+5439 ∧
    Runs (machine (K := K) b n)
      (initList (machine (K := K) b n) (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn bits)))
      (ready a b n key (List.ofFn c.1) (List.ofFn c.2.1) (List.ofFn c.2.2)) (41070624779+6050*q) := by
  refine ⟨control b _,?_⟩
  let n := 256+budget 256
  let tm := machine (K := K) b n
  let old := KeyOracleJointSetup.machine (K := K) b n
  let c := decode budget q bits
  let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn bits)
  have setup := (KeyOracleJointSetup.decoded a b budget q bits key).2
  have lifted := call.run mem old.m tm.m (fun _ => rfl) _ setup
  change Runs tm (call.config mem (initList old input)) (call.config mem _) _ at lifted
  have start : call.config mem (initList old input) = initList tm input := rfl
  rw [start] at lifted
  have out := runs_join lifted (runs_step (seed_step a b n key (List.ofFn c.1)
    (List.ofFn c.2.1) (List.ofFn c.2.2) List.length_ofFn))
  convert out using 1; omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSeedSetup
