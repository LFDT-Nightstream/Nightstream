import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.ColumnMachine
import ProtogaLattice.Implementation.Machines.Bytecode.TypedSubroutine

/-!
# Calling a byte program on a canonical bit tape

DR-018. The input uses little-endian octets followed by the machine separator.
The byte program returns one ASCII bit per output symbol.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BitByteCall

open Turing Protocols.IVC BytePipeline CompilerAig
open BlockMap (Runs runs_step runs_join)

inductive Port | input | scratch | result deriving DecidableEq
inductive Phase | scan | pack | collect | emit deriving DecidableEq

instance : Fintype Port := ⟨{.input,.scratch,.result},by intro j; cases j <;> decide⟩
instance : Fintype Phase := ⟨{.scan,.pack,.collect,.emit},by intro j; cases j <;> decide⟩

abbrev Stack (K : Type) := K ⊕ Port
abbrev Alphabet {K : Type} : Stack K → Type
  | .inl _ => UInt8
  | .inr .input => Option Bool
  | .inr .scratch | .inr .result => Bool

variable {K L V : Type} (p : Program K L V)
abbrev Reg (V : Type) := V ⊕ Option UInt8
abbrev Code (K L V : Type) := TM2.Stmt (Alphabet (K := K)) (L ⊕ Phase) (Reg V)

def localCall : TypedSubroutine.Call K (Alphabet (K := K)) L V (L ⊕ Phase) (Reg V) where
  stack := .inl
  label := .inl
  state := .inl
  resume := .inr .collect
  localState := Sum.elim id (fun _ => p.init)
  local_state := fun _ => rfl

def reg {V : Type} : Reg V → Option UInt8 := Sum.elim (fun _ => none) id
def putBit (b : Bool) : UInt8 := if b then 1 else 0
def shift (x : UInt8) (b : Bool) := x*2+putBit b

def packBits : ℕ → Code K L V → Code K L V
  | 0, q => q
  | n+1, q => .pop (.inr .scratch) (fun v b => .inr (some (shift ((reg v).getD 0) (b.getD false)))) (packBits n q)

def jump (l : Phase) : Code K L V := .goto fun _ => .inr l

def phaseCode : Phase → Code K L V
  | .scan => .pop (.inr .input) (fun _ x => .inr (x.join.map putBit))
      (.branch (fun v => (reg v).isSome) (.push (.inr .scratch) (fun v => (reg v).getD 0 != 0) (jump .scan)) (jump .pack))
  | .pack => .peek (.inr .scratch) (fun _ b => .inr (b.map (fun _ => 0)))
      (.branch (fun v => (reg v).isSome) (packBits 8 (.push (.inl p.io) (fun v => (reg v).getD 0) (jump .pack)))
        (.load (fun _ => .inl p.init) (.goto fun _ => .inl p.main)))
  | .collect => .pop (.inl p.io) (fun _ x => .inr x)
      (.branch (fun v => (reg v).isSome) (.push (.inr .scratch) (fun v => truth ((reg v).getD 0)) (jump .collect)) (jump .emit))
  | .emit => .pop (.inr .scratch) (fun _ x => .inr (x.map putBit))
      (.branch (fun v => (reg v).isSome) (.push (.inr .result) (fun v => (reg v).getD 0 != 0) (jump .emit))
        (.load (fun _ => .inr none) .halt))

def code := Sum.elim (fun l => (localCall p).code (p.code l)) (phaseCode p)

variable [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]

def withLocal (localCode : L → Code K L V) (phases : Phase → Code K L V := phaseCode p) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack K, k₀ := .inr .input, k₁ := .inr .result, Γ := Alphabet,
          Γk₀Fin := inferInstanceAs (Fintype (Option Bool)), Λ := L ⊕ Phase, main := .inr .scan,
          σ := Reg V, initialState := .inr none, m := Sum.elim localCode phases }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

def machine := withLocal p (fun l => (localCall p).code (p.code l))

def extend (localStacks : K → List UInt8) (input : List (Option Bool)) (scratch result : List Bool) :
    ∀ k : Stack K, List (Alphabet k)
  | .inl k => localStacks k
  | .inr .input => input
  | .inr .scratch => scratch
  | .inr .result => result

def mem (xs : List UInt8) := extend (fun k => if k=p.io then xs else [])

def memory : (localCall p).Memory where
  extend s := extend s [] [] []
  stack_eq _ _ := rfl
  update_eq s k w := by
    funext j
    rcases j with i | i
    · by_cases h : i=k
      · subst i; simp [extend,localCall,Function.update]; rfl
      · simp [extend,localCall,Function.update,h]; rfl
    · cases i <;> rfl

def cfg (l : Phase) (v : Reg V) (xs : List UInt8) (input : List (Option Bool)) (scratch result : List Bool) : (machine p).tm.Cfg :=
  ⟨some (.inr l),v,mem p xs input scratch result⟩

omit [Fintype K] [Fintype L] [Fintype V] in
section
theorem update_in (xs i j s o) : Function.update (mem p xs i s o) (.inr .input) j = mem p xs j s o := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl
theorem update_tmp (xs i s t o) : Function.update (mem p xs i s o) (.inr .scratch) t = mem p xs i t o := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl
theorem update_out (xs i s o u) : Function.update (mem p xs i s o) (.inr .result) u = mem p xs i s u := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl
theorem update_io (xs ys i s o) : Function.update (mem p xs i s o) (.inl p.io) ys = mem p ys i s o := by
  funext k; rcases k with k | k
  · by_cases h : k=p.io
    · subst k; simp [mem,extend]
    · simp [mem,extend,Function.update,h]
  · cases k <;> rfl

@[simp] theorem io_mem (xs i s o) : mem p xs i s o (.inl p.io) = xs := by simp [mem,extend]
@[simp] theorem in_mem (xs i s o) : mem p xs i s o (.inr .input) = i := rfl
@[simp] theorem tmp_mem (xs i s o) : mem p xs i s o (.inr .scratch) = s := rfl

end

theorem scan_with_coins (coins bits scratch : List Bool) (v : Reg V) (localCode : L → Code K L V := fun l => code p (.inl l)) :
    Runs (withLocal p localCode).tm (cfg p .scan v [] (machineInput bits coins) scratch [])
      (cfg p .pack (.inr none) [] (coins.map some) (bits.reverse++scratch) []) (bits.length+1) := by
  induction bits generalizing v scratch with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code p (.inr .scan)) _ _) = _
    simp [code,phaseCode,TM2.stepAux,cfg,machineInput,reg,jump,update_in]
    rfl
  | cons b bs ih =>
    have step : (withLocal p localCode).tm.step (cfg p .scan v [] (machineInput (b::bs) coins) scratch []) =
        some (cfg p .scan (.inr (some (putBit b))) [] (machineInput bs coins) (b::scratch) []) := by
      change some (TM2.stepAux (code p (.inr .scan)) _ _) = _
      cases b <;> simp [code,phaseCode,TM2.stepAux,cfg,machineInput,reg,jump,putBit,update_in,update_tmp] <;> rfl
    have run := runs_join (runs_step step) (ih (b::scratch) (.inr (some (putBit b))))
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.one_add] using run

theorem scan_run (bits scratch : List Bool) (v : Reg V) :
    Runs (machine p).tm (cfg p .scan v [] (machineInput bits []) scratch [])
      (cfg p .pack (.inr none) [] [] (bits.reverse++scratch) []) (bits.length+1) :=
  scan_with_coins p [] bits scratch v

omit [Fintype K] [Fintype L] [Fintype V] in
theorem pack_run (bs tail : List Bool) (v : UInt8) (xs : List UInt8) (q : Code K L V) (input : List (Option Bool) := []) :
    TM2.stepAux (packBits bs.length q) (.inr (some v)) (mem p xs input (bs++tail) []) =
      TM2.stepAux q (.inr (some (bs.foldl shift v))) (mem p xs input tail []) := by
  induction bs generalizing v with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,packBits,TM2.stepAux,tmp_mem,List.cons_append,List.head?_cons,List.tail_cons,
      Option.getD_some,reg,Sum.elim_inr,id_eq,update_tmp,List.foldl_cons]
    exact ih _

def highBits (x : UInt8) := (List.ofFn fun i : Fin 8 => x.toBitVec.getLsbD i.val).reverse

theorem high_length (x : UInt8) : (highBits x).length = 8 := by simp [highBits]

theorem read_nat_bits (n x : Nat) (small : x < 2 ^ n) :
    (List.ofFn (fun i : Fin n => x.testBit i.val)).reverse.foldl shift 0 = UInt8.ofNat x := by
  induction n generalizing x with
  | zero =>
    have : x = 0 := by simpa using small
    subst x
    rfl
  | succ n ih =>
    rw [List.ofFn_succ, List.reverse_cons, List.foldl_append]
    simp only [Fin.val_zero, Fin.val_succ, Nat.testBit_succ]
    rw [ih (x / 2) ((Nat.div_lt_iff_lt_mul (by decide)).mpr (by simpa [Nat.pow_succ] using small))]
    change UInt8.ofNat (x/2) * 2 + putBit (x.testBit 0) = UInt8.ofNat x
    have bit (b : Bool) : putBit b = UInt8.ofNat b.toNat := by cases b <;> rfl
    rw [bit, Nat.toNat_testBit, Nat.pow_zero, Nat.div_one,
      ← show UInt8.ofNat 2 = 2 from rfl, ← UInt8.ofNat_mul, ← UInt8.ofNat_add]
    exact congrArg UInt8.ofNat (by omega)

theorem high_value : ∀ x : UInt8, (highBits x).foldl shift 0 = x := by
  intro x
  simpa only [highBits, BitVec.getLsbD, UInt8.ofNat_toNat, UInt8.toNat_toBitVec] using read_nat_bits 8 x.toNat x.toNat_lt

theorem reversed (xs : List UInt8) : (seedBits xs).reverse = xs.reverse.flatMap highBits := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [seedBits,highBits,List.reverse_cons,← ih]

theorem local_input (xs : List UInt8) :
    (localCall p).config (memory p) (initList p.tm xs) =
      ⟨some (.inl p.main),.inl p.init,mem p xs [] [] []⟩ := by
  apply congrArg (TM2.Cfg.mk _ _)
  funext j
  rcases j with k | k
  · by_cases h : k=p.io <;> simp [localCall,memory,mem,extend,initList,Program.tm,h]; rfl
  · cases k <;> rfl

theorem local_output (xs : List UInt8) :
    (localCall p).config (memory p) (haltList p.tm xs) = cfg p .collect (.inl p.init) xs [] [] [] := by
  apply congrArg (TM2.Cfg.mk _ _)
  funext j
  rcases j with k | k
  · by_cases h : k=p.io <;> simp [localCall,memory,mem,extend,haltList,Program.tm,h]; rfl
  · cases k <;> rfl

theorem pack_with_input (input : List (Option Bool)) (xs stored : List UInt8) (v : Reg V) (localCode : L → Code K L V := fun l => code p (.inl l))
    (phases : Phase → Code K L V := phaseCode p) (onPack : phases .pack = phaseCode p .pack := by rfl) :
    Runs (withLocal p localCode phases).tm (cfg p .pack v stored input (xs.flatMap highBits) [])
      (⟨some (.inl p.main),.inl p.init,mem p (xs.reverse++stored) input [] []⟩) (xs.length+1) := by
  induction xs generalizing stored v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (phases .pack) _ _) = _
    rw [onPack]
    simp only [phaseCode,TM2.stepAux,List.flatMap_nil,tmp_mem,List.head?_nil,Option.map_none,reg,Sum.elim_inr,
      id_eq,Option.isSome_none,Bool.cond_false,List.reverse_nil,List.nil_append]
    rfl
  | cons x xs ih =>
    let tail := xs.flatMap highBits
    have step : (withLocal p localCode phases).tm.step (cfg p .pack v stored input (highBits x ++ tail) []) =
        some (cfg p .pack (.inr (some x)) (x::stored) input tail []) := by
      have present : ((highBits x ++ tail).head?.map (fun _ => (0 : UInt8))) = some 0 := by
        cases eq : highBits x with
        | nil => have len := high_length x; rw [eq] at len; contradiction
        | cons => rfl
      change some (TM2.stepAux (phases .pack) _ _) = _
      rw [onPack]
      simp only [phaseCode,TM2.stepAux,tmp_mem,present,reg,Sum.elim_inr,id_eq,Option.isSome_some,Bool.cond_true]
      erw [← high_length x,pack_run p (highBits x) tail 0 stored _ input,high_value x]
      simp [TM2.stepAux,io_mem,jump,update_io,cfg]
      rfl
    have run := runs_join (runs_step step) (ih (x::stored) (.inr (some x)))
    simpa only [List.flatMap_cons,List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,
      Nat.one_add,tail] using run

theorem pack_bytes (xs stored : List UInt8) (v : Reg V) :
    Runs (machine p).tm (cfg p .pack v stored [] (xs.flatMap highBits) [])
      ((localCall p).config (memory p) (initList p.tm (xs.reverse++stored))) (xs.length+1) := by
  rw [local_input]
  exact pack_with_input p [] xs stored v

theorem load_input (xs : List UInt8) (coins : List Bool) (localCode : L → Code K L V := fun l => code p (.inl l)) :
    Runs (withLocal p localCode).tm (initList (withLocal p localCode).tm (machineInput (seedBits xs) coins))
      (⟨some (.inl p.main),.inl p.init,mem p xs (coins.map some) [] []⟩) (9*xs.length+2) := by
  have scan := scan_with_coins p coins (seedBits xs) [] (.inr none) localCode
  rw [List.append_nil,reversed] at scan
  have pack := pack_with_input p (coins.map some) xs.reverse [] (.inr none) localCode
  rw [List.reverse_reverse,List.append_nil] at pack
  have first : initList (withLocal p localCode).tm (machineInput (seedBits xs) coins) =
      cfg p .scan (.inr none) [] (machineInput (seedBits xs) coins) [] [] := by
    apply congrArg (TM2.Cfg.mk _ _)
    funext j
    rcases j with k | k
    · simp [mem,extend]; rfl
    · cases k <;> rfl
  rw [first,show 9*xs.length+2 = (seedBits xs).length+1+(xs.reverse.length+1) by
    rw [seedBits_length,List.length_reverse]; omega]
  exact runs_join scan pack

theorem collect_run (bits scratch : List Bool) (v : Reg V) :
    Runs (machine p).tm (cfg p .collect v (bits.map ascii) [] scratch [])
      (cfg p .emit (.inr none) [] [] (bits.reverse++scratch) []) (bits.length+1) := by
  induction bits generalizing v scratch with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code p (.inr .collect)) _ _) = _
    simp [code,phaseCode,TM2.stepAux,cfg,reg,jump,update_io]; rfl
  | cons b bs ih =>
    have step : (machine p).tm.step (cfg p .collect v ((b::bs).map ascii) [] scratch []) =
        some (cfg p .collect (.inr (some (ascii b))) (bs.map ascii) [] (b::scratch) []) := by
      change some (TM2.stepAux (code p (.inr .collect)) _ _) = _
      simp [code,phaseCode,TM2.stepAux,cfg,reg,jump,update_io,update_tmp]; rfl
    have run := runs_join (runs_step step) (ih (b::scratch) (.inr (some (ascii b))))
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.one_add] using run

theorem emit_run (scratch out : List Bool) (v : Reg V) :
    Runs (machine p).tm (cfg p .emit v [] [] scratch out)
      (haltList (machine p).tm (scratch.reverse++out)) (scratch.length+1) := by
  induction scratch generalizing v out with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code p (.inr .emit)) _ _) = _
    simp only [code,phaseCode,TM2.stepAux,tmp_mem,List.head?_nil,List.tail_nil,Option.map_none,reg,Sum.elim_inr,
      id_eq,Option.isSome_none,Bool.cond_false,update_tmp,List.reverse_nil,List.nil_append]
    apply congrArg some
    apply congrArg (TM2.Cfg.mk _ _)
    funext j
    rcases j with k | k
    · simp [mem,extend]
      rfl
    · cases k <;> rfl
  | cons b bs ih =>
    have step : (machine p).tm.step (cfg p .emit v [] [] (b::bs) out) =
        some (cfg p .emit (.inr (some (putBit b))) [] [] bs (b::out)) := by
      change some (TM2.stepAux (code p (.inr .emit)) _ _) = _
      cases b <;> simp [code,phaseCode,TM2.stepAux,cfg,reg,jump,putBit,update_tmp,update_out] <;> rfl
    have run := runs_join (runs_step step) (ih (b::out) (.inr (some (putBit b))))
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.one_add] using run

theorem outputs (xs : List UInt8) (bits : List Bool) (time : ℕ)
    (run : Nonempty (TM2OutputsInTime p.tm xs (some (bits.map ascii)) time)) :
    Nonempty (TM2OutputsInTime (machine p).tm (machineInput (seedBits xs) []) (some bits)
      (9*xs.length+2*bits.length+time+4)) := by
  obtain ⟨r⟩ := run
  have input := load_input p xs []
  have sim := (localCall p).run (memory p) p.code (code p) (fun _ => rfl) r.steps r.evals_in_steps
  change Runs (machine p).tm ((localCall p).config (memory p) (initList p.tm xs))
    ((localCall p).config (memory p) (haltList p.tm (bits.map ascii))) r.steps at sim
  erw [local_input,local_output] at sim
  have collect := collect_run p bits [] (.inl p.init)
  rw [List.append_nil] at collect
  have emit := emit_run p bits.reverse [] (.inr none)
  rw [List.reverse_reverse,List.append_nil] at emit
  have ran := runs_join (runs_join (runs_join input sim) collect) emit
  refine ⟨{steps := _,evals_in_steps := ran,steps_le_m := ?_}⟩
  simp only [List.length_reverse]
  have bound := r.steps_le_m
  omega

theorem local_size (q : p.tm.Stmt) :
    statementSize (machine p).tm ((localCall p).code q) = statementSize p.tm q := by
  induction q <;> simp_all [TypedSubroutine.Call.code,statementSize]

theorem control : controlSize (machine p).tm = controlSize p.tm + 301 := by
  have ports : Finset.univ = ({.input,.scratch,.result} : Finset Port) := rfl
  have phases : Finset.univ = ({.scan,.pack,.collect,.emit} : Finset Phase) := rfl
  have sizes : (∑ l : Phase, statementSize (machine p).tm (code p (.inr l))) = 30 := by
    rw [phases]
    simp only [Finset.sum_insert (by decide : Phase.scan ∉ {Phase.pack,.collect,.emit}),
      Finset.sum_insert (by decide : Phase.pack ∉ {Phase.collect,.emit}),
      Finset.sum_insert (by decide : Phase.collect ∉ {Phase.emit}),Finset.sum_singleton]
    simp only [code,Sum.elim_inr,phaseCode, jump, packBits, statementSize, Nat.reduceAdd]
  have alph : (∑ k : Port, Nat.card (Alphabet (K := K) (.inr k))) = 7 := by
    rw [ports]
    simp only [Finset.sum_insert (by decide : Port.input ∉ {Port.scratch,.result}),
      Finset.sum_insert (by decide : Port.scratch ∉ {Port.result}),Finset.sum_singleton]
    change Nat.card (Option Bool) + (Nat.card Bool + Nat.card Bool) = 7
    simp [Nat.card_eq_fintype_card]
  have labels : Nat.card Phase = 4 := by rw [Nat.card_eq_fintype_card]; decide
  have stackCount : Nat.card Port = 3 := by rw [Nat.card_eq_fintype_card]; decide
  have registers : Nat.card (Option UInt8) = 257  := by
    rw [Nat.card_eq_fintype_card,Fintype.card_option]
    have h : Fintype.card UInt8 = 256 := by
      simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
        ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
    omega
  unfold controlSize
  change Nat.card (V ⊕ Option UInt8) + Nat.card (L ⊕ Phase) + Nat.card (K ⊕ Port) +
    (∑ k : Stack K, Nat.card (Alphabet k)) +
    (∑ l : L ⊕ Phase, statementSize (machine p).tm (code p l)) = _
  simp only [Nat.card_sum,Fintype.sum_sum_type,alph,sizes,labels,stackCount,registers]
  have localCode (l : L) := local_size p (p.code l)
  change _ + ((∑ l : L, statementSize (machine p).tm ((localCall p).code (p.code l))) + 30) =
    Nat.card V + Nat.card L + Nat.card K + (∑ _ : K, Nat.card UInt8) +
    (∑ l : L, statementSize p.tm (p.code l)) + 301
  simp only [localCode]
  change _ + _ + _ + ((∑ _ : K, Nat.card UInt8) + 7) + _ = _
  omega

def successfulOpening : Encoding (WitnessVector (2^19) × WitnessVector (2^19)) where
  encode x := openingEncoding.encode (.inl x)
  decode bs := (openingEncoding.decode bs).bind fun o => match o with
    | .inl x => some x
    | .inr _ => none
  canonical bs x := by
    rw [← openingEncoding.canonical,Option.bind_eq_some_iff]
    constructor
    · rintro ⟨a,h,e⟩
      cases a with
      | inl y => cases e; exact h
      | inr => contradiction
    · intro h; exact ⟨_,h,rfl⟩

attribute [local instance] Circuit.fact_nonSquare_v1

set_option synthInstance.maxSize 1024 in
theorem column (a : Application) (c : Fin a.logCols → Bool) (seed : List UInt8) :
    Nonempty (PhysicalTapeUpdate.AffineMachine (controlSize FreshDigitArithmetic.program.tm + 627252)
      0 4832362774 successfulOpening PhysicalBitProgram.raw
      (fun x => List.ofFn fun i : Fin 64 => ((a.lane seed).lay.decodeAt x.2 c).val.testBit i.val)) := by
  let prog := FreshColumnMachine.fullProgram a c
  refine ⟨⟨machine prog,?_,?_,?_⟩⟩
  · intro k
    rcases k with k | k
    · exact (inferInstance : Finite UInt8)
    · cases k <;> first | exact (inferInstance : Finite (Option Bool)) | exact (inferInstance : Finite Bool)
  · rw [control]
    have bound := FreshColumnMachine.full_control a c
    change controlSize prog.tm ≤ _ at bound
    omega
  · rintro ⟨W,w⟩
    let bits := List.ofFn fun i : Fin 64 => ((a.lane seed).lay.decodeAt w c).val.testBit i.val
    have packed : bits.map ascii = CompilerModel.CompilerCCS.FieldMachine.packed ((a.lane seed).lay.decodeAt w c) :=
      List.map_ofFn ..
    have localRun := FreshColumnMachine.full_time a c seed W w
    rw [← packed] at localRun
    have run := outputs prog (openingBytes (.inl (W,w))) bits 524425 localRun
    change Nonempty (TM2OutputsInTime (machine prog).tm ((machineInput (seedBits (openingBytes (.inl (W,w)))) []).map id)
      (some (bits.map id)) (0*_+4832362774))
    erw [List.map_id (machineInput (seedBits (openingBytes (.inl (W,w)))) []),List.map_id bits]
    simp only [Nat.zero_mul,Nat.zero_add]
    have bound : 9*(openingBytes (.inl (W,w))).length + 2*bits.length + 524425 + 4 = 4832362774 := by
      rw [FreshColumnMachine.opening_length W w,show bits.length = 64 from List.length_ofFn]
      rfl
    exact bound ▸ run

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BitByteCall
