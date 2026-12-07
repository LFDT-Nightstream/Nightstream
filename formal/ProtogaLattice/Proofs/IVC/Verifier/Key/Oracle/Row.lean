import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Center

/-! # Writing a Paper 2 indexed polynomial from centered v1 coefficients -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow

open Turing Protocols.IVC AdaptiveFoldGame Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)
open PhysicalBitFilter (Stack Γ mem updateIn updateSaved updateOut)

private abbrev Label := Option (Fin 65 × Bool)
private abbrev Reg := Bool × Bool × Option Bool
private abbrev Code := TM2.Stmt Γ Label Reg
private def initial : Reg := (false,false,none)
private def go (n : Fin 65) (digit : Bool) : Code := .goto fun _ => some (n,digit)

private def prepend : List Bool → Code → Code
  | [],tail => tail
  | b::bs,tail => prepend bs (.push .out (fun _ => b) tail)

private def readDigits : ℕ → Code → Code
  | 0,tail => tail
  | n+1,tail => .pop .input (fun v b => (v.1,false,b.join))
      (.push .saved (fun v => v.2.2.getD false) (readDigits n tail))

private def entry (i : Fin 64) (digits : Bool) : Code :=
  let next := go i.succ true
  if digits then
    let header := prepend (true :: true :: natural i.val) (.load (fun _ => initial) (go i.castSucc false))
    .pop .saved (fun v b => (v.1,v.2.1,b))
      (.branch (fun v => v.2.2.isSome)
        (.branch (fun v => v.2.2.getD false)
          (prepend [true,true,false,false] (.load (fun v => (v.1,true,none)) next))
          (.branch (fun v => v.2.1) (prepend [true,false] next) next))
        (.branch (fun v => v.1 && v.2.1)
          (prepend [true,true,false,false] header) (prepend [true,false] header)))
  else
    .pop .input (fun _ b => (b.join.getD false,false,none))
      (readDigits 63 (.push .out (fun _ => false) next))

private def code (consumeSeparator : Bool) : Label → Code
  | none => .push .out (fun _ => false) (go 64 false)
  | some (n,b) => Fin.cases (if consumeSeparator then .pop .input (fun _ _ => initial) .halt else .halt) (fun i => entry i b) n

abbrev program (consumeSeparator : Bool) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := Label, main := none, σ := Reg, initialState := initial, m := code consumeSeparator }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

abbrev machine := program true

private def cfg (n : Fin 65) (b : Bool) (v : Reg) (xs : List (Option Bool)) (saved out : List Bool) : machine.tm.Cfg :=
  ⟨some (some (n,b)),v,mem xs saved out⟩

private theorem prepend_spec (bs : List Bool) (tail : Code) (v : Reg) (xs saved out) :
    TM2.stepAux (prepend bs tail) v (mem xs saved out) = TM2.stepAux tail v (mem xs saved (bs++out)) := by
  induction bs generalizing tail with
  | nil => rfl
  | cons b bs ih =>
    rw [prepend,ih]
    simp [TM2.stepAux,mem,updateOut]

private theorem read_spec (bs : List Bool) (neg : Bool) (prev : Option Bool) (tail : Code) (xs saved out) :
    ∃ last, TM2.stepAux (readDigits bs.length tail) (neg,false,prev) (mem (bs.map some ++ xs) saved out) =
      TM2.stepAux tail (neg,false,last) (mem xs (bs.reverse ++ saved) out) := by
  induction bs generalizing prev saved with
  | nil => exact ⟨prev,rfl⟩
  | cons b bs ih =>
    obtain ⟨last,h⟩ := ih (some b) (b::saved)
    refine ⟨last,?_⟩
    simpa only [List.length_cons,readDigits,List.map_cons,List.cons_append,TM2.stepAux,mem,List.head?_cons,
      Option.join_some,Option.getD_some,List.tail_cons,updateIn,updateSaved,List.reverse_cons,List.append_assoc,List.singleton_append,List.nil_append] using h

private def entryBits (i : ℕ) (z : ℤ) := true :: true :: (natural i ++ integer z)

private theorem drain (sep : Bool) (i : Fin 64) (neg : Bool) (xs : List (Option Bool)) (out digits : List Bool)
    (m : ℕ) (prev : Option Bool) :
    let val := digits.foldl (fun a b => Nat.bit b a) m
    Runs (program sep).tm (cfg i.succ true (neg,decide (m ≠ 0),prev) xs digits (natural m ++ out))
      (cfg i.castSucc false initial xs [] (entryBits i.val (if neg then -(val:ℤ) else val) ++ out)) (digits.length+1) := by
  induction digits generalizing prev m with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (entry i true) _ _) = _
    have hn : ¬ (m:ℤ) < 0 := by omega
    cases neg <;> by_cases h : m = 0 <;>
      simp [entry,prepend_spec,TM2.stepAux,mem,updateSaved,go,entryBits,cfg,integer,bit,h,hn,Nat.pos_iff_ne_zero,List.append_assoc] <;> rfl
  | cons b ds ih =>
    let next := Nat.bit b m
    have number (h : m = 0 → b = true) : natural next = true :: (bit b ++ natural m) := by
      simp only [next,natural,Nat.bits_append_bit m b h,records,List.flatMap_cons,List.cons_append,List.append_assoc]
    have step : ∃ after, (program sep).tm.step (cfg i.succ true (neg,decide (m ≠ 0),prev) xs (b::ds) (natural m ++ out)) =
        some (cfg i.succ true (neg,decide (next ≠ 0),after) xs ds (natural next ++ out)) := by
      cases b with
      | false =>
        refine ⟨some false,?_⟩
        by_cases h : m = 0
        · subst m
          change some (TM2.stepAux (entry i true) _ _) = _
          simp [next,entry,TM2.stepAux,mem,updateSaved,go,cfg]
          rfl
        · rw [number fun hm => (h hm).elim]
          change some (TM2.stepAux (entry i true) _ _) = _
          simp [next,entry,prepend_spec,TM2.stepAux,mem,updateSaved,go,cfg,bit,h]
          rfl
      | true =>
        refine ⟨none,?_⟩
        rw [number fun _ => rfl]
        change some (TM2.stepAux (entry i true) _ _) = _
        simp [next,entry,prepend_spec,TM2.stepAux,mem,updateSaved,go,cfg,bit]
        rfl
    obtain ⟨after,one⟩ := step
    simpa only [List.length_cons,Nat.one_add,List.foldl_cons] using runs_join (runs_step one) (ih next after)

private def signed (a : Fin Params.v1Modulus) := KeyOracleMagnitude.input (centre a) 63

set_option maxRecDepth 2048 in
private theorem one (sep : Bool) (i : Fin 64) (a : Fin Params.v1Modulus) (xs : List (Option Bool)) (out : List Bool) :
    Runs (program sep).tm (cfg i.succ false initial ((signed a).map some ++ xs) [] out)
      (cfg i.castSucc false initial xs [] (entryBits i.val (centre a) ++ out)) 65 := by
  let z := centre a
  let neg := decide (z < 0)
  let bs := z.natAbs.bits ++ List.replicate (63-z.natAbs.size) false
  have fit : z.natAbs < 2^63 := by
    dsimp [z]; rw [centre_eq_valMinAbs]; exact (ZMod.natAbs_valMinAbs_le _).trans_lt (by decide)
  have len : bs.length = 63 := by simp only [bs,List.length_append,List.length_replicate,Nat.size_eq_bits_len,
    Nat.add_sub_of_le (Nat.size_le.mpr fit)]
  have read := read_spec bs neg none (.push .out (fun _ => false) (go i.succ true)) xs [] out
  obtain ⟨last,start⟩ := read
  rw [len,List.append_nil] at start
  have step : (program sep).tm.step (cfg i.succ false initial ((signed a).map some ++ xs) [] out) =
      some (cfg i.succ true (neg,false,last) xs bs.reverse (natural 0 ++ out)) := by
    apply congrArg some
    change TM2.stepAux (entry i false) initial (mem ((neg::bs).map some ++ xs) [] out) = _
    simp only [entry,Bool.false_eq_true,↓reduceIte,TM2.stepAux,List.map_cons,List.cons_append,mem,
      List.head?_cons,Option.join_some,Option.getD_some,List.tail_cons,updateIn]
    rw [start]
    simp only [TM2.stepAux,mem,updateOut,go]
    rfl
  have ending := drain sep i neg xs out bs.reverse 0 last
  have val : bs.foldr Nat.bit 0 = z.natAbs := KeyOracleMagnitude.value_padded _ _
  have sign : (if neg then -(z.natAbs:ℤ) else z.natAbs) = z := by
    simp [neg]; split <;> simp_all [abs_of_neg,abs_of_nonneg]
  simp only [List.foldl_reverse,List.length_reverse,len,val,sign] at ending
  exact runs_join (runs_step step) ending

private theorem rows (sep : Bool) {n : ℕ} (bound : n ≤ 64) (f : Fin n → Fin Params.v1Modulus) (xs : List (Option Bool)) (out : List Bool) :
    Runs (program sep).tm (cfg ⟨n,by omega⟩ false initial
      (((List.ofFn f).reverse.flatMap signed).map some ++ xs) [] out)
      (cfg 0 false initial xs [] ((List.finRange n).flatMap (fun i => entryBits i.val (centre (f i))) ++ out))
      (65*n) := by
  induction n generalizing out with
  | zero => rfl
  | succ n ih =>
    let i : Fin 64 := ⟨n,by omega⟩
    let a := f (Fin.last n)
    let earlier := fun j : Fin n => f j.castSucc
    have head := one sep i a (((List.ofFn earlier).reverse.flatMap signed).map some ++ xs) out
    have tail := ih (by omega) earlier (entryBits n (centre a) ++ out)
    have path := runs_join head tail
    rw [List.ofFn_succ_last,List.reverse_append,List.reverse_singleton,List.singleton_append,List.flatMap_cons,
      List.map_append,List.append_assoc]
    have inds : List.finRange (n+1) = (List.finRange n).map Fin.castSucc ++ [Fin.last n] := by
      change List.ofFn _ = _
      rw [List.ofFn_succ_last]
      change _ = (List.ofFn id).map Fin.castSucc ++ _
      rw [List.map_ofFn]; rfl
    rw [inds,List.flatMap_append,List.flatMap_map,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.append_assoc]
    convert path using 1; simp [i,a,earlier,Nat.mul_succ,Nat.add_comm]

private theorem finish (out : List Bool) :
    machine.tm.step (cfg 0 false initial [none] [] out) = some (haltList machine.tm out) := by
  have h : haltList machine.tm out = ⟨none,initial,mem [] [] out⟩ := by
    unfold haltList; congr 1; funext k; cases k <;> rfl
  rw [h]
  change some (TM2.stepAux (.pop .input (fun _ _ => initial) .halt : Code) initial (mem [none] [] out)) = _
  simp only [TM2.stepAux,mem,List.tail_cons,updateIn]
  rfl

theorem row (v : RqC Params.v1Modulus 64) :
    Runs machine.tm (initList machine.tm (machineInput ((List.ofFn v.coeff).reverse.flatMap signed) []))
      (haltList machine.tm (indexed fun i => integer (centre (v.coeff i)))) 4162 := by
  let input := machineInput ((List.ofFn v.coeff).reverse.flatMap signed) []
  let out := indexed fun i => integer (centre (v.coeff i))
  have start : machine.tm.step (initList machine.tm input) = some (cfg 64 false initial input [] [false]) := by
    have h : (initList machine.tm input).stk = mem input [] [] := by funext k; cases k <;> rfl
    change some (TM2.stepAux (code true none) initial (initList machine.tm input).stk) = _
    rw [h]; simp only [code,TM2.stepAux,mem,updateOut,go]; rfl
  have path := rows true (n := 64) (by decide) v.coeff [none] [false]
  simp only [input,machineInput,List.map_nil,List.append_nil] at start ⊢
  change Runs machine.tm _ (cfg 0 false initial [none] [] out) _ at path
  have left := runs_join (runs_step (m := machine.tm) start) path
  have complete := runs_join left (runs_step (m := machine.tm) (finish out))
  exact complete

def rowInput (v : RqC Params.v1Modulus 64) := (List.ofFn v.coeff).reverse.flatMap signed

def rowOutput (v : RqC Params.v1Modulus 64) := indexed fun i => integer (centre (v.coeff i))

def boundary (label : Option (program false).tm.Λ) (xs : List (Option Bool)) (out : List Bool) :
    (program false).tm.Cfg := ⟨label,initial,mem xs [] out⟩

theorem append_row (v : RqC Params.v1Modulus 64) (xs : List (Option Bool)) (out : List Bool) :
    Runs (program false).tm (boundary (some (program false).tm.main) ((rowInput v).map some ++ xs) out)
      (boundary none xs (rowOutput v ++ out)) 4162 := by
  let input := (rowInput v).map some ++ xs
  have start : (program false).tm.step (boundary (some (program false).tm.main) input out) =
      some (cfg 64 false initial input [] (false :: out)) := by
    change some (TM2.stepAux (code false none) initial (mem input [] out)) = _
    simp only [code,TM2.stepAux,mem,updateOut,go]; rfl
  have path := rows false (n := 64) (by decide) v.coeff xs (false :: out)
  have final (bits) : (program false).tm.step (cfg 0 false initial xs [] bits) = some (boundary none xs bits) := rfl
  have joined := runs_join (runs_join (runs_step (m := (program false).tm) start) path)
    (runs_step (m := (program false).tm) (final _))
  simpa only [rowOutput,indexed,records,List.append_assoc,List.singleton_append,entryBits] using joined

private theorem sizes (sep : Bool) (i : Fin 64) :
    statementSize (program sep).tm (entry i false) = 129 ∧
    statementSize (program sep).tm (entry i true) = 29+2*(natural i.val).length := by
  let size := statementSize (program sep).tm
  have pushSize (bs : List Bool) (k : Code) : size (prepend bs k) = bs.length + size k := by
    induction bs generalizing k with
    | nil => simp [prepend]
    | cons b bs ih =>
      rw [prepend,ih]
      change bs.length+(1+size k) = bs.length+1+size k; omega
  have readSize (n : ℕ) (k : Code) : size (readDigits n k) = 2*n+size k := by
    induction n with
    | zero => simp [readDigits]
    | succ n ih => change 1+(1+size (readDigits n k)) = _; rw [ih]; omega
  constructor
  · change 1+size (readDigits 63 _) = _
    rw [readSize]; rfl
  · let header := prepend (true :: true :: natural i.val) (.load (fun _ => initial) (go i.castSucc false))
    have sz : size header = (natural i.val).length+4 := by
      rw [show size header = _ from pushSize _ _]
      change _+1+1+2 = _; omega
    change 1+(1+(1+6+(1+3+1))+(1+(1+(1+(1+(1+size header))))+(1+(1+size header)))) = _
    rw [sz]; omega

theorem program_control (sep : Bool) : controlSize (program sep).tm = if sep then 12451 else 12449 := by
  have alph (k : Stack) : Nat.card (Γ k) = if k = .input then 3 else 2 := by
    cases k <;> simp [Γ,Nat.card_eq_fintype_card]
  change Nat.card Reg + Nat.card Label + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ l : Label, statementSize (program sep).tm (code sep l)) = _
  simp only [alph,Nat.card_eq_fintype_card]
  rw [Fintype.sum_option,Fintype.sum_prod_type,Fin.sum_univ_succ]
  simp only [Fintype.sum_bool]
  simp only [Reg,Label,Fintype.card_prod,Fintype.card_option,Fintype.card_fin,Fintype.card_bool]
  have succSize (i : Fin 64) (b : Bool) : statementSize (program sep).tm (code sep (some (i.succ,b))) = statementSize (program sep).tm (entry i b) := rfl
  simp_rw [succSize]
  simp_rw [(sizes sep _).1,(sizes sep _).2]
  cases sep <;> decide

theorem control : controlSize machine.tm = 12451 := program_control true

def writer := PhysicalTapeSequence.machine KeyOracleCenter.stream machine

theorem resources :
    controlSize writer.tm = 12843 ∧ ∀ v : RqC Params.v1Modulus 64,
      Nonempty (TM2OutputsInTime writer.tm
        ((machineInput (seedBits (RqC.encode v)) []).map writer.inputAlphabet.symm)
        (some ((indexed fun i => integer (centre (v.coeff i))).map writer.outputAlphabet.symm)) 12423) := by
  constructor
  · rw [writer,PhysicalTapeSequence.control,KeyOracleCenter.stream_control,control]
  intro v
  let raw := machineInput (seedBits (RqC.encode v)) []
  let mid := (List.ofFn v.coeff).reverse.flatMap signed
  let out := indexed fun i => integer (centre (v.coeff i))
  have left : TM2OutputsInTime KeyOracleCenter.stream.tm (raw.map KeyOracleCenter.stream.inputAlphabet.symm)
      (some (mid.map KeyOracleCenter.stream.outputAlphabet.symm)) 65 := by
    change TM2OutputsInTime KeyOracleCenter.stream.tm (raw.map id) (some (mid.map id)) 65
    erw [List.map_id,List.map_id]
    exact { steps := 65, evals_in_steps := KeyOracleCenter.polynomial v, steps_le_m := le_rfl }
  have right : TM2OutputsInTime machine.tm ((machineInput mid []).map machine.inputAlphabet.symm)
      (some (out.map machine.outputAlphabet.symm)) 4162 := by
    change TM2OutputsInTime machine.tm ((machineInput mid []).map id) (some (out.map id)) 4162
    erw [List.map_id,List.map_id]
    exact { steps := 4162, evals_in_steps := row v, steps_le_m := le_rfl }
  have width (a : Fin Params.v1Modulus) : (signed a).length = 64 := by
    have fit : (centre a).natAbs < 2^63 := by
      rw [centre_eq_valMinAbs]; exact (ZMod.natAbs_valMinAbs_le _).trans_lt (by decide)
    simp only [signed,KeyOracleMagnitude.input,List.length_cons,List.length_append,List.length_replicate,
      Nat.size_eq_bits_len,Nat.add_sub_of_le (Nat.size_le.mpr fit)]
  have len : mid.length = 4096 := by
    simp [mid,width]
  have h := PhysicalTapeSequence.outputs KeyOracleCenter.stream machine left right
  rw [len] at h
  exact h

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRow
