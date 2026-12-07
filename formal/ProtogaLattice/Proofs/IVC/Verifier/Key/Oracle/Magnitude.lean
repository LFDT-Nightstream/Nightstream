import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WitnessWriter
import ProtogaLattice.Implementation.Machines.Bits.Filter

/-! # TM2 cost of writing Paper 2 integers and indices from little-endian magnitude bits -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude

open Turing Protocols.IVC BytePipeline.BlockMap AdaptiveFoldGame Params.ModuleSISWire
open PhysicalBitFilter (Stack Γ mem updateIn updateSaved updateOut)

inductive Phase | sign | read | digit deriving DecidableEq
instance : Fintype Phase := ⟨{.sign,.read,.digit},by intro p; cases p <;> decide⟩

private abbrev Reg := Bool × Bool × Option Bool
private abbrev Code := TM2.Stmt Γ Phase Reg

private def prepend : List Bool → Code → Code
  | [],s => s
  | b::bs,s => prepend bs (.push .out (fun _ => b) s)

private def code (signed : Bool) : Phase → Code
  | .sign => .pop .input (fun _ x => (x.join.getD false,false,none)) (.goto fun _ => .read)
  | .read => .pop .input (fun v x => (v.1,false,x.join))
      (.branch (fun v => v.2.2.isSome)
        (.push .saved (fun v => v.2.2.getD false) (.goto fun _ => .read))
        (.push .out (fun _ => false) (.goto fun _ => .digit)))
  | .digit =>
    let next := TM2.Stmt.goto (fun _ : Reg => Phase.digit)
    let done_ : Code := .load (fun _ => (false,false,none)) .halt
    .pop .saved (fun v x => (v.1,v.2.1,x))
      (.branch (fun v => v.2.2.isSome)
        (.branch (fun v => v.2.2.getD false)
          (prepend [true,true,false,false] (.load (fun v => (v.1,true,none)) next))
          (.branch (fun v => v.2.1) (prepend [true,false] next) next))
        (if signed then .branch (fun v => v.1 && v.2.1)
          (prepend [true,true,false,false] done_) (prepend [true,false] done_) else done_))

def machine (signed : Bool) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
          Λ := Phase, main := .sign, σ := Reg, initialState := (false,false,none), m := code signed }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

private def cfg (signed : Bool) (p : Phase) (v : Reg) (inp : List (Option Bool)) (saved out : List Bool) :
    (machine signed).tm.Cfg := ⟨some p,v,mem inp saved out⟩

private theorem scan (s neg : Bool) (prev : Option Bool) (bs saved : List Bool) :
    ∃ last, Runs (machine s).tm (cfg s .read (neg,false,prev) (machineInput bs []) saved [])
      (cfg s .digit (neg,false,last) [] (bs.reverse ++ saved) [false]) (bs.length+1) := by
  induction bs generalizing prev saved with
  | nil =>
    refine ⟨none,runs_step ?_⟩
    change some (TM2.stepAux (code s .read) _ _) = _
    simp [code,TM2.stepAux,cfg,machineInput,PhysicalBitFilter.mem,updateIn,updateOut]
    rfl
  | cons b bs ih =>
    obtain ⟨last,tail⟩ := ih (some b) (b::saved)
    have step : (machine s).tm.step (cfg s .read (neg,false,prev) (machineInput (b::bs) []) saved []) =
        some (cfg s .read (neg,false,some b) (machineInput bs []) (b::saved) []) := by
      change some (TM2.stepAux (code s .read) _ _) = _
      simp [code,TM2.stepAux,cfg,machineInput,PhysicalBitFilter.mem,updateIn,updateSaved]
      rfl
    refine ⟨last,?_⟩
    simpa only [List.length_cons,List.reverse_cons,List.append_assoc,List.singleton_append,Nat.one_add] using runs_join (runs_step step) tail

def value (bs : List Bool) := bs.foldr Nat.bit 0

private def signedValue (neg : Bool) (m : ℕ) : ℤ := if neg then -(m:ℤ) else m

private def result (s neg : Bool) (m : ℕ) := if s then integer (signedValue neg m) else natural m

private theorem finish (s neg : Bool) (m : ℕ) (prev : Option Bool) :
    (machine s).tm.step (cfg s .digit (neg,decide (m ≠ 0),prev) [] [] (natural m)) =
      some (haltList (machine s).tm (result s neg m)) := by
  have final (xs : List Bool) : haltList (machine s).tm xs = ⟨none,(false,false,none),PhysicalBitFilter.mem [] [] xs⟩ := by
    unfold haltList; congr 1; funext k; cases k <;> rfl
  rw [final]
  change some (TM2.stepAux (code s .digit) _ _) = _
  apply congrArg some
  cases s <;> cases neg <;> by_cases h : m = 0 <;>
    simp [code,prepend,TM2.stepAux,PhysicalBitFilter.mem,updateSaved,updateOut,result,signedValue,integer,bit,h,Nat.pos_iff_ne_zero] <;> rfl

private theorem drain (s neg : Bool) (prev : Option Bool) (digits : List Bool) (m : ℕ) :
    Runs (machine s).tm (cfg s .digit (neg,decide (m ≠ 0),prev) [] digits (natural m))
      (haltList (machine s).tm (result s neg (digits.foldl (fun a b => Nat.bit b a) m))) (digits.length+1) := by
  induction digits generalizing m prev with
  | nil => exact runs_step (finish s neg m prev)
  | cons b rest ih =>
    let next := Nat.bit b m
    have number (h : m = 0 → b = true) : natural next = true :: (bit b ++ natural m) := by
      simp only [next,natural,Nat.bits_append_bit m b h,records,List.flatMap_cons,List.cons_append,List.append_assoc]
    have step : ∃ after, (machine s).tm.step (cfg s .digit (neg,decide (m ≠ 0),prev) [] (b::rest) (natural m)) =
        some (cfg s .digit (neg,decide (next ≠ 0),after) [] rest (natural next)) := by
      cases b with
      | false =>
        refine ⟨some false,?_⟩
        by_cases h : m = 0
        · subst m
          change some (TM2.stepAux (code s .digit) _ _) = _
          simp [next,code,TM2.stepAux,cfg,PhysicalBitFilter.mem,updateSaved]
          rfl
        · rw [number (fun hm => (h hm).elim)]
          change some (TM2.stepAux (code s .digit) _ _) = _
          simp [next,code,prepend,TM2.stepAux,cfg,PhysicalBitFilter.mem,updateSaved,updateOut,bit,h]
          rfl
      | true =>
        refine ⟨none,?_⟩
        rw [number (fun _ => rfl)]
        change some (TM2.stepAux (code s .digit) _ _) = _
        simp [next,code,prepend,TM2.stepAux,cfg,PhysicalBitFilter.mem,updateSaved,updateOut,bit]
        rfl
    obtain ⟨after,one⟩ := step
    simpa only [List.length_cons,Nat.one_add,List.foldl_cons] using runs_join (runs_step one) (ih after next)

private theorem run (s neg : Bool) (bs : List Bool) :
    Runs (machine s).tm (initList (machine s).tm (machineInput (neg :: bs) []))
      (haltList (machine s).tm (result s neg (value bs))) (2*bs.length+3) := by
  have init : initList (machine s).tm (machineInput (neg :: bs) []) =
      cfg s .sign (false,false,none) (machineInput (neg :: bs) []) [] [] := by
    unfold initList cfg; congr 1; funext k; cases k <;> rfl
  have start : (machine s).tm.step (cfg s .sign (false,false,none) (machineInput (neg :: bs) []) [] []) =
      some (cfg s .read (neg,false,none) (machineInput bs []) [] []) := by
    change some (TM2.stepAux (code s .sign) _ _) = _
    simp [code,TM2.stepAux,cfg,machineInput,PhysicalBitFilter.mem,updateIn]
    rfl
  obtain ⟨last,first⟩ := scan s neg none bs []
  simp only [List.append_nil] at first
  have path := runs_join (runs_join (runs_step start) first) (drain s neg last bs.reverse 0)
  rw [init]
  simpa only [value,List.foldl_reverse,List.length_reverse,show 1+(bs.length+1)+(bs.length+1) = 2*bs.length+3 by omega]
    using path

private theorem value_bits (n : ℕ) : value n.bits = n := by
  induction n using Nat.binaryRec' with
  | zero => rfl
  | bit b n hn ih =>
    simp only [Nat.bits_append_bit _ _ hn,value,List.foldr_cons] at *
    rw [ih]

theorem value_padded (n pad : ℕ) : value (n.bits ++ List.replicate pad false) = n := by
  have zero : (List.replicate pad false).foldr Nat.bit 0 = 0 := by
    induction pad with
    | zero => rfl
    | succ pad ih => rw [List.replicate_succ,List.foldr_cons,ih]; rfl
  simpa only [value,List.foldr_append,zero] using value_bits n

private theorem signed_abs (z : ℤ) : signedValue (decide (z < 0)) z.natAbs = z := by
  cases z <;> simp [signedValue]; omega

theorem control (s : Bool) : controlSize (machine s).tm = (if s then 58 else 49) := by
  let tm := (machine s).tm
  have alph (k : Stack) : Nat.card (Γ k) = if k = .input then 3 else 2 := by
    cases k <;> simp [Γ,Nat.card_eq_fintype_card]
  change Nat.card Reg + Nat.card Phase + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ p : Phase, statementSize tm (code s p)) = _
  simp only [alph,Nat.card_eq_fintype_card]
  cases s <;> decide

def input (z : ℤ) (width : ℕ) : List Bool :=
  decide (z < 0) :: (z.natAbs.bits ++ List.replicate (width-z.natAbs.size) false)

private theorem fixed (s : Bool) (z : ℤ) (w : ℕ) (fits : z.natAbs < 2^w) :
    Runs (machine s).tm (initList (machine s).tm (machineInput (input z w) []))
      (haltList (machine s).tm (if s then integer z else natural z.natAbs)) (2*w+3) := by
  have len : (z.natAbs.bits ++ List.replicate (w-z.natAbs.size) false).length = w := by
    rw [List.length_append,List.length_replicate,Nat.size_eq_bits_len,Nat.add_sub_of_le (Nat.size_le.mpr fits)]
  have path := run s (decide (z < 0)) (z.natAbs.bits ++ List.replicate (w-z.natAbs.size) false)
  rw [len,value_padded] at path
  unfold result at path
  rw [signed_abs] at path
  exact path

theorem field (a : Fin Params.v1Modulus) :
    Runs (machine true).tm (initList (machine true).tm (machineInput (input (centre a) 63) []))
      (haltList (machine true).tm (integer (centre a))) 129 := by
  have bound : (centre a).natAbs < 2^63 := by
    rw [centre_eq_valMinAbs]
    exact (ZMod.natAbs_valMinAbs_le _).trans_lt (by decide)
  exact fixed true _ _ bound

theorem index {w : ℕ} (i : Fin (2^w)) :
    Runs (machine false).tm (initList (machine false).tm (machineInput (input (i.val:ℤ) w) []))
      (haltList (machine false).tm (natural i.val)) (2*w+3) :=
  fixed false _ _ i.isLt

theorem resources :
    controlSize (machine true).tm = 58 ∧ controlSize (machine false).tm = 49 ∧
    (∀ a : Fin Params.v1Modulus, Runs (machine true).tm
      (initList (machine true).tm (machineInput (input (centre a) 63) []))
      (haltList (machine true).tm (integer (centre a))) 129) ∧
    ∀ (w : ℕ) (i : Fin (2^w)), Runs (machine false).tm
      (initList (machine false).tm (machineInput (input (i.val:ℤ) w) []))
      (haltList (machine false).tm (natural i.val)) (2*w+3) :=
  ⟨control true,control false,field,fun _ i => index i⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMagnitude
