import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Driver
import ProtogaLattice.Implementation.Machines.Bytecode.TypedControl

/-! # Translating finite-alphabet TM2 instructions to the oracle driver's byte stacks -/

namespace ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes
open Turing Protocols.IVC
open AdaptiveFoldGame.BitByteCall (Alphabet Stack extend)

abbrev Word (w : ℕ) := Fin w → Bool
abbrev Bank (K : Type) (w : ℕ) := Option (K × Fin w)
abbrev Code (K L V : Type) (w : ℕ) := TM2.Stmt (Alphabet (K := Bank K w)) L (V × Word w)

variable {K L V : Type} [DecidableEq K] {w : ℕ}

theorem setScratch (s : Bank K w → List UInt8) (a : List (Option Bool)) (b c d : List Bool) :
    Function.update (extend s a b c) (.inr .scratch) d = extend s a d c := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl

theorem setResult (s : Bank K w → List UInt8) (a : List (Option Bool)) (b c d : List Bool) :
    Function.update (extend s a b c) (.inr .result) d = extend s a b d := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl

def byte (b : Bool) : UInt8 := if b then 1 else 0

inductive Access (V : Type) (w : ℕ)
  | push (value : V → Word w)
  | peek (empty : Word w)
  | pop (empty : Word w)

def digit (empty : Bool) (head : Option UInt8) := head.elim empty (· == 1)

def cells (op : Access V w) (v : V) (i : Fin w) (xs : List UInt8) :=
  match op with
  | .push f => byte (f v i) :: xs
  | .peek _ => xs
  | .pop _ => xs.tail

def observed (op : Access V w) (old : Word w) (i : Fin w) (xs : List UInt8) :=
  match op with
  | .push _ => old i
  | .peek empty | .pop empty => digit (empty i) xs.head?

def sweep (op : Access V w) (k : K) : List (Fin w) → Code K L V w → Code K L V w
  | [], next => next
  | i :: rest, next =>
    let port := Sum.inl (some (k,i))
    let read := fun (v : V × Word w) (empty : Word w) (head : Option UInt8) =>
      (v.1, Function.update v.2 i (digit (empty i) head))
    let tail := sweep op k rest next
    match op with
    | .push f => .push port (fun v => byte (f v.1 i)) tail
    | .peek empty => .peek port (fun v b => read v empty b) tail
    | .pop empty => .pop port (fun v b => read v empty b) tail

def written (op : Access V w) (v : V) (k : K) (visited : List (Fin w))
    (st : Bank K w → List UInt8) : Bank K w → List UInt8
  | some (j,i) => if j = k ∧ i ∈ visited then cells op v i (st (some (j,i))) else st (some (j,i))
  | none => st none

def scanned (op : Access V w) (old : Word w) (k : K) (visited : List (Fin w))
    (st : Bank K w → List UInt8) : Word w := fun i =>
  if i ∈ visited then observed op old i (st (some (k,i))) else old i

private theorem extend_update (st : Bank K w → List UInt8) (i : Bank K w) (xs input scratch result) :
    Function.update (extend st input scratch result) (.inl i) xs =
      extend (Function.update st i xs) input scratch result := by
  funext j
  rcases j with k | port
  · by_cases h : k=i
    · subst k; simp [extend]
    · simp [extend,Function.update_of_ne h,Function.update_of_ne (show Sum.inl k ≠ (Sum.inl i : Stack _) from fun e => h (Sum.inl.inj e))]
  · cases port <;> rfl

private theorem written_cons (op : Access V w) (v : V) (k : K) (visited : List (Fin w)) (st i) :
    written op v k (i::visited) st = Function.update (written op v k visited st) (some (k,i))
      (cells op v i (st (some (k,i)))) := by
  funext port
  rcases port with _ | ⟨j,t⟩
  · rfl
  · by_cases hj : j=k <;> by_cases ht : t=i <;> simp [written,Function.update,hj,ht]

omit [DecidableEq K] in
private theorem scanned_cons (op : Access V w) (old : Word w) (k : K) (visited : List (Fin w)) (st i) :
    scanned op old k (i::visited) st = Function.update (scanned op old k visited st) i
      (observed op old i (st (some (k,i)))) := by
  funext t
  by_cases ht : t=i <;> simp [scanned,Function.update,ht]

private theorem scan_loop (op : Access V w) (k : K) (v : V) (old : Word w) (st input scratch result)
    (next : Code K L V w) (todo visited : List (Fin w)) (unique : todo.Nodup) (fresh : todo.Disjoint visited) :
    TM2.stepAux (sweep op k todo next) (v,scanned op old k visited st)
      (extend (written op v k visited st) input scratch result) =
    TM2.stepAux next (v,scanned op old k (todo.reverse ++ visited) st)
      (extend (written op v k (todo.reverse ++ visited) st) input scratch result) := by
  induction todo generalizing visited with
  | nil => rfl
  | cons i rest ih =>
    obtain ⟨notRest,distinct⟩ := List.nodup_cons.mp unique
    obtain ⟨notDone,disjoint⟩ := List.disjoint_cons_left.mp fresh
    have tail := ih (i::visited) distinct (List.disjoint_cons_right.mpr ⟨notRest,disjoint⟩)
    rw [List.reverse_cons,List.append_assoc,List.singleton_append]
    rw [scanned_cons,written_cons] at tail
    have before : written op v k visited st (some (k,i)) = st (some (k,i)) := by simp [written,notDone]
    cases op with
    | push f =>
      have unchanged : Function.update (scanned (.push f) old k visited st) i (old i) = scanned (.push f) old k visited st := by
        apply Function.update_eq_self_iff.mpr
        simp [scanned,notDone]
      simpa only [sweep,TM2.stepAux,extend_update,extend,before,cells,observed,unchanged] using tail
    | peek empty =>
      have unchanged : Function.update (written (.peek empty) v k visited st) (some (k,i)) (st (some (k,i))) =
          written (.peek empty) v k visited st := Function.update_eq_self_iff.mpr before.symm
      simpa only [sweep,TM2.stepAux,extend,before,cells,observed,unchanged] using tail
    | pop empty =>
      simpa only [sweep,TM2.stepAux,extend_update,extend,before,cells,observed] using tail


def changeBank (op : Access V w) (v : V) (k : K) (st : Bank K w → List UInt8) : Bank K w → List UInt8
  | some (j,i) => if j=k then cells op v i (st (some (j,i))) else st (some (j,i))
  | none => st none

theorem sweep_all (op : Access V w) (k : K) (v : V) (old : Word w) (st input scratch result) (next : Code K L V w) :
    TM2.stepAux (sweep op k (List.finRange w) next) (v,old) (extend st input scratch result) =
      TM2.stepAux next (v,fun i => observed op old i (st (some (k,i))))
        (extend (changeBank op v k st) input scratch result) := by
  have start : written op v k [] st = st := by funext j; rcases j with _ | ⟨j,i⟩ <;> simp [written]
  have finish : written op v k (List.finRange w).reverse st = changeBank op v k st := by
    funext j; rcases j with _ | ⟨j,i⟩ <;> simp [written,changeBank]
  have init : scanned op old k [] st = old := by funext i; simp [scanned]
  have read : scanned op old k (List.finRange w).reverse st = fun i => observed op old i (st (some (k,i))) := by
    funext i; simp [scanned]
  simpa only [List.append_nil,init,read,start,finish]
    using scan_loop op k v old st input scratch result next (List.finRange w) [] (List.nodup_finRange _) (by simp)

variable {Γ : K → Type} (enc : ∀ k, Option (Γ k) ↪ Word w)

def bank (st : ∀ k, List (Γ k)) : Bank K w → List UInt8
  | none => []
  | some (k,i) => (st k).map (fun a => byte (enc k (some a) i))

def blank : Word w := fun _ => false

noncomputable def compile : TM2.Stmt Γ L V → Code K L V w
  | .push k f q => sweep (.push (fun v => enc k (some (f v)))) k (List.finRange w) (compile q)
  | .peek k f q => sweep (.peek (enc k none)) k (List.finRange w)
      (.load (fun v => (f v.1 (Function.invFun (enc k) v.2),blank)) (compile q))
  | .pop k f q => sweep (.pop (enc k none)) k (List.finRange w)
      (.load (fun v => (f v.1 (Function.invFun (enc k) v.2),blank)) (compile q))
  | .load f q => .load (fun v => (f v.1,blank)) (compile q)
  | .branch f q₁ q₂ => .branch (fun v => f v.1) (compile q₁) (compile q₂)
  | .goto f => .load (fun v => (v.1,blank)) (.goto (fun v => f v.1))
  | .halt => .load (fun v => (v.1,blank)) .halt

def config (c : TM2.Cfg Γ L V) (input : List (Option Bool)) (scratch result : List Bool) : TM2.Cfg (Alphabet (K := Bank K w)) L (V × Word w) :=
  ⟨c.l,(c.var,blank),extend (bank enc c.stk) input scratch result⟩

private theorem push_bank (k : K) (f : V → Γ k) (v : V) (st : ∀ k, List (Γ k)) :
    changeBank (.push (fun v => enc k (some (f v)))) v k (bank enc st) =
      bank enc (Function.update st k (f v :: st k)) := by
  funext j
  rcases j with _ | ⟨j,i⟩
  · rfl
  · by_cases h : j=k
    · subst j; simp [changeBank,cells,bank]
    · simp [changeBank,bank,h]

private theorem peek_bank (k : K) (v : V) (st : ∀ k, List (Γ k)) :
    changeBank (.peek (enc k none)) v k (bank enc st) = bank enc st := by
  funext j; rcases j with _ | ⟨j,i⟩ <;> simp [changeBank,cells,bank]

private theorem pop_bank (k : K) (v : V) (st : ∀ k, List (Γ k)) :
    changeBank (.pop (enc k none)) v k (bank enc st) = bank enc (Function.update st k (st k).tail) := by
  funext j
  rcases j with _ | ⟨j,i⟩
  · rfl
  · by_cases h : j=k
    · subst j; cases h : st k <;> simp [changeBank,cells,bank,h]
    · simp [changeBank,bank,h]

omit [DecidableEq K] in
private theorem read_digit (k : K) (st : ∀ k, List (Γ k)) (i : Fin w) :
    digit (enc k none i) ((bank enc st) (some (k,i))).head? = enc k (st k).head? i := by
  cases h : st k with
  | nil => simp [bank,h,digit]
  | cons a xs => cases hbit : enc k (some a) i <;> simp [bank,h,hbit,digit,byte]

theorem step (q : TM2.Stmt Γ L V) (v : V) (old : Word w) (st : ∀ k, List (Γ k)) (input scratch result) :
    TM2.stepAux (compile enc q) (v,old) (extend (bank enc st) input scratch result) =
      config enc (TM2.stepAux q v st) input scratch result := by
  induction q generalizing v old st with
  | push k f q ih => simp only [compile,sweep_all,push_bank,TM2.stepAux]; exact ih ..
  | peek k f q ih =>
    simp only [compile,sweep_all,peek_bank,observed,read_digit,TM2.stepAux]
    rw [show Function.invFun (enc k) (fun i => enc k (st k).head? i) = (st k).head? from Function.leftInverse_invFun (enc k).injective _]
    exact ih ..
  | pop k f q ih =>
    simp only [compile,sweep_all,pop_bank,observed,read_digit,TM2.stepAux]
    rw [show Function.invFun (enc k) (fun i => enc k (st k).head? i) = (st k).head? from Function.leftInverse_invFun (enc k).injective _]
    exact ih ..
  | load f q ih => exact ih ..
  | branch f q₁ q₂ ih₁ ih₂ => cases h : f v <;> simp [compile,TM2.stepAux,h,ih₁,ih₂]
  | goto f => rfl
  | halt => rfl

theorem run (machine : L → TM2.Stmt Γ L V) (n : ℕ) (src : Option (TM2.Cfg Γ L V))
    (input : List (Option Bool)) (scratch result : List Bool) :
    let translate := fun c => config enc c input scratch result
    (flip Option.bind (TM2.step (fun l => compile enc (machine l))))^[n] (src.map translate) =
      ((flip Option.bind (TM2.step machine))^[n] src).map translate := by
  induction n generalizing src with
  | zero => rfl
  | succ n ih =>
    simp only [Function.iterate_succ_apply]
    rw [← ih]
    congr 1
    rcases src with _ | ⟨_ | l,v,st⟩
    · rfl
    · rfl
    · exact congrArg some (step enc (machine l) v blank st input scratch result)

open TypedSubroutine (nodes)

omit [DecidableEq K] in
private theorem sweep_nodes (op : Access V w) (k : K) (todo : List (Fin w)) (next : Code K L V w) :
    nodes (sweep op k todo next) = todo.length + nodes next := by
  induction todo with
  | nil => simp [sweep]
  | cons i rest ih => cases op <;> simp [sweep,nodes,ih,Nat.add_assoc,Nat.add_left_comm]

omit [DecidableEq K] in
theorem compile_nodes (q : TM2.Stmt Γ L V) : nodes (compile enc q) ≤ (w+2)*nodes q := by
  induction q with
  | push k f q ih | peek k f q ih | pop k f q ih | load f q ih =>
    simp only [compile,sweep_nodes,List.length_finRange,nodes,Nat.mul_add,Nat.mul_one]
    omega
  | branch f q₁ q₂ ih₁ ih₂ =>
    simp only [compile,nodes,Nat.mul_add,Nat.mul_one]
    omega
  | goto f | halt => simp [compile,nodes]

noncomputable def planeWidth (m : FinTM2) :=
  letI := m.kFin
  Nat.clog 2 (1 + ∑ k, Nat.card (m.Γ k))

noncomputable def encoding (m : FinTM2) (finite : ∀ k, Finite (m.Γ k)) (k : m.K) :
    Option (m.Γ k) ↪ Word (planeWidth m) := by
  letI := m.kFin
  letI := Fintype.ofFinite (m.Γ k)
  apply Nonempty.some
  apply Function.Embedding.nonempty_of_card_le
  have term := Finset.single_le_sum (f := fun j => Nat.card (m.Γ j)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)
  simp only [Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,Fintype.card_option]
  rw [← Nat.card_eq_fintype_card]
  exact (by omega : Nat.card (m.Γ k)+1 ≤ 1+∑ j, Nat.card (m.Γ j)).trans (Nat.le_pow_clog (by decide) _)

theorem machine_run (m : FinTM2) (finite : ∀ k, Finite (m.Γ k)) (n : ℕ)
    (src : Option m.Cfg) (input : List (Option Bool)) (scratch result : List Bool) :
    let enc := encoding m finite
    let translate := fun c => config enc c input scratch result
    (flip Option.bind (TM2.step (fun l => compile enc (m.m l))))^[n] (src.map translate) =
        ((flip Option.bind (TM2.step m.m))^[n] src).map translate ∧
      ∀ l, TypedSubroutine.nodes (compile enc (m.m l)) ≤ (planeWidth m+2)*statementSize m (m.m l) := by
  refine ⟨run ..,fun l => ?_⟩
  exact (TypedSubroutine.nodes_eq m _).symm ▸ compile_nodes ..

end ProtogaLattice.Exec.IVC.LaneCost.AttackerBytePlanes
