import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes

/-! # Loading a public seed and random bits into the simulated attacker's input stack -/

namespace ProtogaLattice.Exec.IVC.LaneCost.AttackerInput

open Turing Protocols.IVC AttackerBytePlanes
open AdaptiveFoldGame.BitByteCall (Alphabet Stack extend)

variable {K L V : Type} [DecidableEq K] {w : ℕ}

def reverseBits (i : Fin w) : ℕ → Code K L V w → Code K L V w
  | 0, next => next
  | n+1, next =>
    .pop (.inr .result) (fun v b => (v.1,fun _ => b.getD false))
      (.push (.inr .scratch) (fun v => v.2 i) (reverseBits i n next))

private theorem reverse_bits (i : Fin w) (xs : List Bool) (s : Bank K w → List UInt8)
    (a b c v old) (next : Code K L V w)
    (reset : ∀ x y mem, TM2.stepAux next (v,x) mem = TM2.stepAux next (v,y) mem) :
    TM2.stepAux (reverseBits i xs.length next) (v,old) (extend s a b (xs++c)) =
      TM2.stepAux next (v,old) (extend s a (xs.reverse++b) c) := by
  induction xs generalizing b old with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons,reverseBits,List.cons_append,TM2.stepAux,extend,List.head?_cons,
      Option.getD_some,List.tail_cons,setResult,setScratch,List.reverse_cons,List.append_assoc]
    exact (ih _ _).trans (reset ..)

def pushWord (k : K) : List (Fin w) → Code K L V w → Code K L V w
  | [], next => next
  | i :: rest, next => .push (.inl (some (k,i))) (fun v => byte (v.2 i)) (pushWord k rest next)

private def partialBank (k : K) (digits : List (Fin w)) (word : Word w) (s : Bank K w → List UInt8) :
    Bank K w → List UInt8
  | some (j,i) => if j=k ∧ i ∈ digits then byte (word i)::s (some (j,i)) else s (some (j,i))
  | none => s none

private theorem push_word (k : K) (todo visited : List (Fin w)) (distinct : todo.Nodup)
    (fresh : todo.Disjoint visited) (word : Word w) (s : Bank K w → List UInt8) (a b c v) (next : Code K L V w) :
    TM2.stepAux (pushWord k todo next) (v,word) (extend (partialBank k visited word s) a b c) =
      TM2.stepAux next (v,word) (extend (partialBank k (todo.reverse++visited) word s) a b c) := by
  induction todo generalizing visited with
  | nil => rfl
  | cons i rest ih =>
    obtain ⟨outside,unique⟩ := List.nodup_cons.mp distinct
    obtain ⟨unseen,disj⟩ := List.disjoint_cons_left.mp fresh
    have update : Function.update (extend (partialBank k visited word s) a b c) (.inl (some (k,i)))
        (byte (word i)::s (some (k,i))) = extend (partialBank k (i::visited) word s) a b c := by
      funext j
      rcases j with (_ | ⟨j,t⟩) | port
      · rfl
      · by_cases hj : j=k
        · subst j; by_cases ht : t=i
          · subst t; simp [partialBank,extend]
          · simp [partialBank,extend,Function.update,ht]
        · simp [partialBank,extend,Function.update,hj]
      · cases port <;> rfl
    simpa only [pushWord,TM2.stepAux,extend,show partialBank k visited word s (some (k,i)) = s (some (k,i)) by simp [partialBank,unseen],
      update,List.reverse_cons,List.append_assoc,List.singleton_append] using
        ih (i::visited) unique (List.disjoint_cons_right.mpr ⟨outside,disj⟩)

variable {Γ : K → Type} (enc : ∀ k, Option (Γ k) ↪ Word w)

private theorem push_symbol (k : K) (x : Γ k) (s : ∀ j, List (Γ j)) (a b c v) (next : Code K L V w) :
    TM2.stepAux (pushWord k (List.finRange w) next) (v,enc k (some x)) (extend (bank enc s) a b c) =
      TM2.stepAux next (v,enc k (some x)) (extend (bank enc (Function.update s k (x::s k))) a b c) := by
  have initial : partialBank k [] (enc k (some x)) (bank enc s) = bank enc s := by
    funext j; rcases j with _ | ⟨j,t⟩ <;> simp [partialBank]
  have finalBank : partialBank k (List.finRange w).reverse (enc k (some x)) (bank enc s) =
      bank enc (Function.update s k (x::s k)) := by
    funext j
    rcases j with _ | ⟨j,t⟩
    · rfl
    · by_cases h : j=k
      · subst j; simp [partialBank,bank]
      · simp [partialBank,bank,h]
  simpa only [List.append_nil,initial,finalBank] using
    push_word k (List.finRange w) [] (List.nodup_finRange _) (by simp) (enc k (some x)) (bank enc s) a b c v next

def loadBits (k : K) (symbol : Bool → Γ k) : ℕ → Code K L V w → Code K L V w
  | 0, next => next
  | n+1, next =>
    .pop (.inr .scratch) (fun v b => (v.1,enc k (some (symbol (b.getD false)))))
      (pushWord k (List.finRange w) (loadBits k symbol n next))

private theorem load_bits (k : K) (symbol : Bool → Γ k) (xs : List Bool) (s : ∀ j, List (Γ j))
    (a b c v old) (next : Code K L V w)
    (reset : ∀ x y mem, TM2.stepAux next (v,x) mem = TM2.stepAux next (v,y) mem) :
    TM2.stepAux (loadBits enc k symbol xs.length next) (v,old) (extend (bank enc s) a (xs++b) c) =
      TM2.stepAux next (v,old) (extend (bank enc (Function.update s k (xs.reverse.map symbol ++ s k))) a b c) := by
  induction xs generalizing old s with
  | nil => simp [loadBits]
  | cons x xs ih =>
    simp only [List.length_cons,loadBits,List.cons_append,TM2.stepAux,extend,List.head?_cons,
      Option.getD_some,List.tail_cons,setScratch,push_symbol]
    rw [ih, reset _ old]
    simp [List.map_append,List.append_assoc]

def loader (i : Fin w) (k : K) (symbol : Option Bool → Γ k) (seedWidth coins : ℕ) (entry : L) : Code K L V w :=
  let start : Code K L V w := .load (fun v => (v.1,blank)) (.goto (fun _ => entry))
  let bits := loadBits enc k (fun b => symbol (some b))
  let delimiter : Code K L V w := .load (fun v => (v.1,enc k (some (symbol none))))
    (pushWord k (List.finRange w) (bits seedWidth start))
  reverseBits i (seedWidth+coins) (bits coins delimiter)

private theorem load_reset (k : K) (symbol : Bool → Γ k) (n : ℕ) (next : Code K L V w) (v : V)
    (reset : ∀ x y mem, TM2.stepAux next (v,x) mem = TM2.stepAux next (v,y) mem) :
    ∀ x y mem, TM2.stepAux (loadBits enc k symbol n next) (v,x) mem =
      TM2.stepAux (loadBits enc k symbol n next) (v,y) mem := by
  cases n with
  | zero => exact reset
  | succ n => intros; rfl

theorem load (i : Fin w) (k : K) (symbol : Option Bool → Γ k) (seed coins : List Bool) (entry : L)
    (s : ∀ j, List (Γ j)) (a b c) (v : V) (old : Word w) :
    TM2.stepAux (loader enc i k symbol seed.length coins.length entry) (v,old)
        (extend (bank enc s) a b ((seed++coins)++c)) =
      ⟨some entry,(v,blank),extend (bank enc (Function.update s k ((machineInput seed coins).map symbol ++ s k))) a b c⟩ := by
  dsimp only [loader]
  rw [← List.length_append,reverse_bits _ _ _ _ _ _ _ _ _ (load_reset _ _ _ _ _ _ (by intros; rfl))]
  simp only [List.reverse_append,List.append_assoc]
  rw [← (coins.length_reverse : coins.reverse.length = coins.length),load_bits _ _ _ _ _ _ _ _ _ _ _ (by intros; rfl)]
  simp only [TM2.stepAux,push_symbol]
  rw [← (seed.length_reverse : seed.reverse.length = seed.length),load_bits _ _ _ _ _ _ _ _ _ _ _ (by intros; rfl)]
  simp [machineInput,TM2.stepAux,List.map_map,List.append_assoc,Function.comp_def]

open TypedSubroutine (nodes)

omit [DecidableEq K] in
private theorem reverse_nodes (i : Fin w) (n : ℕ) (next : Code K L V w) :
    nodes (reverseBits i n next) = 2*n + nodes next := by
  induction n with
  | zero => simp [reverseBits]
  | succ n ih => simp [reverseBits,nodes,ih]; omega

omit [DecidableEq K] in
private theorem push_nodes (k : K) (digits : List (Fin w)) (next : Code K L V w) :
    nodes (pushWord k digits next) = digits.length + nodes next := by
  induction digits with
  | nil => simp [pushWord]
  | cons i xs ih => simp [pushWord,nodes,ih]; omega

omit [DecidableEq K] in
private theorem load_nodes (k : K) (symbol : Bool → Γ k) (n : ℕ) (next : Code K L V w) :
    nodes (loadBits enc k symbol n next) = (1+w)*n + nodes next := by
  induction n with
  | zero => simp [loadBits]
  | succ n ih => simp [loadBits,nodes,push_nodes,ih,Nat.mul_succ]; omega

noncomputable def inputDigit (M : TM2ComputableAux (Option Bool) Bool) : Fin (planeWidth M.tm) := by
  letI := M.tm.kFin
  have h := Finset.single_le_sum (f := fun j => Nat.card (M.tm.Γ j)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ M.tm.k₀)
  have size : Nat.card (M.tm.Γ M.tm.k₀) = 3 := (Nat.card_congr M.inputAlphabet).trans (by simp [Nat.card_eq_fintype_card])
  exact ⟨0,Nat.clog_pos (by decide : 1 < 2) (by omega)⟩

noncomputable def instruction (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
    (n b : ℕ) : Code M.tm.K M.tm.Λ M.tm.σ (planeWidth M.tm) :=
  loader (encoding M.tm finite) (inputDigit M) M.tm.k₀ M.inputAlphabet.symm n b M.tm.main

theorem initializes (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k)) (seed coins : List Bool) :
    let code := instruction M finite seed.length coins.length
    TM2.stepAux code (M.tm.initialState,blank) (extend (fun _ => []) [] [] (seed++coins)) =
        config (encoding M.tm finite) (initList M.tm ((machineInput seed coins).map M.inputAlphabet.symm)) [] [] [] ∧
      nodes code = (3+planeWidth M.tm)*(seed.length+coins.length) + planeWidth M.tm+3 := by
  refine ⟨?_,?_⟩
  · have h := load (encoding M.tm finite) (inputDigit M) M.tm.k₀ M.inputAlphabet.symm seed coins M.tm.main
      (fun _ => []) [] [] [] M.tm.initialState blank
    have empty : bank (encoding M.tm finite) (fun _ => []) = fun _ => [] := by
      funext j; rcases j with _ | ⟨j,i⟩ <;> rfl
    simp only [empty,List.append_nil] at h
    refine h.trans ?_
    congr 3
    funext k
    by_cases hk : k=M.tm.k₀
    · subst k; simp [initList]
    · simp [initList,hk]
  · simp only [instruction,loader,reverse_nodes,load_nodes,nodes,push_nodes,List.length_finRange]
    ring

end ProtogaLattice.Exec.IVC.LaneCost.AttackerInput
