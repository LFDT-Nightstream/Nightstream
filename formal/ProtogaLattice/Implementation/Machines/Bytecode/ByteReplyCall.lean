import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap

/-! # Linking a stateful raw reply routine to a stateful programmed reply routine -/

namespace ProtogaLattice.Protocols.IVC.ByteReplyCall

open Turing BytePipeline ByteSubroutine
open BlockMap (Runs runs_join runs_step move_ignore)

variable {K J L M V W : Type}
abbrev Slot (K J : Type) := K ⊕ J ⊕ Fin 3
abbrev Lab (L M : Type) := L ⊕ M ⊕ Fin 3
abbrev Reg (V W : Type) := TransferState (V ⊕ W)
abbrev Op (K J L M V W : Type) := Code (Slot K J) (Lab L M) (Reg V W)
abbrev io : Slot K J := .inr (.inr 0)
abbrev header : Slot K J := .inr (.inr 1)
abbrev tmp : Slot K J := .inr (.inr 2)
abbrev phase (n : Fin 3) : Lab L M := .inr (.inr n)

private def left (a : Program K L V) : Call K L V (Slot K J) (Lab L M) (Reg V W) where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .inl
  resume := phase 1
  state v := .inl (.inl v)
  localState := Sum.elim (Sum.elim id (fun _ => a.init)) (fun _ => a.init)
  local_state := fun _ => rfl

private def right (b : Program J M W) : Call J M W (Slot K J) (Lab L M) (Reg V W) where
  stack k := .inr (.inl k)
  localStack := Sum.elim (fun _ => none) (Sum.elim some (fun _ => none))
  local_iff := by intro j k; rcases j with j | (j|j) <;> simp
  label l := .inr (.inl l)
  resume := phase 2
  state v := .inl (.inr v)
  localState := Sum.elim (Sum.elim (fun _ => b.init) id) (fun _ => b.init)
  local_state := fun _ => rfl

private def saveAddress : ℕ → Op K J L M V W → Op K J L M V W
  | 0,k => k
  | n+1,k => .pop io (fun _ x => .inr x) (.push header received (.push tmp received (saveAddress n k)))

variable [DecidableEq K] [DecidableEq J]
variable (a : Program K L V) (b : Program J M W)

def program (s x r : ℕ) : Program (Slot K J) (Lab L M) (Reg V W) where
  io := io
  init := .inr none
  main := phase 0
  code
    | .inl l => (left a).code (a.code l)
    | .inr (.inl l) => (right b).code (b.code l)
    | .inr (.inr 0) => move io header s (saveAddress x (move tmp (.inl a.io) x
      (.load (fun _ => .inl (.inl a.init)) (.goto fun _ => .inl a.main))))
    | .inr (.inr 1) => move (.inl a.io) tmp r (move tmp (.inr (.inl b.io)) r
      (move header (.inr (.inl b.io)) (s+x) (.load (fun _ => .inl (.inr b.init)) (.goto fun _ => .inr (.inl b.main)))))
    | .inr (.inr 2) => move (.inr (.inl b.io)) tmp r (move tmp io r (.load (fun _ => .inr none) .halt))

def memory (cache matrix input saved scratch : List UInt8) : Slot K J → List UInt8
  | .inl k => if k=a.io then cache else []
  | .inr (.inl j) => if j=b.io then matrix else []
  | .inr (.inr i) => ![input,saved,scratch] i

private theorem putLeft (c m i h t z : List UInt8) : Function.update (memory a b c m i h t) (.inl a.io) z =
    memory a b z m i h t := by
  funext k; rcases k with k | (j|f)
  · by_cases eq : k=a.io <;> simp [memory,Function.update,eq]
  · rfl
  · rfl

private theorem putRight (c m i h t z : List UInt8) : Function.update (memory a b c m i h t) (.inr (.inl b.io)) z =
    memory a b c z i h t := by
  funext k; rcases k with k | (j|f)
  · rfl
  · by_cases eq : j=b.io <;> simp [memory,Function.update,eq]
  · rfl

private theorem putIO (c m i h t z : List UInt8) : Function.update (memory a b c m i h t) io z =
    memory a b c m z h t := by
  funext k
  rcases k with k | (j|f) <;> try rfl
  fin_cases f <;> rfl
private theorem putHeader (c m i h t z : List UInt8) : Function.update (memory a b c m i h t) header z =
    memory a b c m i z t := by
  funext k
  rcases k with k | (j|f) <;> try rfl
  fin_cases f <;> rfl
private theorem putTmp (c m i h t z : List UInt8) : Function.update (memory a b c m i h t) tmp z =
    memory a b c m i h z := by
  funext k
  rcases k with k | (j|f) <;> try rfl
  fin_cases f <;> rfl

private theorem save (xs tail c m h t : List UInt8) (v : Reg V W) (k : Op K J L M V W)
    (ignore : ∀ u v st, TM2.stepAux k u st = TM2.stepAux k v st) :
    TM2.stepAux (saveAddress xs.length k) v (memory a b c m (xs++tail) h t) =
      TM2.stepAux k v (memory a b c m tail (xs.reverse++h) (xs.reverse++t)) := by
  induction xs generalizing h t v with
  | nil => rfl
  | cons q qs ih =>
    simp only [List.length_cons,saveAddress,TM2.stepAux,List.cons_append,putIO,putHeader,putTmp]
    simp only [memory,Matrix.cons_val_zero,Matrix.cons_val_one,
      List.head?_cons,List.tail_cons,received,Sum.elim_inr,Option.getD_some] at *
    rw [ih,ignore (.inr (some q)) v]
    simp

variable [Fintype K] [Fintype J] [Fintype L] [Fintype M] [Fintype V] [Fintype W]

def cfg (s x r : ℕ) (label : Option (Lab L M)) (v : Reg V W) (c m i h t : List UInt8) :
    (program a b s x r).tm.Cfg := ⟨label,v,memory a b c m i h t⟩

private theorem start (seed addr cache matrix : List UInt8) (r : ℕ) :
    (program a b seed.length addr.length r).tm.step
      (cfg a b seed.length addr.length r (some (phase 0)) (.inr none) cache matrix (seed++addr) [] []) =
    some (cfg a b seed.length addr.length r (some (.inl a.main)) (.inl (.inl a.init)) (addr++cache) matrix []
      (seed++addr).reverse []) := by
  let k : Op K J L M V W := .load (fun _ => .inl (.inl a.init)) (.goto fun _ => .inl a.main)
  have ignore : ∀ u v st, TM2.stepAux k u st = TM2.stepAux k v st := fun _ _ _ => rfl
  let ready := move tmp (.inl a.io) addr.length k
  have ignoreSave : ∀ u v st, TM2.stepAux (saveAddress addr.length ready) u st =
      TM2.stepAux (saveAddress addr.length ready) v st := by
    cases addr.length with
    | zero => exact move_ignore _ _ _ _ ignore
    | succ n => intro u v st; rfl
  apply congrArg some
  change TM2.stepAux (move io header seed.length (saveAddress addr.length ready)) _ _ = _
  erw [move_bytes io header (by simp [io,header]) seed addr (memory a b cache matrix (seed++addr) [] [])
    rfl _ _ ignoreSave,putIO,putHeader]
  change TM2.stepAux (saveAddress addr.length ready) _ (memory a b cache matrix addr (seed.reverse++[]) []) = _
  rw [List.append_nil]
  have copy := save a b addr [] cache matrix seed.reverse [] (.inr none) ready (move_ignore _ _ _ _ ignore)
  rw [List.append_nil,List.append_nil] at copy
  erw [copy]
  have release := move_bytes tmp (.inl a.io) (by simp [tmp]) addr.reverse [] (memory a b cache matrix []
    (addr.reverse++seed.reverse) addr.reverse) (by simp [memory]) (.inr none) k ignore
  rw [List.length_reverse,putTmp,putLeft,List.reverse_reverse] at release
  refine release.trans ?_
  simp [memory,k,TM2.stepAux,cfg,List.reverse_append]; rfl

private theorem handoff (seed addr raw cache matrix : List UInt8) :
    (program a b seed.length addr.length raw.length).tm.step
      (cfg a b seed.length addr.length raw.length (some (phase 1)) (.inl (.inl a.init))
        (raw++cache) matrix [] (seed++addr).reverse []) =
    some (cfg a b seed.length addr.length raw.length (some (.inr (.inl b.main))) (.inl (.inr b.init))
      cache ((seed++addr)++(raw++matrix)) [] [] []) := by
  let h := seed++addr
  let k : Op K J L M V W := .load (fun _ => .inl (.inr b.init)) (.goto fun _ => .inr (.inl b.main))
  have ignore : ∀ u v st, TM2.stepAux k u st = TM2.stepAux k v st := fun _ _ _ => rfl
  let endCode := move header (.inr (.inl b.io)) h.length k
  have endIg := move_ignore header (.inr (.inl b.io)) h.length k ignore
  let mid := move tmp (.inr (.inl b.io)) raw.length endCode
  let v : Reg V W := .inl (.inl a.init)
  have first := move_bytes (.inl a.io) tmp (by simp [tmp]) raw cache
    (memory a b (raw++cache) matrix [] h.reverse []) (by simp [memory]) v mid
    (move_ignore _ _ _ _ endIg)
  have second := move_bytes tmp (.inr (.inl b.io)) (by simp [tmp]) raw.reverse []
    (memory a b cache matrix [] h.reverse raw.reverse) (by simp [memory]) v endCode endIg
  have last := move_bytes header (.inr (.inl b.io)) (by simp [header]) h.reverse []
    (memory a b cache (raw++matrix) [] h.reverse []) (by simp [memory]) v k ignore
  rw [putLeft,putTmp] at first
  rw [List.length_reverse,putTmp,putRight,List.reverse_reverse] at second
  rw [List.length_reverse,putHeader,putRight,List.reverse_reverse] at last
  apply congrArg some
  change TM2.stepAux (move (.inl a.io) tmp raw.length (move tmp (.inr (.inl b.io)) raw.length
    (move header (.inr (.inl b.io)) (seed.length+addr.length) k))) v _ = _
  rw [← List.length_append]
  refine first.trans ?_
  change TM2.stepAux mid v (memory a b cache matrix [] h.reverse (raw.reverse++[])) = _
  rw [List.append_nil]
  refine second.trans ?_
  change TM2.stepAux endCode v (memory a b cache (raw++(if b.io=b.io then matrix else [])) [] h.reverse []) = _
  rw [ite_eq_left rfl]
  refine last.trans ?_
  simp [memory,k,TM2.stepAux,cfg,h]; rfl

private theorem finish (s x : ℕ) (reply cache matrix : List UInt8) :
    (program a b s x reply.length).tm.step
      (cfg a b s x reply.length (some (phase 2)) (.inl (.inr b.init)) cache (reply++matrix) [] [] []) =
    some (cfg a b s x reply.length none (.inr none) cache matrix reply [] []) := by
  let k : Op K J L M V W := .load (fun _ => .inr none) .halt
  let v : Reg V W := .inl (.inr b.init)
  have first := move_bytes (.inr (.inl b.io)) tmp (by simp [tmp]) reply matrix
    (memory a b cache (reply++matrix) [] [] []) (by simp [memory]) v (move tmp io reply.length k)
    (move_ignore _ _ _ _ (fun _ _ _ => rfl))
  have last := move_bytes tmp io (by simp [io,tmp]) reply.reverse [] (memory a b cache matrix [] [] reply.reverse)
    (by simp [memory]) v k (fun _ _ _ => rfl)
  rw [putRight,putTmp] at first
  rw [List.length_reverse,putTmp,putIO,List.reverse_reverse] at last
  apply congrArg some
  refine first.trans ?_
  change TM2.stepAux (move tmp io reply.length k) v (memory a b cache matrix [] [] (reply.reverse++[])) = _
  rw [List.append_nil]
  refine last.trans ?_
  change cfg a b s x reply.length none (.inr none) cache matrix (reply++[]) [] [] = _
  rw [List.append_nil]

theorem run (seed addr raw reply cache next matrix : List UInt8) {t u : ℕ}
    (size : reply.length = raw.length)
    (lookup : Nonempty (TM2OutputsInTime a.tm (addr++cache) (some (raw++next)) t))
    (respond : Nonempty (TM2OutputsInTime b.tm ((seed++addr)++(raw++matrix)) (some (reply++matrix)) u)) :
    ∃ n ≤ t+u+3, Runs (program a b seed.length addr.length raw.length).tm
      (cfg a b seed.length addr.length raw.length (some (phase 0)) (.inr none) cache matrix (seed++addr) [] [])
      (cfg a b seed.length addr.length raw.length none (.inr none) next matrix reply [] []) n := by
  let P := program a b seed.length addr.length raw.length
  let h := (seed++addr).reverse
  obtain ⟨l⟩ := lookup
  obtain ⟨r⟩ := respond
  have lrun := (left a).run (memory a b [] matrix [] h []) a.code P.code (fun _ => rfl) l.steps l.evals_in_steps
  have rrun := (right b).run (memory a b next [] [] [] []) b.code P.code (fun _ => rfl) r.steps r.evals_in_steps
  have lmem (xs : List UInt8) : (left (M:=M) (W:=W) a).memory (memory a b [] matrix [] h [])
      (fun k => if k=a.io then xs else []) = memory a b xs matrix [] h [] := by
    funext k; rcases k with k | (j|f) <;> rfl
  have rmem (xs : List UInt8) : (right (L:=L) (V:=V) b).memory (memory a b next [] [] [] [])
      (fun k => if k=b.io then xs else []) = memory a b next xs [] [] [] := by
    funext k; rcases k with k | (j|f) <;> rfl
  have stack {A B C : Type} [DecidableEq A] [Fintype A] [Fintype B] [Fintype C]
      (p : Program A B C) (xs : List UInt8) :
      (initList p.tm xs).stk = (fun k => if k=p.io then xs else []) ∧
      (haltList p.tm xs).stk = (fun k => if k=p.io then xs else []) := by
    constructor <;> funext k <;> change A at k <;> by_cases eq : k=p.io <;> simp [initList,haltList,Program.tm,eq] <;> subst k <;> rfl
  unfold Call.config at lrun rrun
  rw [(stack a _).1,(stack a _).2,lmem,lmem] at lrun
  rw [(stack b _).1,(stack b _).2,rmem,rmem] at rrun
  have done := finish a b seed.length addr.length reply next matrix
  rw [size] at done
  refine ⟨1+l.steps+1+r.steps+1,by have := l.steps_le_m; have := r.steps_le_m; omega,?_⟩
  exact runs_join (runs_join (runs_join (runs_join (runs_step (start a b seed addr cache matrix raw.length)) lrun)
    (runs_step (handoff a b seed addr raw next matrix))) rrun) (runs_step done)

theorem control (s x r : ℕ) : controlSize (program a b s x r).tm =
    controlSize a.tm + controlSize b.tm + 4*s + 7*x + 8*r + 1037 := by
  let P := program a b s x r
  have lc (l : L) : statementSize P.tm (P.code (.inl l)) = statementSize a.tm (a.code l) := call_size a P (left a) _
  have rc (l : M) : statementSize P.tm (P.code (.inr (.inl l))) = statementSize b.tm (b.code l) := call_size b P (right b) _
  have sa (n : ℕ) (k : Op K J L M V W) : statementSize P.tm (saveAddress n k) = 3*n+statementSize P.tm k := by
    induction n with
    | zero => simp [saveAddress]
    | succ n ih => change 1+(1+(1+statementSize P.tm (saveAddress n k))) = _; rw [ih]; omega
  have extra : (∑ l : Fin 3, statementSize P.tm (P.code (phase l))) = 4*s+7*x+8*r+6 := by
    rw [Fin.sum_univ_three]
    change statementSize P.tm (move io header s _) + statementSize P.tm (move (.inl a.io) tmp r _) +
      statementSize P.tm (move (.inr (.inl b.io)) tmp r _) = _
    erw [move_size P,sa,move_size P,move_size P,move_size P,move_size P,move_size P,move_size P]
    change 2*s+(3*x+(2*x+2))+(2*r+(2*r+(2*(s+x)+2)))+(2*r+(2*r+2)) = _
    omega
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,
      fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [program_control,program_control,program_control]
  change Fintype.card (Reg V W)+Fintype.card (Lab L M)+257*Fintype.card (Slot K J)+
    (∑ l : Lab L M, statementSize P.tm (P.code l)) = _
  simp only [Reg,TransferState,Lab,Slot,Fintype.card_sum,Fintype.card_option,Fintype.card_fin,bytes,
    Fintype.sum_sum_type,lc,rc,extra]
  omega

end ProtogaLattice.Protocols.IVC.ByteReplyCall
