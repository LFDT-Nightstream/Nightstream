import ProtogaLattice.Proofs.History.Recovery.Reporter.Evidence

/-!
# Moving the attacker coins from the private tape into the extractor's input frame
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack

open Turing Protocols.IVC

variable (M : TM2ComputableAux (Option Bool) Bool)

abbrev Reg := M.tm.σ ⊕ Option Bool
abbrev Label := M.tm.Λ ⊕ Bool
abbrev Code := TM2.Stmt M.tm.Γ (Label M) (Reg M)

def localState : Reg M → M.tm.σ := Sum.elim id (fun _ => M.tm.initialState)
def value : Reg M → Option Bool := Sum.elim (fun _ => none) id

def embed : M.tm.Stmt → Code M
  | .push k f q => .push k (f ∘ localState M) (embed q)
  | .peek k f q => .peek k (fun v s => .inl (f (localState M v) s)) (embed q)
  | .pop k f q => .pop k (fun v s => .inl (f (localState M v) s)) (embed q)
  | .load f q => .load (fun v => .inl (f (localState M v))) (embed q)
  | .branch f p q => .branch (f ∘ localState M) (embed p) (embed q)
  | .goto f => .goto fun v => .inl (f (localState M v))
  | .halt => .halt

def popIn (q : Code M) : Code M := .pop M.tm.k₀ (fun _ s => .inr (s.bind M.inputAlphabet)) q
def pushSave (q : Code M) : Code M := .push M.tm.k₁ (fun v => M.outputAlphabet.symm ((value M v).getD false)) q
def copyCoins : ℕ → Code M → Code M
  | 0, q => q
  | k+1, q => popIn M (pushSave M (copyCoins k q))

def pushHead (head : List Bool) (q : Code M) : Code M :=
  head.foldl (fun k b => .push M.tm.k₀ (fun _ => M.inputAlphabet.symm (some b)) k) q

def capture (k : ℕ) : Code M :=
  popIn M (.branch (Option.isSome ∘ value M) (pushSave M (.goto fun _ => .inr false))
    (copyCoins M k (.push M.tm.k₀ (fun _ => M.inputAlphabet.symm none) (.goto fun _ => .inr true))))

def restore (head : List Bool) : Code M :=
  .pop M.tm.k₁ (fun _ s => .inr (s.map M.outputAlphabet)) <| .branch (Option.isSome ∘ value M)
    (.push M.tm.k₀ (fun v => M.inputAlphabet.symm (value M v)) (.goto fun _ => .inr true))
    (pushHead M head (.load (fun _ => .inl M.tm.initialState) (.goto fun _ => .inl M.tm.main)))

def machine (head : List Bool) (k : ℕ) : TM2ComputableAux (Option Bool) Bool where
  tm := {M.tm with
    Λ := Label M
    ΛFin := by letI := M.tm.ΛFin; infer_instance
    σ := Reg M
    σFin := by letI := M.tm.σFin; infer_instance
    initialState := .inl M.tm.initialState
    main := .inr false
    m := fun l => match l with
      | .inl l => embed M (M.tm.m l)
      | .inr false => capture M k
      | .inr true => restore M head }
  inputAlphabet := M.inputAlphabet
  outputAlphabet := M.outputAlphabet

theorem distinct_stacks : M.tm.k₀ ≠ M.tm.k₁ := by
  intro same
  have eq := Nat.card_congr (M.inputAlphabet.symm.trans ((Equiv.cast (congrArg M.tm.Γ same)).trans M.outputAlphabet))
  simp [Nat.card_eq_fintype_card] at eq

def mem (xs : List (Option Bool)) (ys : List Bool) : ∀ k, List (M.tm.Γ k) :=
  Function.update (initList M.tm (xs.map M.inputAlphabet.symm)).stk M.tm.k₁ (ys.map M.outputAlphabet.symm)

theorem in_mem (xs : List (Option Bool)) (ys : List Bool) : mem M xs ys M.tm.k₀ = xs.map M.inputAlphabet.symm := by
  rw [mem,Function.update_of_ne (distinct_stacks M)]; simp [initList]

theorem out_mem (xs : List (Option Bool)) (ys : List Bool) : mem M xs ys M.tm.k₁ = ys.map M.outputAlphabet.symm := by
  rw [mem,Function.update_self]

theorem change_in (xs xt : List (Option Bool)) (ys : List Bool) :
    Function.update (mem M xs ys) M.tm.k₀ (xt.map M.inputAlphabet.symm) = mem M xt ys := by
  funext j
  by_cases hi : j=M.tm.k₀
  · subst j; rw [Function.update_self,in_mem]
  by_cases ho : j=M.tm.k₁
  · subst j; rw [Function.update_of_ne hi,out_mem,out_mem]
  · simp [mem,initList,hi,ho]

theorem change_out (xs : List (Option Bool)) (ys yt : List Bool) :
    Function.update (mem M xs ys) M.tm.k₁ (yt.map M.outputAlphabet.symm) = mem M xs yt := by
  unfold mem; rw [Function.update_idem]

theorem init_mem (xs : List (Option Bool)) : mem M xs [] = (initList M.tm (xs.map M.inputAlphabet.symm)).stk := by
  funext j
  by_cases h : j=M.tm.k₁
  · subst j; rw [out_mem]; simp [initList,(distinct_stacks M).symm]
  · rw [mem,Function.update_of_ne h]

theorem copied (bits : List Bool) (q : Code M) (v : Reg M) (xs : List (Option Bool)) (ys : List Bool) :
    TM2.stepAux (copyCoins M bits.length q) v (mem M (bits.map some ++ xs) ys) =
      TM2.stepAux q (bits.getLast?.elim v (fun b => .inr (some b))) (mem M xs (bits.reverse ++ ys)) := by
  induction bits generalizing v ys with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,copyCoins,popIn,pushSave,List.map_cons,List.cons_append,TM2.stepAux,in_mem,
      List.head?_cons,List.tail_cons,Option.bind_some,Equiv.apply_symm_apply,value,Sum.elim_inr]
    have upd := change_in M (some b :: (bs.map some ++ xs)) (bs.map some ++ xs) ys
    rw [upd,out_mem]
    rw [← List.map_cons,change_out,ih]
    cases bs with
    | nil => rfl
    | cons t ts => simp [List.reverse_cons,List.append_assoc,List.getLast?_eq_some_getLast (l:=t::ts) nofun]

theorem pushed (head : List Bool) (q : Code M) (v : Reg M) (xs : List (Option Bool)) (ys : List Bool) :
    TM2.stepAux (pushHead M head q) v (mem M xs ys) = TM2.stepAux q v (mem M (head.map some ++ xs) ys) := by
  induction head generalizing q with
  | nil => rfl
  | cons b bs ih =>
    rw [pushHead,List.foldl_cons,←pushHead,ih,TM2.stepAux,in_mem,←List.map_cons,change_in]
    rfl

def cfg (head : List Bool) (k : ℕ) (phase : Bool) (v : Reg M) (xs : List (Option Bool)) (ys : List Bool) :
    (machine M head k).tm.Cfg := ⟨some (.inr phase),v,mem M xs ys⟩

def lifted (head : List Bool) (k : ℕ) (c : M.tm.Cfg) : (machine M head k).tm.Cfg := ⟨c.l.map .inl,.inl c.var,c.stk⟩

theorem embed_step (head : List Bool) (k : ℕ) (q : M.tm.Stmt) (v : M.tm.σ) (s : ∀ j, List (M.tm.Γ j)) :
    TM2.stepAux (embed M q) (.inl v) s = lifted M head k (TM2.stepAux q v s) := by
  induction q generalizing v s with
  | push j f q ih | peek j f q ih | pop j f q ih | load f q ih => exact ih _ _
  | branch f q r iq ir => cases eq : f v <;> simp [embed,TM2.stepAux,localState,eq,iq,ir] <;> rfl
  | goto | halt => rfl

theorem simulate (head : List Bool) (k n : ℕ) (a b : M.tm.Cfg) (h : (flip bind M.tm.step)^[n] (some a)=some b) :
    (flip bind (machine M head k).tm.step)^[n] (some (lifted M head k a))=some (lifted M head k b) := by
  induction n generalizing a b with
  | zero => cases h; rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply'] at h ⊢
    cases eq : (flip bind M.tm.step)^[n] (some a) with
    | none => rw [eq] at h; contradiction
    | some mid =>
      rw [eq] at h
      rw [ih _ _ eq]
      obtain ⟨l,v,s⟩ := mid
      cases l with
      | none => contradiction
      | some l =>
        change some (TM2.stepAux (M.tm.m l) v s)=some b at h
        cases h
        exact congrArg some (embed_step M head k _ _ _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack
