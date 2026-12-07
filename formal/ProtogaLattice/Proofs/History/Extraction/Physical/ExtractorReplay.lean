import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveStage
import ProtogaLattice.Proofs.History.Recovery.Reporter.RepackRun

/-!
# Replaying a physical extractor on a framed child tape

HyperNova Appendix H.3, Lemma 18. The framing scan moves the literal child
coin bits behind the parent input separator before it enters the extractor.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalExtractorReplay

open Protocols.IVC PhysicalRecursiveStage Turing
open FoldProjectionMachine (frame)

variable (M : TM2ComputableAux (Option Bool) Bool)

abbrev Stk := Option M.tm.K
abbrev Γ : Stk M → Type
  | none => Bool
  | some k => M.tm.Γ k
abbrev Label := M.tm.Λ ⊕ Fin 4
abbrev Reg := CompactReporter.Repack.Reg M
abbrev Code := TM2.Stmt (Γ M) (Label M) (Reg M)

private def embed : M.tm.Stmt → Code M
  | .push k f q => .push (some k) (f ∘ CompactReporter.Repack.localState M) (embed q)
  | .peek k f q => .peek (some k) (fun v s => .inl (f (CompactReporter.Repack.localState M v) s)) (embed q)
  | .pop k f q => .pop (some k) (fun v s => .inl (f (CompactReporter.Repack.localState M v) s)) (embed q)
  | .load f q => .load (fun v => .inl (f (CompactReporter.Repack.localState M v))) (embed q)
  | .branch f p q => .branch (f ∘ CompactReporter.Repack.localState M) (embed p) (embed q)
  | .goto f => .goto fun v => .inl (f (CompactReporter.Repack.localState M v))
  | .halt => .halt

private def reg := CompactReporter.Repack.value M

private def popIn (q : Code M) : Code M :=
  .pop (some M.tm.k₀) (fun _ s => .inr (s.bind M.inputAlphabet)) q

private def pushIn (q : Code M) : Code M :=
  .push (some M.tm.k₀) (fun v => M.inputAlphabet.symm (reg M v)) q

private def go (i : Fin 4) : Code M := .goto fun _ => .inr i

private def scanCoins : Code M :=
  popIn M (.branch (fun v => (reg M v).getD false)
    (popIn M (.push (some M.tm.k₁) (fun v => M.outputAlphabet.symm ((reg M v).getD false)) (go M 0)))
    (go M 1))

private def scanParent : Code M :=
  popIn M (.branch (Option.isSome ∘ reg M)
    (.push none (fun v => (reg M v).getD false) (go M 1)) (go M 2))

private def restoreCoins : Code M :=
  .pop (some M.tm.k₁) (fun _ x => .inr (x.map M.outputAlphabet))
    (.branch (Option.isSome ∘ reg M) (pushIn M (go M 2)) (pushIn M (go M 3)))

private def restoreParent : Code M :=
  .pop none (fun _ x => .inr x) (.branch (Option.isSome ∘ reg M)
    (pushIn M (go M 3)) (.load (fun _ => .inl M.tm.initialState) (.goto fun _ => .inl M.tm.main)))

def machine : TM2ComputableAux (Option Bool) Bool where
  tm := by
    letI := M.tm.kFin
    exact {
      K := Stk M
      k₀ := some M.tm.k₀
      k₁ := some M.tm.k₁
      Γ := Γ M
      Γk₀Fin := M.tm.Γk₀Fin
      Λ := Label M
      ΛFin := by letI := M.tm.ΛFin; infer_instance
      σ := Reg M
      σFin := by letI := M.tm.σFin; infer_instance
      initialState := .inl M.tm.initialState
      main := .inr 0
      m := fun l => match l with
        | .inl q => embed M (M.tm.m q)
        | .inr i => ![scanCoins M,scanParent M,restoreCoins M,restoreParent M] i }
  inputAlphabet := M.inputAlphabet
  outputAlphabet := M.outputAlphabet

private def extend (s : ∀ k, List (M.tm.Γ k)) (scratch : List Bool) :
    ∀ k, List (Γ M k)
  | some k => s k
  | none => scratch

private def mem (x : List (Option Bool)) (coins saved : List Bool) :=
  extend M (CompactReporter.Repack.mem M x coins) saved

theorem in_mem (x : List (Option Bool)) (c s : List Bool) :
    mem M x c s (some M.tm.k₀) = x.map M.inputAlphabet.symm :=
  CompactReporter.Repack.in_mem M x c

theorem out_mem (x : List (Option Bool)) (c s : List Bool) :
    mem M x c s (some M.tm.k₁) = c.map M.outputAlphabet.symm :=
  CompactReporter.Repack.out_mem M x c

theorem change (a : ∀ k, List (M.tm.Γ k)) (s : List Bool) (k : M.tm.K) (v : List (M.tm.Γ k)) :
    Function.update (extend M a s) (some k) v = extend M (Function.update a k v) s := by
  funext i
  cases i with
  | none => simp [extend]
  | some i =>
    by_cases h : i = k
    · subst i; simp [extend]
    · simp [extend,h]

theorem scratch (a : ∀ k, List (M.tm.Γ k)) (s t : List Bool) :
    Function.update (extend M a s) none t = extend M a t := by
  funext i
  cases i <;> simp [extend]

theorem change_in (x y : List (Option Bool)) (c s : List Bool) :
    Function.update (mem M x c s) (some M.tm.k₀) (y.map M.inputAlphabet.symm) = mem M y c s := by
  rw [mem,change,CompactReporter.Repack.change_in]
  rfl

theorem change_out (x : List (Option Bool)) (u v s : List Bool) :
    Function.update (mem M x u s) (some M.tm.k₁) (v.map M.outputAlphabet.symm) = mem M x v s := by
  rw [mem,change,CompactReporter.Repack.change_out]
  rfl

private def cfg (i : Fin 4) (v : Reg M) (x : List (Option Bool)) (c s : List Bool) :
    (machine M).tm.Cfg := ⟨some (.inr i),v,mem M x c s⟩

private def lifted (c : M.tm.Cfg) : (machine M).tm.Cfg :=
  ⟨c.l.map .inl,.inl c.var,extend M c.stk []⟩

theorem lifted_stmt (q : M.tm.Stmt) (v : M.tm.σ) (a : ∀ k, List (M.tm.Γ k)) :
    TM2.stepAux (embed M q) (.inl v) (extend M a []) = lifted M (TM2.stepAux q v a) := by
  induction q generalizing v a with
  | push k f q ih | pop k f q ih =>
    simp only [embed,TM2.stepAux,change,Function.comp_apply,CompactReporter.Repack.localState,Sum.elim_inl]
    exact ih _ _
  | peek k f q ih | load f q ih => exact ih _ _
  | branch f q r ihq ihr => cases h : f v <;> simp [embed,TM2.stepAux,CompactReporter.Repack.localState,h,ihq,ihr] <;> rfl
  | goto | halt => rfl

theorem simulate (n : ℕ) (a b : M.tm.Cfg)
    (h : (flip bind M.tm.step)^[n] (some a) = some b) :
    (flip bind (machine M).tm.step)^[n] (some (lifted M a)) = some (lifted M b) := by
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
        change some (TM2.stepAux (M.tm.m l) v s) = some b at h
        cases h
        exact congrArg some (lifted_stmt M _ _ _)

theorem pop_in_step (q : Code M) (v : Reg M) (a : Option Bool) (x : List (Option Bool))
    (c s : List Bool) :
    TM2.stepAux (popIn M q) v (mem M (a::x) c s) =
      TM2.stepAux q (.inr a) (mem M x c s) := by
  simp only [popIn,TM2.stepAux,in_mem,List.map_cons,List.head?_cons,List.tail_cons,
    Option.bind_some,Equiv.apply_symm_apply]
  rw [change_in]

theorem scan_bit (b : Bool) (x : List (Option Bool)) (c s : List Bool) (v : Reg M) :
    (machine M).tm.step (cfg M 0 v (some true :: some b :: x) c s) =
      some (cfg M 0 (.inr (some b)) x (b::c) s) := by
  change some (TM2.stepAux (scanCoins M) v _) = _
  rw [scanCoins,pop_in_step]
  change some (TM2.stepAux (popIn M _) (.inr (some true)) _) = _
  rw [pop_in_step]
  change some (TM2.stepAux (go M 0) (.inr (some b))
    (Function.update (mem M x c s) (some M.tm.k₁) (M.outputAlphabet.symm b :: _))) = _
  rw [out_mem,←List.map_cons,change_out]
  rfl

theorem scan_end (x : List (Option Bool)) (c s : List Bool) (v : Reg M) :
    (machine M).tm.step (cfg M 0 v (some false :: x) c s) =
      some (cfg M 1 (.inr (some false)) x c s) := by
  change some (TM2.stepAux (scanCoins M) v _) = _
  rw [scanCoins,pop_in_step]
  rfl

theorem scan_coins (bits x : List Bool) (c s : List Bool) (v : Reg M) :
    (flip bind (machine M).tm.step)^[bits.length+1]
      (some (cfg M 0 v ((frame bits x).map some ++ [none]) c s)) =
    some (cfg M 1 (.inr (some false)) (x.map some ++ [none]) (bits.reverse++c) s) := by
  induction bits generalizing c v with
  | nil =>
    simpa only [List.length_nil,zero_add,Function.iterate_one,Function.flip_def,Option.bind_eq_bind,Option.bind_some,
      frame,List.map_cons,List.cons_append,List.reverse_nil,List.nil_append] using scan_end M _ c s v
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simp only [Function.flip_def,Option.bind_eq_bind,Option.bind_some,frame,List.map_cons,List.cons_append]
    rw [scan_bit]
    simpa only [Function.flip_def,Option.bind_eq_bind,List.reverse_cons,List.append_assoc,List.singleton_append] using ih (b::c) (.inr (some b))

theorem scan_parent_bit (b : Bool) (x : List (Option Bool)) (c s : List Bool) (v : Reg M) :
    (machine M).tm.step (cfg M 1 v (some b::x) c s) =
      some (cfg M 1 (.inr (some b)) x c (b::s)) := by
  change some (TM2.stepAux (scanParent M) v _) = _
  rw [scanParent,pop_in_step]
  change some (TM2.stepAux (go M 1) (.inr (some b))
    (Function.update (mem M x c s) none (b::s))) = _
  rw [mem,scratch]
  rfl

theorem scan_parent_end (c s : List Bool) (v : Reg M) :
    (machine M).tm.step (cfg M 1 v [none] c s) = some (cfg M 2 (.inr none) [] c s) := by
  change some (TM2.stepAux (scanParent M) v _) = _
  rw [scanParent,pop_in_step]
  rfl

theorem scan_parent (x c s : List Bool) (v : Reg M) :
    (flip bind (machine M).tm.step)^[x.length+1] (some (cfg M 1 v (x.map some ++ [none]) c s)) =
      some (cfg M 2 (.inr none) [] c (x.reverse ++ s)) := by
  induction x generalizing s v with
  | nil =>
    simpa only [List.length_nil,zero_add,Function.iterate_one,Function.flip_def,Option.bind_eq_bind,Option.bind_some,
      List.map_nil,List.nil_append,List.reverse_nil] using scan_parent_end M c s v
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simp only [Function.flip_def,Option.bind_eq_bind,Option.bind_some,List.map_cons,List.cons_append]
    rw [scan_parent_bit]
    simpa only [Function.flip_def,Option.bind_eq_bind,List.reverse_cons,List.append_assoc,List.singleton_append] using ih (b::s) (.inr (some b))

theorem restore_coin_bit (b : Bool) (x : List (Option Bool)) (c s : List Bool) (v : Reg M) :
    (machine M).tm.step (cfg M 2 v x (b::c) s) =
      some (cfg M 2 (.inr (some b)) (some b::x) c s) := by
  change some (TM2.stepAux (restoreCoins M) v _) = _
  simp only [restoreCoins,TM2.stepAux,out_mem,List.map_cons,List.head?_cons,List.tail_cons,
    Option.map_some,Equiv.apply_symm_apply]
  rw [change_out]
  change some (TM2.stepAux (pushIn M (go M 2)) (.inr (some b)) _) = _
  simp only [pushIn,TM2.stepAux,reg,CompactReporter.Repack.value,Sum.elim_inr,go,in_mem,←List.map_cons,id_eq]
  rw [change_in]
  rfl

theorem restore_coin_end (x : List (Option Bool)) (s : List Bool) (v : Reg M) :
    (machine M).tm.step (cfg M 2 v x [] s) = some (cfg M 3 (.inr none) (none::x) [] s) := by
  change some (TM2.stepAux (restoreCoins M) v _) = _
  simp only [restoreCoins,TM2.stepAux,out_mem,List.map_nil,List.head?_nil,List.tail_nil,Option.map_none]
  rw [←List.map_nil (f := M.outputAlphabet.symm),change_out]
  change some (TM2.stepAux (pushIn M (go M 3)) (.inr none) _) = _
  simp only [pushIn,TM2.stepAux,reg,CompactReporter.Repack.value,Sum.elim_inr,go,in_mem,←List.map_cons,id_eq]
  rw [change_in]
  rfl

theorem restored_coins (c s : List Bool) (x : List (Option Bool)) (v : Reg M) :
    (flip bind (machine M).tm.step)^[c.length+1] (some (cfg M 2 v x c s)) =
      some (cfg M 3 (.inr none) (none::(c.reverse.map some++x)) [] s) := by
  induction c generalizing x v with
  | nil =>
    simpa only [List.length_nil,zero_add,Function.iterate_one,Function.flip_def,Option.bind_eq_bind,Option.bind_some,
      List.reverse_nil,List.map_nil,List.nil_append] using restore_coin_end M x s v
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simp only [Function.flip_def,Option.bind_eq_bind,Option.bind_some]
    rw [restore_coin_bit]
    simpa only [Function.flip_def,Option.bind_eq_bind,List.reverse_cons,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.singleton_append]
      using ih (some b::x) (.inr (some b))

theorem restore_parent_bit (b : Bool) (x : List (Option Bool)) (s : List Bool) (v : Reg M) :
    (machine M).tm.step (cfg M 3 v x [] (b::s)) =
      some (cfg M 3 (.inr (some b)) (some b::x) [] s) := by
  change some (TM2.stepAux (restoreParent M) v _) = _
  unfold restoreParent
  have atScratch : mem M x [] (b::s) none = b::s := rfl
  simp only [TM2.stepAux,atScratch,List.head?_cons,List.tail_cons]
  rw [show Function.update (mem M x [] (b::s)) none s = mem M x [] s from scratch M _ _ _]
  change some (TM2.stepAux (pushIn M (go M 3)) (.inr (some b)) _) = _
  simp only [pushIn,TM2.stepAux,reg,CompactReporter.Repack.value,Sum.elim_inr,go,in_mem,←List.map_cons,id_eq]
  rw [change_in]
  rfl

theorem restore_parent_end (x : List (Option Bool)) (v : Reg M) :
    (machine M).tm.step (cfg M 3 v x [] []) =
      some (lifted M (initList M.tm (x.map M.inputAlphabet.symm))) := by
  change some (TM2.stepAux (restoreParent M) v _) = _
  have atScratch : mem M x [] [] none = [] := rfl
  simp only [restoreParent,TM2.stepAux,atScratch,List.head?_nil,List.tail_nil]
  rw [show Function.update (mem M x [] []) none [] = mem M x [] [] from scratch M _ _ _]
  unfold mem
  rw [CompactReporter.Repack.init_mem]
  rfl

theorem restored_parent (s : List Bool) (x : List (Option Bool)) (v : Reg M) :
    (flip bind (machine M).tm.step)^[s.length+1] (some (cfg M 3 v x [] s)) =
      some (lifted M (initList M.tm ((s.reverse.map some++x).map M.inputAlphabet.symm))) := by
  induction s generalizing x v with
  | nil =>
    simpa only [List.length_nil,zero_add,Function.iterate_one,Function.flip_def,Option.bind_eq_bind,Option.bind_some,
      List.reverse_nil,List.map_nil,List.nil_append] using restore_parent_end M x v
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simp only [Function.flip_def,Option.bind_eq_bind,Option.bind_some]
    rw [restore_parent_bit]
    simpa only [Function.flip_def,Option.bind_eq_bind,List.reverse_cons,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.singleton_append]
      using ih (some b::x) (.inr (some b))

def overhead (parent coins : ℕ) : ℕ := (parent+1)+(coins+1)+(parent+1)+(coins+1)

theorem prep (x bits : List Bool) :
    (flip bind (machine M).tm.step)^[overhead x.length bits.length]
      (some (initList (machine M).tm ((machineInput (frame bits x) []).map M.inputAlphabet.symm))) =
    some (lifted M (initList M.tm ((machineInput x bits).map M.inputAlphabet.symm))) := by
  have start : initList (machine M).tm ((machineInput (frame bits x) []).map M.inputAlphabet.symm) =
      cfg M 0 (.inl M.tm.initialState) ((frame bits x).map some++[none]) [] [] := by
    have input : machineInput (frame bits x) [] = (frame bits x).map some++[none] := by simp [machineInput]
    rw [input]
    change _ = (⟨_,_,extend M (CompactReporter.Repack.mem M _ []) []⟩ : (machine M).tm.Cfg)
    rw [CompactReporter.Repack.init_mem]
    unfold initList
    congr 1
    funext j
    cases j with
    | none => rfl
    | some j =>
      by_cases same : j=M.tm.k₀
      · subst j; simp [extend,machine]; rfl
      · simp [extend,machine,same]
  rw [start,overhead,Function.iterate_add_apply,Function.iterate_add_apply,Function.iterate_add_apply,
    scan_coins,List.append_nil,scan_parent,List.append_nil]
  have rc := restored_coins M bits.reverse x.reverse [] (.inr none)
  rw [List.length_reverse,List.reverse_reverse,List.append_nil] at rc
  rw [rc]
  have rp := restored_parent M x.reverse (none::bits.map some) (.inr none)
  rw [List.length_reverse,List.reverse_reverse] at rp
  rw [rp]
  simp only [machineInput,List.singleton_append,List.append_assoc]

theorem outputs (x bits out : List Bool) {t : ℕ} (run : TM2OutputsInTime M.tm
    ((machineInput x bits).map M.inputAlphabet.symm) (some (out.map M.outputAlphabet.symm)) t) :
    Nonempty (TM2OutputsInTime (machine M).tm ((machineInput (frame bits x) []).map M.inputAlphabet.symm)
      (some (out.map M.outputAlphabet.symm)) (t+overhead x.length bits.length)) := by
  refine ⟨{ steps := run.steps+overhead x.length bits.length
            evals_in_steps := ?_
            steps_le_m := Nat.add_le_add_right run.steps_le_m _ }⟩
  rw [Function.iterate_add_apply,prep]
  have halt : lifted M (haltList M.tm (out.map M.outputAlphabet.symm)) =
      haltList (machine M).tm (out.map M.outputAlphabet.symm) := by
    unfold lifted haltList
    congr 1
    funext j
    cases j with
    | none => rfl
    | some j =>
      by_cases same : j=M.tm.k₁
      · subst j; simp [extend,machine]; rfl
      · simp [extend,machine,same]
  change _ = some (haltList (machine M).tm (out.map M.outputAlphabet.symm))
  rw [←halt]
  exact simulate M _ _ _ run.evals_in_steps

theorem embed_size (q : M.tm.Stmt) :
    statementSize (machine M).tm (embed M q) = statementSize M.tm q := by
  induction q <;> simp only [embed,statementSize, *]

theorem control : controlSize (machine M).tm = controlSize M.tm + 33 := by
  let _ := M.tm.kFin
  let _ := M.tm.ΛFin
  let _ := M.tm.σFin
  have fin4 (f : Fin 4 → ℕ) : (∑ i,f i) = f 0+f 1+f 2+f 3 := by
    rw [Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_one]
    change f 0+(f 1+(f 2+f 3)) = _
    omega
  have alph : (∑ i : Stk M, Nat.card (Γ M i)) = 2 + ∑ i : M.tm.K, Nat.card (M.tm.Γ i) := by
    rw [Fintype.sum_option]
    simp only [Γ,Nat.card_eq_fintype_card (α := Bool),Fintype.card_bool]
  unfold controlSize
  change Nat.card (Reg M) + Nat.card (Label M) + Nat.card (Stk M) + (∑ i : Stk M, Nat.card (Γ M i)) +
    (∑ i : Label M, statementSize (machine M).tm ((machine M).tm.m i)) = _
  have original (l : M.tm.Λ) : statementSize (machine M).tm ((machine M).tm.m (.inl l)) =
      statementSize M.tm (M.tm.m l) := embed_size M _
  have cases : (∑ i : Fin 4, statementSize (machine M).tm ((machine M).tm.m (.inr i))) = 23 := by
    rw [fin4]
    rfl
  simp only [alph,Reg,CompactReporter.Repack.Reg,Label,Stk,Nat.card_sum,Nat.card_eq_fintype_card (α := Option M.tm.K),Nat.card_eq_fintype_card (α := M.tm.K),
    Nat.card_eq_fintype_card (α:=Option Bool),Nat.card_eq_fintype_card (α:=Fin 4),
    Fintype.card_option,Fintype.card_bool,Fintype.card_fin,Fintype.sum_sum_type,original,cases]
  omega

noncomputable def profile (p : MachineProfile) : MachineProfile :=
  ⟨p.control+33,0,p.time+2*Polynomial.X+4⟩

open PhysicalRecursiveStage in
theorem replay_answer {τ α : Type} [Fintype τ] {tape : Encoding τ} {output : Encoding α}
    {p : MachineProfile} {k : ℕ} {run : Run (fun _ => k)} (admitted : p.Admits (fun _ => k) run)
    {answer : τ → (Fin k → Bool) → α} (correct : ∀ t r, run (tape.encode t) r = output.encode (answer t r)) :
    Nonempty (TapeMachine (profile p) (childTape tape k) output (fun u => answer u.1 u.2)) := by
  obtain ⟨_,cert,cost⟩ := admitted
  let tm := cert.machine
  let extra (u : τ × (Fin k → Bool)) := overhead (tape.encode u.1).length k
  refine ⟨⟨machine tm,?_,(control tm).trans_le (Nat.add_le_add_right cost 33),
    fun u => cert.steps (tape.encode u.1) u.2 + extra u,?_,?_⟩⟩
  · intro j
    cases j with
    | none => exact inferInstanceAs (Finite Bool)
    | some j => exact cert.finiteAlphabet j
  · rintro ⟨t,r⟩
    obtain ⟨run⟩ := cert.computes (tape.encode t) r
    rw [correct t r] at run
    have earned := outputs tm (tape.encode t) (List.ofFn r) _ run
    rw [List.length_ofFn] at earned
    rw [child_bytes]
    exact earned
  · intro n size
    have widths (u : τ × (Fin k → Bool)) : extra u ≤ 2*n+4 := by
      have h := size u
      rw [child_bytes,FramedMSIS.frame_length,List.length_ofFn] at h
      dsimp [extra,overhead]
      omega
    have inputSize (t : τ) : (tape.encode t).length ≤ n := by
      have h := size (t,fun _ => false)
      rw [child_bytes,FramedMSIS.frame_length,List.length_ofFn] at h
      omega
    have original (t : τ) :
        (∑ r : Fin k → Bool, cert.steps (tape.encode t) r) ≤ p.time.eval n * 2^k := by
      exact (cert.expected (tape.encode t)).trans
        (Nat.mul_le_mul_right _ (BytePipeline.monotone_eval _ (inputSize t)))
    rw [Finset.sum_add_distrib]
    have cost : (∑ u : τ × (Fin k → Bool), cert.steps (tape.encode u.1) u.2) ≤
        p.time.eval n * Fintype.card (τ × (Fin k → Bool)) := by
      rw [Fintype.sum_prod_type,Fintype.card_prod,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
      exact (Finset.sum_le_sum fun t _ => original t).trans_eq (by simp [mul_left_comm])
    have scan : (∑ u : τ × (Fin k → Bool), extra u) ≤
        (2*n+4) * Fintype.card (τ × (Fin k → Bool)) :=
      (Finset.sum_le_sum fun u _ => widths u).trans_eq (by simp [mul_comm])
    exact (Nat.add_le_add cost scan).trans_eq (by simp [profile, add_mul, add_assoc])

open PhysicalRecursiveStage in
theorem child_answer {T : Types} {wire : StageWire T} {st : State T} {tape : Encoding st.Tape}
    {p : MachineProfile} {k : ℕ} (certified : PhysicalRecursiveStage.Machine p wire st tape k) :
    Nonempty (TapeMachine (profile p) (childTape tape k) wire.opening
      (fun u => certified.answer u.1 u.2)) := by
  exact replay_answer certified.admitted certified.computes

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalExtractorReplay
