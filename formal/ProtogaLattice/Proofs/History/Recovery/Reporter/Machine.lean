import ProtogaLattice.Proofs.History.Recovery.Evidence.Tapes

/-!
# Prepending the fixed setup frame to an admitted extractor's public input
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter

open Turing Protocols.IVC

variable (M : TM2ComputableAux (Option Bool) Bool)

abbrev Code := TM2.Stmt M.tm.Γ (Option M.tm.Λ) M.tm.σ

def embed : M.tm.Stmt → Code M
  | .push k f q => .push k f (embed q)
  | .peek k f q => .peek k f (embed q)
  | .pop k f q => .pop k f (embed q)
  | .load f q => .load f (embed q)
  | .branch f p q => .branch f (embed p) (embed q)
  | .goto f => .goto (some ∘ f)
  | .halt => .halt

def prepend (head : List Bool) (q : Code M) : Code M :=
  head.foldl (fun k b => .push M.tm.k₀ (fun _ => M.inputAlphabet.symm (some b)) k) q

def machine (head : List Bool) : TM2ComputableAux (Option Bool) Bool where
  tm := {M.tm with
    Λ := Option M.tm.Λ
    ΛFin := by letI := M.tm.ΛFin; infer_instance
    main := none
    m := fun l => match l with
      | none => prepend M head (.goto fun _ => some M.tm.main)
      | some l => embed M (M.tm.m l) }
  inputAlphabet := M.inputAlphabet
  outputAlphabet := M.outputAlphabet

def lifted (head : List Bool) (c : M.tm.Cfg) : (machine M head).tm.Cfg := ⟨c.l.map some,c.var,c.stk⟩

theorem embed_step (head : List Bool) (q : M.tm.Stmt) (v : M.tm.σ) (s : ∀ k, List (M.tm.Γ k)) :
    TM2.stepAux (embed M q) v s = lifted M head (TM2.stepAux q v s) := by
  induction q generalizing v s with
  | push k f q ih | peek k f q ih | pop k f q ih | load f q ih => exact ih _ _
  | branch f q r iq ir => cases eq : f v <;> simp [embed,TM2.stepAux,eq,iq,ir] <;> rfl
  | goto | halt => rfl

theorem simulate (head : List Bool) (n : ℕ) (a b : M.tm.Cfg) (h : (flip bind M.tm.step)^[n] (some a)=some b) :
    (flip bind (machine M head).tm.step)^[n] (some (lifted M head a))=some (lifted M head b) := by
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
        exact congrArg some (embed_step M head _ _ _)

def memory (xs : List (M.tm.Γ M.tm.k₀)) := (initList M.tm xs).stk

theorem push_input (xs : List (M.tm.Γ M.tm.k₀)) (b : M.tm.Γ M.tm.k₀) :
    Function.update (memory M xs) M.tm.k₀ (b::memory M xs M.tm.k₀) = memory M (b::xs) := by
  funext k
  by_cases eq : k=M.tm.k₀
  · subst k; simp [memory,initList]
  · simp [memory,initList,eq]

theorem prepend_step (head : List Bool) (q : Code M) (v : M.tm.σ) (s : List (M.tm.Γ M.tm.k₀)) :
    TM2.stepAux (prepend M head q) v (memory M s) =
      TM2.stepAux q v (memory M (head.map (fun b => M.inputAlphabet.symm (some b)) ++ s)) := by
  induction head generalizing q with
  | nil => rfl
  | cons b bs ih =>
    rw [prepend,List.foldl_cons,←prepend,ih,TM2.stepAux,push_input]
    rfl

theorem starts (head x r : List Bool) :
    (machine M head).tm.step (initList (machine M head).tm ((machineInput x r).map M.inputAlphabet.symm)) =
      some (lifted M head (initList M.tm ((machineInput (head++x) r).map M.inputAlphabet.symm))) := by
  change some (TM2.stepAux (prepend M head _) M.tm.initialState (memory M _)) = _
  erw [prepend_step]
  have append : (machineInput (head++x) r).map M.inputAlphabet.symm =
      head.map (fun b => M.inputAlphabet.symm (some b)) ++ (machineInput x r).map M.inputAlphabet.symm := by
    simp [machineInput,List.append_assoc,Function.comp_def]
  rw [append]; rfl

theorem outputs (head x r out : List Bool) {t : ℕ} (run : TM2OutputsInTime M.tm
    ((machineInput (head++x) r).map M.inputAlphabet.symm) (some (out.map M.outputAlphabet.symm)) t) :
    Nonempty (TM2OutputsInTime (machine M head).tm ((machineInput x r).map M.inputAlphabet.symm)
      (some (out.map M.outputAlphabet.symm)) (t+1)) := by
  refine ⟨{steps:=run.steps+1,steps_le_m:=Nat.add_le_add_right run.steps_le_m _,evals_in_steps:=?_}⟩
  rw [Function.iterate_succ_apply]
  simp only [Function.flip_def,Option.bind_eq_bind,Option.bind_some,Option.map_some]
  rw [starts M head x r]
  exact simulate M head _ _ _ run.evals_in_steps

theorem embed_size (head : List Bool) (q : M.tm.Stmt) :
    statementSize (machine M head).tm (embed M q) = statementSize M.tm q := by
  induction q <;> simp only [embed,statementSize, *]

theorem prepend_size (head xs : List Bool) (q : Code M) :
    statementSize (machine M head).tm (prepend M xs q) = xs.length + statementSize (machine M head).tm q := by
  induction xs generalizing q with
  | nil => simp [prepend]
  | cons b bs ih =>
    rw [prepend,List.foldl_cons,←prepend,ih,List.length_cons]
    change _ + (1 + _) = _
    omega

theorem control (head : List Bool) : controlSize (machine M head).tm = controlSize M.tm + head.length + 2 := by
  let _ := M.tm.ΛFin
  let _ := M.tm.kFin
  unfold controlSize
  change Nat.card M.tm.σ + Nat.card (Option M.tm.Λ) + Nat.card M.tm.K +
    (∑ k, Nat.card (M.tm.Γ k)) + (∑ l : Option M.tm.Λ, statementSize (machine M head).tm ((machine M head).tm.m l)) = _
  rw [Nat.card_eq_fintype_card (α:=Option _),Fintype.card_option,← Nat.card_eq_fintype_card,Fintype.sum_option]
  have original (l : M.tm.Λ) : statementSize (machine M head).tm ((machine M head).tm.m (some l)) =
      statementSize M.tm (M.tm.m l) := embed_size M head _
  have start := prepend_size M head head (.goto fun _ => some M.tm.main)
  change statementSize (machine M head).tm ((machine M head).tm.m none) = head.length+1 at start
  simp only [original,start]
  omega

noncomputable def profile (p : MachineProfile) (width : ℕ) : MachineProfile :=
  ⟨p.control+width+2,p.tape.comp (Polynomial.C width+Polynomial.X),
    p.time.comp (Polynomial.C width+Polynomial.X)+1⟩

def coins {e : ℕ → ℕ} (head x : List Bool) : Coins (e (head.length+x.length)) ≃ Coins (e (head++x).length) :=
  Equiv.cast (by rw [List.length_append])

theorem cast_tape {m n : ℕ} (h : m=n) (r : Coins m) : List.ofFn (Equiv.cast (congrArg Coins h) r) = List.ofFn r := by
  subst n; rfl

def rerun {e : ℕ → ℕ} (head : List Bool) (E : Run e) : Run (fun n => e (head.length+n)) :=
  fun x r => E (head++x) (coins head x r)

theorem admitted {p : MachineProfile} {e : ℕ → ℕ} {E : Run e} (adm : p.Admits e E) (head : List Bool) :
    (profile p head.length).Admits (fun n => e (head.length+n)) (rerun head E) := by
  obtain ⟨tape,⟨cert,limit⟩⟩ := adm
  refine ⟨fun n => ?_,⟨{
    machine := machine cert.machine head
    finiteAlphabet := cert.finiteAlphabet
    steps := fun x r => cert.steps (head++x) (coins head x r)+1
    computes := ?_
    expected := ?_ }, (control _ _).le.trans (Nat.add_le_add_right (Nat.add_le_add_right limit _) _)⟩⟩
  · simpa only [profile,Polynomial.eval_comp,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_C] using tape (head.length+n)
  · intro x r
    obtain ⟨run⟩ := cert.computes (head++x) (coins head x r)
    have eq : List.ofFn (coins head x r) = List.ofFn r := cast_tape (congrArg e (List.length_append.symm)) r
    rw [eq] at run
    exact outputs _ head x _ _ run
  · intro x
    have sum := Equiv.sum_comp (coins (e:=e) head x) (cert.steps (head++x))
    have orig := cert.expected (head++x)
    simp only [Finset.sum_add_distrib,sum,Finset.sum_const,Finset.card_univ,Fintype.card_fun,
      Fintype.card_bool,Fintype.card_fin,nsmul_eq_mul,mul_one,profile,Polynomial.eval_add,Polynomial.eval_comp,
      Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_one,add_one_mul,Nat.cast_id]
    exact Nat.add_le_add (by simpa only [List.length_append] using orig) (le_refl _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter
