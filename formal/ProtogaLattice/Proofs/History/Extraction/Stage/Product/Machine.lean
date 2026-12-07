import ProtogaLattice.Proofs.History.Extraction.Stage.Projection
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Machine cost of replaying a stage on a framed product tape
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct

open Turing Protocols.IVC
open FoldProjectionMachine (project frame)

variable (M : TM2ComputableAux (Option Bool) Bool)

private def embed : M.tm.Stmt → TM2.Stmt M.tm.Γ (Option M.tm.Λ) (Option M.tm.σ)
  | .push k f q => .push k (fun v => f (v.getD M.tm.initialState)) (embed q)
  | .peek k f q => .peek k (fun v a => some (f (v.getD M.tm.initialState) a)) (embed q)
  | .pop k f q => .pop k (fun v a => some (f (v.getD M.tm.initialState) a)) (embed q)
  | .load f q => .load (fun v => some (f (v.getD M.tm.initialState))) (embed q)
  | .branch f q r => .branch (fun v => f (v.getD M.tm.initialState)) (embed q) (embed r)
  | .goto f => .goto (fun v => some (f (v.getD M.tm.initialState)))
  | .halt => .halt

private def scanCode : TM2.Stmt M.tm.Γ (Option M.tm.Λ) (Option M.tm.σ) :=
  let enter := .load (fun _ => some M.tm.initialState) (.goto fun _ => some M.tm.main)
  let mark := fun b : Bool => if b then some M.tm.initialState else none
  let present := fun (_ : Option M.tm.σ) (s : Option (M.tm.Γ M.tm.k₀)) => mark (s.any fun x => (M.inputAlphabet x).isSome)
  .peek M.tm.k₀ present (.branch Option.isSome
    (.pop M.tm.k₀ (fun _ s => mark (s.any fun x => (M.inputAlphabet x).getD false)) (.branch Option.isSome
      (.peek M.tm.k₀ present (.branch Option.isSome
        (.pop M.tm.k₀ (fun _ _ => some M.tm.initialState) (.goto fun _ => none)) enter)) enter)) enter)

def machine : TM2ComputableAux (Option Bool) Bool where
  tm := {M.tm with
    Λ := Option M.tm.Λ
    ΛFin := by letI := M.tm.ΛFin; infer_instance
    main := none
    σ := Option M.tm.σ
    σFin := by letI := M.tm.σFin; infer_instance
    initialState := some M.tm.initialState
    m := fun l => match l with | some l => embed M (M.tm.m l) | none => scanCode M }
  inputAlphabet := M.inputAlphabet
  outputAlphabet := M.outputAlphabet

private def lifted (c : M.tm.Cfg) : (machine M).tm.Cfg := ⟨c.l.map some,some c.var,c.stk⟩

theorem lifted_stmt (q : M.tm.Stmt) (v : M.tm.σ) (s : ∀ k, List (M.tm.Γ k)) :
    TM2.stepAux (embed M q) (some v) s = lifted M (TM2.stepAux q v s) := by
  induction q generalizing v s with
  | push k f q ih | peek k f q ih | pop k f q ih | load f q ih => exact ih _ _
  | branch f q r iq ir => cases eq : f v <;> simp [embed,TM2.stepAux,eq,iq,ir] <;> rfl
  | goto | halt => rfl

theorem simulate (n : ℕ) (a b : M.tm.Cfg) (h : (flip bind M.tm.step)^[n] (some a)=some b) :
    (flip bind (machine M).tm.step)^[n] (some (lifted M a))=some (lifted M b) := by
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
        exact congrArg some (lifted_stmt M _ _ _)

private def memory (bs : List (Option Bool)) := (initList M.tm (bs.map M.inputAlphabet.symm)).stk

theorem read (xs : List (Option Bool)) : memory M xs M.tm.k₀ = xs.map M.inputAlphabet.symm := by
  simp [memory,initList]

theorem popped (b : Option Bool) (xs : List (Option Bool)) :
    Function.update (memory M (b::xs)) M.tm.k₀ (xs.map M.inputAlphabet.symm) = memory M xs := by
  funext k
  by_cases eq : k=M.tm.k₀
  · subst k; rw [Function.update_self,read]
  · simp [memory,initList,eq]

private def scan (x : List Bool) : (machine M).tm.Cfg :=
  ⟨some none,some M.tm.initialState,memory M (machineInput x [])⟩

private def ready (x : List Bool) := lifted M (initList M.tm ((machineInput x []).map M.inputAlphabet.symm))

theorem scan_step (x : List Bool) : (machine M).tm.step (scan M x) =
    match x with
    | [] | [true] => some (ready M [])
    | false::xs => some (ready M xs)
    | true::_::xs => some (scan M xs) := by
  have head (b : Option Bool) (xs : List (Option Bool)) :
      ((memory M (b::xs)) M.tm.k₀).head? = some (M.inputAlphabet.symm b) := by rw [read]; rfl
  have tail (b : Option Bool) (xs : List (Option Bool)) :
      ((memory M (b::xs)) M.tm.k₀).tail = xs.map M.inputAlphabet.symm := by rw [read]; rfl
  cases x with
  | nil =>
    change some (TM2.stepAux (scanCode M) _ (memory M [none])) = _
    simp only [scanCode,TM2.stepAux,head,Option.any_some,Equiv.apply_symm_apply,Option.isSome_none]
    rfl
  | cons a xs =>
    cases a with
    | false =>
      change some (TM2.stepAux (scanCode M) _ (memory M (some false :: machineInput xs []))) = _
      simp only [scanCode,TM2.stepAux,head,tail,popped,Option.any_some,Equiv.apply_symm_apply,
        Option.isSome_some,Option.getD_some]
      rfl
    | true =>
      cases xs with
      | nil =>
        change some (TM2.stepAux (scanCode M) _ (memory M [some true,none])) = _
        simp only [scanCode,TM2.stepAux,head,tail,popped,Option.any_some,Equiv.apply_symm_apply,
          Option.isSome_some,Option.getD_some,Option.isSome_none]
        rfl
      | cons b bs =>
        change some (TM2.stepAux (scanCode M) _ (memory M (some true :: some b :: machineInput bs []))) = _
        simp only [scanCode,TM2.stepAux,head,tail,popped,Option.any_some,Equiv.apply_symm_apply,
          Option.isSome_some,Option.getD_some]
        rfl

def scanSteps : List Bool → ℕ
  | true::_::xs => scanSteps xs+1
  | _ => 1

theorem frame_steps (coins tape : List Bool) : scanSteps (frame coins tape) = coins.length+1 := by
  induction coins with
  | nil => rfl
  | cons b bs ih => change scanSteps (frame bs tape)+1 = _; rw [ih]; rfl

theorem scanned (x : List Bool) :
    (flip bind (machine M).tm.step)^[scanSteps x] (some (scan M x)) = some (ready M (project x)) := by
  match x with
  | [] => exact scan_step M []
  | false::xs => exact scan_step M (false::xs)
  | [true] => exact scan_step M [true]
  | true::b::xs =>
    rw [scanSteps,Function.iterate_succ_apply]
    change (flip bind (machine M).tm.step)^[scanSteps xs] ((machine M).tm.step (scan M (true::b::xs))) = _
    rw [scan_step]
    exact scanned xs

theorem length_bounds (x : List Bool) : scanSteps x ≤ x.length+1 ∧ (project x).length ≤ x.length := by
  match x with
  | [] => decide
  | [true] => decide
  | false::xs => simp only [scanSteps,project,List.length_cons]; omega
  | true::b::xs =>
    have ih := length_bounds xs
    change scanSteps xs+1 ≤ xs.length+1+1+1 ∧ (project xs).length ≤ xs.length+1+1
    omega

theorem outputs (x out : List Bool) {t : ℕ} (run : TM2OutputsInTime M.tm
    ((machineInput (project x) []).map M.inputAlphabet.symm) (some (out.map M.outputAlphabet.symm)) t) :
    Nonempty (TM2OutputsInTime (machine M).tm ((machineInput x []).map M.inputAlphabet.symm)
      (some (out.map M.outputAlphabet.symm)) (scanSteps x+t)) := by
  refine ⟨{steps:=run.steps+scanSteps x,steps_le_m:=by have := run.steps_le_m; omega,evals_in_steps:=?_}⟩
  rw [Function.iterate_add_apply]
  change (flip bind (machine M).tm.step)^[run.steps]
    ((flip bind (machine M).tm.step)^[scanSteps x] (some (scan M x))) = _
  rw [scanned]
  exact simulate M _ _ _ run.evals_in_steps

theorem embed_size (q : M.tm.Stmt) : statementSize (machine M).tm (embed M q) = statementSize M.tm q := by
  induction q <;> simp only [embed,statementSize, *]

theorem control : controlSize (machine M).tm ≤ controlSize M.tm+16 := by
  let _ := M.tm.ΛFin
  let _ := M.tm.kFin
  let _ := M.tm.σFin
  unfold controlSize
  change Nat.card (Option M.tm.σ) + Nat.card (Option M.tm.Λ) + Nat.card M.tm.K +
    (∑ k, Nat.card (M.tm.Γ k)) + (∑ l : Option M.tm.Λ, statementSize (machine M).tm ((machine M).tm.m l)) ≤ _
  rw [Nat.card_eq_fintype_card (α := Option M.tm.σ), Nat.card_eq_fintype_card (α := Option M.tm.Λ), Fintype.card_option, Fintype.card_option, ← Nat.card_eq_fintype_card, ← Nat.card_eq_fintype_card, Fintype.sum_option]
  have original (l : M.tm.Λ) : statementSize (machine M).tm ((machine M).tm.m (some l)) = statementSize M.tm (M.tm.m l) :=
    embed_size M _
  have start : statementSize (machine M).tm ((machine M).tm.m none) = 14 := rfl
  simp only [original,start]
  omega

noncomputable def parentProfile (p : MachineProfile) : MachineProfile := ⟨p.control+16,0,p.time+Polynomial.X+1⟩

theorem admits {p : MachineProfile} {run : Run (fun _ => 0)} (h : p.Admits (fun _ => 0) run) :
    (parentProfile p).Admits (fun _ => 0) (fun x r => run (project x) r) := by
  obtain ⟨_,⟨cert,cost⟩⟩ := h
  let m := cert.machine
  refine ⟨fun _ => Nat.zero_le _, ⟨{
    machine := machine m
    finiteAlphabet := cert.finiteAlphabet
    steps := fun x r => scanSteps x+cert.steps (project x) r
    computes := ?_
    expected := ?_ },(control m).trans (by dsimp [parentProfile,m]; omega)⟩⟩
  · intro x r
    have empty : List.ofFn r=[] := List.length_eq_zero_iff.mp List.length_ofFn
    obtain ⟨base⟩ := cert.computes (project x) r
    rw [empty] at base
    change Nonempty (TM2OutputsInTime (machine m).tm ((machineInput x (List.ofFn r)).map m.inputAlphabet.symm) _ _)
    rw [empty]
    exact outputs m x _ base
  · intro x
    have time := cert.expected (project x)
    simp only [pow_zero,mul_one] at time
    have bounded := (length_bounds x).1
    have mono : p.time.eval (project x).length ≤ p.time.eval x.length := BytePipeline.monotone_eval p.time (length_bounds x).2
    simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,
      Fintype.card_fin,pow_zero,one_smul,parentProfile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_one,
      mul_one]
    omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct
