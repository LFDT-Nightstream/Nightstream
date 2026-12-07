import ProtogaLattice.Implementation.Machines.Bytecode.ByteTransfer
import Mathlib.Algebra.BigOperators.Fin

/-!
# Reusing one finite byte program on a stream of fixed-size blocks
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline.BlockMap

open Turing ByteSubroutine

variable {K L V : Type} [DecidableEq K]

abbrev Slots (K : Type) := K ⊕ (Bool ⊕ Unit)
abbrev Labels (L : Type) := L ⊕ Fin 4
abbrev St (V : Type) := TransferState V
abbrev io : Slots K := .inr (.inl false)
abbrev tmp : Slots K := .inr (.inl true)
abbrev acc : Slots K := .inr (.inr ())
abbrev main : Labels L := .inr 0
abbrev read : Labels L := .inr 1
abbrev doneBlock : Labels L := .inr 2
abbrev drain : Labels L := .inr 3

def call (a : Program K L V) : Call K L V (Slots K) (Labels L) (St V) where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .inl
  resume := doneBlock
  state := .inl
  localState := Sum.elim id (fun _ => a.init)
  local_state := fun _ => rfl

def present : St V → Bool := Sum.elim (fun _ => false) Option.isSome

def program (a : Program K L V) (w z : ℕ) : Program (Slots K) (Labels L) (St V) where
  io := io
  main := main
  init := .inr none
  code
    | .inl l => (call a).code (a.code l)
    | .inr 0 => .peek io (fun _ x => .inr x) (.branch present (.goto fun _ => read) (.goto fun _ => drain))
    | .inr 1 => move io tmp w (move tmp (.inl a.io) w (.load (fun _ => .inl a.init) (.goto fun _ => .inl a.main)))
    | .inr 2 => move (.inl a.io) acc z (.load (fun _ => .inr none) (.goto fun _ => main))
    | .inr 3 => .pop acc (fun _ x => .inr x) (.branch present (.push io received (.goto fun _ => drain))
        (.load (fun _ => .inr none) .halt))

def mem (a : Program K L V) (localBytes input scratch out : List UInt8) : Slots K → List UInt8
  | .inl k => if k = a.io then localBytes else []
  | .inr (.inl false) => input
  | .inr (.inl true) => scratch
  | .inr (.inr _) => out

theorem put_local (a : Program K L V) (l i s o x : List UInt8) :
    Function.update (mem a l i s o) (.inl a.io) x = mem a x i s o := by
  funext k
  rcases k with k | (b|u)
  · by_cases h : k = a.io <;> simp [mem,h,Function.update]
  · cases b <;> rfl
  · rfl

theorem put_io (a : Program K L V) (l i s o x : List UInt8) :
    Function.update (mem a l i s o) io x = mem a l x s o := by
  funext k; rcases k with k | (b|u) <;> try rfl
  cases b <;> rfl

theorem put_tmp (a : Program K L V) (l i s o x : List UInt8) :
    Function.update (mem a l i s o) tmp x = mem a l i x o := by
  funext k; rcases k with k | (b|u) <;> try rfl
  cases b <;> rfl

theorem put_acc (a : Program K L V) (l i s o x : List UInt8) :
    Function.update (mem a l i s o) acc x = mem a l i s x := by
  funext k; rcases k with k | (b|u) <;> try rfl
  cases b <;> rfl

variable [Fintype K] [Fintype L] [Fintype V]

def cfg (a : Program K L V) (w z : ℕ) (label : Labels L) (v : St V) (l i s o : List UInt8) :
    (program a w z).tm.Cfg := ⟨some label,v,mem a l i s o⟩

theorem enter (a : Program K L V) (w z : ℕ) (b : UInt8) (xs out : List UInt8) :
    (program a w z).tm.step (cfg a w z main (.inr none) [] (b::xs) [] out) =
      some (cfg a w z read (.inr (some b)) [] (b::xs) [] out) := rfl

theorem move_ignore {A B S : Type} [DecidableEq A] (src dst : A) (n : ℕ) (k : Code A B (St S))
    (no : ∀ u v mem, TM2.stepAux k u mem = TM2.stepAux k v mem) :
    ∀ u v mem, TM2.stepAux (move src dst n k) u mem = TM2.stepAux (move src dst n k) v mem := by
  cases n with
  | zero => exact no
  | succ n => intro u v st; rfl

theorem read_input (a : Program K L V) (z : ℕ) (xs tail prev : List UInt8) (v : St V) :
    (program a xs.length z).tm.step (cfg a xs.length z read v [] (xs++tail) [] prev) =
      some (cfg a xs.length z (.inl a.main) (.inl a.init) xs tail [] prev) := by
  let k : Code (Slots K) (Labels L) (St V) := .load (fun _ => .inl a.init) (.goto fun _ => .inl a.main)
  have endIrrel : ∀ u v st, TM2.stepAux k u st = TM2.stepAux k v st := fun _ _ _ => rfl
  apply congrArg some
  change TM2.stepAux (move io tmp xs.length (move tmp (.inl a.io) xs.length k)) v (mem a [] (xs++tail) [] prev) = _
  rw [move_bytes io tmp (by simp [io,tmp]) xs tail _ rfl _ _ (move_ignore _ _ _ _ endIrrel),put_io,put_tmp]
  change TM2.stepAux (move tmp (.inl a.io) xs.length k) v (mem a [] tail (xs.reverse ++ []) prev) = _
  rw [List.append_nil,← List.length_reverse (as := xs),move_bytes tmp (.inl a.io) (by simp [tmp])
    xs.reverse [] _ (by simp [mem]) _ k endIrrel,put_tmp,put_local,List.reverse_reverse]
  simp [mem,k,TM2.stepAux,cfg]; rfl

theorem return_output (a : Program K L V) (w : ℕ) (ys tail prev : List UInt8) :
    (program a w ys.length).tm.step (cfg a w ys.length doneBlock (.inl a.init) ys tail [] prev) =
      some (cfg a w ys.length main (.inr none) [] tail [] (ys.reverse++prev)) := by
  apply congrArg some
  change TM2.stepAux (move (.inl a.io) acc ys.length (.load (fun _ => .inr none) (.goto fun _ => main)))
    (.inl a.init) (mem a ys tail [] prev) = _
  rw [move_bytes (.inl a.io) acc (by simp [acc]) ys [] _ (by simp [mem]) _ _ (fun _ _ _ => rfl),
    put_local,put_acc]
  rfl

theorem local_start (a : Program K L V) (w z : ℕ) (input tail prev : List UInt8) :
    (call a).config (mem a [] tail [] prev) (initList a.tm input) =
      cfg a w z (.inl a.main) (.inl a.init) input tail [] prev := by
  unfold Call.config cfg; congr 1
  funext j; rcases j with k | (b | u)
  · by_cases h : k=a.io <;> simp [Call.memory,call,initList,Program.tm,mem,h]; rfl
  · cases b <;> rfl
  · rfl

theorem local_end (a : Program K L V) (w z : ℕ) (output tail prev : List UInt8) :
    (call a).config (mem a [] tail [] prev) (haltList a.tm output) =
      cfg a w z doneBlock (.inl a.init) output tail [] prev := by
  unfold Call.config cfg; congr 1
  funext j; rcases j with k | (b | u)
  · by_cases h : k=a.io <;> simp [Call.memory,call,haltList,Program.tm,mem,h]; rfl
  · cases b <;> rfl
  · rfl

abbrev Runs (m : FinTM2) (x y : m.Cfg) (n : ℕ) :=
  (flip bind m.step)^[n] (some x) = some y

theorem runs_step {m : FinTM2} {x y : m.Cfg} (h : m.step x = some y) : Runs m x y 1 := h

theorem runs_join {m : FinTM2} {x y z : m.Cfg} {p q : ℕ} (left : Runs m x y p) (right : Runs m y z q) :
    Runs m x z (p+q) := by
  unfold Runs at *
  rw [Nat.add_comm p q,Function.iterate_add_apply,left,right]

theorem run_one (a : Program K L V) {w z t : ℕ} {xs ys : List UInt8} (hw : xs.length=w)
    (hz : ys.length=z) (pos : 0<w) (tail prev : List UInt8)
    (localRun : Nonempty (TM2OutputsInTime a.tm xs (some ys) t)) :
    ∃ n ≤ t+3, Runs (program a w z).tm (cfg a w z main (.inr none) [] (xs++tail) [] prev)
      (cfg a w z main (.inr none) [] tail [] (ys.reverse++prev)) n := by
  subst w; subst z
  obtain ⟨r⟩ := localRun
  let P := program a xs.length ys.length
  have body := (call a).run (mem a [] tail [] prev) a.code P.code (fun _ => rfl) r.steps r.evals_in_steps
  erw [local_start a xs.length ys.length, local_end a xs.length ys.length] at body
  change Runs P.tm _ _ r.steps at body
  cases xs with
  | nil => simp at pos
  | cons b xs =>
    let start := runs_step (enter a (b::xs).length ys.length b (xs++tail) prev)
    let setup := runs_step (read_input a ys.length (b::xs) tail prev (.inr (some b)))
    let finish := runs_step (return_output a (b::xs).length ys tail prev)
    exact ⟨_,by have := r.steps_le_m; omega,runs_join (runs_join (runs_join start setup) body) finish⟩

theorem run_blocks {α : Type} (a : Program K L V) (w z t : ℕ) (input output : α → List UInt8)
    (width : ∀ x, (input x).length = w) (size : ∀ x, (output x).length = z) (pos : 0<w)
    (each : ∀ x, Nonempty (TM2OutputsInTime a.tm (input x) (some (output x)) t))
    (xs : List α) (prev : List UInt8) :
    ∃ n ≤ xs.length*(t+3), Runs (program a w z).tm (cfg a w z main (.inr none) [] (xs.flatMap input) [] prev)
      (cfg a w z main (.inr none) [] [] [] ((xs.flatMap output).reverse++prev)) n := by
  induction xs generalizing prev with
  | nil => exact ⟨0,by simp,rfl⟩
  | cons x xs ih =>
    obtain ⟨p,hp,hfirst⟩ := run_one a (width x) (size x) pos (xs.flatMap input) prev (each x)
    obtain ⟨q,hq,hrest⟩ := ih ((output x).reverse++prev)
    refine ⟨p+q,by simp only [List.length_cons,Nat.succ_mul]; omega,?_⟩
    simpa only [List.flatMap_cons,List.reverse_append,List.append_assoc] using runs_join hfirst hrest

theorem drain_done (a : Program K L V) (w z : ℕ) (v : St V) (rem out : List UInt8) :
    Runs (program a w z).tm (cfg a w z drain v [] out [] rem)
      (haltList (program a w z).tm (rem.reverse++out)) (rem.length+1) := by
  induction rem generalizing v out with
  | nil =>
    apply runs_step
    change some (⟨none,.inr none, Function.update (mem a [] out [] []) acc []⟩ : (program a w z).tm.Cfg) = _
    erw [put_acc,List.reverse_nil,List.nil_append]
    apply congrArg some; apply congrArg (TM2.Cfg.mk (Γ := fun _ : Slots K => UInt8) (none : Option (Labels L)) (Sum.inr (α := V) (none : Option UInt8))); funext j
    rcases j with j | (b | u)
    · simp [Program.tm,program,io,mem]
    · cases b <;> rfl
    · rfl
  | cons b bs ih =>
    have first : (program a w z).tm.step (cfg a w z drain v [] out [] (b::bs)) =
        some (cfg a w z drain (.inr (some b)) [] (b::out) [] bs) := by
      change some (⟨some drain,.inr (some b), Function.update (Function.update (mem a [] out [] (b::bs)) acc bs)
        io (b::out)⟩ : (program a w z).tm.Cfg) = _
      erw [put_acc,put_io]; rfl
    have joined := runs_join (runs_step first) (ih (.inr (some b)) (b::out))
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.one_add] using joined

theorem map_time {α : Type} (a : Program K L V) (w z t : ℕ) (input output : α → List UInt8)
    (width : ∀ x, (input x).length = w) (size : ∀ x, (output x).length = z) (pos : 0<w)
    (each : ∀ x, Nonempty (TM2OutputsInTime a.tm (input x) (some (output x)) t)) (xs : List α) :
    Nonempty (TM2OutputsInTime (program a w z).tm (xs.flatMap input) (some (xs.flatMap output))
      (xs.length*(t+3)+(xs.flatMap output).length+2)) := by
  obtain ⟨p,hp,body⟩ := run_blocks a w z t input output width size pos each xs []
  rw [List.append_nil] at body
  let rev := (xs.flatMap output).reverse
  have first : (program a w z).tm.step (cfg a w z main (.inr none) [] [] [] rev) =
      some (cfg a w z drain (.inr none) [] [] [] rev) := rfl
  have last := drain_done a w z (.inr none) rev []
  rw [List.append_nil] at last
  have joined := runs_join (runs_join body (runs_step first)) last
  have beginAt : cfg a w z main (.inr none) [] (xs.flatMap input) [] [] =
      initList (program a w z).tm (xs.flatMap input) := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (b | u)
    · simp [Program.tm,program,io,mem]
    · cases b <;> rfl
    · rfl
  change Runs (program a w z).tm _ (haltList (program a w z).tm ((xs.flatMap output).reverse.reverse)) (p+1+(rev.length+1)) at joined
  erw [beginAt,List.reverse_reverse] at joined
  exact ⟨{steps := _,evals_in_steps := joined,steps_le_m := by simp only [rev,List.length_reverse]; omega}⟩

theorem control (a : Program K L V) (w z : ℕ) :
    controlSize (program a w z).tm = controlSize a.tm + 4*w + 2*z + 1046 := by
  let P := program a w z
  have localSize (l : L) : statementSize P.tm (P.code (.inl l)) = statementSize a.tm (a.code l) :=
    call_size a P (call a) _
  have readSize : statementSize P.tm (P.code read) = 2*w + (2*w + 2) := by
    change statementSize P.tm (move io tmp w (move tmp (.inl a.io) w _)) = _
    erw [move_size P,move_size P]; rfl
  have retSize : statementSize P.tm (P.code doneBlock) = 2*z + 2 := by
    change statementSize P.tm (move (.inl a.io) acc z _) = _
    erw [move_size P]; rfl
  have rest : (∑ l : Fin 4, statementSize P.tm (P.code (.inr l))) = 4*w+2*z+14 := by
    rw [Fin.sum_univ_four]
    change 4 + statementSize P.tm (P.code read) + statementSize P.tm (P.code doneBlock) + 6 = _
    rw [readSize,retSize]; omega
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [program_control,program_control]
  change Fintype.card (St V) + Fintype.card (Labels L) + 257*Fintype.card (Slots K) +
    (∑ l : Labels L, statementSize P.tm (P.code l)) = _
  simp only [Labels,St,TransferState,Slots,Fintype.card_sum,Fintype.card_option,Fintype.card_bool,
    Fintype.card_unit,Fintype.card_fin,bytes,Fintype.sum_sum_type,localSize,rest]
  omega

theorem feasible {α β : Type} {c t w z n : ℕ} {src dst : α → List UInt8}
    (each : Feasible c t src dst) (width : ∀ x, (src x).length=w) (pos : 0<w)
    (size : ∀ x, (dst x).length=z) (items : β → List α) (count : ∀ b, (items b).length=n) :
    Feasible (c+4*w+2*z+1046) (n*(t+3)+n*z+2)
      (fun b => (items b).flatMap src) (fun b => (items b).flatMap dst) := by
  obtain ⟨a,hc,hr⟩ := each
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨program a.program w z⟩,?_,fun b => ?_⟩
  · change controlSize (program a.program w z).tm ≤ _
    rw [control]; change controlSize a.program.tm ≤ c at hc; omega
  have len (xs : List α) : (xs.flatMap dst).length = xs.length*z := by
    induction xs with
    | nil => simp
    | cons x xs ih => simp only [List.flatMap_cons,List.length_append,size,ih,List.length_cons,Nat.succ_mul]; omega
  change Nonempty (TM2OutputsInTime (program a.program w z).tm _ _ _)
  have result := map_time a.program w z t src dst width size pos hr (items b)
  rw [len,count] at result
  exact result

end ProtogaLattice.Protocols.IVC.BytePipeline.BlockMap
