import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockFold

/-! # Calling a byte program on fixed-width records while retaining their framed encoding -/

namespace ProtogaLattice.Protocols.IVC.BytePipeline.RetainByteRecords

open Turing ByteSubroutine BlockMap

variable {K L V : Type} [DecidableEq K]
abbrev Op (K L V : Type) := Code (Slots K) (BlockMap.Labels L) (St V)

def frame (blocks : List (List UInt8)) := blocks.flatMap (fun bs => 1 :: bs) ++ [0]

private def duplicate (a : Program K L V) : ℕ → Op K L V → Op K L V
  | 0,k => k
  | n+1,k => .pop tmp (fun _ b => .inr b) (.push (.inl a.io) received (.push io received (duplicate a n k)))

private def jump (l : BlockMap.Labels L) : Op K L V := .load (fun _ => .inr none) (.goto fun _ => l)

def program (a : Program K L V) (header width result : ℕ) : Program (Slots K) (BlockMap.Labels L) (St V) where
  io := io
  main := main
  init := .inr none
  code
    | .inl l => (call a).code (a.code l)
    | .inr 0 => move io acc header (jump read)
    | .inr 1 => .pop io (fun _ b => .inr b) (.branch (fun v => received v == 1)
      (move io tmp width (jump read)) (.push io (fun _ => 0) (jump drain)))
    | .inr 2 => move (.inl a.io) tmp result (move tmp io result (.load (fun _ => .inr none) .halt))
    | .inr 3 => .peek tmp (fun _ b => .inr b) (.branch present
      (duplicate a width (.push io (fun _ => 1) (jump drain)))
      (move acc (.inl a.io) header (.load (fun _ => .inl a.init) (.goto fun _ => .inl a.main))))

private theorem duplicate_run (a : Program K L V) (xs rest l i o : List UInt8) (v : St V) (k : Op K L V)
    (ignore : ∀ u w s, TM2.stepAux k u s = TM2.stepAux k w s) :
    TM2.stepAux (duplicate a xs.length k) v (mem a l i (xs++rest) o) =
      TM2.stepAux k v (mem a (xs.reverse++l) (xs.reverse++i) rest o) := by
  induction xs generalizing l i v with
  | nil => rfl
  | cons b xs ih =>
    simp only [List.length_cons,duplicate,TM2.stepAux,List.cons_append,put_tmp,put_local,put_io]
    simp only [mem,List.head?_cons,List.tail_cons,received,Sum.elim_inr,Option.getD_some] at *
    rw [ih,ignore (.inr (some b)) v]
    simp

variable [Fintype K] [Fintype L] [Fintype V]

private abbrev cfg (a : Program K L V) (h w z : ℕ) (label : BlockMap.Labels L) (v : St V)
    (l i s o : List UInt8) : (program a h w z).tm.Cfg := ⟨some label,v,mem a l i s o⟩

private theorem collect (a : Program K L V) (h w z : ℕ) (bs : List (List UInt8))
    (width : ∀ b ∈ bs, b.length=w) (suffix saved header : List UInt8) :
    Runs (program a h w z).tm (cfg a h w z read (.inr none) [] (frame bs ++ suffix) saved header)
      (cfg a h w z drain (.inr none) [] (0::suffix) (bs.flatten.reverse++saved) header) (bs.length+1) := by
  induction bs generalizing saved with
  | nil =>
    apply runs_step
    change some (⟨some drain,.inr none,Function.update (Function.update (mem a [] (0::suffix) saved header)
      io suffix) io ((0 : UInt8)::suffix)⟩ : (program a h w z).tm.Cfg) = _
    erw [put_io,put_io]; rfl
  | cons b bs ih =>
    have step : (program a h w z).tm.step
        (cfg a h w z read (.inr none) [] (1::(b++(frame bs++suffix))) saved header) =
          some (cfg a h w z read (.inr none) [] (frame bs++suffix) (b.reverse++saved) header) := by
      apply congrArg some
      change TM2.stepAux (move io tmp w (jump read)) (.inr (some 1))
        (Function.update (mem a [] (1::(b++(frame bs++suffix))) saved header) io (b++(frame bs++suffix))) = _
      rw [put_io,← width b (.head _),move_bytes io tmp (by simp [io,tmp]) b (frame bs++suffix) _ rfl _ _ (fun _ _ _ => rfl),put_io,put_tmp]
      rfl
    have joined := runs_join (runs_step step) (ih (fun s hs => width s (.tail _ hs)) (b.reverse++saved))
    simpa only [frame,List.flatMap_cons,List.cons_append,List.append_assoc,List.flatten_cons,List.reverse_append,
      List.length_cons,Nat.one_add] using joined

private theorem restore (a : Program K L V) (h w z : ℕ) (bs : List (List UInt8))
    (width : ∀ b ∈ bs, b.length=w) (pos : 0<w) (suffix localBytes header : List UInt8) :
    Runs (program a h w z).tm
      (cfg a h w z drain (.inr none) localBytes suffix (bs.flatten) header)
      (cfg a h w z drain (.inr none) (bs.flatten.reverse++localBytes)
        ((bs.map (fun b => 1::b.reverse)).reverse.flatten++suffix) [] header) bs.length := by
  induction bs generalizing localBytes suffix with
  | nil => rfl
  | cons b bs ih =>
    have nonempty : (b++bs.flatten).head?.isSome = true := by
      have len := width b (.head _); cases b <;> simp_all
    have step : (program a h w z).tm.step
        (cfg a h w z drain (.inr none) localBytes suffix (b++bs.flatten) header) =
        some (cfg a h w z drain (.inr none) (b.reverse++localBytes) (1::(b.reverse++suffix)) bs.flatten header) := by
      apply congrArg some
      change TM2.stepAux ((program a h w z).code drain) _ _ = _
      simp only [program,TM2.stepAux,mem,present,Sum.elim_inr,nonempty,Bool.cond_true]
      rw [← width b (.head _),duplicate_run _ b bs.flatten localBytes suffix header _ _ (fun _ _ _ => rfl)]
      change TM2.stepAux (jump drain) (.inr (b++bs.flatten).head?) (Function.update (mem a (b.reverse++localBytes) (b.reverse++suffix) bs.flatten header) io (1::(b.reverse++suffix))) = _
      rw [put_io]; rfl
    have joined := runs_join (runs_step step) (ih (fun s hs => width s (.tail _ hs))
      (1::(b.reverse++suffix)) (b.reverse++localBytes))
    simpa only [List.flatten_cons,List.reverse_append,List.map_cons,List.reverse_cons,List.flatten_append,
      List.flatten_nil,List.nil_append,List.append_assoc,List.cons_append,List.length_cons,Nat.one_add] using joined

theorem run (a : Program K L V) (header out suffix : List UInt8) (bs : List (List UInt8)) {w t : ℕ}
    (width : ∀ b ∈ bs, b.length = w) (pos : 0 < w)
    (localRun : Nonempty (TM2OutputsInTime a.tm (header++bs.flatten) (some out) t)) :
    Nonempty (TM2OutputsInTime (program a header.length w out.length).tm
      (header++(frame bs++suffix)) (some (out++(frame bs++suffix))) (t+2*bs.length+4)) := by
  let P := program a header.length w out.length
  let data := frame bs ++ suffix
  have init : initList P.tm (header++data) = cfg a header.length w out.length main (.inr none) [] (header++data) [] [] := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (b|u)
    · simp [mem,Program.tm,P,program,io]
    · cases b <;> rfl
    · rfl
  have start : P.tm.step (initList P.tm (header++data)) =
      some (cfg a header.length w out.length read (.inr none) [] data [] header.reverse) := by
    rw [init]; apply congrArg some
    change TM2.stepAux (move io acc header.length (jump read)) _ _ = _
    erw [move_bytes io acc (by simp [io,acc]) header data (mem a [] (header++data) [] []) rfl (.inr none) (jump (K:=K) (V:=V) (read (L:=L))) (fun _ _ _ => rfl),put_io,put_acc]
    change cfg a header.length w out.length read (.inr none) [] data [] (header.reverse++[]) = _
    rw [List.append_nil]
  have forward := collect a header.length w out.length bs width suffix [] header.reverse
  let back := bs.reverse.map List.reverse
  have widths (b) (hb : b ∈ back) : b.length = w := by
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hb
    exact List.length_reverse.trans (width y (List.mem_reverse.mp hy))
  have undo := restore a header.length w out.length back widths pos (0::suffix) [] header.reverse
  have backEq : back.flatten = bs.flatten.reverse := by simp [back,List.reverse_flatten,List.map_reverse]
  have frameEq : (back.map (fun b => (1:UInt8)::b.reverse)).reverse.flatten ++ (0::suffix) = data := by
    simp [back,List.map_reverse,List.map_map,Function.comp_def,data,frame,List.flatMap_def]
  rw [backEq,List.reverse_reverse,List.append_nil,frameEq] at undo
  have enter : P.tm.step (cfg a header.length w out.length drain (.inr none) bs.flatten data [] header.reverse) =
      some (cfg a header.length w out.length (.inl a.main) (.inl a.init) (header++bs.flatten) data [] []) := by
    apply congrArg some
    let enterCode : Op K L V := .load (fun _ => .inl a.init) (.goto fun _ => .inl a.main)
    change TM2.stepAux (move acc (.inl a.io) header.length enterCode)
      (.inr none) (mem a bs.flatten data [] header.reverse) = _
    have step := move_bytes acc (.inl a.io) (by simp [acc]) header.reverse []
      (mem a bs.flatten data [] header.reverse) (by simp [mem]) (.inr none) enterCode (fun _ _ _ => rfl)
    rw [List.length_reverse,put_acc,put_local,List.reverse_reverse] at step
    refine step.trans ?_
    simp [mem,enterCode,TM2.stepAux]; rfl
  obtain ⟨r⟩ := localRun
  have body := (call a).run (mem a [] data [] []) a.code P.code (fun _ => rfl) r.steps r.evals_in_steps
  erw [BlockMap.local_start a w out.length,BlockMap.local_end a w out.length] at body
  have finish : P.tm.step (cfg a header.length w out.length doneBlock (.inl a.init) out data [] []) =
      some (haltList P.tm (out++data)) := by
    apply congrArg some
    refine (BlockFold.unload_bytes a out data (.inl a.init)).trans ?_
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (b|u)
    · simp [mem,P,program,Program.tm,io]
    · cases b <;> simp [mem,P,program,Program.tm,io]; rfl
    · rfl
  simp only [List.append_nil] at forward
  change Runs P.tm _ _ r.steps at body
  refine ⟨{steps := _,evals_in_steps := runs_join (runs_join (runs_join (runs_join (runs_join
    (runs_step start) forward) undo) (runs_step enter)) body) (runs_step finish),steps_le_m := ?_}⟩
  have := r.steps_le_m
  simp only [back,List.length_map,List.length_reverse]
  omega

theorem control (a : Program K L V) (h w z : ℕ) :
    controlSize (program a h w z).tm = controlSize a.tm + 4*h + 5*w + 4*z + 1050 := by
  let P := program a h w z
  have localSize (l : L) : statementSize P.tm (P.code (.inl l)) = statementSize a.tm (a.code l) :=
    call_size a P (call a) _
  have dupSize (n : ℕ) (k : Op K L V) :
      statementSize P.tm (duplicate a n k) = 3*n+statementSize P.tm k := by
    induction n with
    | zero => simp [duplicate]
    | succ n ih =>
      change 1+(1+(1+statementSize P.tm (duplicate a n k))) = _
      rw [ih]; omega
  have extra : (∑ l : Fin 4, statementSize P.tm (P.code (.inr l))) = 4*h+5*w+4*z+18 := by
    rw [Fin.sum_univ_four]
    change statementSize P.tm (move io acc h _) + (1+(1+statementSize P.tm (move io tmp w _) + 3)) +
      statementSize P.tm (move (.inl a.io) tmp z _) +
      (1+(1+statementSize P.tm (duplicate a w _) + statementSize P.tm (move acc (.inl a.io) h _))) = _
    erw [move_size P,move_size P,move_size P,move_size P,dupSize,move_size P]
    change 2*h+2+(1+(1+(2*w+2)+3))+(2*z+(2*z+2))+(1+(1+(3*w+3)+(2*h+2))) = _
    omega
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,
      fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [program_control,program_control]
  change Fintype.card (St V) + Fintype.card (BlockMap.Labels L) + 257*Fintype.card (Slots K) +
    (∑ l : BlockMap.Labels L, statementSize P.tm (P.code l)) = _
  simp only [BlockMap.Labels,St,TransferState,Slots,Fintype.card_sum,Fintype.card_option,Fintype.card_bool,
    Fintype.card_unit,Fintype.card_fin,bytes,Fintype.sum_sum_type,localSize,extra]
  omega

end ProtogaLattice.Protocols.IVC.BytePipeline.RetainByteRecords
