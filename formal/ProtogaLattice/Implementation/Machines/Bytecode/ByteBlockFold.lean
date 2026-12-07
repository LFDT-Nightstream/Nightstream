import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap

/-!
# Iterating a finite byte routine over fixed-width blocks with a persistent accumulator
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline.BlockFold

open Turing ByteSubroutine
open BlockMap (Slots St io tmp call mem put_io put_tmp put_local move_ignore Runs runs_step runs_join)

variable {K L V : Type} [DecidableEq K]

abbrev entry : BlockMap.Labels L := .inr 0
abbrev read : BlockMap.Labels L := .inr 1
abbrev loop : BlockMap.Labels L := .inr 2
abbrev finish : BlockMap.Labels L := .inr 3

def loadBytes (a : Program K L V) (n : ℕ) (v : St V) (l : BlockMap.Labels L) : Code (Slots K) (BlockMap.Labels L) (St V) :=
  move io tmp n (move tmp (.inl a.io) n (.load (fun _ => v) (.goto (fun _ => l))))

def program (a : Program K L V) (w z : ℕ) : Program (Slots K) (BlockMap.Labels L) (St V) where
  io := io
  main := entry
  init := .inr none
  code
    | .inl l => (call a).code (a.code l)
    | .inr 0 => loadBytes a z (.inr none) loop
    | .inr 1 => loadBytes a w (.inl a.init) (.inl a.main)
    | .inr 2 => .peek io (fun _ x => .inr x) (.branch BlockMap.present (.goto fun _ => read) (.goto fun _ => finish))
    | .inr 3 => move (.inl a.io) tmp z (move tmp io z (.load (fun _ => .inr none) .halt))

variable [Fintype K] [Fintype L] [Fintype V]

def cfg (a : Program K L V) (w z : ℕ) (l : BlockMap.Labels L) (v : St V) (state xs : List UInt8) :
    (program a w z).tm.Cfg := ⟨some l,v,mem a state xs [] []⟩

omit [Fintype K] [Fintype L] [Fintype V] in
theorem load_bytes (a : Program K L V) (xs tail state : List UInt8) (v reg : St V) (l : BlockMap.Labels L) :
    TM2.stepAux (loadBytes a xs.length reg l) v (mem a state (xs++tail) [] []) =
      ⟨some l,reg,mem a (xs++state) tail [] []⟩ := by
  let endCode : Code (Slots K) (BlockMap.Labels L) (St V) := .load (fun _ => reg) (.goto (fun _ => l))
  have ignore : ∀ u v st, TM2.stepAux endCode u st = TM2.stepAux endCode v st := fun _ _ _ => rfl
  unfold loadBytes
  rw [move_bytes io tmp (by simp [io,tmp]) xs tail _ rfl _ _ (move_ignore _ _ _ _ ignore),put_io,put_tmp]
  change TM2.stepAux (move tmp (.inl a.io) xs.length endCode) v (mem a state tail (xs.reverse++[]) []) = _
  rw [List.append_nil,← List.length_reverse (as:=xs),move_bytes tmp (.inl a.io) (by simp [tmp]) xs.reverse [] _
    (by simp [mem]) _ endCode ignore,put_tmp,put_local,List.reverse_reverse]
  simp [mem,endCode,TM2.stepAux]

omit [Fintype K] [Fintype L] [Fintype V] in
theorem unload_bytes (a : Program K L V) (xs tail : List UInt8) (v : St V) :
    TM2.stepAux (move (.inl a.io) tmp xs.length (move tmp io xs.length
      (.load (fun _ => .inr none) (.halt : Code _ (BlockMap.Labels L) _)))) v (mem a xs tail [] []) =
      ⟨none,.inr none,mem a [] (xs++tail) [] []⟩ := by
  let endCode : Code (Slots K) (BlockMap.Labels L) (St V) := .load (fun _ => .inr none) .halt
  have ignore : ∀ u v st, TM2.stepAux endCode u st = TM2.stepAux endCode v st := fun _ _ _ => rfl
  change TM2.stepAux (move (.inl a.io) tmp xs.length (move tmp io xs.length endCode)) v (mem a xs tail [] []) = _
  rw [move_bytes (.inl a.io) tmp (by simp [tmp]) xs [] _ (by simp [mem]) _ _ (move_ignore _ _ _ _ ignore),put_local,put_tmp]
  change TM2.stepAux (move tmp io xs.length endCode) v (mem a [] tail (xs.reverse++[]) []) = _
  rw [List.append_nil,← List.length_reverse (as:=xs),move_bytes tmp io (by simp [io,tmp]) xs.reverse [] _
    (by simp [mem]) _ endCode ignore,put_tmp,put_io,List.reverse_reverse]
  simp [mem,endCode,TM2.stepAux]

theorem unload (a : Program K L V) (xs : List UInt8) (w : ℕ) :
    (program a w xs.length).tm.step (cfg a w xs.length finish (.inr none) xs []) =
      some (haltList (program a w xs.length).tm xs) := by
  apply congrArg some
  change TM2.stepAux (move (.inl a.io) tmp xs.length (move tmp io xs.length _)) (.inr none) (mem a xs [] [] []) = _
  refine (unload_bytes a xs [] (.inr none)).trans ?_
  rw [List.append_nil]
  apply congrArg (TM2.Cfg.mk _ _)
  funext j; rcases j with k | (b|u)
  · simp [mem,program,Program.tm,io]
  · cases b <;> simp [mem,program,Program.tm,io]; rfl
  · rfl

theorem local_start (a : Program K L V) (w z : ℕ) (input tail : List UInt8) :
    (call a).config (mem a [] tail [] []) (initList a.tm input) = cfg a w z (.inl a.main) (.inl a.init) input tail :=
  BlockMap.local_start a w z input tail []

theorem local_end (a : Program K L V) (w z : ℕ) (output tail : List UInt8) :
    (call a).config (mem a [] tail [] []) (haltList a.tm output) = cfg a w z loop (.inl a.init) output tail :=
  BlockMap.local_end a w z output tail []

theorem one (a : Program K L V) {w z t : ℕ} (block state out tail : List UInt8) (v : St V)
    (len : block.length=w) (pos : 0<w)
    (run : Nonempty (TM2OutputsInTime a.tm (block++state) (some out) t)) :
    ∃ n ≤ t+2, Runs (program a w z).tm (cfg a w z loop v state (block++tail)) (cfg a w z loop (.inl a.init) out tail) n := by
  subst w
  obtain ⟨r⟩ := run
  have body := (call a).run (mem a [] tail [] []) a.code (program a block.length z).code (fun _ => rfl) r.steps r.evals_in_steps
  erw [local_start a block.length z,local_end a block.length z] at body
  cases block with
  | nil => simp at pos
  | cons b bs =>
    let p := program a (b::bs).length z
    have first : p.tm.step (cfg a (b::bs).length z loop v state ((b::bs)++tail)) =
        some (cfg a (b::bs).length z read (.inr (some b)) state ((b::bs)++tail)) := rfl
    have second := congrArg some (load_bytes a (b::bs) tail state (.inr (some b)) (.inl a.init) (.inl a.main))
    refine ⟨1+1+r.steps,by have := r.steps_le_m; omega,?_⟩
    exact runs_join (runs_join (runs_step first) (runs_step second)) body

theorem iterate {α β : Type} (a : Program K L V) (w z t : ℕ) (bin : α → List UInt8) (enc : β → List UInt8)
    (f : β → α → β) (width : ∀ x, (bin x).length=w) (pos : 0<w)
    (each : ∀ (b : β) (x : α), Nonempty (TM2OutputsInTime a.tm (bin x ++ enc b) (some (enc (f b x))) t))
    (xs : List α) (b : β) (v : St V) :
    ∃ n ≤ xs.length*(t+2), ∃ u, Runs (program a w z).tm (cfg a w z loop v (enc b) (xs.flatMap bin))
      (cfg a w z loop u (enc (xs.foldl f b)) []) n := by
  induction xs generalizing b v with
  | nil => exact ⟨0,by simp,v,rfl⟩
  | cons x xs ih =>
    obtain ⟨p,hp,run⟩ := one (z:=z) a (bin x) (enc b) (enc (f b x)) (xs.flatMap bin) v (width x) pos (each b x)
    obtain ⟨q,hq,u,rest⟩ := ih (f b x) (.inl a.init)
    exact ⟨p+q,by simp only [List.length_cons,Nat.succ_mul]; omega,u,runs_join run rest⟩

theorem fold_time {α β : Type} (a : Program K L V) (w z t : ℕ) (bin : α → List UInt8) (enc : β → List UInt8)
    (f : β → α → β) (width : ∀ x, (bin x).length=w) (pos : 0<w) (size : ∀ b, (enc b).length=z)
    (each : ∀ (b : β) (x : α), Nonempty (TM2OutputsInTime a.tm (bin x ++ enc b) (some (enc (f b x))) t))
    (xs : List α) (b : β) : Nonempty (TM2OutputsInTime (program a w z).tm (enc b ++ xs.flatMap bin)
      (some (enc (xs.foldl f b))) (xs.length*(t+2)+3)) := by
  obtain ⟨p,time,v,body⟩ := iterate a w z t bin enc f width pos each xs b (.inr none)
  have init : initList (program a w z).tm (enc b ++ xs.flatMap bin) = cfg a w z entry (.inr none) [] (enc b ++ xs.flatMap bin) := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (u|v)
    · simp [mem,Program.tm,program,io]
    · cases u <;> rfl
    · rfl
  have start := load_bytes a (enc b) (xs.flatMap bin) [] (.inr none) (.inr none) loop
  rw [size,List.append_nil] at start
  have first : (program a w z).tm.step (cfg a w z entry (.inr none) [] (enc b ++ xs.flatMap bin)) =
      some (cfg a w z loop (.inr none) (enc b) (xs.flatMap bin)) := congrArg some start
  have last : (program a w z).tm.step (cfg a w z loop v (enc (xs.foldl f b)) []) =
      some (cfg a w z finish (.inr none) (enc (xs.foldl f b)) []) := rfl
  have done := unload a (enc (xs.foldl f b)) w
  rw [size] at done
  refine ⟨{steps:=1+p+1+1,steps_le_m:=by omega,evals_in_steps:=?_}⟩
  rw [init]
  exact runs_join (runs_join (runs_join (runs_step first) body) (runs_step last)) (runs_step done)

theorem control (a : Program K L V) (w z : ℕ) :
    controlSize (program a w z).tm = controlSize a.tm + 4*w + 8*z + 1042 := by
  let P := program a w z
  have localSize (l : L) : statementSize P.tm (P.code (.inl l)) = statementSize a.tm (a.code l) :=
    call_size a P (call a) _
  have staged (n : ℕ) (v : St V) (l : BlockMap.Labels L) :
      statementSize P.tm (loadBytes a n v l) = 4*n+2 := by
    unfold loadBytes
    erw [move_size P,move_size P]
    change 2*n+(2*n+2) = _; omega
  have endSize : statementSize P.tm (P.code finish) = 4*z+2 := by
    change statementSize P.tm (move (.inl a.io) tmp z (move tmp io z _)) = _
    erw [move_size P,move_size P]
    change 2*z+(2*z+2) = _; omega
  have rest : (∑ l : Fin 4, statementSize P.tm (P.code (.inr l))) = 4*w+8*z+10 := by
    rw [Fin.sum_univ_four]
    change statementSize P.tm (loadBytes a z _ _) + statementSize P.tm (loadBytes a w _ _) + 4 + statementSize P.tm (P.code finish) = _
    rw [staged,staged,endSize]; omega
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [program_control,program_control]
  change Fintype.card (St V) + Fintype.card (BlockMap.Labels L) + 257*Fintype.card (Slots K) +
    (∑ l : BlockMap.Labels L, statementSize P.tm (P.code l)) = _
  simp only [BlockMap.Labels,St,TransferState,Slots,Fintype.card_sum,Fintype.card_option,Fintype.card_bool,
    Fintype.card_unit,Fintype.card_fin,bytes,Fintype.sum_sum_type,localSize,rest]
  omega

theorem feasible {α β ι : Type} {c t w z n : ℕ} (bin : α → List UInt8) (enc : β → List UInt8)
    (f : β → α → β) (each : Feasible c t (fun p : α × β => bin p.1 ++ enc p.2) (fun p => enc (f p.2 p.1)))
    (width : ∀ a, (bin a).length=w) (pos : 0<w) (size : ∀ b, (enc b).length=z)
    (initial : ι → β) (items : ι → List α) (count : ∀ i, (items i).length=n) :
    Feasible (c+4*w+8*z+1042) (n*(t+2)+3) (fun i => enc (initial i) ++ (items i).flatMap bin)
      (fun i => enc ((items i).foldl f (initial i))) := by
  obtain ⟨a,bound,run⟩ := each
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨program a.program w z⟩,?_,fun i => ?_⟩
  · change controlSize (program a.program w z).tm ≤ _
    rw [control]; change controlSize a.program.tm ≤ c at bound; omega
  have h := fold_time a.program w z t bin enc f width pos size (fun b x => run (x,b)) (items i) (initial i)
  rw [count] at h; exact h

end ProtogaLattice.Protocols.IVC.BytePipeline.BlockFold
