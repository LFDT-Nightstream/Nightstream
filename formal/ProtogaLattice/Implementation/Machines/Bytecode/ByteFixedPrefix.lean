import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockFold

/-!
# Transforming one fixed-size prefix while preserving an arbitrary byte suffix
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline.FixedPrefix

open Turing ByteSubroutine
open BlockMap (Slots St io tmp mem call runs_join runs_step)

variable {K L V : Type} [DecidableEq K]

def program (a : Program K L V) (w z : ℕ) : Program (Slots K) (BlockMap.Labels L) (St V) where
  io := io
  main := BlockFold.entry
  init := .inr none
  code
    | .inl l => (call a).code (a.code l)
    | .inr 0 => BlockFold.loadBytes a w (.inl a.init) (.inl a.main)
    | .inr 2 => move (.inl a.io) tmp z (move tmp io z (.load (fun _ => .inr none) .halt))
    | .inr _ => .halt

variable [Fintype K] [Fintype L] [Fintype V]

theorem time (a : Program K L V) (x y tail : List UInt8) (t : ℕ) (h : Nonempty (TM2OutputsInTime a.tm x (some y) t)) :
    Nonempty (TM2OutputsInTime (program a x.length y.length).tm (x++tail) (some (y++tail)) (t+2)) := by
  let P := program a x.length y.length
  let cfg (l : BlockMap.Labels L) (v : St V) (localBytes xs : List UInt8) : P.tm.Cfg := ⟨some l,v,mem a localBytes xs [] []⟩
  have init : initList P.tm (x++tail) = cfg BlockFold.entry (.inr none) [] (x++tail) := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (b|u)
    · simp [mem,Program.tm,P,program,io]
    · cases b <;> rfl
    · rfl
  have first := BlockFold.load_bytes a x tail [] (.inr none) (.inl a.init) (.inl a.main)
  rw [List.append_nil] at first
  have enter : P.tm.step (cfg BlockFold.entry (.inr none) [] (x++tail)) = some (cfg (.inl a.main) (.inl a.init) x tail) := congrArg some first
  have last : P.tm.step (cfg BlockFold.loop (.inl a.init) y tail) = some (haltList P.tm (y++tail)) := by
    apply congrArg some
    change TM2.stepAux (move (.inl a.io) tmp y.length (move tmp io y.length _)) (.inl a.init) (mem a y tail [] []) = _
    refine (BlockFold.unload_bytes a y tail (.inl a.init)).trans ?_
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (b|u)
    · simp [mem,Program.tm,P,program,io]
    · cases b <;> simp [mem,Program.tm,P,program,io]; rfl
    · rfl
  obtain ⟨r⟩ := h
  have body := (call a).run (mem a [] tail [] []) a.code P.code (fun _ => rfl) r.steps r.evals_in_steps
  erw [BlockFold.local_start a x.length y.length,BlockFold.local_end a x.length y.length] at body
  refine ⟨{steps:=1+r.steps+1,steps_le_m:=by have := r.steps_le_m; omega,evals_in_steps:=?_}⟩
  rw [init]; exact runs_join (runs_join (runs_step enter) body) (runs_step last)

theorem control (a : Program K L V) (w z : ℕ) :
    controlSize (program a w z).tm = controlSize a.tm + 4*w + 4*z + 1038 := by
  let P := program a w z
  have localSize (l : L) : statementSize P.tm (P.code (.inl l)) = statementSize a.tm (a.code l) := call_size a P (call a) _
  have load : statementSize P.tm (P.code BlockFold.entry) = 4*w+2 := by
    change statementSize P.tm (move io tmp w (move tmp (.inl a.io) w _)) = _
    erw [move_size P,move_size P]; change 2*w+(2*w+2)=_; omega
  have release : statementSize P.tm (P.code BlockFold.loop) = 4*z+2 := by
    change statementSize P.tm (move (.inl a.io) tmp z (move tmp io z _)) = _
    erw [move_size P,move_size P]; change 2*z+(2*z+2)=_; omega
  have rest : (∑ l : Fin 4, statementSize P.tm (P.code (.inr l))) = 4*w+4*z+6 := by
    rw [Fin.sum_univ_four]
    change statementSize P.tm (P.code BlockFold.entry) + 1 + statementSize P.tm (P.code BlockFold.loop) + 1 = _
    rw [load,release]; omega
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [program_control,program_control]
  change Fintype.card (St V) + Fintype.card (BlockMap.Labels L) + 257*Fintype.card (Slots K) + (∑ l : BlockMap.Labels L, statementSize P.tm (P.code l)) = _
  simp only [BlockMap.Labels,St,TransferState,Slots,Fintype.card_sum,Fintype.card_option,Fintype.card_bool,Fintype.card_unit,Fintype.card_fin,bytes,Fintype.sum_sum_type,localSize,rest]
  omega

theorem feasible {α : Type} {c t w z : ℕ} {src dst : α → List UInt8} (h : Feasible c t src dst)
    (width : ∀ a, (src a).length=w) (size : ∀ a, (dst a).length=z) (tail : α → List UInt8) :
    Feasible (c+4*w+4*z+1038) (t+2) (fun a => src a ++ tail a) (fun a => dst a ++ tail a) := by
  obtain ⟨a,bound,run⟩ := h
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨program a.program w z⟩,?_,fun x => ?_⟩
  · change controlSize (program a.program w z).tm ≤ _
    rw [control]; change controlSize a.program.tm ≤ c at bound; omega
  have r := time a.program (src x) (dst x) (tail x) t (run x)
  rw [width,size] at r; exact r

end ProtogaLattice.Protocols.IVC.BytePipeline.FixedPrefix
