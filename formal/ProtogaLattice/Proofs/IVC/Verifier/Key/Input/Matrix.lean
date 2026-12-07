import ProtogaLattice.Proofs.IVC.Verifier.Key.Seeded.Matrix

/-!
# Preparing the DR-011 matrix from the full v1 application and seed encoding
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyInputMatrix

open Protocols.IVC BytePipeline ByteSubroutine Turing

abbrev State := TransferState Unit

def reader : Program Bool (Fin 3) State where
  io := false
  main := 0
  init := .inr none
  code
    | 0 => move false true 32 (.load (fun _ => .inr none) (.goto fun _ => 1))
    | 1 => .pop false (fun _ c => .inr c) (.branch (Sum.elim (fun _ => false) Option.isSome)
        (.goto fun _ => 1) (.goto fun _ => 2))
    | 2 => move true false 32 (.load (fun _ => .inr none) .halt)

def pair (s r : List UInt8) (k : Bool) := bif k then r else s

def cfg (l : Fin 3) (v : State) (xs saved : List UInt8) : reader.tm.Cfg := ⟨some l,v,pair xs saved⟩

theorem set_true (x y z : List UInt8) : Function.update (pair x y) true z = pair x z := by
  funext b; cases b <;> rfl

theorem set_false (x y z : List UInt8) : Function.update (pair x y) false z = pair z y := by
  funext b; cases b <;> rfl

theorem extract (key : List UInt8) (width : key.length=32) (tail : List UInt8) :
    reader.tm.step (initList reader.tm (key++tail)) = some (cfg 1 (.inr none) tail key.reverse) := by
  have st : (initList reader.tm (key++tail)).stk = pair (key++tail) [] := by
    funext k; cases k <;> rfl
  change some (TM2.stepAux (move false true 32 (.load (fun _ => .inr none) (.goto fun _ => (1 : Fin 3)))) (.inr none) (initList reader.tm (key++tail)).stk) = _
  erw [st,← width,move_bytes false true (by decide) key tail _ rfl _ _ (fun _ _ _ => rfl),set_false,set_true]
  simp only [pair,Bool.cond_true,List.append_nil]; rfl

theorem remaining (v : State) (input seed : List UInt8) (width : seed.length=32) :
    BlockMap.Runs reader.tm (cfg 1 v input seed.reverse) (haltList reader.tm seed) (input.length+2) := by
  induction input generalizing v with
  | nil =>
    have start : reader.tm.step (cfg 1 v [] seed.reverse) = some (cfg 2 (.inr none) [] seed.reverse) := by
      change some (⟨some (2 : Fin 3),.inr none,Function.update (pair [] seed.reverse) false []⟩ : reader.tm.Cfg) = _
      erw [set_false]; rfl
    have last : reader.tm.step (cfg 2 (.inr none) [] seed.reverse) = some (haltList reader.tm seed) := by
      change some (TM2.stepAux (move true false 32 (.load (fun _ => .inr none) .halt)) (.inr none) (pair [] seed.reverse)) = _
      rw [show 32 = seed.reverse.length by simpa using width.symm,
        move_bytes true false (by decide) seed.reverse [] _ (by simp [pair]) _ _ (fun _ _ _ => rfl),set_true,set_false]
      simp only [List.reverse_reverse,List.append_nil,pair,Bool.cond_false]
      apply congrArg some; apply congrArg (TM2.Cfg.mk none (Sum.inr (α := Unit) (none : Option UInt8)))
      funext b; cases b <;> rfl
    have joined := BlockMap.runs_join (BlockMap.runs_step start) (BlockMap.runs_step last)
    exact joined
  | cons b bs ih =>
    have step : reader.tm.step (cfg 1 v (b::bs) seed.reverse) = some (cfg 1 (.inr (some b)) bs seed.reverse) := by
      change some (⟨some (1 : Fin 3),.inr (some b),Function.update (pair (b::bs) seed.reverse) false bs⟩ : reader.tm.Cfg) = _
      erw [set_false]; rfl
    simpa only [List.length_cons,Nat.one_add] using BlockMap.runs_join (BlockMap.runs_step step) (ih (.inr (some b)))

theorem reader_time (s : KeyInput) :
    Nonempty (TM2OutputsInTime reader.tm s.bytes (some (List.ofFn s.seed)) (s.bytes.length+3)) := by
  let key := List.ofFn s.seed
  let tail := s.bytes.drop 32
  have h : key ++ tail = s.bytes := by
    change _ ++ (List.drop 32 (_ ++ _)) = _
    rw [List.drop_left' (show key.length = 32 from List.length_ofFn)]; rfl
  have full := BlockMap.runs_join (BlockMap.runs_step (extract key List.length_ofFn tail))
    (remaining (.inr none) tail key List.length_ofFn)
  rw [h] at full
  exact ⟨{steps := _,evals_in_steps := full,steps_le_m := by simp only [tail,List.length_drop]; omega}⟩

theorem reader_cost : controlSize reader.tm = 911 := by
  rw [program_control]
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  simp only [State,TransferState,Fintype.card_sum,Fintype.card_option,Fintype.card_bool,Fintype.card_unit,
    Fintype.card_fin,bytes,Fin.sum_univ_three]
  decide

theorem prepared_matrix_from_input :
    computesWithin 796008043 KeyInput.bytes (fun s => s.keyBytes.drop (KeySampler.keyStart s))
      (fun s => s.bytes.length+11613503498) := by
  obtain ⟨r,hc,hr⟩ := SeededKeyMatrix.matrix
  let := r.kDec
  let := r.kFin
  let := r.lFin
  let := r.vFin
  let P := thenRun reader r.program
  have bound : controlSize P.tm ≤ 911 + 796007126 + 6 :=
    (thenRun_control reader r.program).trans (Nat.add_le_add_right (Nat.add_le_add reader_cost.le hc) 6)
  refine ⟨⟨P.tm,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),bound,fun s => ?_⟩
  have combined := thenRun_time reader r.program s.bytes (List.ofFn s.seed) (SeededKeyMatrix.matrixBytes s)
    (s.bytes.length+3) 11613503493 (reader_time s) (hr s)
  have suffix : s.keyBytes.drop (KeySampler.keyStart s) = SeededKeyMatrix.matrixBytes s := List.drop_left
  let result (x y : List UInt8) := Nonempty (TM2OutputsInTime P.tm x (some y) (s.bytes.length+11613503498))
  change result (s.bytes.map id) ((s.keyBytes.drop (KeySampler.keyStart s)).map id)
  apply Eq.mpr (congrArg₂ result (List.map_id _) ((List.map_id _).trans suffix))
  rw [show s.bytes.length+3+11613503493+2 = s.bytes.length+11613503498 by omega] at combined
  exact combined

end ProtogaLattice.Exec.IVC.LaneCost.KeyInputMatrix
