import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup

/-! # Consuming the next fresh Module-SIS reply behind retained cache records -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh

open Turing Protocols.IVC BytePipeline ByteSubroutine
open BlockMap (Runs runs_step runs_join mem put_io put_tmp put_acc io tmp acc present)
open IdealDR011 AdaptiveFoldGame.KeyOracleByteCache
open KeyOracleRawMachine (serialize)
open KeyOracleCacheLookup (rawWidth entryWidth)

abbrev Slot := BlockMap.Slots Unit
abbrev Reg := TransferState Unit
abbrev Op := Code Slot (Fin 4) Reg

private def jump (l : Fin 4) : Op := .load (fun _ => .inr none) (.goto fun _ => l)
private def halt : Op := .load (fun _ => .inr none) .halt
private def mark (b : UInt8) : Op → Op := .push io (fun _ => b)
private def shell : Program Unit Unit Unit := ⟨(),(),(),fun _ => .halt⟩

def machine : Program Slot (Fin 4) Reg where
  io := io
  main := 0
  init := .inr none
  code
    | 0 => .pop io (fun _ b => .inr b) (.branch (fun v => received v == 1)
      (move io tmp 757 (jump 0)) (jump 1))
    | 1 => .pop io (fun _ b => .inr b) (.branch (fun v => received v == 1)
      (move io acc 672 (mark 0 (jump 2))) (mark 0 (mark 0 (jump 2))))
    | 2 => .peek tmp (fun _ b => .inr b) (.branch present
      (move tmp io 757 (mark 1 (jump 2))) (jump 3))
    | 3 => .peek acc (fun _ b => .inr b) (.branch present
      (move acc io 672 (mark 1 halt)) (mark 0 halt))

private abbrev cfg (l : Fin 4) (xs rev raw : List UInt8) : machine.tm.Cfg :=
  ⟨some l,.inr none,mem shell [] xs rev raw⟩

def freshBytes (fresh : List Stream) := RetainByteRecords.frame (fresh.map serialize)
def packet : List Stream → List UInt8
  | [] => [0]
  | r::_ => 1::serialize r

attribute [local irreducible] move

private theorem collect (rs : Records) (tail saved : List UInt8) :
    Runs machine.tm (cfg 0 (KeyOracleCacheLookup.stored rs ++ tail) saved [])
      (cfg 1 tail ((rs.map KeyOracleCacheLookup.entryBytes).flatten.reverse ++ saved) []) (rs.length+1) := by
  induction rs generalizing saved with
  | nil =>
    apply runs_step
    change some (⟨some (1 : Fin 4),.inr none,Function.update (mem shell [] (0::tail) saved []) io tail⟩ : machine.tm.Cfg) = _
    erw [put_io]; rfl
  | cons p rs ih =>
    let b := KeyOracleCacheLookup.entryBytes p
    let rest := KeyOracleCacheLookup.stored rs ++ tail
    have width : b.length = 757 := entryWidth p
    have step : machine.tm.step (cfg 0 (1::(b++rest)) saved []) = some (cfg 0 rest (b.reverse++saved) []) := by
      apply congrArg some
      change TM2.stepAux (move io tmp 757 (jump 0)) (.inr (some 1))
        (Function.update (mem shell [] (1::(b++rest)) saved []) io (b++rest)) = _
      rw [put_io,← width,move_bytes io tmp (by decide) b rest _ rfl _ _ (fun _ _ _ => rfl),put_io,put_tmp]
      rfl
    have joined := runs_join (runs_step step) (ih (b.reverse++saved))
    simpa only [KeyOracleCacheLookup.stored,RetainByteRecords.frame,List.map_cons,List.flatMap_cons,
      List.flatten_cons,List.reverse_append,List.append_assoc,List.cons_append,rest,b,List.length_cons,Nat.one_add] using joined

private theorem restore (blocks : List (List UInt8)) (width : ∀ b ∈ blocks, b.length=757) (data raw : List UInt8) :
    Runs machine.tm (cfg 2 data blocks.flatten raw)
      (cfg 3 ((blocks.map (fun b => 1::b.reverse)).reverse.flatten ++ data) [] raw) (blocks.length+1) := by
  induction blocks generalizing data with
  | nil => rfl
  | cons b bs ih =>
    have nonempty : (b++bs.flatten).head?.isSome = true := by have := width b (.head _); cases b <;> simp_all
    have step : machine.tm.step (cfg 2 data (b++bs.flatten) raw) =
        some (cfg 2 (1::(b.reverse++data)) bs.flatten raw) := by
      apply congrArg some
      change TM2.stepAux (machine.code 2) _ _ = _
      simp only [machine,TM2.stepAux,mem,present,Sum.elim_inr,nonempty,Bool.cond_true]
      rw [← width b (.head _),move_bytes tmp io (by decide) b bs.flatten (mem shell [] data (b++bs.flatten) raw)
        rfl _ (mark 1 (jump 2)) (fun _ _ _ => rfl),put_tmp,put_io]
      change TM2.stepAux (jump 2) (.inr (b++bs.flatten).head?) (Function.update (mem shell [] _ _ _) io (1::(b.reverse++data))) = _
      rw [put_io]; rfl
    simpa only [List.map_cons,List.reverse_cons,List.flatten_append,List.flatten_cons,List.flatten_nil,
      List.nil_append,List.append_assoc,List.cons_append,List.length_cons,Nat.one_add] using
      runs_join (runs_step step) (ih (fun x hx => width x (.tail _ hx)) (1::(b.reverse++data)))

private def savedRaw (fresh : List Stream) := (fresh.head?.map (fun r => (serialize r).reverse)).getD []

private theorem consume (fresh : List Stream) (saved : List UInt8) :
    machine.tm.step (cfg 1 (freshBytes fresh) saved []) =
      some (cfg 2 (0::freshBytes fresh.tail) saved (savedRaw fresh)) := by
  cases fresh with
  | nil =>
    apply congrArg some
    change TM2.stepAux (mark 0 (mark 0 (jump 2))) (.inr (some 0))
      (Function.update (mem shell [] [0] saved []) io []) = _
    rw [put_io]
    simp only [mark,TM2.stepAux,put_io]; rfl
  | cons r rest =>
    let tail := freshBytes rest
    have step := move_bytes io acc (by decide : (io : Slot) ≠ acc) (serialize r) tail
      (mem shell [] (serialize r ++ tail) saved []) rfl (.inr (some 1)) (mark 0 (jump 2)) (fun _ _ _ => rfl)
    rw [rawWidth,put_io,put_acc] at step
    have eqn : freshBytes (r::rest) = 1::(serialize r ++ tail) := by simp [freshBytes,RetainByteRecords.frame,tail,List.append_assoc]
    rw [eqn]
    apply congrArg some
    change TM2.stepAux (move io acc 672 (mark 0 (jump 2))) (.inr (some 1))
      (Function.update (mem shell [] (1::(serialize r ++ tail)) saved []) io (serialize r ++ tail)) = _
    rw [put_io,step]
    simp only [mark,TM2.stepAux,put_io]
    change cfg 2 (0::tail) saved ((serialize r).reverse++[]) = _
    rw [List.append_nil]; simp only [tail,List.tail_cons,savedRaw,List.head?_cons,Option.map_some,Option.getD_some]

private theorem finish (fresh : List Stream) (data : List UInt8) :
    machine.tm.step (cfg 3 data [] (savedRaw fresh)) = some (haltList machine.tm (packet fresh ++ data)) := by
  have done (xs : List UInt8) :
      (⟨none,.inr none,mem shell [] xs [] []⟩ : machine.tm.Cfg) = haltList machine.tm xs := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (b|u)
    · simp [mem,Program.tm,machine,io]
    · cases b <;> rfl
    · rfl
  apply congrArg some
  cases fresh with
  | nil =>
    change TM2.stepAux (mark 0 halt) (.inr none) (mem shell [] data [] []) = _
    simp only [mark,TM2.stepAux,put_io]; exact done _
  | cons r rest =>
    let raw := (serialize r).reverse
    have len : raw.length = 672 := List.length_reverse.trans (rawWidth r)
    have presentRaw : raw.head?.isSome = true := by cases h : raw <;> simp_all
    simp only [savedRaw,List.head?_cons,Option.map_some,Option.getD_some]
    change TM2.stepAux (machine.code 3) (.inr none) (mem shell [] data [] raw) = _
    conv_lhs => simp only [machine,TM2.stepAux,mem,present,Sum.elim_inr,presentRaw,Bool.cond_true]
    conv_lhs => rw [← len,move_bytes acc io (by decide) raw [] (mem shell [] data [] raw) (by simp [mem])
      _ (mark 1 halt) (fun _ _ _ => rfl),put_acc,put_io]
    simp only [mark,TM2.stepAux,put_io,raw,List.reverse_reverse]
    simp only [packet,List.cons_append]; exact done _

theorem run (rs : Records) (fresh : List Stream) :
    Nonempty (TM2OutputsInTime machine.tm (KeyOracleCacheLookup.stored rs ++ freshBytes fresh)
      (some (packet fresh ++ (KeyOracleCacheLookup.stored rs ++ freshBytes fresh.tail))) (2*rs.length+4)) := by
  let blocks := rs.map KeyOracleCacheLookup.entryBytes
  let back := blocks.reverse.map List.reverse
  have width (b) (hb : b ∈ back) : b.length = 757 := by
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hb
    obtain ⟨e,_,rfl⟩ := List.mem_map.mp (List.mem_reverse.mp hy)
    exact List.length_reverse.trans (entryWidth e)
  have undo := restore back width (0::freshBytes fresh.tail) (savedRaw fresh)
  have wire : (back.map (fun b => (1:UInt8)::b.reverse)).reverse.flatten ++ (0::freshBytes fresh.tail) =
      KeyOracleCacheLookup.stored rs ++ freshBytes fresh.tail := by
    simp [KeyOracleCacheLookup.stored,back,blocks,RetainByteRecords.frame,List.map_reverse,List.map_map,
      Function.comp_def,List.flatMap_def]
  rw [show back.flatten = blocks.flatten.reverse by simp [back,List.reverse_flatten,List.map_reverse],wire] at undo
  have go := collect rs (freshBytes fresh) []
  simp only [List.append_nil] at go
  have init (xs : List UInt8) : initList machine.tm xs = cfg 0 xs [] [] := by
    apply congrArg (TM2.Cfg.mk _ _); funext j; rcases j with k | (b|u)
    · simp [mem,Program.tm,machine,io]
    · cases b <;> rfl
    · rfl
  refine ⟨{steps := rs.length+1+1+(back.length+1)+1,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · rw [init]
    exact runs_join (runs_join (runs_join go (runs_step (consume fresh _))) undo) (runs_step (finish fresh _))
  · simp only [back,blocks,List.length_map,List.length_reverse]; omega

theorem control : controlSize machine.tm = 7036 := by
  rw [program_control]
  simp only [Slot,BlockMap.Slots,Reg,TransferState,Fintype.card_sum,Fintype.card_option,Fintype.card_unit,
    Fintype.card_bool,Fintype.card_fin,Fin.sum_univ_four]
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,
      fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [bytes]
  change _ + (1+(1+statementSize machine.tm (move io tmp 757 _) + 2) +
    (1+(1+statementSize machine.tm (move io acc 672 _) + 4)) +
    (1+(1+statementSize machine.tm (move tmp io 757 _) + 2)) +
    (1+(1+statementSize machine.tm (move acc io 672 _) + 3))) = _
  erw [move_size machine,move_size machine,move_size machine,move_size machine]
  decide

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheFresh
