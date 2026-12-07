import ProtogaLattice.Proofs.History.Extraction.Physical.ChildFanout
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.Tape

/-!
# Pointwise affine composition on canonical bit strings
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalAffineProgram

open Protocols.IVC PhysicalTapeUpdate PhysicalChildFanout Turing

theorem output_length {α β : Type} {c s d : ℕ}
    {input : Encoding α} {output : Encoding β} {f : α → β}
    (P : AffineMachine c s d input output f) (a : α) :
    (output.encode (f a)).length ≤ (1+c*s)*(input.encode a).length+(1+c*d) := by
  obtain ⟨r⟩ := P.computes a
  have len := outputs_length_le P.machine.tm r
  simp only [List.length_map, machineInput, List.map_nil, List.append_nil,
    List.length_append, List.length_singleton] at len
  apply len.trans
  calc
    _ ≤ (input.encode a).length + 1 + (s*(input.encode a).length+d)*c :=
      Nat.add_le_add_left (Nat.mul_le_mul_left _ P.controlBound) _
    _ = _ := by ring

theorem compose {α β γ : Type} {c s d c' s' d' : ℕ}
    {input : Encoding α} {middle : Encoding β} {output : Encoding γ}
    {f : α → β} {g : β → γ}
    (P : AffineMachine c s d input middle f) (Q : AffineMachine c' s' d' middle output g) :
    Nonempty (AffineMachine (c+c'+43) (s+(s'+2)*(1+c*s))
      (d+d'+4+(s'+2)*(1+c*d)) input output (g ∘ f)) := by
  refine ⟨⟨PhysicalTapeSequence.machine P.machine Q.machine, ?_, ?_, ?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact P.finiteAlphabet k
    · exact Q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add P.controlBound Q.controlBound) _
  · intro a
    obtain ⟨p⟩ := P.computes a
    obtain ⟨q⟩ := Q.computes (f a)
    obtain ⟨run⟩ := PhysicalTapeSequence.outputs P.machine Q.machine p q
    have h := Nat.mul_le_mul_left (s'+2) (output_length P a)
    refine ⟨{ steps := run.steps
              evals_in_steps := run.evals_in_steps
              steps_le_m := run.steps_le_m.trans ?_ }⟩
    simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc, Nat.one_mul, Nat.mul_one] at h ⊢
    omega

theorem product {α β γ : Type} {c s d c' s' d' : ℕ}
    {input : Encoding α} {left : Encoding β} {right : Encoding γ}
    {f : α → β} {g : α → γ}
    (P : AffineMachine c s d input left f) (Q : AffineMachine c' s' d' input right g) :
    Nonempty (AffineMachine (c+c'+62) (s+s'+2 + 2*(1+c*s) + 2*(1+c'*s'))
      (d+d'+9 + 2*(1+c*d) + 2*(1+c'*d')) input (pairEncoding left right) (fun a => (f a, g a))) := by
  refine ⟨⟨PhysicalTapeFanout.machine P.machine Q.machine, ?_, ?_, ?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact P.finiteAlphabet k
    · exact Q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · rw [PhysicalTapeFanout.control]
    exact Nat.add_le_add_right (Nat.add_le_add P.controlBound Q.controlBound) _
  · intro a
    obtain ⟨p⟩ := P.computes a
    obtain ⟨q⟩ := Q.computes a
    have witness := PhysicalTapeFanout.outputs P.machine Q.machine p q
    change Nonempty (TM2OutputsInTime (PhysicalTapeFanout.machine P.machine Q.machine).tm
      ((machineInput (input.encode a) []).map id)
      (some (((pairEncoding left right).encode (f a,g a)).map id)) _) at *
    rw [List.map_id, List.map_id]
    obtain ⟨run⟩ := witness
    have l := output_length P a
    have r := output_length Q a
    refine ⟨{ steps := run.steps
              evals_in_steps := run.evals_in_steps
              steps_le_m := run.steps_le_m.trans ?_ }⟩
    simp only [machineInput, List.map_nil, List.append_nil, List.length_append, List.length_map,
      List.length_singleton, Nat.mul_add, Nat.add_mul, Nat.mul_assoc, Nat.one_mul, Nat.mul_one] at l r ⊢
    omega

namespace ReadBits

inductive Stack | input | saved | output deriving DecidableEq
inductive Phase | raw | prefix | discard | restore deriving DecidableEq
instance : Fintype Stack := ⟨{.input,.saved,.output}, by intro k; cases k <;> decide⟩
instance : Fintype Phase := ⟨{.raw,.prefix,.discard,.restore}, by intro k; cases k <;> decide⟩

abbrev Γ : Stack → Type | .input => Option Bool | _ => Bool
abbrev Code := TM2.Stmt Γ Phase (Option Bool)

def jump (p : Phase) : Code := .goto fun _ => p

def popInput (next : Code) : Code := .pop .input (fun _ x => x.join) next

def code : Phase → Code
  | .raw => popInput (.branch Option.isSome (.push .saved (·.getD false) (jump .raw)) (jump .restore))
  | .prefix => popInput (.branch (·.getD false)
      (popInput (.push .saved (·.getD false) (jump .prefix))) (jump .discard))
  | .discard => popInput (.branch Option.isSome (jump .discard) (jump .restore))
  | .restore => .pop .saved (fun _ v => v)
      (.branch Option.isSome (.push .output (·.getD false) (jump .restore)) .halt)

abbrev machine (start : Phase) : TM2ComputableAux (Option Bool) Bool where
  tm :=
    { K := Stack
      k₀ := .input
      k₁ := .output
      Γ := Γ
      Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
      Λ := Phase
      main := start
      σ := Option Bool
      initialState := none
      m := code }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

def mem (xs : List (Option Bool)) (s out : List Bool) : ∀ k, List (Γ k)
  | .input => xs | .saved => s | .output => out

def cfg (p : Option Phase) (v : Option Bool) (xs : List (Option Bool)) (s out : List Bool) :
    (machine .raw).tm.Cfg :=
  ⟨p, v, mem xs s out⟩

abbrev Steps (n : ℕ) (from_ to_ : (machine .raw).tm.Cfg) :=
  (flip bind (machine .raw).tm.step)^[n] (some from_) = some to_

theorem updateInput (x y : List (Option Bool)) (s out : List Bool) :
    Function.update (mem x s out) .input y = mem y s out := by funext k; cases k <;> rfl

theorem updateSaved (x : List (Option Bool)) (s t out : List Bool) :
    Function.update (mem x s out) .saved t = mem x t out := by funext k; cases k <;> rfl

theorem updateOutput (x : List (Option Bool)) (s out y : List Bool) :
    Function.update (mem x s out) .output y = mem x s y := by funext k; cases k <;> rfl

theorem raw (xs s : List Bool) (v : Option Bool) :
    Steps (xs.length+1) (cfg (some .raw) v (machineInput xs []) s [])
      (cfg (some .restore) none [] (xs.reverse ++ s) []) := by
  induction xs generalizing s v with
  | nil =>
    change some (TM2.stepAux (code .raw) v _) = _
    simp only [code, popInput, TM2.stepAux, machineInput, List.map_nil, List.append_nil,
      mem, updateInput, jump, List.reverse_nil, List.nil_append]
    rfl
  | cons b xs ih =>
    unfold Steps
    rw [List.length_cons, Function.iterate_succ_apply]
    have step : (machine .raw).tm.step (cfg (some .raw) v (machineInput (b::xs) []) s []) =
        some (cfg (some .raw) (some b) (machineInput xs []) (b::s) []) := by
      change some (TM2.stepAux (code .raw) v _) = _
      simp only [code, popInput, TM2.stepAux, machineInput, List.map_cons, List.cons_append,
        mem, updateInput, updateSaved, jump, List.head?_cons, List.tail_cons, Option.join_some,
        Option.isSome_some, Bool.cond_true, Option.getD_some]
      rfl
    change (flip bind (machine .raw).tm.step)^[xs.length+1]
      ((machine .raw).tm.step (cfg (some .raw) v (machineInput (b::xs) []) s [])) = _
    rw [step]
    simpa only [List.reverse_cons, List.append_assoc, List.singleton_append] using ih (b::s) (some b)

open FoldProjectionMachine (frame) in
theorem read_prefix (xs ys s : List Bool) (v : Option Bool) :
    Steps (xs.length+1) (cfg (some .prefix) v (machineInput (frame xs ys) []) s [])
      (cfg (some .discard) (some false) (machineInput ys []) (xs.reverse ++ s) []) := by
  induction xs generalizing s v with
  | nil =>
    change some (TM2.stepAux (code .prefix) v _) = _
    simp only [code, popInput, TM2.stepAux, machineInput, frame, List.map_cons, List.cons_append,
      mem, updateInput, jump, List.reverse_nil, List.nil_append]
    rfl
  | cons b xs ih =>
    unfold Steps
    rw [List.length_cons, Function.iterate_succ_apply]
    have step : (machine .raw).tm.step (cfg (some .prefix) v (machineInput (frame (b::xs) ys) []) s []) =
        some (cfg (some .prefix) (some b) (machineInput (frame xs ys) []) (b::s) []) := by
      change some (TM2.stepAux (code .prefix) v _) = _
      simp only [code, popInput, TM2.stepAux, machineInput, frame, List.map_cons, List.cons_append,
        mem, updateInput, updateSaved, jump, List.head?_cons, List.tail_cons, Option.join_some,
        Bool.cond_true, Option.getD_some]
      rfl
    change (flip bind (machine .raw).tm.step)^[xs.length+1]
      ((machine .raw).tm.step (cfg (some .prefix) v (machineInput (frame (b::xs) ys) []) s [])) = _
    rw [step]
    simpa only [List.reverse_cons, List.append_assoc, List.singleton_append] using ih (b::s) (some b)

theorem discard (xs s : List Bool) (v : Option Bool) :
    Steps (xs.length+1) (cfg (some .discard) v (machineInput xs []) s [])
      (cfg (some .restore) none [] s []) := by
  induction xs generalizing v with
  | nil =>
    change some (TM2.stepAux (code .discard) v _) = _
    simp only [code, popInput, TM2.stepAux, machineInput, List.map_nil, List.append_nil,
      mem, updateInput, jump]
    rfl
  | cons b xs ih =>
    unfold Steps
    rw [List.length_cons, Function.iterate_succ_apply]
    have step : (machine .raw).tm.step (cfg (some .discard) v (machineInput (b::xs) []) s []) =
        some (cfg (some .discard) (some b) (machineInput xs []) s []) := by
      change some (TM2.stepAux (code .discard) v _) = _
      simp only [code, popInput, TM2.stepAux, machineInput, List.map_cons, List.cons_append,
        mem, updateInput, jump, List.head?_cons, List.tail_cons, Option.join_some,
        Option.isSome_some, Bool.cond_true]
      rfl
    change (flip bind (machine .raw).tm.step)^[xs.length+1]
      ((machine .raw).tm.step (cfg (some .discard) v (machineInput (b::xs) []) s [])) = _
    rw [step]
    exact ih (some b)

theorem restore (s out : List Bool) (v : Option Bool) :
    Steps (s.length+1) (cfg (some .restore) v [] s out)
      (cfg none none [] [] (s.reverse ++ out)) := by
  induction s generalizing out v with
  | nil =>
    change some (TM2.stepAux (code .restore) v _) = _
    simp only [code, TM2.stepAux, mem, updateSaved, List.reverse_nil, List.nil_append]
    rfl
  | cons b s ih =>
    unfold Steps
    rw [List.length_cons, Function.iterate_succ_apply]
    have step : (machine .raw).tm.step (cfg (some .restore) v [] (b::s) out) =
        some (cfg (some .restore) (some b) [] s (b::out)) := by
      change some (TM2.stepAux (code .restore) v _) = _
      simp only [code, TM2.stepAux, mem, updateSaved, updateOutput, jump,
        List.head?_cons, List.tail_cons, Option.isSome_some, Bool.cond_true, Option.getD_some]
      rfl
    change (flip bind (machine .raw).tm.step)^[s.length+1]
      ((machine .raw).tm.step (cfg (some .restore) v [] (b::s) out)) = _
    rw [step]
    simpa only [List.reverse_cons, List.append_assoc, List.singleton_append] using ih (b::out) (some b)

theorem inCfg (start : Phase) (xs : List (Option Bool)) :
    initList (machine start).tm xs = cfg (some start) none xs [] [] := by
  change TM2.Cfg.mk _ _ _ = TM2.Cfg.mk _ _ _
  congr 1
  funext k
  cases k <;> rfl

theorem outCfg (start : Phase) (xs : List Bool) :
    haltList (machine start).tm xs = cfg none none [] [] xs := by
  change TM2.Cfg.mk _ _ _ = TM2.Cfg.mk _ _ _
  congr 1
  funext k
  cases k <;> rfl

theorem finite (j : Stack) : Finite (Γ j) := by cases j <;> dsimp [Γ] <;> infer_instance

theorem raw_outputs (xs : List Bool) :
    Nonempty (TM2OutputsInTime (machine .raw).tm (machineInput xs []) (some xs) (2*xs.length+2)) := by
  refine ⟨{ steps := (xs.length+1)+(xs.length+1)
            evals_in_steps := ?_
            steps_le_m := by omega }⟩
  change _ = some _
  rw [inCfg, outCfg, Function.iterate_add_apply, raw xs [] none, List.append_nil]
  simpa only [Steps, List.length_reverse, List.reverse_reverse, List.append_nil] using restore xs.reverse [] none

open FoldProjectionMachine (frame) in
theorem prefix_outputs (xs ys : List Bool) :
    Nonempty (TM2OutputsInTime (machine .prefix).tm (machineInput (frame xs ys) []) (some xs)
      ((frame xs ys).length+2)) := by
  refine ⟨{ steps := ((xs.length+1)+(ys.length+1))+(xs.length+1)
            evals_in_steps := ?_
            steps_le_m := by rw [FramedMSIS.frame_length]; omega }⟩
  change (flip bind (machine .raw).tm.step)^[((_+_)+_)] (some (initList (machine .prefix).tm _)) =
    some (haltList (machine .prefix).tm _)
  rw [inCfg, outCfg, Function.iterate_add_apply, read_prefix xs ys [] none, List.append_nil,
    Function.iterate_add_apply,
    discard ys xs.reverse (some false)]
  change Steps (xs.length+1) (cfg (some .restore) none [] xs.reverse []) (cfg none none [] [] xs)
  simpa only [List.length_reverse, List.reverse_reverse, List.append_nil] using restore xs.reverse [] none

end ReadBits

theorem identity {α : Type} (enc : Encoding α) :
    Nonempty (AffineMachine (controlSize (ReadBits.machine .raw).tm) 2 2 enc enc id) := by
  refine ⟨⟨ReadBits.machine .raw, ReadBits.finite, le_rfl, ?_⟩⟩
  intro a
  change Nonempty (TM2OutputsInTime (ReadBits.machine .raw).tm ((machineInput (enc.encode a) []).map id)
    (some ((enc.encode a).map id)) _)
  simpa only [List.map_id] using ReadBits.raw_outputs (enc.encode a)

theorem first {α β : Type} (left : Encoding α) (right : Encoding β) :
    Nonempty (AffineMachine (controlSize (ReadBits.machine .prefix).tm) 1 2
      (pairEncoding left right) left Prod.fst) := by
  refine ⟨⟨ReadBits.machine .prefix, ReadBits.finite, le_rfl, ?_⟩⟩
  rintro ⟨a,b⟩
  rw [one_mul]
  change Nonempty (TM2OutputsInTime (ReadBits.machine .prefix).tm
    ((machineInput (FoldProjectionMachine.frame (left.encode a) (right.encode b)) []).map id)
    (some ((left.encode a).map id)) ((FoldProjectionMachine.frame (left.encode a) (right.encode b)).length+2))
  simpa only [List.map_id] using ReadBits.prefix_outputs (left.encode a) (right.encode b)

theorem second {α β : Type} (left : Encoding α) (right : Encoding β) :
    Nonempty (AffineMachine (controlSize (StageProduct.machine (ReadBits.machine .raw)).tm) 3 3
      (pairEncoding left right) right Prod.snd) := by
  refine ⟨⟨StageProduct.machine (ReadBits.machine .raw), ReadBits.finite, le_rfl, ?_⟩⟩
  rintro ⟨a,b⟩
  open FoldProjectionMachine in
  let bits := frame (left.encode a) (right.encode b)
  have idRun : Nonempty (TM2OutputsInTime (ReadBits.machine .raw).tm
      ((machineInput (right.encode b) []).map id) (some ((right.encode b).map id))
      (2*(right.encode b).length+2)) := by
    simpa only [List.map_id] using ReadBits.raw_outputs (right.encode b)
  obtain ⟨run⟩ := idRun
  have h := StageProduct.outputs (ReadBits.machine .raw) bits (right.encode b)
    (t := 2*(right.encode b).length+2)
  have projected : FoldProjectionMachine.project bits = right.encode b :=
    FoldProjectionMachine.project_frame _ _
  rw [projected] at h
  obtain ⟨out⟩ := h run
  have len := StageProduct.length_bounds bits
  rw [projected] at len
  refine ⟨{ steps := out.steps
            evals_in_steps := out.evals_in_steps
            steps_le_m := out.steps_le_m.trans (show _ ≤ 3*bits.length+3 by omega) }⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalAffineProgram
