import ProtogaLattice.Implementation.IVC.Verifier.Key.Layout.Dimension
import Mathlib.Data.FinEnum

/-!
# DR-011 key coefficient rejection on a finite byte machine

Each candidate has eight little-endian bytes. A word is outside the v1 field precisely when
its low byte is at least 197 and its seven high bytes are all 255.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeySampler

open Turing Protocols.IVC

abbrev Word := Fin 8 → UInt8
def raw (w : Word) := [w 0, w 1, w 2, w 3, w 4, w 5, w 6, w 7]
def rejects (w : Word) : Bool := decide (197 ≤ (w 0).toNat) && ((w 1).toNat == 255) &&
  ((w 2).toNat == 255) && ((w 3).toNat == 255) && ((w 4).toNat == 255) &&
  ((w 5).toNat == 255) && ((w 6).toNat == 255) && ((w 7).toNat == 255)

theorem rejects_iff (w : Word) : rejects w = true ↔ Params.v1Modulus ≤ wordValue (raw w) := by
  have h0 := (w 0).toNat_lt
  have h1 := (w 1).toNat_lt
  have h2 := (w 2).toNat_lt
  have h3 := (w 3).toNat_lt
  have h4 := (w 4).toNat_lt
  have h5 := (w 5).toNat_lt
  have h6 := (w 6).toNat_lt
  have h7 := (w 7).toNat_lt
  simp only [rejects, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, raw, wordValue, List.foldr_cons, List.foldr_nil, Params.v1Modulus]
  omega

abbrev Label (n : ℕ) := Option (Fin (n+1))
abbrev State := Bool × UInt8
abbrev Instr (n : ℕ) := TM2.Stmt (fun _ : Bool => UInt8) (Label n) State

def pushByte {n : ℕ} (test : Bool → UInt8 → Bool) (rest : Instr n) : Instr n :=
  .pop false (fun s c => (test s.1 (c.getD 0), c.getD 0)) (.push true Prod.snd rest)

def popN {n : ℕ} : ℕ → Instr n → Instr n
  | 0, rest => rest
  | k+1, rest => .pop true (fun s _ => s) (popN k rest)

def zeros {n : ℕ} : ℕ → Instr n → Instr n
  | 0, rest => rest
  | k+1, rest => .push true (fun _ => 0) (zeros k rest)

def read8 {n : ℕ} (rest : Instr n) : Instr n :=
  pushByte (fun _ b => decide (197 ≤ b.toNat)) <|
    (pushByte (fun prev b => prev && (b.toNat == 255)))^[7] rest

def machine (n : ℕ) : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ _ := UInt8
  Λ := Label n
  main := some ⟨n, by omega⟩
  σ := State
  initialState := (false, 0)
  m
    | none => .pop true (fun _ c => (c.isSome, c.getD 0)) <| .branch Prod.fst
        (.push false Prod.snd (.goto fun _ => none)) (.load (fun _ => (false, 0)) .halt)
    | some rem =>
        let next : Fin (n+1) := ⟨rem.val - 1, by omega⟩
        .peek false (fun _ c => (c.isSome, 0)) <| .branch Prod.fst
          (read8 (.branch (fun s => s.1 || (rem.val == 0))
            (popN 8 (.goto fun _ => some rem)) (.goto fun _ => some next)))
          (if rem.val = 0 then .goto fun _ => none
           else zeros 8 (.goto fun _ => some next))

def stackPair (input rev : List UInt8) (b : Bool) : List UInt8 := bif b then rev else input

theorem update_left (x y z : List UInt8) : Function.update (stackPair x y) false z = stackPair z y := by
  funext b
  cases b <;> rfl

theorem update_right (x y z : List UInt8) : Function.update (stackPair x y) true z = stackPair x z := by
  funext b
  cases b <;> rfl

theorem stack_left (x y : List UInt8) : stackPair x y false = x := rfl
theorem stack_right (x y : List UInt8) : stackPair x y true = y := rfl

def cfg (n : ℕ) (l : Label n) (v : State) (input rev : List UInt8) : (machine n).Cfg :=
  ⟨some l, v, stackPair input rev⟩

def lastState (w : Word) : State := (rejects w, w 7)

theorem step_word (n : ℕ) (rem : Fin (n+1)) (w : Word) (tail rev : List UInt8) (v : State) :
    (machine n).step (cfg n (some rem) v (raw w ++ tail) rev) =
      some (if rejects w || rem.val == 0 then cfg n (some rem) (lastState w) tail rev
        else cfg n (some ⟨rem.val-1, by omega⟩) (lastState w) tail ((raw w).reverse ++ rev)) := by
  unfold FinTM2.step TM2.step cfg machine
  simp only [read8, pushByte, Function.iterate_succ_apply', Function.iterate_zero_apply, TM2.stepAux,
    raw, List.cons_append, List.nil_append, stack_left, stack_right, update_left, update_right,
    List.head?_cons, List.tail_cons, Option.isSome_some, Option.getD_some, Bool.cond_true]
  change some (bif rejects w || rem.val == 0 then _ else _) = _
  cases h : rejects w || rem.val == 0 <;>
    simp [popN, TM2.stepAux, update_right, stack_right, lastState, rejects] <;> rfl

theorem step_end (n : ℕ) (rem : Fin (n+1)) (v : State) (rev : List UInt8) :
    (machine n).step (cfg n (some rem) v [] rev) =
      some (if rem.val = 0 then cfg n none (false,0) [] rev
        else cfg n (some ⟨rem.val-1,by omega⟩) (false,0) [] (List.replicate 8 0 ++ rev)) := by
  by_cases h : rem.val = 0 <;>
    simp [FinTM2.step, TM2.step, cfg, machine, stack_left, TM2.stepAux, h, zeros, stack_right]
  all_goals
    apply congrArg some
    apply congrArg (TM2.Cfg.mk _ _)
    funext b
    cases b <;> rfl

theorem restore_nil (n : ℕ) (v : State) (out : List UInt8) :
    (machine n).step (cfg n none v out []) = some (haltList (machine n) out) := by
  simp [FinTM2.step, TM2.step, cfg, machine, stack_right, TM2.stepAux, haltList]
  congr 2
  funext b
  cases b <;> rfl

theorem restore_cons (n : ℕ) (v : State) (out : List UInt8) (b : UInt8) (rev : List UInt8) :
    (machine n).step (cfg n none v out (b::rev)) = some (cfg n none (true,b) (b::out) rev) := by
  simp [FinTM2.step, TM2.step, cfg, machine, stack_right, TM2.stepAux]
  congr 2
  funext c
  cases c <;> rfl

abbrev Halts {n : ℕ} (a : (machine n).Cfg) (out : List UInt8) (steps : ℕ) : Prop :=
  (flip bind (machine n).step)^[steps] (some a) = some (haltList (machine n) out)

theorem halts_step {n k : ℕ} {a b : (machine n).Cfg} {out : List UInt8}
    (step : (machine n).step a = some b) (rest : Halts b out k) : Halts a out (k+1) := by
  unfold Halts at *
  rw [Function.iterate_succ_apply]
  change (flip bind (machine n).step)^[k] ((machine n).step a) = _
  rw [step]
  exact rest

theorem restore (n : ℕ) (v : State) (out rev : List UInt8) :
    Halts (cfg n none v out rev) (rev.reverse ++ out) (rev.length+1) := by
  induction rev generalizing out v with
  | nil => exact restore_nil n v out
  | cons b bs ih =>
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.add_assoc] using
      halts_step (restore_cons n v out b bs) (ih (true,b) (b::out))

def padded : ℕ → List Word → List UInt8
  | k, [] => List.replicate (8*k) 0
  | 0, _::_ => []
  | k+1, w::ws => if rejects w then padded (k+1) ws else raw w ++ padded k ws

theorem pad (n k : ℕ) (hk : k ≤ n) (v : State) (rev : List UInt8) :
    ∃ t ≤ k+2+(rev.length+8*k), Halts (cfg n (some ⟨k,by omega⟩) v [] rev)
      (rev.reverse ++ List.replicate (8*k) 0) t := by
  induction k generalizing v rev with
  | zero =>
    refine ⟨rev.length+2, by omega, ?_⟩
    simpa using halts_step (by simpa using step_end n (0 : Fin (n+1)) v rev) (restore n (false,0) [] rev)
  | succ k ih =>
    obtain ⟨t,le,run⟩ := ih (by omega) (false,0) (List.replicate 8 0 ++ rev)
    refine ⟨t+1, by simp at le; omega, ?_⟩
    have step := step_end n (⟨k+1, by omega⟩ : Fin (n+1)) v rev
    simp only [Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel] at step
    have e : (8*(k+1)) = 8+8*k := by omega
    simpa only [List.reverse_append, List.reverse_replicate,List.append_assoc,
      ← List.replicate_add,e] using halts_step step run

theorem collect (ws : List Word) (n k : ℕ) (hk : k ≤ n) (v : State) (rev : List UInt8) :
    ∃ t ≤ ws.length+k+2+(rev.length+8*k), Halts (cfg n (some ⟨k,by omega⟩) v (ws.flatMap raw) rev)
      (rev.reverse ++ padded k ws) t := by
  induction ws generalizing k v rev with
  | nil => simpa [padded] using pad n k hk v rev
  | cons w ws ih =>
    have first := step_word n ⟨k,by omega⟩ w (ws.flatMap raw) rev v
    cases k with
    | zero =>
      simp [padded] at first ⊢
      obtain ⟨t,le,run⟩ := ih 0 (by omega) (lastState w) rev
      have nil0 : ∀ u : List Word, padded 0 u = [] := by intro u; cases u <;> rfl
      refine ⟨t+1, by omega, ?_⟩
      simpa [nil0] using halts_step first run
    | succ k =>
      cases h : rejects w with
      | true =>
        simp [h,padded] at first ⊢
        obtain ⟨t,le,run⟩ := ih (k+1) hk (lastState w) rev
        exact ⟨t+1,by omega,halts_step first run⟩
      | false =>
        simp [h,padded] at first ⊢
        obtain ⟨t,le,run⟩ := ih k (by omega) (lastState w) ((raw w).reverse ++ rev)
        refine ⟨t+1,by simp [raw] at le; omega, ?_⟩
        simpa only [List.reverse_append,List.reverse_reverse,List.append_assoc] using halts_step first run

theorem samples (k : ℕ) (ws : List Word) :
    Nonempty (TM2OutputsInTime (machine k) (ws.flatMap raw) (some (padded k ws))
      (ws.length + 9*k + 2)) := by
  obtain ⟨t,le,run⟩ := collect ws k k le_rfl (false,0) []
  have start : initList (machine k) (ws.flatMap raw) = cfg k (some ⟨k, by omega⟩) (false,0) (ws.flatMap raw) [] := by
    unfold initList cfg
    congr 1
    funext b
    cases b <;> rfl
  refine ⟨{steps := t, evals_in_steps := ?_, steps_le_m := by simp at le; omega}⟩
  rw [start]
  change Halts _ _ _
  simpa only [List.reverse_nil, List.nil_append] using run

def acceptedValues (ws : List Word) : List ℕ := (ws.map (fun w => wordValue (raw w))).filter (· < Params.v1Modulus)

theorem raw_canonical (w : Word) : wordBytes 8 (wordValue (raw w)) = raw w :=
  wordBytes_wordValue (raw w)

theorem padded_encoding (k : ℕ) (ws : List Word) :
    padded k ws = encodeFn (wordBytes 8) k (fun i => (acceptedValues ws).getD i.val 0) := by
  induction ws generalizing k with
  | nil =>
    induction k with
    | zero => rfl
    | succ k ih =>
      change List.replicate (8*(k+1)) 0 = _
      rw [show 8*(k+1) = 8+8*k by omega, List.replicate_add]
      unfold encodeFn
      rw [List.ofFn_succ, List.flatten_cons]
      simp only [acceptedValues, List.map_nil,List.filter_nil,List.getD_nil,Fin.val_succ,encodeFn,padded] at ih ⊢
      rw [show wordBytes 8 0 = List.replicate 8 (0 : UInt8) by decide]
      exact congrArg (List.replicate 8 (0 : UInt8) ++ ·) ih
  | cons w ws ih =>
    cases k with
    | zero => rfl
    | succ k =>
      unfold encodeFn
      by_cases bad : rejects w = true
      · have h := (rejects_iff w).mp bad
        simpa [padded, bad, acceptedValues, Nat.not_lt.mpr h, encodeFn] using ih (k+1)
      · have good := Nat.lt_of_not_ge (fun h => bad ((rejects_iff w).mpr h))
        simp only [padded, ite_eq_right bad, acceptedValues, List.map_cons, List.filter_cons, decide_eq_true good,
          ite_true, List.ofFn_succ, List.flatten_cons, Fin.val_zero,
          List.getD_cons_zero, Fin.val_succ, List.getD_cons_succ, raw_canonical]
        exact congrArg (raw w ++ ·) (ih k)

def wordAt (bytes : List UInt8) (i : ℕ) : Word := fun j => bytes.getD (8*i+j.val) 0

theorem raw_eq_ofFn (w : Word) : raw w = List.ofFn w := by
  simp [raw, List.ofFn_succ]

theorem raw_at (bytes : List UInt8) (i : ℕ) (room : 8*(i+1) ≤ bytes.length) :
    raw (wordAt bytes i) = ((bytes.drop (8*i)).take 8) := by
  rw [raw_eq_ofFn]
  apply List.ext_getElem
  · simp [List.length_take, Nat.min_eq_left (by omega : 8 ≤ bytes.length - 8*i)]
  · intro j hj hj'
    simp only [List.length_ofFn] at hj
    simp only [List.getElem_ofFn, wordAt, List.getElem_take, List.getElem_drop]
    exact List.getD_eq_getElem _ _ (by omega)

def candidates (n : ℕ) (bytes : List UInt8) : List Word := (List.range n).map (wordAt bytes)

theorem raw_candidates (n : ℕ) (bytes : List UInt8) (room : 8*n ≤ bytes.length) :
    (candidates n bytes).flatMap raw = bytes.take (8*n) := by
  induction n with
  | zero => simp [candidates]
  | succ n ih =>
    have enough : 8*n ≤ bytes.length := by omega
    simp only [candidates, List.range_succ, List.map_append,List.map_singleton,List.flatMap_append,
      List.flatMap_cons,List.flatMap_nil,List.append_nil]
    rw [show ((List.range n).map (wordAt bytes)).flatMap raw = bytes.take (8*n) from ih enough,
      raw_at bytes n room, ← List.take_add]
    congr 1

def shakeBytes (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :=
  shake128 (keyInput (List.ofFn s.seed) i.val j.val) (8*keyWords)

theorem squeeze_length (rate n : ℕ) (state : Array UInt64) :
    (Keccak.squeeze rate n state).length = rate*n := by
  induction n generalizing state with
  | zero => simp [Keccak.squeeze]
  | succ n ih => simp [Keccak.squeeze, Keccak.rateBytes, ih, Nat.mul_succ, Nat.add_comm]

theorem shakeBytes_length (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :
    (shakeBytes s i j).length = 8*keyWords := by
  simp [shakeBytes,shake128,Keccak.shake,Keccak.shake128Rate,keyWords,squeeze_length]

theorem values_keyStream (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :
    acceptedValues (candidates keyWords (shakeBytes s i j)) =
      (keyStream (List.ofFn s.seed) i.val j.val).filter (· < Params.v1Modulus) := by
  apply congrArg (List.filter (fun w : ℕ => decide (w < Params.v1Modulus)))
  change ((List.range keyWords).map (wordAt (shakeBytes s i j))).map _ =
    (List.range keyWords).map (fun k => wordValue (((shakeBytes s i j).drop (8*k)).take 8))
  rw [List.map_map]
  apply List.map_congr_left
  intro k hk
  change wordValue (raw (wordAt _ k)) = _
  have room : 8*(k+1) ≤ (shakeBytes s i j).length := by
    rw [shakeBytes_length]
    have h := List.mem_range.mp hk
    omega
  exact congrArg wordValue (raw_at _ k room)

theorem kept_lt (stream : List ℕ) (i : ℕ) :
    ((stream.filter (· < Params.v1Modulus)).getD i 0) < Params.v1Modulus := by
  let kept := stream.filter (· < Params.v1Modulus)
  by_cases hl : i < kept.length
  · change kept.getD i 0 < _
    rw [List.getD_eq_getElem _ _ hl]
    exact of_decide_eq_true (List.mem_filter.mp (List.getElem_mem (l := kept) hl)).2
  · change kept.getD i 0 < _
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega : kept.length ≤ i)]
    decide

theorem sampled_key (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :
    padded 64 (candidates keyWords (shakeBytes s i j)) = RqC.encode (s.lane.key i j) := by
  rw [padded_encoding, values_keyStream]
  apply congrArg (encodeFn (wordBytes 8) 64)
  funext t
  have eqn := coeff_keyElement Params.v1Modulus 64 (List.ofFn s.seed) i.val j.val t
  change _ = ((keyElement Params.v1Modulus 64 (List.ofFn s.seed) i.val j.val).coeff t).val
  rw [eqn]
  exact (Nat.mod_eq_of_lt (kept_lt _ _)).symm

abbrev Completes (k : ℕ) (input output : List UInt8) (t : ℕ) :=
  Nonempty (TM2OutputsInTime (machine k) input (some output) t)

theorem valid_key_element_run (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :
    Nonempty (TM2OutputsInTime (machine 64) (shakeBytes s i j) (some (RqC.encode (s.lane.key i j))) 662) := by
  let ws := candidates keyWords (shakeBytes s i j)
  have out := samples 64 ws
  have rawEq : ws.flatMap raw = shakeBytes s i j :=
    (raw_candidates _ _ (shakeBytes_length s i j).ge).trans (List.take_of_length_le (shakeBytes_length s i j).le)
  have len : ws.length = 84 := by simp [ws,candidates,keyWords]
  have output : padded 64 ws = RqC.encode (s.lane.key i j) := sampled_key s i j
  change Completes 64 (ws.flatMap raw) (padded 64 ws) (ws.length + 9*64+2) at out
  rw [rawEq, len, output] at out
  exact out

set_option maxRecDepth 20000 in
theorem machine_control : controlSize (machine 64) = 3560 := by
  change Nat.card State + Nat.card (Label 64) + Nat.card Bool + (∑ _ : Bool, Nat.card UInt8) +
      (∑ l : Label 64, statementSize (machine 64) ((machine 64).m l)) = _
  simp only [State, Label, Nat.card_eq_fintype_card,
    Fintype.card_option, Fintype.card_fin]
  decide

theorem key_element_machine :
    computesWithin 3560
      (fun x : KeyInput × Fin 17 × Fin (2^19) => shakeBytes x.1 x.2.1 x.2.2)
      (fun x => RqC.encode (x.1.lane.key x.2.1 x.2.2)) (fun _ => 662) := by
  refine ⟨⟨machine 64, Equiv.refl _, Equiv.refl _⟩, fun _ => (inferInstance : Finite UInt8), machine_control.le, ?_⟩
  intro x
  let input := shakeBytes x.1 x.2.1 x.2.2
  let output := RqC.encode (x.1.lane.key x.2.1 x.2.2)
  change Nonempty (TM2OutputsInTime (machine 64) (input.map (id : UInt8 → UInt8))
    (some (output.map (id : UInt8 → UInt8))) 662)
  change Completes 64 (input.map id) (output.map id) 662
  rw [List.map_id, List.map_id]
  exact valid_key_element_run _ _ _

def keyStart (s : KeyInput) :=
  (s.lane.pp ++ CompilerModel.bits (ccsWords s.lane.dk.cs ++ s.lane.layWords)).length

def entryOffset (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :=
  keyStart s + (i.val * (2^19) + j.val) * 512

/-- The sampler output occupies the 512 bytes at its row-major offset in the prepared key. -/
theorem serialized_entry (s : KeyInput) (i : Fin 17) (j : Fin (2^19)) :
    ((s.keyBytes.drop (entryOffset s i j)).take 512) = RqC.encode (s.lane.key i j) := by
  let prefixBytes := s.lane.pp ++ CompilerModel.bits (ccsWords s.lane.dk.cs ++ s.lane.layWords)
  change (((prefixBytes ++ encodeFn RqC.encodeVec 17 s.lane.key).drop
    (prefixBytes.length + (i.val * (2^19) + j.val) * 512)).take 512) = _
  rw [List.drop_length_add_append]
  apply List.ext_getElem?
  intro t
  rw [List.getElem?_take]
  by_cases ht : t < 512
  · rw [ite_eq_left ht,List.getElem?_drop]
    have offset : (i.val * 2^19 + j.val) * 512 + t = i.val * (2^19*512) + (j.val*512+t) := by omega
    have room : j.val*512+t < 2^19*512 := by have hj := j.isLt; omega
    rw [offset]
    exact (getElem?_encodeFn RqC.encodeVec (2^19*512) RqC.length_encodeVec 17 s.lane.key i room).trans
      (getElem?_encodeFn RqC.encode 512 RqC.length_encode _ (s.lane.key i) j ht)
  · rw [ite_eq_right ht,List.getElem?_eq_none (by rw [RqC.length_encode]; omega)]

end ProtogaLattice.Exec.IVC.LaneCost.KeySampler
