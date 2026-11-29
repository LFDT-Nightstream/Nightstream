import NightstreamFPrime.Export.Codec
import Mathlib.Tactic

open NightstreamFPrime.Export.Codec

namespace Nightstream.AtomParser

structure State where
  frames : List (List Value)
  number : Option Nat
  done : Option Value

def emit (s : State) (x : Value) : State :=
  match s.frames with
  | [] => {s with number := none, done := some x}
  | frame :: tail => {s with frames := (frame ++ [x]) :: tail, number := none}

def flush (s : State) : State :=
  match s.number with
  | none => s
  | some n => emit s (.atom n)

def close (s : State) : State :=
  match s.frames with
  | [] => s
  | frame :: tail => emit {s with frames := tail} (.array frame)

def step (s : State) (b : Nat) : State :=
  if 48 ≤ b ∧ b < 58 then {s with number := some (s.number.getD 0 * 10 + (b-48))}
  else
    let t := flush s
    if b = 91 then {t with frames := []::t.frames}
    else if b = 93 then close t
    else t

def bytes (str : String) : List Nat := str.toUTF8.data.toList.map UInt8.toNat

def feed (s : State) (str : String) : State := (bytes str).foldl step s

theorem bytes_append (a b : String) : bytes (a++b) = bytes a ++ bytes b := by
  simp [bytes, String.toByteArray_append, ByteArray.data_append]

theorem feed_append (s : State) (a b : String) : feed s (a++b) = feed (feed s a) b := by
  simp [feed,bytes_append]

theorem comma (s : State) : feed s "," = flush s := rfl
theorem start (s : State) : feed s "[" = {flush s with frames := []::(flush s).frames} := rfl
theorem finish (s : State) : feed s "]" = close (flush s) := rfl
theorem newline (s : State) : feed s "\n" = flush s := rfl

private theorem byteDigit (n : Nat) (small : n < 10) : bytes (String.singleton n.digitChar) = [48+n] := by
  have val := Nat.toNat_digitChar_of_lt_ten small
  have ascii : n.digitChar.utf8Size = 1 := by
    unfold Char.utf8Size
    have lt : n.digitChar.val ≤ 0x7f := by change n.digitChar.toNat ≤ 127; omega
    simp [lt]
  simp only [bytes, String.toUTF8_eq_toByteArray, String.toByteArray_singleton, List.utf8Encode_singleton,
    String.utf8EncodeChar_eq_singleton ascii, List.toByteArray]
  change [n.digitChar.toNat % 256] = [48+n]
  rw [val, Nat.mod_eq_of_lt (by omega)]

private theorem feedDigit (s : State) (n : Nat) (small : n < 10) :
    feed s (String.singleton n.digitChar) = {s with number := some (s.number.getD 0 * 10 + n)} := by
  simp [feed,byteDigit _ small,step,show 48+n<58 by omega]

private theorem decimal (n : Nat) (s : State) (empty : s.number = none) :
    feed s (toString n) = {s with number := some n} := by
  rw [Nat.toString_eq_ofList_toDigits, Nat.toDigits_eq_ite (by decide : 1 < 10)]
  split
  next small =>
    change feed s (String.singleton n.digitChar) = _
    simp [feedDigit _ _ small,empty]
  next large =>
    rw [String.ofList_append,feed_append]
    change feed (feed s (toString (n/10))) (String.singleton (n%10).digitChar) = _
    rw [decimal _ _ empty, feedDigit _ _ (Nat.mod_lt _ (by decide))]
    simp only [Option.getD_some]
    congr 2
    omega
termination_by n

private def Correct (v : Value) : Prop :=
  ∀ s : State, s.number = none → flush (feed s v.render) = emit s v

private theorem children (xs : List Value) (correct : ∀ x ∈ xs, Correct x) (frame : List Value)
    (tail : List (List Value)) (done : Option Value) :
    flush (feed ⟨frame::tail,none,done⟩ (String.intercalate "," (xs.map Value.render))) =
      ⟨(frame ++ xs)::tail,none,done⟩ := by
  induction xs generalizing frame with
  | nil => simp [feed,bytes,flush]
  | cons x xs ih =>
    cases xs with
    | nil => exact correct x (by simp) _ rfl
    | cons y ys =>
      rw [List.map_cons, String.intercalate_cons_of_ne_nil (by simp), feed_append, feed_append, comma,
        correct x (by simp) _ rfl]
      change flush (feed ⟨(frame ++ [x])::tail,none,done⟩ _) = _
      rw [ih (fun z hz => correct z (by simp [hz]))]
      simp

theorem rendered (v : Value) : Correct v := by
  intro s pending
  cases v with
  | atom n =>
    rw [Value.render]
    rw [decimal n s pending]
    simp [flush,emit]
  | array xs =>
    rw [Value.render]
    rw [feed_append,feed_append,start,finish]
    cases s with | mk frames number done =>
      dsimp only at pending
      subst number
      change flush (close (flush (feed ⟨[]::frames,none,done⟩ _))) = _
      rw [children xs (fun x _ => rendered x)]
      cases frames <;> rfl
termination_by sizeOf v
decreasing_by simp_wf; have := List.sizeOf_lt_of_mem ‹_›; omega

theorem document (v : Value) :
    (flush (feed ⟨[],none,none⟩ (v.render ++ "\n"))).done = some v := by
  rw [feed_append,newline,rendered _ _ rfl]
  rfl

end Nightstream.AtomParser
