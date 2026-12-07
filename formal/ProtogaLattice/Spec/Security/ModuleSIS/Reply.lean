import ProtogaLattice.Spec.Security.ModuleSIS.Wire

/-! # Framing raw solver bits for the fixed-width Paper 2 reply -/

namespace ProtogaLattice.Params.ModuleSISWire

def openSlots : ℕ → List Bool → Option ℕ
  | n, [] => some n
  | 0, _ :: _ => none
  | n+1, true :: xs => openSlots (n+2) xs
  | n+1, false :: xs => openSlots n xs

theorem slots_append (n : ℕ) (xs ys : List Bool) :
    openSlots n (xs ++ ys) = (openSlots n xs).bind (fun k => openSlots k ys) := by
  induction xs generalizing n with
  | nil => rfl
  | cons b xs ih => cases n <;> cases b <;> simp only [List.cons_append,openSlots,ih,Option.bind_none]

theorem complete_prefix {xs ys : List Bool} (left : openSlots 1 xs = some 0)
    (right : openSlots 1 ys = some 0) (common : xs <+: ys) : xs = ys := by
  obtain ⟨tail,rfl⟩ := common
  rw [slots_append,left,Option.bind_some] at right
  cases tail with
  | nil => exact (List.append_nil _).symm
  | cons => contradiction

def splitMachineCoins (fuel bits : ℕ) (raw : List Bool) :=
  (raw.drop (fuel*bits), (raw.take (fuel*bits)).reverse)

def solverCoinBlock (bits : ℕ) (pool : List Bool) (i : Fin bits) := pool[i.val]?.getD false

def queryStackPrefix (right : List (Option Bool)) := (right.takeWhile Option.isSome).filterMap id

def queryTransferSteps (query : List Bool) := 2 * query.length + 2

def replyTransferSteps (left right : List (Option Bool)) (answer : List Bool) :=
  max left.length right.length + 2 * answer.length + 3

def replyString (width : ℕ) (xs : List Bool) :=
  if xs.length ≤ width ∧ openSlots 1 xs = some 0 then xs else []

def replyBits (width : ℕ) (xs : List Bool) :=
  if xs.length ≤ width ∧ openSlots 1 xs = some 0 then xs ++ List.replicate (width-xs.length) false
  else List.replicate width true

theorem reply_width (width : ℕ) (xs : List Bool) : (replyBits width xs).length = width := by
  unfold replyBits
  split <;> simp_all

end ProtogaLattice.Params.ModuleSISWire
