import W24ByteProducer
import W24RecordedLaw

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open NightstreamFPrime.Spec.Compression.Akita
open Replay.Simulate (Cache comp ask)
open Digest.ByteOracle (Encoding encode supply combined)
open Adaptive (Table)

noncomputable section

inductive Slot (Point Addr : Type)
  | digest (x : ByteArray)
  | fallback (p : Point)
  | resolved (a : Addr)

variable {Point Addr D Y M O R : Type} {Cell : Addr → Type}

def Slot.address : Slot Point Addr → Option Addr
  | .resolved a => some a
  | _ => none

def Value (D Y : Type) (Cell : Addr → Type) : Slot Point Addr → Type
  | .digest _ => D
  | .fallback _ => Y
  | .resolved a => Cell a

abbrev Program (Point : Type) (D Y : Type) (Cell : Addr → Type) (O : Type) :=
  Adaptive.Run (Slot Point Addr) (Value D Y Cell) O

variable (e : Encoding M) (resolve : List (M × D) → Point → Option Addr)
  (emit : (a : Addr) → R → Cell a → Y) (table : Addr → R)

def tape (digest : ByteArray → D) (aux : Point → Y) (cells : Table Cell) :
    Table (Value (Point := Point) D Y Cell)
  | .digest x => digest x
  | .fallback p => aux p
  | .resolved a => cells a

def record (x : ByteArray) (d : D) (log : List (M × D)) :=
  match e.read x with
  | some m => (m, d) :: log
  | none => log

variable [DecidableEq Point]

def replay : Digest.Run Point Y ByteArray D O → Cache Point Addr → List (M × D) →
    Program Point D Y Cell O
  | .done out, _, _ => .done out
  | .digest x next, cache, log =>
    .query (.digest x) fun d => replay (next d) cache (record e x d log)
  | .challenge p next, cache, log =>
    let slot := (cache p).getD (resolve log p)
    let updated := Function.update cache p (some slot)
    match slot with
    | none => .query (.fallback p) fun y => replay (next y) updated log
    | some a => .query (.resolved a) fun cell => replay (next (emit a (table a) cell)) updated log

theorem bound {n : ℕ} {p : Digest.Run Point Y ByteArray D O}
    (h : p.Total n) (cache : Cache Point Addr) (log : List (M × D)) :
    (replay e resolve emit table p cache log).Bound n := by
  induction h generalizing cache log with
  | done => exact .done _ _
  | digest x _ _ _ ih => exact .query _ _ _ fun d => ih d _ _
  | challenge p _ _ _ ih =>
    rw [replay]
    split
    · exact .query _ _ _ fun y => ih y _ _
    · exact .query _ _ _ fun cell => ih _ _ _

def observe (p : Program Point D Y Cell O) (seed : Table (Value (Point := Point) D Y Cell)) :=
  (p.run seed, (p.queries seed).filterMap Slot.address)

def first (_ : Point) (x : Y × Y) := x.1

theorem agrees (outside : ByteArray → D) (hash : M → D) (aux : Point → Y)
    (cells : Table Cell) (p : Digest.Run Point Y ByteArray D O)
    (cache : Cache Point Addr) (log : List (M × D)) :
    let compiled := comp resolve first aux hash (supply e outside p) cache log
    let source := fun a => emit a (table a) (cells a)
    observe (replay e resolve emit table p cache log) (tape (combined e outside hash) aux cells) =
      ((compiled.run source).1, compiled.queries source) := by
  induction p generalizing cache log with
  | done => rfl
  | digest x next ih =>
    cases h : e.read x <;>
      simp only [observe, replay, Adaptive.Run.run, Adaptive.Run.queries, List.filterMap_cons,
        Slot.address, tape, record, combined, h, supply, comp] <;> exact ih _ _ _
  | challenge p next ih =>
    simp only [replay, supply, comp]
    cases h : (cache p).getD (resolve log p) with
    | none => exact ih (aux p) _ _
    | some a =>
      have step := ih (emit a (table a) (cells a))
        (Function.update cache p (some (some a))) log
      exact congrArg (fun x : O × List Addr => (x.1, a :: x.2)) step

omit [DecidableEq Point] in
theorem supply_play (outside : ByteArray → D) {A : Type} (p : Digest.Run Point Y ByteArray D A)
    (verify : A → Digest.Run Point Y M D O) :
    supply e outside (p.follow (fun x => encode e (verify x))) =
      (supply e outside p).follow verify := by
  induction p with
  | done a =>
    rw [Digest.Run.follow, supply, Digest.Run.follow]
    generalize verify a = q
    induction q with
    | done => rfl
    | challenge k _ ih => exact congrArg (Digest.Run.challenge k) (funext ih)
    | digest m _ ih =>
      rw [encode, supply, e.left]
      exact congrArg (Digest.Run.digest m) (funext ih)
  | challenge k _ ih => exact congrArg (Digest.Run.challenge k) (funext ih)
  | digest x _ ih =>
    rw [Digest.Run.follow, supply, supply]
    cases e.read x with
    | none => exact ih _
    | some m => exact congrArg (Digest.Run.digest m) (funext ih)

omit [DecidableEq Point] in
theorem play_total {A : Type} {p : Digest.Run Point Y ByteArray D A} {n q d : ℕ}
    (h : p.Total n) {verify : A → Digest.Run Point Y M D O}
    (lim : ∀ x, (verify x).Bound q d) :
    (p.follow fun x => encode e (verify x)).Total (n + (q + d)) := by
  induction h with
  | done a n =>
    have enc {v : Digest.Run Point Y M D O} {n : ℕ} (hv : v.Total n) :
        (encode e v).Total n := by
      induction hv with
      | done => exact .done _ _
      | challenge _ _ _ _ ih => exact .challenge _ _ _ ih
      | digest _ _ _ _ ih => exact .digest _ _ _ ih
    exact (enc (lim a).total).mono (Nat.le_add_left _ _)
  | challenge _ _ _ _ ih =>
    rw [Nat.succ_add]
    exact .challenge _ _ _ ih
  | digest _ _ _ _ ih =>
    rw [Nat.succ_add]
    exact .digest _ _ _ ih

end
end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.agrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.supply_play
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.play_total
