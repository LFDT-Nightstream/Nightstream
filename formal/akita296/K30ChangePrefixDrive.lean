import K30ChangePrefixRequests

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

structure Input where
  recv : ∀ M : Type, [Nonempty M] → ℕ → ℕ → M
  reply : ℕ → Reply

variable (a : Input) {α β : Type}

def Input.draw (C : Type) [Fintype C] [Nonempty C] (k : ℕ) : C :=
  sample Reply C (a.reply k)

inductive Drives : ℕ → ℕ → Game α → ℕ → ℕ → α → Prop
  | done {k i x} : Drives k i (.pure x) k i x
  | draw {C : Type} [Fintype C] [Nonempty C] {bad next k i l j x} :
      Drives (k+1) 0 (next (a.draw C k)) l j x → Drives k i (.draw C bad next) l j x
  | recv {M : Type} [Nonempty M] {next k i l j x} :
      Drives k (i+1) (next (a.recv M k i)) l j x → Drives k i (.recv M next) l j x

variable {a} {k i l j n h : ℕ} {g : Game α} {x : α} {f : α → Game β} {y : β}

theorem Drives.bind (first : Drives a k i g l j x) (last : Drives a l j (f x) n h y) :
    Drives a k i (g.bind f) n h y := by
  induction first with
  | done => exact last
  | draw _ ih => exact .draw (ih last)
  | recv _ ih => exact .recv (ih last)

variable {W : Type} (read : Reader W) (wire : ℕ → W) (replies : ℕ → Reply)

def input : Input := ⟨fun M _ t => read.message M (wire t), replies⟩

def moves (k n : ℕ) : List (Reply × W) :=
  List.ofFn fun i : Fin n => (replies (k+i.val), wire (k+i.val+1))

theorem Drives.play (run : Drives (input read wire replies) k i g l j x) :
    ∀ m, l = k+m →
      (moves wire replies k m).foldl (fun game move => settle read move.2 (advance move.1 game) 0)
        (settle read (wire k) (Early.game g) i) = .pure x := by
  induction run with
  | done =>
    intros m eq
    have : m = 0 := by omega
    subst m
    simp only [moves, List.ofFn_zero, List.foldl_nil, Early.game, settle]
  | recv _ ih =>
    intro m eq
    simp only [Early.game, settle]
    exact ih m eq
  | @draw C _ _ bad next k i l j x run ih =>
    intro m eq
    have le : k + 1 ≤ l := by
      clear ih eq
      generalize k + 1 = t at run ⊢
      generalize 0 = u at run
      generalize next _ = game at run
      induction run with
      | done => exact Nat.le_refl _
      | recv _ h => exact h
      | draw _ h => exact Nat.le_trans (Nat.le_succ _) h
    cases m with
    | zero => omega
    | succ m =>
      have tail : moves wire replies k (m+1) =
          (replies k, wire (k+1)) :: moves wire replies (k+1) m := by
        rw [moves, List.ofFn_succ, moves]
        simp only [Fin.val_zero, Nat.add_zero, Fin.val_succ, ← Nat.add_assoc,
          Nat.add_right_comm k 1]
      rw [tail, List.foldl_cons]
      simp only [Early.game, settle, advance]
      exact ih m (by omega)

theorem Drives.position (run : Drives (input read wire replies) k 0 g l j x)
    (m : ℕ) (eq : l = k+m) :
    NightstreamFPrime.Spec.Compression.Akita.Extract.position read (Early.game g) (wire k) (moves wire replies k m) = .pure x :=
  run.play read wire replies m eq

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.Drives.bind
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.Drives.play
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.Drives.position
