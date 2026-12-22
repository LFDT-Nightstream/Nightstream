import tests.Research.CycloRefresh.Nested
import tests.Research.CycloRefresh.TwoRefresh

/-! # Public commitment equations on the two-refresh replay schedule -/

namespace ProtogaLattice.Research.CycloRefresh.Nested
open Replay Function Finset
open scoped Matrix
set_option maxRecDepth 8000
set_option maxHeartbeats 1000000
noncomputable section

abbrev Tape (t : ℕ) := Site t → R

structure Transcript (t κ : ℕ) where
  cm : Fin 11 → Vec κ
  hardCm : Coins → Vec κ
  lightCm : Coins → R → (j : Fin t) → (Fin j.val → R) → Vec κ

variable {m κ t : ℕ} (A : Matrix (Fin κ) (Fin m) R) (p : Transcript t κ)

def coins (u : Tape t) : Coins := fun i => u (reset i)

def lights (u : Tape t) : Fin t → R := fun i => u (light i)

def fresh (u : Tape t) (i : Fin t) :=
  p.lightCm (coins u) (u hard) i (fun j => lights u ⟨j.val, j.isLt.trans i.isLt⟩)

def anchor (u : Tape t) :=
  mixInputs p.cm (coins u) + (third + u hard) • p.hardCm (coins u)

def finalCm (u : Tape t) := anchor p u + mixTail (fresh p u) (lights u)

def Stable : Prop := ∀ (u : Tape t) (i : Fin t) (y : R),
  fresh p (update u (light i) y) = fresh p u

theorem stable_one (q : Transcript 1 κ) : Stable q := by
  intro u i y
  funext j
  have zero : j.val = 0 := by omega
  have same : coins (update u (light i) y) = coins u := by
    funext k
    simp [coins, reset, light]
  unfold fresh
  rw [same, update_of_ne (show hard ≠ light i by simp [hard, light])]
  apply congrArg (q.lightCm (coins u) (u hard) j)
  funext l
  have bad := l.isLt
  omega

theorem light_change (u : Tape t) (i : Fin t) (y : R) :
    anchor p (update u (light i) y) = anchor p u ∧
    lights (update u (light i) y) = update (lights u) i y := by
  have same : coins (update u (light i) y) = coins u := by
    funext j
    simp [coins, reset, light]
  constructor
  · rw [anchor, same, update_of_ne (show hard ≠ light i by simp [hard, light]), anchor]
  · funext j
    by_cases h : j = i
    · simp [lights, h]
    · simp [lights, light, h]

variable (D : Finset R) (accept : Tape t → Prop) (read : Tape t → Vec m) (w : Trial t D)

def Missing (u : Tape t) := A *ᵥ read u ≠ finalCm p u

def lightPair (a : Option (Fin 11)) (b : Bool) : Tail m κ t :=
  let u := result D accept w (a, b, none)
  let v := fun j => result D accept w (a, b, some j)
  ⟨fresh p u, lights u, fun j => v j (light j), read u, fun j => read (v j)⟩

def hardPair (a : Option (Fin 11)) : Handoff m κ t :=
  let u := result D accept w (a, false, none)
  let v := result D accept w (a, true, none)
  ⟨p.hardCm (coins u), u hard, v hard, lightPair p D accept read w a false,
    lightPair p D accept read w a true⟩

def decode : TwoRefresh m κ t :=
  let y := fun i => result D accept w (some i, false, none) (reset i)
  ⟨p.cm, coins w.1, y, hardPair p D accept read w none,
    fun i => hardPair p D accept read w (some i)⟩

theorem observed (inside : D ⊆ C) (stable : Stable p) (mem : w ∈ trials D (Site t))
    (ok : covered D accept w) (complete : ¬defect D accept (Missing A p read) w) :
    (decode p D accept read w).Observed A := by
  have opened (s : Slot t) : A *ᵥ read (result D accept w s) = finalCm p (result D accept w s) :=
    Classical.byContradiction fun bad => complete ⟨s, ok s, bad⟩
  have tails (a : Option (Fin 11)) (b : Bool) : (lightPair p D accept read w a b).Observed A
      (anchor p (result D accept w (a, b, none))) := by
    refine ⟨opened _, ?_⟩
    intro j
    let u := result D accept w (a, b, none)
    let v := result D accept w (a, b, some j)
    have pair := change_at D accept (p := path (a, b, none)) (i := light j) mem (ok (a, b, some j))
    have eq : v = update u (light j) (v (light j)) := pair.2.2.2
    refine ⟨inside pair.1, inside pair.2.1, pair.2.2.1, ?_⟩
    change A *ᵥ read v = anchor p u + mixTail (fresh p u) (update (lights u) j (v (light j)))
    have adj := light_change p u j (v (light j))
    have changeCm : finalCm p v = _ := congrArg (finalCm p) eq
    exact (opened _).trans (changeCm.trans (by rw [finalCm, adj.1, adj.2, stable]))
  have hardPairs (a : Option (Fin 11)) :
      (hardPair p D accept read w a).Observed A
        (mixInputs p.cm (coins (result D accept w (a, false, none)))) := by
    let u := result D accept w (a, false, none)
    let v := result D accept w (a, true, none)
    have pair := change_at D accept (p := path (a, false, none)) (i := hard) mem (ok (a, true, none))
    have eq : v = update u hard (v hard) := pair.2.2.2
    have same : coins v = coins u := by
      rw [eq]
      funext i
      simp [coins, reset, hard]
    refine ⟨inside pair.1, inside pair.2.1, Ne.symm pair.2.2.1, tails a false, ?_⟩
    have h : (lightPair p D accept read w a true).Observed A (anchor p v) := tails a true
    rw [anchor, same] at h
    exact h
  refine ⟨hardPairs none, ?_⟩
  intro i
  let v := result D accept w (some i, false, none)
  have pair := change_at D accept (p := []) (i := reset i) mem (ok (some i, false, none))
  have eq : v = update w.1 (reset i) (v (reset i)) := pair.2.2.2
  have same : coins v = update (coins w.1) i (v (reset i)) := by
    funext j
    by_cases hj : j = i
    · simp [coins, hj]
    · change v (reset j) = _
      rw [eq, update_of_ne (show reset j ≠ reset i by simp [reset, hj]), update_of_ne hj]
      rfl
  refine ⟨inside pair.1, inside pair.2.1, pair.2.2.1, ?_⟩
  have h : (hardPair p D accept read w (some i)).Observed A (mixInputs p.cm (coins v)) :=
    hardPairs (some i)
  rw [same] at h
  exact h

end
end ProtogaLattice.Research.CycloRefresh.Nested
