import K30Segments
import K30Challenges
import RecursiveFoldBatch

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.PrefixGame

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
open ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Compression.Verifier
open ProtogaLattice.Exec.IVC.AdaptiveFoldGame (V1Lane)
open NightstreamFPrime.Spec.Compression.Akita (Table Zq)
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)

noncomputable section

variable {e k : ℕ} {X : Fin k → V1Lane e} (S : CompressSetup (ℓ₀ := 6) X)
  (runs : Runs (ℓ₀ := 6) X) (W : Table)

theorem all_align {α : Type} (f g : Fin k → Game (Option α))
    (each : ∀ i, Early.Align Eq (Early.game (f i)) (Early.game (g i))) :
    Early.Align Eq (Early.game (allOf k f)) (Early.game (allOf k g)) := by
  induction k with
  | zero => exact .done rfl
  | succ n ih =>
    apply Early.Align.bind (each 0)
    rintro (_ | a) _ rfl
    · exact .done rfl
    · apply Early.Align.bind (ih (fun c => f c.succ) (fun c => g c.succ) (fun c => each c.succ))
      rintro r _ rfl
      exact .done rfl

theorem all_fits {α : Type} (f : Fin k → Game (Option α))
    (each : ∀ i, Early.Fits Reply (f i) 27) : Early.Fits Reply (allOf k f) (27*k) := by
  induction k with
  | zero => trivial
  | succ n ih =>
    rw [Nat.mul_succ, Nat.add_comm (27*n) 27]
    apply Early.fits_bind (each 0)
    rintro (_ | a)
    · trivial
    · exact Early.fits_bind (k := 0) (ih (fun c => f c.succ) (fun c => each c.succ)) fun _ => trivial

theorem fresh_align (U : Table) :
    Early.Align Eq (Early.game (allOf k (S.freshRun runs W)))
      (Early.game (allOf k (S.freshRun runs U))) := by
  apply all_align
  intro i
  refine .draw fun _ => .draw fun _ => ?_
  apply Early.Align.bind (Early.sumcheck_align ..)
  rintro r _ rfl
  exact .done rfl

theorem fresh_fits : Early.Fits Reply (allOf k (S.freshRun runs W)) (27*k) := by
  apply all_fits
  intro i
  refine ⟨by decide, ⟨_, fair_fields (by decide)⟩, fun _ =>
    ⟨by decide, ⟨_, fair_scalar⟩, fun _ => ?_⟩⟩
  exact Early.fits_bind (k := 0) (Early.sumcheck_fits ⟨_, fair_scalar⟩ ..) fun _ => trivial

abbrev Middle (steps : Fin k → ℕ) :=
  Statement (S.argParams steps) × (Fin S.lookups → Zq)

def fresh : Game (Option (Middle S (stepsOf runs))) :=
  Game.bind (allOf k (S.freshRun runs W)) fun fo => match fo with
    | none => .pure none
    | some f => .recv (Statement (S.argParams (stepsOf runs))) fun st =>
        .draw (Fin S.lookups → Zq) (tauBad (S.argParams (stepsOf runs)) W) fun τ =>
          .pure (if CompressSetup.Checks runs f st then some (st, τ) else none)

def stable (steps : Fin k → ℕ) (w : Table) (m : Middle S steps) : Prop :=
  m.2 ∉ tauBad (S.argParams steps) w → Relation (S.argParams steps) m.1 w

def clear (link : StateLinks (ℓ₀ := 6) X) : Prop :=
  ∃ f st, S.Clear ⟨runs, f, st, W⟩ link

theorem uniform (U : Table) :
    Early.Align Eq (Early.game (fresh S runs W)) (Early.game (fresh S runs U)) := by
  apply Early.Align.bind (fresh_align ..)
  rintro (_ | a) _ rfl
  · exact .done rfl
  exact .read fun _ => .draw fun _ => .done rfl

theorem fits (lookups : S.lookups = 4) : Early.Fits Reply (fresh S runs W) (27*k+1) := by
  apply Early.fits_bind (fresh_fits ..)
  rintro (_ | a)
  · trivial
  exact fun _ => ⟨by decide, exists_fair_base (S.argParams (stepsOf runs)) lookups,
    fun _ => trivial⟩

variable {S runs W} {link : StateLinks (ℓ₀ := 6) X}

theorem avoids (prem : S.Premises rate) (pre : ∀ c, (runs c).Pre (link c)) (W : Table) :
    (fresh S runs W).Avoids fun out =>
      ∀ m, out = some m → stable S (stepsOf runs) W m → clear S runs W link := by
  unfold fresh
  rw [avoids_bind]
  have h := (allOf_avoids k (S.freshRun runs W) _ fun c =>
    freshGame_avoids (freshTruth (X c).dk.cs.toSpec (X c).dk.cs.pubSet
      ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (X c).b
      (S.freshSlice (stepsOf runs) W c))).and_ends
    (allOf_ends k (S.freshRun runs W) (fun _ o => o.2.2.1.length = 6 + 19)
      fun _ => freshGame_ends)
  refine h.mono fun fo ⟨hfo, lengths⟩ => ?_
  rcases fo with _ | f
  · intro m hm
    cases hm
  · intro st τ ok m hm truth
    split at hm
    · rename_i checked
      cases hm
      exact ⟨f, st, CompressSetup.clear_of_checks prem pre (truth ok) checked
        (fun c => hfo f rfl c) (lengths f rfl)⟩
    · cases hm

theorem density (prem : S.Premises rate) (pre : ∀ c, (runs c).Pre (link c)) (W : Table) :
    (fresh S runs W).DensityLe rate := by
  have enough := prem.2 _ (CompressSetup.steps_of_pre pre)
  unfold fresh
  refine densityLe_bind (allOf_densityLe k _ fun c =>
    (freshGame_densityLe (freshTruth (X c).dk.cs.toSpec (X c).dk.cs.pubSet
      ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (X c).b
      (S.freshSlice (stepsOf runs) W c)) (Nat.le_add_right 1 _)).mono
      (enough.fresh_le c)) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
    fun fo _ => ?_
  rcases fo with _ | f
  · trivial
  intro st
  exact ⟨((Compression.Verifier.game_densityLe (S.vf (stepsOf runs)) enough.wf).mono
    enough.error_le st W).1, fun _ => trivial⟩

end
end ProtogaLattice.Akita.K30.PrefixGame

#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.all_align
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.all_fits
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.fresh_align
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.fresh_fits
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.uniform
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.fits
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.avoids
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.density
