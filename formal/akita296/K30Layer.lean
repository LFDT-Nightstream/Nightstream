import K30Fresh
import K30Layout

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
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
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)

noncomputable section

variable {e k : ℕ} {X : Fin k → V1Lane e} (S : CompressSetup (ℓ₀ := 6) X) (steps : Fin k → ℕ)
  (link : StateLinks (ℓ₀ := 6) X) {Wire : Type} (names : Wire → Runs (ℓ₀ := 6) X)

def lead (runs : Runs (ℓ₀ := 6) X) (W : Table) : Game (Option (Middle S steps)) :=
  if h : stepsOf runs = steps then
    if ∀ c, (runs c).Pre (link c) then h ▸ fresh S runs W else .pure none
  else .pure none

def layer : Layer E Wire (Middle S steps) where
  lead w := lead S steps link (names w)
  post m W V := Split.post (S.vf steps) m.1 W V m.2
  key := Split.registered (S.argParams steps)
  good w W := clear S (names w) W link
  stable := stable S steps
  before := 27*k+1
  after := (S.argParams steps).witnessVars +
    ((S.argParams steps).laneVars + (S.argParams steps).keyBlockVars) + 2

structure Enough : Prop where
  prem : S.Premises rate
  legal : ∀ i, 0 < steps i ∧ steps i ≤ (X i).L
  lookups : S.lookups = 4
  claims : (S.argParams steps).claims ≤ 32
  span : (S.argParams steps).spanVars ≤ 30
  columns : (S.vf steps).columnVars = 2

variable {S steps}

private theorem vacuous {α : Type} {P : α → Prop} (g : Game α) (h : ∀ a, P a) :
    g.Avoids P := by
  induction g with
  | pure => exact h _
  | recv _ _ ih => exact fun m => ih m
  | draw _ _ _ ih => exact fun c _ => ih c

theorem post_sound (enough : Enough S steps) (m : Middle S steps) (W V : Table) :
    (Split.post (S.vf steps) m.1 W V m.2).Avoids fun out => ∀ r, out = some r →
      Split.Opens ![Split.registered (S.argParams steps), W, V] r → stable S steps W m := by
  have h := enough.prem.2 _ enough.legal
  by_cases ok : m.2 ∈ tauBad (S.argParams steps) W
  · exact vacuous _ (fun _ _ _ _ n => (n ok).elim)
  have main : (afterTables (S.vf steps) m.1 W).Avoids fun res =>
      ∀ a, res = some a → Relation (S.argParams steps) a.1 a.2 :=
    Compression.Verifier.game_avoids (S.vf steps) h.wf
      (countsNonzero_params _ _ _ _ _ _ _ _ h.small)
      (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) h.columns h.rows h.key_fits m.1 W
  exact (Split.avoids _ _ _ _ _ main ok).mono fun _ sound r ended opens _ => sound r ended opens

theorem sound (enough : Enough S steps) : (layer S steps link names).Sound Reply where
  lead_sound w W := by
    show (lead S steps link (names w) W).Avoids fun out =>
      ∀ m, out = some m → stable S steps W m → clear S (names w) W link
    unfold lead
    split
    · rename_i eq
      subst steps
      split
      · rename_i pre
        exact avoids enough.prem pre W
      · intro _ h; cases h
    · intro _ h; cases h
  post_sound := post_sound enough
  lead_uniform w W U := by
    change Early.Align Eq (Early.game (lead _ _ _ _ _)) (Early.game (lead _ _ _ _ _))
    unfold lead
    split
    · rename_i eq
      subst steps
      split
      · exact uniform _ _ _ _
      · exact .done rfl
    · exact .done rfl
  post_uniform _ _ _ _ _ := Split.align ..
  lead_staged w W := by
    show NightstreamFPrime.Spec.Compression.Akita.Extract.Staged Reply
      (Early.game (lead S steps link (names w) W)) (List.replicate (27*k+1) rate)
    unfold lead
    split
    · rename_i eq
      subst steps
      split
      · rename_i pre
        exact Early.staged (fits _ _ _ enough.lookups) (density enough.prem pre W)
      · trivial
    · trivial
  post_staged m W V := by
    have h := enough.prem.2 _ enough.legal
    exact Early.staged
      (Split.fits (S.vf steps) m.1 W V m.2
        (exists_fair_challenges _ enough.lookups enough.claims enough.span) ⟨_, fair_scalar⟩
        ⟨_, fair_fields (enough.columns.le.trans (by decide))⟩)
      (Split.density _ _ _ _ _ (((Compression.Verifier.game_densityLe _ h.wf).mono h.error_le) _ _))
  first := Nat.succ_pos _
  second := Nat.succ_pos _

end
end ProtogaLattice.Akita.K30.PrefixGame

#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.post_sound
#audit_axioms ProtogaLattice.Akita.K30.PrefixGame.sound
