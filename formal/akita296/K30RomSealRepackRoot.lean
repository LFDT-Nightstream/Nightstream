import K30RomSealRepackHonest

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open K30V29W29 (root rootVars rootBatch root_sized quotientDigits₀ rootDecode)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

theorem fits_of_range (x : SetupFold.Input) (range : RangeHolds 8 rootVars x.table) :
    FitsTable x := by
  intro i j k small
  rw [Shape.pack, coeff_ofCoeffs _ small]
  have inside : ((i.val * (batch.shape 1).blockLength + j.val) *
      (batch.shape 1).innerDegree + k) < 2 ^ rootVars := by
    have hi : i.val < 122 := i.isLt
    have hj : j.val < 2048 := j.isLt
    change k < 1024 at small
    change (i.val * 2048 + j.val) * 1024 + k < 268435456
    omega
  simpa using (rangeHolds_iff (b := 8) (by decide) rootVars x.table).mp range _ inside

variable (s : Supply) (A : Fresh.Key) (tables : Fin 3 → Table)
    (points : (g : Fin 3) → Point (root.opening g) E) (weights : Fin 3 → E)

def rootChallenge (v : SetupFold.View) : root.Challenge :=
  fun g i => (rootDecode E g (v (V29W29.index ⟨g,i⟩))).getD 0

def nextTable (v : SetupFold.View) :=
  let o := Registered.tower s A
  batchNext o.β o.key o.openKey rootVars root_sized.1 8 quotientDigits₀ tables
    points weights (rootChallenge v)

theorem range (v : SetupFold.View)
    (fit : ¬ Fit.unfit V29W29.index (Registered.tower s A).key tables v) :
    RangeHolds 8 rootVars (nextTable s A tables points weights v) := by
  let o := Registered.tower s A
  have valid := Batch.honestClaim_satisfies (B := root) (β := o.β) (key := o.key)
    (openKey := o.openKey) tables points weights (rootChallenge v) K30V29W29.honest.1
    (by intro g; fin_cases g <;> constructor <;> decide)
    (by intro g; fin_cases g <;> decide)
    (by unfold PathFits; exact ⟨by decide,by decide⟩)
    (fun g => Classical.byContradiction fun bad => fit ⟨g,bad⟩)
  exact (Batch.liftedFold_holds (fits := root_sized.1) (digits := quotientDigits₀)
    root_sized.2.2.2.2.1 (by constructor <;> decide) (by decide) root_sized.2.1
    rootBatch root_sized.2.2.1 valid).2.1

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)

variable (gen : Oracle Body → Targets × Certificate)
  (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 57 → h k = g k) → gen h = gen g)

def picked (h : Oracle Body) := (Restart.attempt (Restart.plan gen h) h).getD (0,0)

def drawn (h : Oracle Body) :=
  Extract.view (h (Restart.branchKey (Restart.plan gen h) (picked gen h)))

def produced (h : Oracle Body) := nextTable s A tables points
  (Restart.select gen h (picked gen h)).opening.weight (drawn gen h)

include early in
theorem determined (h g : Oracle Body) (agree : ∀ k : Key Body, k.rest.length < 143 → h k = g k) :
    produced s A tables points gen h = produced s A tables points gen g := by
  have same := Restart.stable gen early h g fun k hk => agree k (by omega)
  have branch (p : Fin 4 → Restart.Branch) (i : Fin 4 × Fin 4096) :
      h (Restart.branchKey p i) = g (Restart.branchKey p i) := by
    apply agree
    simp only [Restart.branchKey, Pages.key, List.length_map, List.length_range]
    decide
  have choose : picked gen h = picked gen g := by
    unfold picked Restart.attempt
    simp only [same,branch]
  unfold produced drawn Restart.select
  rw [choose,same,branch]

variable (test : Path E (Word Body) maxStages → Prop)

theorem produced_range (h : Oracle Body)
    (good : Fit.rootReady gen (fun _ => tables) s A test h) :
    RangeHolds 8 rootVars (produced s A tables points gen h) := by
  obtain ⟨p,found,_,_,_,r,recd,fit⟩ := good
  have e : picked gen h = p := by
    unfold Restart.run at found
    split at found
    · exact congrArg (fun o => Option.getD o (0,0)) found
    · cases found
  apply range
  have read : (Registered.point gen h p test).reply 58 =
      some (h (Restart.branchKey (Restart.plan gen h) p)) := by
    unfold Registered.point
    rw [Registered.recorded _ _ _ _ (by decide), path_key _ _ _ _ (by decide)]
    rfl
  have eq := Option.some.inj (read.symm.trans recd)
  unfold drawn
  rw [e,eq]
  exact fit

variable (pages : Oracle Body → SetupFold.PrefixInput)
  (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 143 → h k = g k) → pages h = pages g)

def withTable (h : Oracle Body) :=
  {pages h with table := produced s A tables points gen h}

include early prior in
theorem prefix_fixed (h g : Oracle Body) (agree : ∀ k : Key Body, k.rest.length < 143 → h k = g k) :
    withTable s A tables points gen pages h = withTable s A tables points gen pages g := by
  unfold withTable
  rw [prior h g agree,determined s A tables points gen early h g agree]

def prepared (h : Oracle Body) :=
  SetupFold.prepare (withTable s A tables points gen pages h) h

variable (β : ∀ g, Module.Basis (Fin (batch.planes g)) Zq E)
  (point : Oracle Body → (g : Fin 2) → Point (batch.opening g) E)

def Both (h : Oracle Body) : Prop :=
  let x := prepared s A tables points gen pages h
  Fit.rootReady gen (fun _ => tables) s A test h ∧
    SetupFold.choose (withTable s A tables points gen pages h) h ≠ none ∧
    Generated (supply .v29w29 s) x β (point h) x.cert.opening.weight₁ h test

include early prior in
theorem both_bound :
    mass {h | ¬ Both s A tables points gen test pages β point h} < 1/2^20 := by
  let before := withTable s A tables points gen pages
  let last := prepared s A tables points gen pages
  let first := {h | ¬ Fit.rootReady gen (fun _ => tables) s A test h}
  let second := {h | SetupFold.choose (before h) h = none}
  let third := {h | search (supply .v29w29 s) (last h) h = none}
  have fixed := prefix_fixed s A tables points gen early pages prior
  have one : mass first < 1/2^21 :=
    Fit.root_bound gen early (fun _ => tables) (fun _ _ _ => rfl) s A test
  have two : mass second < 1/2^22 := by
    unfold mass
    refine lt_of_eq_of_lt (Eq.trans (Finset.expect_congr rfl ?_)
      (SetupFold.prefix_failure before fixed)) ?_
    · intro h _
      simp only [second,Set.mem_ofPred_eq]
      exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
    · rw [show 4096 = 64*64 by decide, pow_mul]
      have sm : (3/4 : ℝ)^64 < 1/2^22 := by norm_num
      exact lt_of_le_of_lt (pow_le_of_le_one (by positivity) (by norm_num) (by decide)) sm
  have three : mass third < 1/2^180 :=
    bound (supply .v29w29 s) last (SetupFold.causal before fixed)
  have both := (mass_or_le second third).trans_lt (add_lt_add two three)
  refine lt_of_le_of_lt ((mass_mono ?_).trans (mass_or_le first _))
    ((add_lt_add one both).trans (by norm_num))
  intro h fail
  by_cases good : Fit.rootReady gen (fun _ => tables) s A test h
  · right
    by_cases found : SetupFold.choose (before h) h = none
    · exact .inl found
    right
    cases e : search (supply .v29w29 s) (last h) h with
    | none => exact e
    | some n =>
      have ok : FitsTable (last h) :=
        fits_of_range _ (produced_range s A tables points gen test h good)
      exact (fail ⟨good,found,generated _ _ β (point h) _ ok h test e⟩).elim
  · exact .inl good

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.fits_of_range
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.rootChallenge
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.nextTable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.range
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.picked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.drawn
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.produced
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.determined
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.produced_range
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.withTable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.prefix_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.prepared
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Both
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.both_bound
