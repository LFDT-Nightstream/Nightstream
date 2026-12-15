import K30RomSealRepackLift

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

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)

section

variable (s : V29W29.Supply) (x : SetupFold.Input)

def reply (h : Oracle Body) :=
  h (Pages.key x.targets x.cert 86 x.slots ((search s x h).getD 0))

theorem reply_fixed (h g : Oracle Body)
    (agree : ∀ k : Key Body, k.rest.length < 200 → h k = g k) : reply s x h = reply s x g := by
  have same (n : Fin 4096) :
      h (Pages.key x.targets x.cert 86 x.slots n) = g (Pages.key x.targets x.cert 86 x.slots n) :=
    agree _ (by simp only [Pages.key,List.length_map,List.length_range]; decide)
  have eq : search s x h = search s x g := by
    unfold search Pages.find
    apply congrArg (fun f => (List.finRange 4096).find? f)
    funext n
    rw [same]
  unfold reply
  rw [eq,same]

theorem carried (β : ∀ g, Module.Basis (Fin (batch.planes g)) Zq E)
    (pt : (g : Fin 2) → Point (batch.opening g) E) (weight : Fin 2 → E)
    (h : Oracle Body) (test : Path E (Word Body) maxStages → Prop)
    (good : Generated s x β pt weight h test) :
    Suitable (successor s x β pt weight (reply s x h)) := by
  obtain ⟨n,found,r,read,_,_,sat⟩ := good
  rw [Registered.recorded _ _ _ _ (by decide),path_key _ _ _ _ (by decide)] at read
  have eq : reply s x h = r := by
    rw [reply,found,Option.getD_some]
    exact Option.some.inj read
  rw [eq]
  exact suitable s x β pt weight sat

end

variable (s : Supply) (A : Fresh.Key) (tables : Fin 3 → Table)
    (points : (g : Fin 3) → Point (root.opening g) E)
    (gen : Oracle Body → Targets × Certificate)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 57 → h k = g k) → gen h = gen g)
    (test : Path E (Word Body) maxStages → Prop)
    (pages : Oracle Body → SetupFold.PrefixInput)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 143 → h k = g k) → pages h = pages g)
    (β : ∀ g, Module.Basis (Fin (batch.planes g)) Zq E)
    (point : Oracle Body → (g : Fin 2) → Point (batch.opening g) E)
    (next : Oracle Body → Coefficient.Input)
    (fixed : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 200 → h k = g k) →
      point h = point g ∧ next h = next g)

def feed (h : Oracle Body) : Coefficient.Input :=
  let x := prepared s A tables points gen pages h
  let t := supply .v29w29 s
  {next h with table := successor t x β (point h) x.cert.opening.weight₁ (reply t x h)}

include early prior fixed in
theorem causal (h g : Oracle Body) (agree : ∀ k : Key Body, k.rest.length < 200 → h k = g k) :
    feed s A tables points gen pages β point next h =
    feed s A tables points gen pages β point next g := by
  have eq : prepared s A tables points gen pages h = prepared s A tables points gen pages g :=
    SetupFold.causal _ (prefix_fixed s A tables points gen early pages prior) h g
      fun k hk => agree k (by omega)
  obtain ⟨p,n⟩ := fixed h g agree
  simp only [feed,eq,p,n]
  exact congrArg (fun r => {next g with table := (successor (supply .v29w29 s)
    (prepared s A tables points gen pages g) β (point g)
    (prepared s A tables points gen pages g).cert.opening.weight₁ r)})
    (reply_fixed (supply .v29w29 s) (prepared s A tables points gen pages g) h g agree)

variable (γ : Module.Basis (Fin coefficient.opening.planes) Zq E) (pt : Point coefficient.opening E)

def Stages (h : Oracle Body) : Prop :=
  Both s A tables points gen test pages β point h ∧
    Lift.Generated (supply .v29w29 s) γ pt (feed s A tables points gen pages β point next h) h test

include early prior fixed in
theorem stages_bound :
    mass {h | ¬ Stages s A tables points gen test pages β point next γ pt h} < 1/2^19 := by
  have one := both_bound s A tables points gen early test pages prior β point
  have two := Lift.bound (supply .v29w29 s) γ pt _
    (causal s A tables points gen early pages prior β point next fixed) test
  refine lt_of_le_of_lt ((mass_mono ?_).trans (mass_or_le _ _))
    ((add_lt_add one two).trans (by norm_num))
  intro h failed
  by_cases good : Both s A tables points gen test pages β point h
  · exact .inr ⟨carried _ _ _ _ _ _ _ good.2.2,fun hit => failed ⟨good,hit⟩⟩
  · exact .inl good

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.reply
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.reply_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.carried
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.feed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.causal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Stages
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.stages_bound
