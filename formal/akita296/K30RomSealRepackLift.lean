import K30RomSealRepackRoot
import K30RomSealCoefficient

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open K30V29W29 (vars₁ batch₁ quotientDigits)
open Key20 (open64_fits)
open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (s : V29W29.Supply) (x : SetupFold.Input)
  (β : ∀ g, Module.Basis (Fin (batch.planes g)) Zq E)
  (point : (g : Fin 2) → Point (batch.opening g) E) (weight : Fin 2 → E)

def successor (a : Reply) :=
  stateNext β (keys s) (Batch.OpenKey.ofSetup s batch) vars₁ sizes.2.2.2.1 8 quotientDigits
    (state s x) point weight (challenges a)

def Suitable (table : Table) : Prop :=
  RangeHolds 8 vars₁ table ∧ ∀ i, coefficient.shape.blocks *
    (coefficient.shape.blockLength * coefficient.shape.innerDegree) ≤ i → table i = 0

theorem suitable {a : Reply} (ok : Satisfies s x β point weight a) :
    Suitable (successor s x β point weight a) := by
  unfold Satisfies at ok
  refine ⟨?_,?_⟩
  · exact (Batch.liftedFold_holds (B := batch) (base := 8) (fits := sizes.2.2.2.1)
      (digits := quotientDigits) (by intro g; fin_cases g <;> rfl) (by constructor <;> decide)
      (by decide) sizes.2.2.2.2.1 batch₁ sizes.2.2.2.2.2.1 ok).2.1
  · intro i large
    have le : batch.quotientRoom quotientDigits ≤ i := le_trans (by decide) large
    exact FlatRelation.completion_of_le _
      (Batch.flatRelation_counts β _ _ vars₁ sizes.2.2.2.1 quotientDigits) _
      ((Batch.flatRelation_quotientEnd β _ _ vars₁ sizes.2.2.2.1 quotientDigits).trans_le le)

namespace Lift

def index : Fin coefficient.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)

theorem shape : coefficient.shape.Bounded := by
  constructor
  · constructor <;> decide
  · decide
  · decide
  · decide
  · unfold PathFits
    exact ⟨by decide,by decide⟩

def source (t : Table) (i : Fin coefficient.shape.blocks) :=
  coefficient.shape.embed (coefficient.shape.pack t i)

theorem small (t : Table) (ok : Suitable t) (i : Fin coefficient.shape.blocks) (j) :
    normInf (source t i j) ≤ 4 := by
  have digits : Balanced 8 (coefficient.shape.pack t i) := by
    intro u k hk
    rw [Shape.pack,coeff_ofCoeffs _ hk]
    apply (rangeHolds_iff (b := 8) (by decide) vars₁ t).mp ok.1
    have hi : i.val < 76 := i.isLt
    have hu : u.val < 2048 := u.isLt
    change k < 128 at hk
    change (i.val * 2048 + u.val) * 128 + k < 33554432
    omega
  have zero : j.2.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ j.2.isLt)
  rw [source,Shape.embed,ite_eq_left zero]
  exact (vecNormInf_le_iff _ _).mp digits.vecNormInf_le j.1

def challenge (v : SetupFold.View) (i : Fin coefficient.shape.blocks) :=
  (Coefficient.decode (v (index i))).getD 0

def fits (t : Table) (v : SetupFold.View) :=
  Encodable coefficient.fold.responseBase coefficient.fold.responseDigits
    (response coefficient.opening (challenge v) (source t))

theorem unfit (t : Table) (ok : Suitable t) : mass {v | ¬ fits t v} ≤ 1/16 := by
  have fair : SignFair Coefficient.decode := Replay.signFair_open open64_fits rfl
  have sparse : ∀ slot c, Coefficient.decode slot = some c → normSq c ≤ 71 :=
    fun _ _ found => (normSq_of_mem (Replay.open_mem found).1).le
  have le := response_unfit_le coefficient.opening index index.injective
    (fun _ => Coefficient.decode) (fun _ => fair) (fun _ => sparse) (source t) (small t ok)
    (b := 8) (δ := 4) (k := 23) (ℓ := 17) (by decide) (by decide) (by decide) (by decide)
  refine le.trans ?_
  norm_num [coefficient]

def bits := foldWorkBits coefficient.shape.blocks (setBits false coefficient.opening.carrierDegree)

theorem work_bits : bits = 7 := by decide

def keep (t : Table) (a : Reply) : Prop :=
  a none ∈ workZeros (Replay.CodeSlot E) bits ∧ fits t (Extract.view a)

theorem chance (t : Table) (ok : Suitable t) : 1/137 ≤ mass {a | keep t a} := by
  have lower : 1 ≤ mass {v | fits t v} + 1/16 := by
    have one : mass (Set.univ : Set SetupFold.View) = 1 := by unfold mass; simp
    refine one.ge.trans ((mass_mono ?_).trans ((mass_or_le {v | fits t v}
      {v | ¬ fits t v}).trans (add_le_add le_rfl (unfit t ok))))
    exact fun v _ => Classical.em (fits t v)
  have law := mass_view (workZeros (Replay.CodeSlot E) bits) {v | fits t v}
  have rate : mass (workZeros (Replay.CodeSlot E) bits : Set (Replay.CodeSlot E)) = 1/128 := by
    rw [work_bits, SetupFold.work_mass 7 (by decide)]
    norm_num
  rw [rate] at law
  refine le_trans ?_ law.ge
  linarith

def key := Key.ofSetup s coefficient.shape
def openKey := OpeningKey.ofSetup s coefficient.opening

variable (γ : Module.Basis (Fin coefficient.opening.planes) Zq E)
    (pt : Point coefficient.opening E)

def Satisfies (t : Table) (a : Reply) : Prop :=
  let c := challenge (Extract.view a)
  let claim := sourceClaim γ (key s) (openKey s) (source t) pt
  (NightstreamFPrime.Spec.Compression.Akita.honest γ (openKey s) pt coefficient.fold c
    (commitSource (key s) (source t)).2).Satisfies γ (claim.statement (key s) (openKey s)) c

theorem satisfies (t : Table) (a : Reply) (hit : keep t a) : Satisfies s γ pt t a :=
  sourceClaim_satisfies (O := coefficient.opening) (fold := coefficient.fold)
    (source t) pt (challenge (Extract.view a)) shape (by constructor <;> decide) (by decide)
    (by unfold PathFits; exact ⟨by decide,by decide⟩) hit.2

def output (t : Table) (a : Reply) :=
  liftNext γ (key s) (openKey s) coefficient.fold coefficient.vars (by decide)
    quotientDigits (source t) pt (challenge (Extract.view a))

theorem output_range (t : Table) (a : Reply) (hit : keep t a) :
    RangeHolds 8 coefficient.vars (output s γ pt t a) := by
  have h := satisfies s γ pt t a hit
  unfold Satisfies at h
  exact FlatRelation.completion_range _ (by constructor <;> decide)
    (h.alphabets.rangeHolds (by decide) (by decide) coefficient.vars)

def plan (y : Coefficient.Input) : Pages.Plan :=
  ⟨y.targets,y.cert,y.slots,fun a => decide (Suitable y.table → keep y.table a)⟩

def search (y : Coefficient.Input) (h : Oracle Body) :=
  Pages.find y.targets y.cert 142 y.slots (fun a => (plan y).keep a = true) h

private theorem miss (y : Coefficient.Input) :
    (𝔼 a : Reply, if (plan y).keep a then (0 : ℝ) else 1)^4096 ≤ (136/137 : ℝ)^4096 := by
  by_cases ok : Suitable y.table
  · have sum : (𝔼 a : Reply, if (plan y).keep a then (0 : ℝ) else 1) +
        mass {a | keep y.table a} = 1 := by
      unfold mass
      rw [← Finset.expect_add_distrib]
      refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
      intro a _
      by_cases k : keep y.table a <;> simp [plan,ok,k]
    apply pow_le_pow_left₀
    · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
    · linarith [chance y.table ok]
  · simp only [plan,ok,false_implies,decide_true,ite_true,Finset.expect_const Finset.univ_nonempty]
    apply pow_le_pow_left₀ <;> norm_num

variable (gen : Oracle Body → Coefficient.Input)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 200 → h k = g k) → gen h = gen g)

include prior in
private theorem estimate :
    mass {h | search (gen h) h = none} ≤ ((136/137 : ℝ)^64)^64 := by
  rw [← pow_mul, show 64 * 64 = 4096 by decide]
  have law := Pages.adaptive 142 (fun h => plan (gen h)) (fun h g eq =>
    congrArg plan (prior h g eq))
  unfold mass
  refine le_trans (le_of_eq (Eq.trans (Finset.expect_congr rfl ?_) law)) ?_
  · intro h _
    unfold search
    simp only [Set.mem_ofPred_eq,plan]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · exact le_trans (Finset.expect_le_expect fun h _ => miss (gen h))
      (Finset.expect_const Finset.univ_nonempty _).le

include prior in
theorem exhausted : mass {h | search (gen h) h = none} < 1/2^43 := by
  have a : (136/137 : ℝ)^64 < 627/1000 := by norm_num
  have allowance : ((136/137 : ℝ)^64)^64 < 1/2^43 := by
    calc
      _ < (627/1000 : ℝ)^64 := by gcongr
      _ < _ := by norm_num
  exact lt_of_le_of_lt (estimate gen prior) allowance

def Generated (y : Coefficient.Input) (h : Oracle Body)
    (test : Path E (Word Body) maxStages → Prop) : Prop :=
  ∃ n, search y h = some n ∧
    let c := Pages.put y.cert 142 y.slots n
    let p := (transcript maxStages test).final (.done (stream (present y.targets c))) h
    ∃ a, p.reply 200 = some a ∧ keep y.table a ∧ Satisfies s γ pt y.table a ∧
      RangeHolds 8 coefficient.vars (output s γ pt y.table a)

include prior in
theorem bound (test : Path E (Word Body) maxStages → Prop) :
    mass {h | Suitable (gen h).table ∧ ¬ Generated s γ pt (gen h) h test} < 1/2^43 := by
  refine lt_of_le_of_lt (mass_mono ?_) (exhausted gen prior)
  rintro h ⟨ok,fail⟩
  cases e : search (gen h) h with
  | none => exact e
  | some n =>
    let y := gen h
    have hit := Pages.accepted y.targets y.cert 142 y.slots (fun a => (plan y).keep a = true)
      h e test
    have k := of_decide_eq_true hit ok
    exact (fail ⟨n,e,_,Registered.recorded _ _ _ _ (by decide),k,
      satisfies s γ pt _ _ k,output_range s γ pt _ _ k⟩).elim

end Lift
end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.successor
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Suitable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.suitable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.index
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.shape
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.source
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.small
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.challenge
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.unfit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.work_bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.keep
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.chance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.key
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.openKey
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.Satisfies
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.satisfies
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.output
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.output_range
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.Generated
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Lift.bound
