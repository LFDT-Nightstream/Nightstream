import K30RomSealOffload

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open K30V29W29 (level₂ level₂_sized quotientDigits)
open Key20 (open64 open64_fits)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

structure Input where
  targets : Targets
  cert : Certificate
  table : Table
  slots : Wire.Opening.Slot

def decode := (Replay.CodeSlot.open open64 open64_fits :
  Replay.CodeSlot E → Option (Rq level₂.opening.carrierDegree))

def Input.src (x : Input) : Fin level₂.shape.blocks → level₂.shape.Source :=
  fun i => decompose level₂.shape.sourceBase (level₂.shape.pack x.table i)

theorem Input.small (x : Input) (i : Fin level₂.shape.blocks) (col) :
    normInf (x.src i col) ≤ 4 := by
  have radix : Radix level₂.shape.sourceBase := by constructor <;> decide
  have digits := decompose_balanced_of_radix radix level₂.shape.sourceDigits
    (level₂.shape.pack x.table i)
  exact (vecNormInf_le_iff _ _).mp digits.vecNormInf_le col

def fits (x : Input) (v : SetupFold.View) : Prop :=
  Encodable level₂.fold.responseBase level₂.fold.responseDigits
    (response level₂.opening (fun i => (decode (v (V29W29.index₂ i))).getD 0) x.src)

theorem unfit (x : Input) : mass {v | ¬ fits x v} ≤ 1/64 := by
  have fair : SignFair decode := Replay.signFair_open open64_fits rfl
  have sparse : ∀ slot c, decode slot = some c → normSq c ≤ 71 :=
    fun _ _ found => (normSq_of_mem (Replay.open_mem found).1).le
  have le := response_unfit_le level₂.opening V29W29.index₂ V29W29.index₂.injective
    (fun _ => decode) (fun _ => fair) (fun _ => sparse) x.src x.small
    (b := 8) (δ := 4) (k := 25) (ℓ := 18) (by decide) (by decide) (by decide) (by decide)
  refine le.trans ?_
  norm_num [level₂]

def bits := foldWorkBits level₂.shape.blocks (setBits false level₂.opening.carrierDegree)

theorem work_bits : bits = 7 := by decide

def keep (x : Input) (a : Reply) : Prop :=
  a none ∈ workZeros (Replay.CodeSlot E) bits ∧ fits x (Extract.view a)

theorem chance (x : Input) : 1/131 ≤ mass {a | keep x a} := by
  have lower : 1 ≤ mass {v | fits x v} + 1/64 := by
    have one : mass (Set.univ : Set SetupFold.View) = 1 := by unfold mass; simp
    refine one.ge.trans ((mass_mono ?_).trans ((mass_or_le {v | fits x v}
      {v | ¬ fits x v}).trans (add_le_add le_rfl (unfit x))))
    exact fun v _ => Classical.em (fits x v)
  have law := mass_view (workZeros (Replay.CodeSlot E) bits) {v | fits x v}
  have rate : mass (workZeros (Replay.CodeSlot E) bits : Set (Replay.CodeSlot E)) = 1/128 := by
    rw [work_bits, SetupFold.work_mass 7 (by decide)]
    norm_num
  rw [rate] at law
  refine le_trans ?_ law.ge
  linarith

def plan (x : Input) : Pages.Plan :=
  ⟨x.targets, x.cert, x.slots, fun a => decide (keep x a)⟩

def search (x : Input) (h : Oracle Body) :=
  Pages.find x.targets x.cert 142 x.slots (fun a => (plan x).keep a = true) h

theorem kept (x : Input) (h : Oracle Body) {n : Fin 4096} (found : search x h = some n)
    (test : Path E (Word Body) maxStages → Prop) :
    let c := Pages.put x.cert 142 x.slots n
    let point := (transcript maxStages test).final (.done (stream (present x.targets c))) h
    ∃ a, point.reply 200 = some a ∧ keep x a := by
  have hit := Pages.accepted x.targets x.cert 142 x.slots (fun a => (plan x).keep a = true)
    h found test
  exact ⟨_, Registered.recorded _ _ _ _ (by decide), of_decide_eq_true hit⟩

private theorem miss (x : Input) :
    (𝔼 a : Reply, if (plan x).keep a then (0 : ℝ) else 1)^4096 ≤ (130/131 : ℝ)^4096 := by
  have sum : (𝔼 a : Reply, if (plan x).keep a then (0 : ℝ) else 1) +
      mass {a | keep x a} = 1 := by
    unfold mass
    rw [← Finset.expect_add_distrib]
    refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
    intro a _
    by_cases ok : keep x a <;> simp [plan,ok]
  apply pow_le_pow_left₀
  · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
  · linarith [chance x]

variable (gen : Oracle Body → Input)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 200 → h k = g k) → gen h = gen g)

include prior in
theorem exhausted :
    mass {h | search (gen h) h = none} ≤ ((130/131 : ℝ)^64)^64 := by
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

theorem allowance : ((130/131 : ℝ)^64)^64 < 1/2^44 := by
  have a : (130/131 : ℝ)^64 < 123/200 := by norm_num
  calc
    _ < (123/200 : ℝ)^64 := by gcongr
    _ < _ := by norm_num

variable (s : Supply) (A : Fresh.Key) (test : Path E (Word Body) maxStages → Prop)

def tier :=
  let o := Registered.tower s A
  Tier.tensored (liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Key20.Level.vars level₂)
    (And.left level₂_sized) quotientDigits
    (And.left (And.right level₂_sized)) (Key20.Level.batch level₂)
    (And.left (And.right (And.right level₂_sized))) o.block₂ decode (track A reader).read 51
    200) level₂.tail

def Ready (x : Input) (p : Path E (Word Body) maxStages) : Prop :=
  let t := tier s A
  DecodesAt t.decode t.block t.start t.foldBits p ∧
    t.read.nonce (p.wire t.start) < responseTries ∧
    ∃ r, p.reply 200 = some r ∧ fits x (Extract.view r)

private theorem ready (x : Input) (p : Path E (Word Body) maxStages) (r : Reply)
    (recd : p.reply 200 = some r) (hit : keep x r) : Ready s A x p := by
  refine ⟨?_,nonce_bound (p.wire 200).body,r,recd,hit.2⟩
  have same : (tier s A).foldBits = bits := by
    simp only [tier,Tier.tensored,liftFold,bits]
  rw [same]
  refine ⟨r,recd,hit.1,?_⟩
  intro b
  exact Replay.open_isSome open64_fits rfl (by decide) _

def Done (h : Oracle Body) : Prop :=
  let x := gen h
  ∃ n, search x h = some n ∧
    Ready s A x ((transcript maxStages test).final
      (.done (stream (present x.targets (Pages.put x.cert 142 x.slots n)))) h)

include prior in
theorem bound : mass {h | ¬ Done gen s A test h} < 1/2^44 := by
  refine lt_of_le_of_lt ((mass_mono ?_).trans (exhausted gen prior)) allowance
  intro h fail
  cases e : search (gen h) h with
  | none => exact e
  | some n =>
    obtain ⟨r,recd,hit⟩ := kept _ _ e test
    exact (fail ⟨n,e,ready s A _ _ r recd hit⟩).elim

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.Input
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.decode
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.Input.src
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.Input.small
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.unfit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.work_bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.keep
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.chance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.kept
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.allowance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.tier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.Ready
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.Done
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Coefficient.bound
