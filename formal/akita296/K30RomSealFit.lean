import NightstreamFPrime.Spec.Compression.Akita.FitChance
import K30RomSealRoot

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open K30V29W29

variable (block : root.Block → Coord)
    (keys : (g : Fin 3) → NightstreamFPrime.Spec.Compression.Akita.Key (root.shape g))
    (tables : Fin 3 → Table)

def source (g : Fin 3) := (commit (keys g) (tables g)).2.source

theorem bounded (g : Fin 3) (i : Fin (root.shape g).blocks) (col) :
    normInf (source keys tables g i col) ≤ 32768 := by
  have base : Base (root.shape g).sourceBase (root.shape g).sourceDigits := by
    fin_cases g <;> constructor <;> decide
  have le := (decompose_balanced base ((root.shape g).pack (tables g) i)).vecNormInf_le
  have size : (root.shape g).sourceBase / 2 = 32768 := by fin_cases g <;> rfl
  rw [size] at le
  exact (vecNormInf_le_iff _ _).mp le col

def unfit (look : Coord → Replay.CodeSlot E) : Prop :=
  ∃ g, ¬ Encodable (root.fold g).responseBase (root.fold g).responseDigits
    (response (root.opening g) (fun i => (rootDecode E g (look (block ⟨g,i⟩))).getD 0)
      (source keys tables g))

theorem root_unfit (injective : Function.Injective block) :
    mass {look | unfit block keys tables look} ≤ 1/2^106 := by
  let decode := fun g (_ : Fin (root.shape g).blocks) => rootDecode E g
  have fair : ∀ g i, SignFair (decode g i) :=
    fun _ _ => Replay.signFair_open Key20.open128_fits rfl
  have sparse : ∀ g i slot c, decode g i slot = some c → normSq c ≤ 31 :=
    fun g _ _ _ found => (normSq_of_mem (rootDecode_mem found)).le
  let src := source keys tables
  have bounds := bounded keys tables
  have apart : ∀ g, Function.Injective fun i : Fin (root.shape g).blocks => block ⟨g, i⟩ :=
    fun g a b same => eq_of_heq (Sigma.mk.inj (injective same)).2
  have key := response_unfit_le (root.opening 0) (fun i => block ⟨0, i⟩) (apart 0) (decode 0)
    (fair 0) (sparse 0) (src 0) (bounds 0) (b := 8) (δ := 9) (k := 132) (ℓ := 94)
    (by decide) (by decide) (by decide) (by decide)
  have wide := response_unfit_le (root.opening 1) (fun i => block ⟨1, i⟩) (apart 1) (decode 1)
    (fair 1) (sparse 1) (src 1) (bounds 1) (b := 8) (δ := 9) (k := 132) (ℓ := 94)
    (by decide) (by decide) (by decide) (by decide)
  have inverse := response_unfit_le (root.opening 2) (fun i => block ⟨2, i⟩) (apart 2)
    (decode 2) (fair 2) (sparse 2) (src 2) (bounds 2) (b := 8) (δ := 9) (k := 132) (ℓ := 94)
    (by decide) (by decide) (by decide) (by decide)
  refine (mass_mono fun look unfit => ?_).trans ((mass_exists_le Finset.univ fun g look =>
    ¬ Encodable (root.fold g).responseBase (root.fold g).responseDigits (response (root.opening g)
      (fun i => (decode g i (look (block ⟨g, i⟩))).getD 0) (src g))).trans ?_)
  · obtain ⟨g, bad⟩ := unfit
    exact ⟨g, Finset.mem_univ g, bad⟩
  · rw [Fin.sum_univ_three]
    refine (add_le_add (add_le_add key wide) inverse).trans ?_
    norm_num [root, Shape.key30, shapeW, shapeV]

open NightstreamFPrime.Spec.RandomOracle (expect_update)

private theorem at_key (j : Key Body) :
    mass {h : Oracle Body | unfit V29W29.index keys tables (Extract.view (h j))} ≤ 1/2^106 := by
  have le := root_unfit V29W29.index keys tables V29W29.index.injective
  rw [← mass_view_only] at le
  unfold NightstreamFPrime.Spec.RandomOracle.mass at le ⊢
  rw [expect_update j]
  simp only [Set.mem_ofPred_eq, Function.update_self, Finset.expect_const Finset.univ_nonempty]
  exact le

variable (gen : Oracle Body → Targets × Certificate)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 57 → h k = g k) → gen h = gen g)
    (src : Oracle Body → Fin 3 → Table)
    (fixed : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 58 → h k = g k) → src h = src g)

include early fixed in
theorem per_attempt (p : Fin 4 × Fin 4096) :
    mass {h : Oracle Body | unfit V29W29.index keys (src h)
      (Extract.view (h (Restart.branchKey (Restart.plan gen h) p)))} ≤ 1/2^106 := by
  unfold NightstreamFPrime.Spec.RandomOracle.mass
  rw [exchange (fun k : Key Body => k.rest.length = 58)]
  refine le_of_le_of_eq (Finset.expect_le_expect (g := fun _ => (1/2^106 : ℝ)) ?_)
    (Finset.expect_const Finset.univ_nonempty _)
  intro h _
  let merge (g : Oracle Body) := fun k : Key Body => if k.rest.length = 58 then g k else h k
  have prior (g : Oracle Body) : ∀ k : Key Body, k.rest.length < 58 → merge g k = h k :=
    fun k hk => ite_eq_right hk.ne
  have tables_eq (g) := fixed _ _ (prior g)
  have plan_eq (g) := Restart.stable gen early _ _ (prior g)
  have length : (Restart.branchKey (Restart.plan gen h) p).rest.length = 58 := by
    simp [Restart.branchKey, Pages.key]
  unfold merge at tables_eq plan_eq
  simp only [Set.mem_ofPred_eq, tables_eq, plan_eq, length, ↓reduceIte]
  exact at_key keys (src h) (Restart.branchKey (Restart.plan gen h) p)

include early fixed in
theorem selected :
    mass {h : Oracle Body | ∃ p, Restart.run gen h = some p ∧ unfit V29W29.index keys (src h)
      (Extract.view (h (Restart.branchKey (Restart.plan gen h) p)))} ≤ 1/2^92 := by
  let bad := fun p (h : Oracle Body) => unfit V29W29.index keys (src h)
    (Extract.view (h (Restart.branchKey (Restart.plan gen h) p)))
  refine (mass_mono fun h fail => ?_).trans ((mass_exists_le Finset.univ bad).trans ?_)
  · obtain ⟨p,_,hit⟩ := fail
    exact ⟨p,Finset.mem_univ p,hit⟩
  · refine (Finset.sum_le_sum (fun i _ => per_attempt keys gen early src fixed i)).trans ?_
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin,
      nsmul_eq_mul]
    norm_num

variable (s : Supply) (A : Fresh.Key) (test : Path E (Word Body) maxStages → Prop)

def rootReady (h : Oracle Body) : Prop :=
  ∃ p, Restart.run gen h = some p ∧
    let x := Registered.point gen h p test
    let o := Registered.tower s A
    let t := Registered.first s A
    RootLinked t 57 o.commit o.value o.place
      ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 57
        (track A reader).read o.value o.place).weights x) x ∧
    DecodesAt t.decode t.block t.start t.foldBits x ∧
    t.read.nonce (x.wire t.start) < responseTries ∧
    ∃ r, x.reply 58 = some r ∧ ¬ unfit o.block o.key (src h) (Extract.view r)

include early fixed in
theorem root_bound : mass {h | ¬ rootReady gen src s A test h} < 1/2^21 := by
  let empty := {h | Restart.run gen h = none}
  let o := Registered.tower s A
  let failure := {h | ∃ p, Restart.run gen h = some p ∧ unfit V29W29.index o.key (src h)
    (Extract.view (h (Restart.branchKey (Restart.plan gen h) p)))}
  have cost : mass empty < 1/2^22 := by
    unfold NightstreamFPrime.Spec.RandomOracle.mass
    refine lt_of_eq_of_lt (Finset.expect_congr rfl ?_) (Restart.bound gen early)
    intro h _
    by_cases yes : Restart.run gen h = none <;> simp [empty,yes]
  have loss : mass failure ≤ 1/2^92 := selected o.key gen early src fixed
  refine lt_of_le_of_lt ((mass_mono ?_).trans (mass_or_le empty failure))
    ((add_lt_add_of_lt_of_le cost loss).trans (by norm_num))
  intro h bad
  cases found : Restart.run gen h with
  | none => exact .inl found
  | some p =>
    right
    refine ⟨p,found,?_⟩
    by_contra fit
    have dec := Registered.decoded s A gen h p test found
    apply bad
    refine ⟨p,found,Registered.linked s A gen h p test found,dec.1,dec.2,
      h (Restart.branchKey (Restart.plan gen h) p),?_,fit⟩
    unfold Registered.point
    rw [Registered.recorded _ _ _ _ (by decide), path_key _ _ _ _ (by decide)]
    rfl

theorem setup_tail_limit (k ℓ : ℕ) (enough : 71*k ≤ 100*ℓ)
    (sized : 2 * ((level₁.shape 0).blocks * 23 * ((level₁.shape 0).sourceBase / 2)^2) * ℓ ≤
      (((level₁.fold 0).responseBase / 2 - 1) *
        ∑ u ∈ Finset.range (level₁.fold 0).responseDigits, (level₁.fold 0).responseBase ^ u)^2) :
    k ≤ 5 ∧ 49152 ≤ 2 * (((level₁.shape 0).blockLength * (level₁.shape 0).sourceDigits *
      (level₁.shape 0).innerDegree : ℕ) : ℝ) / 2^k := by
  have value : (((level₁.fold 0).responseBase / 2 - 1) *
        ∑ u ∈ Finset.range (level₁.fold 0).responseDigits, (level₁.fold 0).responseBase ^ u)^2 =
        112347^2 := by decide
  rw [value] at sized
  change 2*(64*23*1024^2)*ℓ ≤ 112347^2 at sized
  have small : k ≤ 5 := by omega
  refine ⟨small, ?_⟩
  change 49152 ≤ 2 * ((128 * 6 * 1024 : ℕ) : ℝ) / 2^k
  have lim : (2 : ℝ)^k ≤ 2^5 := pow_le_pow_right₀ (by norm_num) small
  rw [le_div_iff₀ (by positivity)]
  exact (mul_le_mul_of_nonneg_left lim (by norm_num : (0 : ℝ) ≤ 49152)).trans (by norm_num)

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.source
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.unfit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.root_unfit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.per_attempt
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.selected
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.setup_tail_limit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.rootReady
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Fit.root_bound
