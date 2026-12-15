import K30RomSealOffload

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open K30V29W29 hiding mass

def batch : Batch (Fin 2) where
  shape := ![{shapeS with blockLength := 64, blocks := 128, sourceBase := 576, sourceDigits := 7}, shapeW₁]
  carrierDegree _ := 256
  carrierPositive _ := ⟨by decide⟩
  planes _ := 2
  packing := ![2, 2]
  tower g := by fin_cases g <;> rfl
  fold := ![⟨23, 8, 6⟩, ⟨23, 8, 4⟩]
  openDegree := 256
  openDivides _ := ⟨2, rfl⟩
  openRank := 1
  chain := level₁.chain

def coefficient : Key20.Level where
  shape :=
  { innerDegree := 128, outerDegree := 128, divides := ⟨1, rfl⟩
    blocks := 76, blockLength := 2048, sourceBase := 8, sourceDigits := 1
    innerRank := 6, openingBase := 8, openingDigits := 22, certifiedBase := 8
    outerRank := 1, slices := 1, chain := some (Key20.maps 128) }
  opening := {
    carrierDegree := 64, planes := 2, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (Key20.maps 128) }
  fold := ⟨51, 8, 4⟩
  vars := 22
  batch := 4

def schedule : Schedule := {V29W29.schedule with
  offload := batch
  levels := .coefficient coefficient 51 :: V29W29.schedule.levels.tail}

theorem honest : (batch.shape 0).Honest := by
  constructor
  · constructor <;> decide
  · constructor <;> decide
  · decide
  · decide
  · unfold PathFits
    exact ⟨by decide,by decide⟩

theorem report_bounds : batchBound level₁ 23 0 = 24117156 ∧
    batchBound batch 23 0 = 24117156 := by decide

theorem sizes : batch.quotientRoom quotientDigits + 159552 =
    coefficient.shape.blocks * coefficient.shape.blockLength * coefficient.shape.innerDegree ∧
    coefficient.opening.quotientRoom coefficient.fold quotientDigits + 20608 =
      level₃.shape.blocks * level₃.shape.blockLength * level₃.shape.innerDegree ∧
    (batch.shape 0).blockLength = 2 ^ Nat.log 2 (batch.shape 0).blockLength ∧
    batch.cells ≤ 2 ^ vars₁ ∧ batch.quotientRoom quotientDigits ≤ 2 ^ vars₁ ∧
    batch.rowCount + 1 ≤ 2 ^ batch₁ ∧ schedule.views.length = 54 ∧
    (∀ i ∈ schedule.views, i.size ≤ 2 ^ 23) ∧
    (∃ i ∈ schedule.views, i.size = 2 ^ 23) := by decide

theorem covered : Covered V29W29.schedule.views schedule.views := by
  unfold Covered
  decide

theorem parameters :
    (schedule.views.map Setup.Instance.key) =
      (((((V29W29.schedule.views.map Setup.Instance.key).set 15 (1024,1,448,false,24117156)).set
        16 (256,1,11264,false,7)).set 23 (256,1,11000,false,7)).set
        27 (128,1,10032,false,7)).set 30 (128,1,1672,false,7) := by decide

def index := coordinates (size := 2048) batch (by rw [Fin.sum_univ_two]; decide)

theorem pad (s : V29W29.Supply) : (batch.shape 0).pad (V29W29.flat s) = V29W29.flat s := by
  funext i
  change (if i / (64 * 1024) < 128 then V29W29.flat s i else 0) = V29W29.flat s i
  split
  · rfl
  · exact (dite_eq_right (by omega : ¬i < 2 ^ 23) : V29W29.flat s i = 0).symm

def src (s : V29W29.Supply) :=
  (commit (Key.ofSetup s (batch.shape 0)) (V29W29.flat s)).2.source

theorem bounded (s : V29W29.Supply) (i : Fin (batch.shape 0).blocks) (col) :
    normInf (src s i col) ≤ 288 := by
  have base : Base (batch.shape 0).sourceBase (batch.shape 0).sourceDigits := by
    constructor <;> decide
  have digits := decompose_balanced base ((batch.shape 0).pack (V29W29.flat s) i)
  exact (vecNormInf_le_iff _ _).mp digits.vecNormInf_le col

def fits (g : Fin 2) (source : Fin (batch.shape g).blocks → (batch.shape g).Source)
    (v : SetupFold.View) : Prop :=
  Encodable (batch.fold g).responseBase (batch.fold g).responseDigits
    (response (batch.opening g) (fun i =>
      (decode₁ E g (v (index ⟨g,i⟩))).getD 0) source)

private theorem apart (g : Fin 2) : Function.Injective
    (fun i : Fin (batch.shape g).blocks => index ⟨g,i⟩) :=
  fun _ _ eq => eq_of_heq (Sigma.mk.inj (index.injective eq)).2

theorem setup (s : V29W29.Supply) : mass {v | ¬ fits 0 (src s) v} ≤ 1/2^15 := by
  have fair : SignFair (decode₁ E 0) := Replay.signFair_open K30Decoder.open256_fits rfl
  have sparse : ∀ slot c, decode₁ E 0 slot = some c → normSq c ≤ 23 :=
    fun _ _ found => (normSq_of_mem (decode₁_mem found)).le
  have le := response_unfit_le (batch.opening 0) (fun i => index ⟨0,i⟩) (apart 0)
    (fun _ => decode₁ E 0) (fun _ => fair) (fun _ => sparse) (src s) (bounded s)
    (b := 8) (δ := 6) (k := 35) (ℓ := 25) (by decide) (by decide) (by decide) (by decide)
  refine le.trans ?_
  norm_num [batch,shapeS]

theorem wide (w : SetupFold.Input) : mass {v | ¬ fits 1 w.src v} ≤ 1/2^25 := by
  have fair : SignFair (decode₁ E 1) := Replay.signFair_open K30Decoder.open256_fits rfl
  have sparse : ∀ slot c, decode₁ E 1 slot = some c → normSq c ≤ 23 :=
    fun _ _ found => (normSq_of_mem (decode₁_mem found)).le
  have le := response_unfit_le (batch.opening 1) (fun i => index ⟨1,i⟩) (apart 1)
    (fun _ => decode₁ E 1) (fun _ => fair) (fun _ => sparse) w.src w.small
    (b := 8) (δ := 4) (k := 47) (ℓ := 34) (by decide) (by decide) (by decide) (by decide)
  refine le.trans ?_
  norm_num [batch,shapeW₁]

def bits := foldWorkBits (Fintype.card batch.Block) batch.familyBits

theorem work_bits : bits = 5 := by
  have count : Fintype.card batch.Block = 250 := by
    unfold Batch.Block
    rw [Fintype.card_sigma, Fin.sum_univ_two]
    simp only [Fintype.card_fin]
    rfl
  rw [bits, count]
  decide


variable (s : V29W29.Supply)

def keep (x : SetupFold.Input) (a : Reply) : Prop :=
  a none ∈ workZeros (Replay.CodeSlot E) bits ∧
    fits 0 (src s) (Extract.view a) ∧ fits 1 x.src (Extract.view a)

theorem chance (x : SetupFold.Input) : 1/33 ≤ mass {a | keep s x a} := by
  have lower : 1 ≤ mass {v | fits 0 (src s) v ∧ fits 1 x.src v} + (1/2^15 + 1/2^25) := by
    have one : mass (Set.univ : Set SetupFold.View) = 1 := by unfold mass; simp
    have union := (mass_or_le {v | ¬ fits 0 (src s) v} {v | ¬ fits 1 x.src v}).trans
      (add_le_add (setup s) (wide x))
    refine one.ge.trans ((mass_mono ?_).trans ((mass_or_le _ _).trans (add_le_add le_rfl union)))
    intro v _
    by_cases a : fits 0 (src s) v
    · by_cases b : fits 1 x.src v
      · exact .inl ⟨a,b⟩
      · exact .inr (.inr b)
    · exact .inr (.inl a)
  have law := mass_view (workZeros (Replay.CodeSlot E) bits) {v | fits 0 (src s) v ∧ fits 1 x.src v}
  have rate : mass (workZeros (Replay.CodeSlot E) bits : Set (Replay.CodeSlot E)) = 1/32 := by
    rw [work_bits, SetupFold.work_mass 5 (by decide)]
    norm_num
  rw [rate] at law
  refine le_trans ?_ law.ge
  linarith

def plan (x : SetupFold.Input) : Pages.Plan :=
  ⟨x.targets, x.cert, x.slots, fun a => decide (keep s x a)⟩

def search (x : SetupFold.Input) (h : Oracle Body) :=
  Pages.find x.targets x.cert 86 x.slots (fun a => (plan s x).keep a = true) h

theorem kept (x : SetupFold.Input) (h : Oracle Body) {n : Fin 4096} (found : search s x h = some n)
    (test : Path E (Word Body) maxStages → Prop) :
    let c := Pages.put x.cert 86 x.slots n
    let point := (transcript maxStages test).final (.done (stream (present x.targets c))) h
    ∃ a, point.reply 144 = some a ∧ keep s x a := by
  have hit := Pages.accepted x.targets x.cert 86 x.slots (fun a => (plan s x).keep a = true)
    h found test
  exact ⟨_, Registered.recorded _ _ _ _ (by decide), of_decide_eq_true hit⟩

private theorem miss (x : SetupFold.Input) :
    (𝔼 a : Reply, if (plan s x).keep a then (0 : ℝ) else 1)^4096 ≤ (32/33 : ℝ)^4096 := by
  have sum : (𝔼 a : Reply, if (plan s x).keep a then (0 : ℝ) else 1) +
      mass {a | keep s x a} = 1 := by
    unfold mass
    rw [← Finset.expect_add_distrib]
    refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
    intro a _
    by_cases ok : keep s x a <;> simp [plan,ok]
  apply pow_le_pow_left₀
  · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
  · linarith [chance s x]

variable (gen : Oracle Body → SetupFold.Input)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 144 → h k = g k) → gen h = gen g)

include prior in
theorem exhausted :
    mass {h | search s (gen h) h = none} ≤ ((32/33 : ℝ)^64)^64 := by
  rw [← pow_mul, show 64 * 64 = 4096 by decide]
  have law := Pages.adaptive 86 (fun h => plan s (gen h)) (fun h g eq =>
    congrArg (plan s) (prior h g eq))
  unfold mass
  refine le_trans (le_of_eq (Eq.trans (Finset.expect_congr rfl ?_) law)) ?_
  · intro h _
    unfold search
    simp only [Set.mem_ofPred_eq,plan]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · exact le_trans (Finset.expect_le_expect fun h _ => miss s (gen h))
      (Finset.expect_const Finset.univ_nonempty _).le

theorem allowance : ((32/33 : ℝ)^64)^64 < 1/2^180 := by
  have a : (32/33 : ℝ)^64 < 7/50 := by norm_num
  calc
    _ < (7/50 : ℝ)^64 := by gcongr
    _ < _ := by norm_num


include prior in
theorem bound : mass {h | search s (gen h) h = none} < 1/2^180 :=
  lt_of_le_of_lt (exhausted s gen prior) allowance

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.batch
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.schedule
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.sizes
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.index
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.pad
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.src
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.setup
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.wide
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.work_bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.keep
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.chance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.kept
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.allowance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.report_bounds
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.covered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.parameters
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.coefficient
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.honest
