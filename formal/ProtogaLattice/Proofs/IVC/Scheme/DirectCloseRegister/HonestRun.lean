import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestCells
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClose

/-!
# The honest run before its first refresh: what its final proof holds

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

The register of `registerSetup` is for a claim with no hash accumulator, and in the register of
the light kind alone for a last step of the light kind and no pending step of the refresh kind.
Here the honest prover's final proof `proveDirectWith` of a run of at most `cap + 1` steps is
shown to be such a claim, with every witness already as its slot reads it.

* `afterFolds_early`, `refreshCount_early`: **the first `cap` folds are light folds of the light
  slot**: the schedule after `n ≤ cap` folds is the light kind with depths `(n, 0)`, and no
  refresh fold is among them.
* `ProverState.Routed`: a state whose books hold no accumulator before a certificate and whose
  pending witnesses are as their slots read them.
* `entryOf_routed`, `first_routed`, `advance_routed`, `runWith_routed`: the honest run keeps it.
* `honest_early`: **an honest state after at most `cap + 1` steps** has a last step of the
  light kind, no hash accumulator, `n − 1` pending light steps, no pending refresh step, and
  every witness as its slot reads it.
* `directEarlyWith_of_correct`, `directEarly_explicit`: the same of `proveDirectWith`.
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- **The schedule after `n ≤ cap` folds**: the light kind ran last, the light slot has depth
`n` and the refresh slot depth `0`. -/
theorem afterFolds_early (cap : ℕ) : ∀ n, n ≤ cap → afterFolds cap n = ⟨.light, ⟨n, 0⟩⟩
  | 0, _ => rfl
  | n + 1, early => by
    have below : n < cap := early
    rw [afterFolds, afterFolds_early cap n below.le]
    simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace, below]

/-- **No refresh fold is among the first `cap` folds.** -/
theorem refreshCount_early (cap : ℕ) (kind : CircuitKind) {n : ℕ} (early : n ≤ cap) :
    refreshCount cap kind n = 0 := by
  refine List.countP_eq_zero.mpr fun j member => ?_
  have below : j < cap := (List.mem_range.mp member).trans_le early
  rw [afterFolds_early cap j below.le]
  simp [Schedule.kind, Schedule.activeDepth, Slots.get, below]

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)
open ProtogaLattice.Exec.Circuit.TwoSlotStep (routedStep routedWit)

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]

/-- **A state whose books are as the register reads them**: a kind's book holds no hash
accumulator while it holds no certificate, and each pending step's witness has `1` in its
constant column and the step's public input in its public columns. -/
structure ProverState.Routed (ps : R.ProverState) : Prop where
  acc : ∀ kind, (ps.book kind).exports = [] → (ps.book kind).acc = none
  pending : ∀ kind, ∀ e ∈ (ps.book kind).pending, routedStep e = e

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The step that a circuit wrote is as its slot reads it**, for an assignment with `1` in
column `0`. -/
theorem entryOf_routed (kind : CircuitKind) {z : Fin (2 ^ ℓz) → Fin q}
    (one : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) :
    routedStep (R.entryOf kind z) = R.entryOf kind z := by
  refine Prod.ext rfl (funext fun c => ?_)
  change routedWit _ (R.entryOf kind z).1 (R.entryOf kind z).2 c = toZ (z c)
  unfold routedWit
  by_cases zero : c.val = 0
  · rw [dite_eq_left zero, one c zero, toZ_one]
  · rw [dite_eq_right zero]
    by_cases inside : c.val ≤ X.w + X.w
    · rw [dite_eq_left inside]
      have column : c.val - 1 + 1 < 2 ^ ℓz := by have := c.isLt; omega
      change toZ ((X.cs kind).pubOf z ⟨c.val - 1, _⟩) = _
      rw [FqCCS.pubOf, dite_eq_left column]
      exact congrArg (fun a => toZ (z a)) (Fin.ext (by change c.val - 1 + 1 = c.val; omega))
    · rw [dite_eq_right inside]
      rfl

variable (H : TwoSlot.Prover X.shape) (G : R.Certifier)
  (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)

/-- The base step's books are empty. -/
theorem first_routed (lay : ∀ kind, R.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness) :
    (R.first H lay z0 ω).Routed :=
  ⟨fun _ _ => rfl, fun _ _ member => absurd member List.not_mem_nil⟩

/-- **A step of the honest prover keeps the books as the register reads them**, from a state
whose assignment has `1` in column `0`: a light fold appends the step that the circuit wrote,
and a refresh fold leaves a certificate. -/
theorem advance_routed (lay : ∀ kind, R.Layout kind) (z0 : X.shape.State) (i : ℕ)
    {ps : R.ProverState} (routed : ps.Routed)
    (one : ∀ j : Fin (2 ^ ℓz), j.val = 0 → ps.z j = 1) (ω : X.shape.Witness) :
    (R.advance H G lay O z0 i ps ω).Routed := by
  have books : ∀ kind, (R.advance H G lay O z0 i ps ω).book kind = (R.fold G O ps).2 kind :=
    fun _ => rfl
  have entry := R.entryOf_routed ps.running.1.schedule.previous one
  refine ⟨fun kind => ?_, fun kind => ?_⟩ <;> rw [books, fold]
  · cases ps.running.1.schedule.kind X.cap <;> dsimp only
    · by_cases same : kind = ps.running.1.schedule.previous
      · subst same
        rw [Function.update_self]
        exact routed.acc _
      · rw [Function.update_of_ne same]
        exact routed.acc kind
    · by_cases same : kind = ps.running.1.schedule.previous
      · subst same
        rw [Function.update_self]
        intro empty
        exact absurd empty (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _))
      · rw [Function.update_of_ne same]
        exact routed.acc kind
  · cases ps.running.1.schedule.kind X.cap <;> dsimp only
    · by_cases same : kind = ps.running.1.schedule.previous
      · subst same
        rw [Function.update_self]
        intro e member
        rcases List.mem_append.mp member with member | member
        · exact routed.pending _ e member
        · obtain rfl := List.mem_singleton.mp member
          exact entry
      · rw [Function.update_of_ne same]
        exact routed.pending kind
    · by_cases same : kind = ps.running.1.schedule.previous
      · subst same
        rw [Function.update_self]
        intro e member
        exact absurd member List.not_mem_nil
      · rw [Function.update_of_ne same]
        exact routed.pending kind

section Run

variable {O} {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)} {H} {G}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}
  (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
  (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
  (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
  (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
  (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)

include hb hsys hG hwidth hlay hgood hD correct in
/-- **The honest run keeps the books as the register reads them**: from an honest state after
step `i ≥ 1` with such books, along witnesses valid from `z_i`, while the step count stays
below `q`. -/
theorem runWith_routed : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
    ps.Honest R O C₀ lat z0 i → ps.Routed → 1 ≤ i → i + ωs.length < q →
      R.ScheduledRun (afterFolds X.cap i) ps.zi ωs → (R.runWith H G lay D O z0 i ps ωs).Routed
  | [], _, _, _, routed, _, _, _ => routed
  | ω :: ωs, i, ps, h, routed, hi, fits, ⟨valid, later⟩ => by
    have next := R.advanceWith_honest hb hsys hG hwidth hlay hgood hD correct h hi
      (by simp only [List.length_cons] at fits; omega) ω (h.kindValid R hi valid)
    exact runWith_routed ωs (i + 1) _ next
      (R.advance_routed H G O (lay (R.foldCert G D O ps)) z0 i routed h.one ω) (by omega)
      (by simp only [List.length_cons] at fits; omega) later

/-- **An honest state after at most `cap + 1` steps is one that the register of the light kind
alone reads.** From the invariant after `n` steps with `1 ≤ n ≤ cap + 1` and books as the
register reads them: the light kind ran last, no kind has a hash accumulator, the light kind
has `n − 1` pending steps and the refresh kind none, and each pending step and the last step
is as its slot reads it. -/
theorem honest_early {n : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n)
    (routed : ps.Routed) (early : n ≤ X.cap + 1) :
    ps.running.1.schedule.previous = .light ∧
      (∀ kind, (R.directClose Ds O ps).acc kind = none) ∧
      ((R.directClose Ds O ps).pending .light).length = n - 1 ∧
      (R.directClose Ds O ps).pending .refresh = [] ∧
      (∀ kind, ((R.directClose Ds O ps).pending kind).map routedStep =
        (R.directClose Ds O ps).pending kind) ∧
      routedStep (R.directClose Ds O ps).last = (R.directClose Ds O ps).last := by
  have schedule : ps.running.1.schedule = ⟨.light, ⟨n - 1, 0⟩⟩ := by
    rw [h.schedule]
    exact afterFolds_early X.cap (n - 1) (by omega)
  have depth : ∀ kind, ((ps.book kind).pending).length =
      (⟨n - 1, 0⟩ : Slots ℕ).get kind := fun kind => by
    rw [h.tracks.count, schedule]
  refine ⟨by rw [schedule], fun kind => ?_, depth .light,
    List.eq_nil_of_length_eq_zero (depth .refresh), fun kind => ?_,
    R.entryOf_routed _ h.one⟩
  · have none : (ps.book kind).acc = none := routed.acc kind (List.eq_nil_of_length_eq_zero (by
      rw [h.count, refreshCount_early X.cap kind (by omega)]))
    change (ps.book kind).acc.map _ = _
    rw [none]
    rfl
  · exact (List.map_congr_left (routed.pending kind)).trans (List.map_id _)

include hb hsys hG hwidth hlay hgood hD correct in
/-- **The honest final proof of a run of at most `cap + 1` steps is one that the register of
the light kind alone reads**, under the hypotheses of `directCompleteWith_of_correct`: the
final proof `proveDirectWith` of a run on the schedule of `1 ≤ n ≤ cap + 1` steps has a last step of
the light kind, no hash accumulator, `n − 1` pending light steps, no pending refresh step, and every
step as its slot reads it. -/
theorem directEarlyWith_of_correct (z0 : X.shape.State) (ω : X.shape.Witness)
    (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < q) (early : ωs.length ≤ X.cap) :
    ∃ p, R.proveDirectWith Ds H G lay D O z0 (ω :: ωs) = some p ∧
      p.running.1.schedule.previous = .light ∧ (∀ kind, p.close.acc kind = none) ∧
      (p.close.pending .light).length = ωs.length ∧ p.close.pending .refresh = [] ∧
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
      routedStep p.close.last = p.close.last := by
  have length : (ω :: ωs).length = 1 + ωs.length := by simp only [List.length_cons]; omega
  have honest := (R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs valid
    short).1
  have start := R.firstWith_honest (O := O) (C₀ := C₀) hb hlay hgood hD correct (z0 := z0)
    (by omega) ω valid.1
  have routed := R.runWith_routed hb hsys hG hwidth hlay hgood hD correct ωs 1 _ start
    (R.first_routed H (lay D) z0 ω) le_rfl (by omega) valid.2
  have facts := R.honest_early (Ds := Ds) honest routed (by omega)
  rw [length, Nat.add_sub_cancel_left] at facts
  exact ⟨_, rfl, facts⟩

end Run

/-- **The honest final proof of a run of at most `cap + 1` steps, for the honest prover as a
function**: `directEarlyWith_of_correct` under the hypotheses of
`directClose_complete_explicit`. -/
theorem directEarly_explicit (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
    (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind)
    (D : ∀ k, R.Cert k)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) (R.Verified O))
    (hD : ∀ k, R.Verified O k (D k))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    (early : ωs.length ≤ X.cap) :
    ∃ p, R.proveDirectWith Ds (X.prover lat) (R.honestCertifier O C₀) lay D O z0 (ω :: ωs) =
        some p ∧
      p.running.1.schedule.previous = .light ∧ (∀ kind, p.close.acc kind = none) ∧
      (p.close.pending .light).length = ωs.length ∧ p.close.pending .refresh = [] ∧
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
      routedStep p.close.last = p.close.last :=
  R.directEarlyWith_of_correct hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hwidth hlay (fun _ _ h => h) hD
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ω ωs valid short early

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
