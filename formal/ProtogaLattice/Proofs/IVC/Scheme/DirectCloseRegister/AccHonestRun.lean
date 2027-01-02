import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestRun

/-!
# The honest run past its first refresh: what its final proof holds

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

The register of `accSetup` is for a claim with at most `cap` pending steps a kind, hash
accumulators of the hosted kinds alone, and each accumulator's root the commitment to the
codeword of its message (`AccClaimFits`). Here the honest prover's final proof `proveDirectWith`
of any run is shown to be such a claim, with every witness already as its slot reads it. A run
of at most `(cap + 1) * (cap + 2)` steps has no accumulator of the refresh kind, so the
register that hosts the light kind's accumulator alone reads it. The register that hosts both
reads every run.

* `afterFolds_lights`, `afterFolds_refresh`, `afterFolds_next`, `afterFolds_round`: **the
  schedule's cycle of `cap + 2` folds**: `cap` light folds of the light slot, a refresh of the
  light slot by the refresh circuit, and a light fold of that circuit's step into the refresh
  slot.
* `refreshCount_refresh_early`: **no fold among the first `cap * (cap + 2) + cap + 1` refreshes
  the refresh slot.**
* `refreshCount_light_pos`, `refreshCount_refresh_pos`: fold `cap` refreshes the light slot and
  fold `cap * (cap + 2) + cap + 1` the refresh slot.
* `ProverState.Carries`, `first_carries`, `advance_carries`, `runWith_carries`: a book with a
  certificate holds an accumulator, and the honest run keeps it.
* `honest_rooted`: **each accumulator of the honest final proof has as root the commitment to
  the codeword of its opening's message.**
* `honest_pending_le`: each kind has at most `cap` pending steps.
* `honest_one_hosted`: **an honest state after at most `(cap + 1) * (cap + 2)` steps has no
  accumulator of the refresh kind.**
* `honest_steps_routed`: every pending step and the last step is as its slot reads it.
* `honest_light_present`, `honest_refresh_present`: **an honest state after at least `cap + 2`
  steps has an accumulator of the light kind**, and after more than `(cap + 1) * (cap + 2)`
  steps one of the refresh kind.
* `directAccWith_of_correct`, `directAcc_explicit`: the same of `proveDirectWith`.
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- **Light folds of the light slot**: from a schedule with the light kind last and an empty
light slot, `i ≤ cap` further folds leave the light kind last and the light slot at depth
`i`. -/
theorem afterFolds_lights {cap m c : ℕ} (start : afterFolds cap m = ⟨.light, ⟨0, c⟩⟩) :
    ∀ i, i ≤ cap → afterFolds cap (m + i) = ⟨.light, ⟨i, c⟩⟩
  | 0, _ => start
  | i + 1, within => by
    have below : i < cap := within
    rw [← Nat.add_assoc, afterFolds, afterFolds_lights start i below.le]
    simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace, below]

/-- **The refresh of the light slot**: fold `cap` after such a schedule is a refresh fold of
the light slot, and it leaves the refresh kind last and the light slot empty. -/
theorem afterFolds_refresh {cap m c : ℕ} (start : afterFolds cap m = ⟨.light, ⟨0, c⟩⟩) :
    afterFolds cap (m + cap + 1) = ⟨.refresh, ⟨0, c⟩⟩ := by
  rw [afterFolds, afterFolds_lights start cap le_rfl]
  simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace]

/-- **The light fold into the refresh slot**: while the refresh slot has depth below `cap`, the
fold after the refresh of the light slot is a light fold of the refresh slot. -/
theorem afterFolds_next {cap m c : ℕ} (start : afterFolds cap m = ⟨.light, ⟨0, c⟩⟩)
    (below : c < cap) : afterFolds cap (m + cap + 2) = ⟨.light, ⟨0, c + 1⟩⟩ := by
  rw [afterFolds, afterFolds_refresh start]
  simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace, below]

/-- **The schedule after `c ≤ cap` cycles of `cap + 2` folds**: the light kind ran last, the
light slot is empty and the refresh slot has depth `c`. -/
theorem afterFolds_round (cap : ℕ) :
    ∀ c, c ≤ cap → afterFolds cap (c * (cap + 2)) = ⟨.light, ⟨0, c⟩⟩
  | 0, _ => by
    rw [Nat.zero_mul]
    rfl
  | c + 1, within => by
    have below : c < cap := within
    have next := afterFolds_next (afterFolds_round cap c below.le) below
    rwa [show c * (cap + 2) + cap + 2 = (c + 1) * (cap + 2) by ring] at next

/-- **No fold among the first `cap * (cap + 2) + cap + 1` refreshes the refresh slot.** -/
theorem refreshCount_refresh_early (cap : ℕ) {n : ℕ} (early : n ≤ cap * (cap + 2) + cap + 1) :
    refreshCount cap .refresh n = 0 := by
  refine List.countP_eq_zero.mpr fun j member => ?_
  have below : j < n := List.mem_range.mp member
  have split : j / (cap + 2) * (cap + 2) + j % (cap + 2) = j := Nat.div_add_mod' j (cap + 2)
  have rest : j % (cap + 2) < cap + 2 := Nat.mod_lt _ (by omega)
  have cycles : j / (cap + 2) ≤ cap := by
    have bound : j < (cap + 1) * (cap + 2) := by
      have : (cap + 1) * (cap + 2) = cap * (cap + 2) + cap + 2 := by ring
      omega
    exact Nat.lt_succ_iff.mp ((Nat.div_lt_iff_lt_mul (by omega)).mpr bound)
  have start := afterFolds_round cap (j / (cap + 2)) cycles
  by_cases light : j % (cap + 2) ≤ cap
  · have at_ := afterFolds_lights start (j % (cap + 2)) light
    rw [split] at at_
    rw [at_]
    simp
  · have last : j % (cap + 2) = cap + 1 := by omega
    have strict : j / (cap + 2) < cap := by
      rcases Nat.lt_or_ge (j / (cap + 2)) cap with lt | ge
      · exact lt
      · have same : j / (cap + 2) = cap := le_antisymm cycles ge
        rw [same] at split
        omega
    have at_ := afterFolds_refresh start
    rw [show j / (cap + 2) * (cap + 2) + cap + 1 = j by omega] at at_
    rw [at_]
    simp [Schedule.kind, Schedule.activeDepth, Slots.get, strict]

/-- **Fold `cap` refreshes the light slot.** -/
theorem refreshCount_light_pos (cap : ℕ) {n : ℕ} (late : cap < n) :
    0 < refreshCount cap .light n := by
  refine List.countP_pos_iff.mpr ⟨cap, List.mem_range.mpr late, ?_⟩
  have at_ := afterFolds_lights (cap := cap) (m := 0) (c := 0) rfl cap le_rfl
  rw [Nat.zero_add] at at_
  rw [at_]
  simp [Schedule.kind, Schedule.activeDepth, Slots.get]

/-- **Fold `cap * (cap + 2) + cap + 1` refreshes the refresh slot.** -/
theorem refreshCount_refresh_pos (cap : ℕ) {n : ℕ} (late : cap * (cap + 2) + cap + 1 < n) :
    0 < refreshCount cap .refresh n := by
  refine List.countP_pos_iff.mpr ⟨cap * (cap + 2) + cap + 1, List.mem_range.mpr late, ?_⟩
  rw [afterFolds_refresh (afterFolds_round cap cap le_rfl)]
  simp [Schedule.kind, Schedule.activeDepth, Slots.get]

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

/-- **A state whose books with a certificate hold an accumulator.** -/
structure ProverState.Carries (ps : R.ProverState) : Prop where
  acc : ∀ kind, (ps.book kind).exports ≠ [] → (ps.book kind).acc ≠ none

/-- The base step's books hold no certificate. -/
theorem first_carries (H : TwoSlot.Prover X.shape) (lay : ∀ kind, R.Layout kind)
    (z0 : X.shape.State) (ω : X.shape.Witness) : (R.first H lay z0 ω).Carries :=
  ⟨fun _ present => absurd rfl present⟩

/-- **A step of the honest prover keeps an accumulator in each book with a certificate**: a
light fold leaves both, and a refresh fold leaves the certificate's new accumulator. -/
theorem advance_carries (H : TwoSlot.Prover X.shape) (G : R.Certifier)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (lay : ∀ kind, R.Layout kind)
    (z0 : X.shape.State) (i : ℕ) {ps : R.ProverState} (carries : ps.Carries)
    (ω : X.shape.Witness) : (R.advance H G lay O z0 i ps ω).Carries := by
  have books : ∀ kind, (R.advance H G lay O z0 i ps ω).book kind = (R.fold G O ps).2 kind :=
    fun _ => rfl
  refine ⟨fun kind => ?_⟩
  rw [books, fold]
  cases ps.running.1.schedule.kind X.cap <;> dsimp only
  · by_cases same : kind = ps.running.1.schedule.previous
    · subst same
      rw [Function.update_self]
      exact carries.acc _
    · rw [Function.update_of_ne same]
      exact carries.acc kind
  · by_cases same : kind = ps.running.1.schedule.previous
    · subst same
      rw [Function.update_self]
      exact fun _ => Option.some_ne_none _
    · rw [Function.update_of_ne same]
      exact carries.acc kind

section Run

variable {H : TwoSlot.Prover X.shape} {G : R.Certifier}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}

/-- **Each accumulator of the honest final proof has as root the commitment on `O` to the
codeword of its opening's message**, for step codes that are the base code extended. -/
theorem honest_rooted {n : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube) (kind : CircuitKind)
    (inst : AccInstance (R.steps kind).acc.Digest K _ _ ν)
    (opening : (R.steps kind).SpotOpening (Ds kind))
    (present : (R.directClose Ds O ps).acc kind = some (inst, opening)) :
    inst.root = treeCommit (R.steps kind).acc O (R.steps kind).accHeight (R.steps kind).coords
      ((R.steps kind).step.code.encode opening.msg) := by
  obtain ⟨aW, book, same⟩ := Option.map_eq_some_iff.mp present
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj same
  have relation := (h.books kind).acc _ book
  refine relation.1.trans (congrArg _ ?_)
  rw [hcode kind]
  exact relation.2.1.symm

/-- **Each kind has at most `cap` pending steps in the honest final proof.** -/
theorem honest_pending_le {n : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n)
    (kind : CircuitKind) : ((R.directClose Ds O ps).pending kind).length ≤ X.cap := by
  change (ps.book kind).pending.length ≤ X.cap
  rw [h.tracks.count]
  exact h.tracks.within kind

/-- **An honest state after at most `(cap + 1) * (cap + 2)` steps has no accumulator of the
refresh kind**, for books that hold no accumulator before a certificate. -/
theorem honest_one_hosted {n : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n)
    (routed : ps.Routed) (early : n ≤ (X.cap + 1) * (X.cap + 2)) :
    (R.directClose Ds O ps).acc .refresh = none := by
  have bound : n - 1 ≤ X.cap * (X.cap + 2) + X.cap + 1 := by
    have : (X.cap + 1) * (X.cap + 2) = X.cap * (X.cap + 2) + X.cap + 2 := by ring
    omega
  have none : (ps.book .refresh).acc = none :=
    routed.acc .refresh (List.eq_nil_of_length_eq_zero (by
      rw [h.count, refreshCount_refresh_early X.cap bound]))
  change (ps.book .refresh).acc.map _ = _
  rw [none]
  rfl

/-- **Every step of the honest final proof is as its slot reads it**, for books whose pending
steps are. -/
theorem honest_steps_routed {n : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n)
    (routed : ps.Routed) :
    (∀ kind, ((R.directClose Ds O ps).pending kind).map routedStep =
        (R.directClose Ds O ps).pending kind) ∧
      routedStep (R.directClose Ds O ps).last = (R.directClose Ds O ps).last :=
  ⟨fun kind => (List.map_congr_left (routed.pending kind)).trans (List.map_id _),
    R.entryOf_routed _ h.one⟩

/-- **An honest state after at least `cap + 2` steps has an accumulator of the light kind**,
for books that hold an accumulator once they hold a certificate. -/
theorem honest_light_present {n : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n)
    (carries : ps.Carries) (late : X.cap + 2 ≤ n) :
    (R.directClose Ds O ps).acc .light ≠ none := by
  have certified : (ps.book .light).exports ≠ [] := fun empty => by
    have count := h.count .light
    have positive := refreshCount_light_pos X.cap (n := n - 1) (by omega)
    rw [empty, List.length_nil] at count
    omega
  intro absent
  exact carries.acc .light certified (Option.map_eq_none_iff.mp absent)

/-- **An honest state after more than `(cap + 1) * (cap + 2)` steps has an accumulator of the
refresh kind.** -/
theorem honest_refresh_present {n : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n)
    (carries : ps.Carries) (late : (X.cap + 1) * (X.cap + 2) < n) :
    (R.directClose Ds O ps).acc .refresh ≠ none := by
  have bound : X.cap * (X.cap + 2) + X.cap + 1 < n - 1 := by
    have : (X.cap + 1) * (X.cap + 2) = X.cap * (X.cap + 2) + X.cap + 2 := by ring
    omega
  have certified : (ps.book .refresh).exports ≠ [] := fun empty => by
    have count := h.count .refresh
    have positive := refreshCount_refresh_pos X.cap bound
    rw [empty, List.length_nil] at count
    omega
  intro absent
  exact carries.acc .refresh certified (Option.map_eq_none_iff.mp absent)

variable (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
  (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
  (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
  (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
  (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
  (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)

include hb hsys hG hwidth hlay hgood hD correct in
/-- **The honest run keeps an accumulator in each book with a certificate**: from an honest
state after step `i ≥ 1`, along witnesses valid from `z_i`, while the step count stays below
`q`. -/
theorem runWith_carries : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
    ps.Honest R O C₀ lat z0 i → ps.Carries → 1 ≤ i → i + ωs.length < q →
      R.ScheduledRun (afterFolds X.cap i) ps.zi ωs → (R.runWith H G lay D O z0 i ps ωs).Carries
  | [], _, _, _, carries, _, _, _ => carries
  | ω :: ωs, i, ps, h, carries, hi, fits, ⟨valid, later⟩ => by
    have next := R.advanceWith_honest hb hsys hG hwidth hlay hgood hD correct h hi
      (by simp only [List.length_cons] at fits; omega) ω (h.kindValid R hi valid)
    exact runWith_carries ωs (i + 1) _ next
      (R.advance_carries H G O (lay (R.foldCert G D O ps)) z0 i carries ω) (by omega)
      (by simp only [List.length_cons] at fits; omega) later

include hb hsys hG hcode hwidth hlay hgood hD correct in
/-- **The honest final proof of any run is one that the register past the first refresh
reads**, under the hypotheses of `directCompleteWith_of_correct`: the final proof
`proveDirectWith` of a run on the schedule of `1 ≤ n < q` steps has at most `cap` pending steps a
kind, each accumulator's root the commitment on `O` to the codeword of its opening's message, every
step as its slot reads it, and no accumulator of the refresh kind when `n ≤ (cap + 1) * (cap + 2)`.
It has an accumulator of the light kind when `cap + 2 ≤ n` and one of the refresh kind when `(cap +
1) * (cap + 2) < n`. -/
theorem directAccWith_of_correct (z0 : X.shape.State) (ω : X.shape.Witness)
    (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < q) :
    ∃ p, R.proveDirectWith Ds H G lay D O z0 (ω :: ωs) = some p ∧
      (∀ kind, (p.close.pending kind).length ≤ X.cap) ∧
      (∀ kind inst opening, p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit (R.steps kind).acc O (R.steps kind).accHeight
          (R.steps kind).coords ((R.steps kind).step.code.encode opening.msg)) ∧
      ((ω :: ωs).length ≤ (X.cap + 1) * (X.cap + 2) → p.close.acc .refresh = none) ∧
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
      routedStep p.close.last = p.close.last ∧
      (X.cap + 2 ≤ (ω :: ωs).length → p.close.acc .light ≠ none) ∧
      ((X.cap + 1) * (X.cap + 2) < (ω :: ωs).length → p.close.acc .refresh ≠ none) := by
  have length : (ω :: ωs).length = 1 + ωs.length := by simp only [List.length_cons]; omega
  have honest := (R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs valid
    short).1
  have start := R.firstWith_honest (O := O) (C₀ := C₀) hb hlay hgood hD correct (z0 := z0)
    (by omega) ω valid.1
  have routed := R.runWith_routed hb hsys hG hwidth hlay hgood hD correct ωs 1 _ start
    (R.first_routed H (lay D) z0 ω) le_rfl (by omega) valid.2
  have carries := R.runWith_carries hb hsys hG hwidth hlay hgood hD correct ωs 1 _ start
    (R.first_carries H (lay D) z0 ω) le_rfl (by omega) valid.2
  exact ⟨_, rfl, R.honest_pending_le (Ds := Ds) honest,
    R.honest_rooted (Ds := Ds) honest hcode,
    fun early => R.honest_one_hosted (Ds := Ds) honest routed early,
    (R.honest_steps_routed (Ds := Ds) honest routed).1,
    (R.honest_steps_routed (Ds := Ds) honest routed).2,
    fun late => R.honest_light_present (Ds := Ds) honest carries late,
    fun late => R.honest_refresh_present (Ds := Ds) honest carries late⟩

end Run

/-- **The honest final proof of any run, for the honest prover as a function**:
`directAccWith_of_correct` under the hypotheses of `directClose_complete_explicit`. -/
theorem directAcc_explicit (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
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
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q) :
    ∃ p, R.proveDirectWith Ds (X.prover lat) (R.honestCertifier O C₀) lay D O z0 (ω :: ωs) =
        some p ∧
      (∀ kind, (p.close.pending kind).length ≤ X.cap) ∧
      (∀ kind inst opening, p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit (R.steps kind).acc O (R.steps kind).accHeight
          (R.steps kind).coords ((R.steps kind).step.code.encode opening.msg)) ∧
      ((ω :: ωs).length ≤ (X.cap + 1) * (X.cap + 2) → p.close.acc .refresh = none) ∧
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
      routedStep p.close.last = p.close.last ∧
      (X.cap + 2 ≤ (ω :: ωs).length → p.close.acc .light ≠ none) ∧
      ((X.cap + 1) * (X.cap + 2) < (ω :: ωs).length → p.close.acc .refresh ≠ none) :=
  R.directAccWith_of_correct hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hcode hwidth hlay (fun _ _ h => h) hD
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ω ωs valid short

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
