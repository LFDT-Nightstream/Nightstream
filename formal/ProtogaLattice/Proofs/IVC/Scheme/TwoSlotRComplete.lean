import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRProver
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRBridge
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotComplete
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Complete
import ProtogaLattice.Implementation.Circuits.Gadgets.SpongeGen

/-!
# Completeness of the deployed final verifier of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
honest prover of `Spec.IVC.Scheme.TwoSlotR` folds on the lattice, keeps a book of pending step
instances for each kind, certifies a kind's pending instances at each refresh fold and once
more at the end. Each statement here names a function `O` on the sponge's states, with no
model and no probability, and none depends on the run's length beyond `n < q`. The certifier
and the final verifiers are correct on every `O`. The theorems on a run take `hlay`, that the
step circuits are complete when a refresh circuit's statement is certified on `O`, and that
hypothesis is what restricts `O`.

* `family_map`, `family_mem`, `mem_ofFn_family`: the family of a list.
* `refreshCount_succ`: the count of refresh folds of a kind, one fold on.
* `CompiledStep.certify_correct`, `certifier_correct`: **the honest certifier is correct** on
  every `O`: its certificate holds the inputs and the old accumulator, the compiled verifier
  accepts it, and its new accumulator is in the tree relation.
* `Book.Correct`, `Book.certify_correct`: a book whose pending instances satisfy the kind's
  system, whose accumulator is in the tree relation and whose certificates the compiled
  verifier accepts, and the honest certificate over such a book.
* `ProverState.Honest`: the invariant of the honest run. The books follow the state and are
  correct, the lattice slots open at the honest bounds, and the last assignment satisfies its
  circuit, which for a refresh circuit means that it verified the honest certificate.
* `entry_sat`, `commit_opens`, `out_commit`, `extension_hash`, `transition_of_fold`: a step
  instance satisfies its kind's system, the fresh instance of an assignment opens and carries
  its output state, and the augmented transition from its parts.
* `latticeFold_honest`, `fold_books`, `first_honest`, `advance_binds`, `advance_honest`,
  `run_honest`, `prove_honest`: **every step of the honest run satisfies its step circuit.**
* `tailSet_sat`, `length_tailSet_le`, `tailInputs_final`, `final_opens`, `final_short`,
  `final_checks`,
  `honest_accepts`: the final proof of an honest state is accepted.
* `StepComplete.mono`, `stepComplete_of_unchecked`: a step circuit that is complete under a
  check of the exported statement is complete under any check that implies it.
* `complete_of_correct`, `ideal_complete_of_correct`: completeness of the deployed and of the
  ideal final verifier for any correct certifier and any lattice prover with complete folds.
* `folds_correct`: the folds of the two-slot lattice prover are complete.
* `r_complete`: **completeness of deployed variant R.** The honest prover's final proof of
  every run on the schedule of fewer than `q` steps is accepted by `RAccepts` on every `O` at which
  the step circuits are complete (`hlay`).
* `r_complete_poseidon`: the same on DR-008's Poseidon2, a function that is a permutation at
  v1's `q`.
* `ideal_complete`: **the honest prover with its certificates is accepted by the ideal final
  verifier** at every bound that is at least each kind's number of refresh folds, on every `O`
  at which the step circuits are complete (`hlay`).

What these do not give. `certifier` is a choice among accepted certificates and not an
algorithm. The step circuits are hypotheses: `hlay` asks each circuit to be complete for the
deployed step relation, in which a refresh circuit is given a statement that some certificate
accepted on `O` has, and the layout's `write` is not given that certificate. So no statement
here holds on every `O` for given circuits. The deployed circuits run the compiled verifier on
Poseidon2 and meet `hlay` at `O = Duplex.poseidonZ q` alone
(`Proofs.FPrime.TwoSlot.RStepComplete`). The ideal circuits run no compiled verifier and meet
it on every `O` (`Proofs.FPrime.TwoSlot.RStepIdealComplete`, with `idealScheme_complete`).
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- The refresh folds of a kind among the first `n + 1` folds are those among the first `n`,
and fold `n` when the schedule selects a refresh of that kind's slot. -/
theorem refreshCount_succ (cap : ℕ) (kind : CircuitKind) (n : ℕ) :
    refreshCount cap kind (n + 1) = refreshCount cap kind n +
      if (afterFolds cap n).kind cap = .refresh ∧ (afterFolds cap n).previous = kind then 1
      else 0 := by
  unfold refreshCount
  rw [List.range_succ, List.countP_append, List.countP_singleton]
  simp only [decide_eq_true_eq]

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] [Fintype K] [DecidableEq K]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  (O : Block F r c → Block F r c)

/-- **The honest certificate of a compiled step is accepted.** Let the step's code be the
extension to `K` of `C₀`, read on the cube, the system's degree at most the step's, and both
trees of at least `2^ν` leaves. For public inputs and witnesses that satisfy the system and an
accumulator in the tree relation on `O`, the statement of `certify` holds the public inputs, the
commitment to the witnesses' base codewords and the accumulator in every old place, the
compiled verifier accepts the certificate on `O`, and its new accumulator is in the tree
relation with the returned witness. `O` is any function on the sponge's states. -/
theorem certify_correct (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (hsat : Z.step.system.FamilySat xs ws) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : AccWitness K k ν)
    (hR : treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system a W) :
    (Z.certify O C₀ xs ws a W).1.1 =
        ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, fun _ => a⟩ ∧
      Z.AcceptsOn O (Z.certify O C₀ xs ws a W).1.1 (Z.certify O C₀ xs ws a W).1.2.1
        (Z.certify O C₀ xs ws a W).1.2.2 ∧
      treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
        (Z.certify O C₀ xs ws a W).1.2.1 (Z.certify O C₀ xs ws a W).2 := by
  have h := Z.compiled_complete O C₀ hcode hdeg hnF hnA xs ws hsat (fun _ => a) (fun _ => W)
    fun _ => hR
  unfold certify
  rw [dite_eq_left h]
  exact ⟨rfl, h.choose_spec.choose_spec.choose_spec⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- A member of the family of a mapped list is the image of the member of the list's family,
for a list that is not empty. -/
theorem family_map {α β : Type} (width : ℕ) (f : α → β) {l : List α} (hl : l ≠ []) (d : β)
    (d' : α) (a : Fin width) : family width (l.map f) d a = f (family width l d' a) := by
  have hpos := List.length_pos_iff.mpr hl
  have hi : min a.val (l.length - 1) < l.length := by omega
  simp only [family, List.length_map]
  rw [List.getD_eq_getElem _ _ (by rwa [List.length_map]), List.getD_eq_getElem _ _ hi,
    List.getElem_map]

/-- Every member of the family of a list that is not empty is in the list: the filling repeats
a member. -/
theorem family_mem {α : Type} (width : ℕ) {l : List α} (hl : l ≠ []) (d : α) (a : Fin width) :
    family width l d a ∈ l := by
  have hpos := List.length_pos_iff.mpr hl
  have hi : min a.val (l.length - 1) < l.length := by omega
  rw [family, List.getD_eq_getElem _ _ hi]
  exact List.getElem_mem _

/-- Every element of a list of at most `width` elements is a member of its family. -/
theorem mem_ofFn_family {α : Type} {width : ℕ} {l : List α} (h : l.length ≤ width) (d : α)
    {x : α} (hx : x ∈ l) : x ∈ List.ofFn (family width l d) := by
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  refine (List.mem_ofFn' _ _).mpr ⟨⟨i, by omega⟩, ?_⟩
  show l.getD (min i (l.length - 1)) d = l[i]
  rw [show min i (l.length - 1) = i by omega, List.getD_eq_getElem _ _ hi]

namespace VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}

omit [NeZero q] in
/-- **The honest certifier of variant R is correct** on every function `O` on the sponge's
states: for compiled steps whose codes extend one base code `C₀`, whose systems have at most
their steps' degrees, and whose trees have at least `2^ν` leaves. -/
theorem certifier_correct [Fintype K] [DecidableEq K]
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (R.steps kind).step.system.degree ≤ (R.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight) :
    (R.certifier O C₀).Correct R O C₀ := fun kind xs ws a W hsat hR =>
  (R.steps kind).certify_correct O C₀ (hcode kind) (hdeg kind) (hnF kind) (hnA kind) xs ws hsat
    a W hR

/-- **A book is correct** on `O` with the base code `C₀`: every pending instance satisfies the
kind's system, the accumulator is in the tree relation with its witness, and the compiled
verifier accepts every certificate. -/
structure Book.Correct (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)) {kind : CircuitKind} (b : R.Book kind) :
    Prop where
  pending : ∀ e ∈ b.pending, (R.steps kind).step.system.Sat e.1 e.2
  acc : ∀ aW, b.acc = some aW →
    treeAccRelation (R.steps kind).acc O (R.steps kind).accHeight (R.steps kind).coords
      (C₀.extend K) (R.steps kind).step.system aW.1 aW.2
  exports : ∀ C ∈ b.exports, R.Verified O kind C

omit [NeZero q] in
/-- **The honest certificate over a correct book.** For a correct certifier, a correct book and
a set of step instances that is not empty and satisfies the kind's system: the certificate
holds the family of the set's public inputs and the book's accumulator as its old one when the
book has one, the compiled verifier accepts it on `O`, and the book after it is correct, with
no pending instance, the certificate's new accumulator and the certificate as its last one. -/
theorem Book.certify_correct {G : R.Certifier} (hG : G.Correct R O C₀) {kind : CircuitKind}
    (b : R.Book kind) (hb : b.Correct R O C₀) {set : List (X.Pub × (Fin (2 ^ ℓz) → ZMod q))}
    (hset : set ≠ []) (hsat : ∀ e ∈ set, (R.steps kind).step.system.Sat e.1 e.2) :
    (b.certify G O set).1.1.xs = family _ (set.map Prod.fst) 0 ∧
      (∀ aW, b.acc = some aW → R.certOld (b.certify G O set).1 = aW.1) ∧
      R.Verified O kind (b.certify G O set).1 ∧
      (b.certify G O set).2.Correct R O C₀ ∧
      ∃ W, (b.certify G O set).2 =
        ⟨[], some (R.certNew (b.certify G O set).1, W), b.exports ++ [(b.certify G O set).1]⟩ := by
  have hfam : (R.steps kind).step.system.FamilySat
      (family (R.steps kind).fresh.width (set.map Prod.fst) 0)
      (family (R.steps kind).fresh.width (set.map Prod.snd) 0) := fun a => by
    rw [family_map _ Prod.fst hset 0 (0, 0) a, family_map _ Prod.snd hset 0 (0, 0) a]
    exact hsat _ (family_mem _ hset _ a)
  have hstart : treeAccRelation (R.steps kind).acc O (R.steps kind).accHeight
      (R.steps kind).coords (C₀.extend K) (R.steps kind).step.system
      (b.acc.getD (R.startAcc O kind)).1 (b.acc.getD (R.startAcc O kind)).2 := by
    cases hacc : b.acc with
    | none => exact accRelation_dummy _ (C₀.extend K).onCube _
    | some aW => exact hb.acc aW hacc
  obtain ⟨hstmt, hver, hrel⟩ := hG kind _ _ _ _ hfam hstart
  refine ⟨congrArg (·.xs) hstmt, fun aW hacc => ?_, hver, ⟨nofun, fun aW haW => ?_, fun C hC => ?_⟩,
    _, rfl⟩
  · have hold := congrArg (fun S : (R.steps kind).Statement => S.olds ⟨0, R.old⟩) hstmt
    refine hold.trans ?_
    rw [hacc]
    rfl
  · obtain rfl := Option.some.inj haW
    exact hrel
  · rcases List.mem_append.mp hC with hC | hC
    · exact hb.exports C hC
    · obtain rfl := List.mem_singleton.mp hC
      exact hver

/-- The step instance of an assignment with `1` in column `0` that satisfies its kind's CCS
satisfies the kind's system, for compiled steps on the kinds' systems. -/
theorem entry_sat (hsys : X.Compiles R.steps) (kind : CircuitKind) {z : Fin (2 ^ ℓz) → Fin q}
    (h0 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) (hsat : (X.cs kind).satC z = true) :
    (R.steps kind).step.system.Sat (R.entryOf kind z).1 (R.entryOf kind z).2 := by
  rw [hsys kind]
  exact ((X.cs kind).satC_iff_toSystem h0).mp hsat

variable [Fact (NonSquare q r)] [NeZero N]

/-- A step circuit that is complete when a refresh circuit's statement meets `Checked` is
complete when it meets any check that implies `Checked`. -/
theorem StepComplete.mono {kind : CircuitKind} {lay : R.Layout kind}
    {Checked Checked' : CircuitKind → RStmt q → Prop}
    (himp : ∀ k S, Checked' k S → Checked k S) (h : R.StepComplete kind lay Checked) :
    R.StepComplete kind lay Checked' := fun inp out hb hi hk hc =>
  h inp out hb hi hk fun hr hp => himp _ _ (hc hr hp)

/-- **A step circuit that is complete with nothing asked of the exported statement is complete
with every check.** -/
theorem stepComplete_of_unchecked {kind : CircuitKind} {lay : R.Layout kind}
    (Checked : CircuitKind → RStmt q → Prop) (h : R.StepComplete kind lay fun _ _ => True) :
    R.StepComplete kind lay Checked :=
  StepComplete.mono R (fun _ _ _ => trivial) h

/-- The fresh instance and witness that a circuit writes with an assignment that has `1` in
column `0`, satisfies the kind's CCS and that the kind's lane layout encodes open at norm
`b − 1`. -/
theorem commit_opens (hb : 2 ≤ X.b) (β : ℕ) (lat : ∀ kind, X.Layout kind) (kind : CircuitKind)
    {z : Fin (2 ^ ℓz) → Fin q} (h0 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1)
    (hsat : (X.cs kind).satC z = true) (henc : X.LaneEncodes kind z) :
    (X.opens (X.b - 1) β lat).fresh kind (R.commit kind z).1.inst (R.commit kind z).2 := by
  refine ⟨rfl, rfl, fun j => ?_, ?_⟩
  · exact ((X.lay kind).infNorm_encodeLaneC_le _ henc.2 j).trans (by omega)
  · show (X.cs kind).satC (pubZC (X.lay kind) (X.cs kind) ((X.cs kind).pubOf z)
      ((X.lay kind).encodeLaneC z)) = true
    have hz : pubZC (X.lay kind) (X.cs kind) ((X.cs kind).pubOf z)
        ((X.lay kind).encodeLaneC z) = z := (X.oneSlot kind).pubZC_encodeLaneC _ h0 henc
    rw [hz]
    exact hsat

/-- The fresh instance that a circuit writes with an assignment carries the assignment's output
state. -/
theorem out_commit (kind : CircuitKind) (z : Fin (2 ^ ℓz) → Fin q) :
    R.scheme.out (R.commit kind z).1 = (X.cs kind).outOf z :=
  rfl

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The state hash of the side state's extension is the state hash of variant R. -/
theorem extension_hash : R.extension.hash = R.stateHash := by
  simp only [extension]

/-- **The augmented transition of variant R past the base step**, from its parts: an
application step or a rest, the state hash of the output, a fresh instance that carries the hash of the
input state, an accepted lattice fold and the side state's update. -/
theorem transition_of_fold {inp : Input R.types} {out : Output R.types}
    (valid : X.stepOrRest inp.zi inp.witness) (hz : out.zNext = X.F inp.zi inp.witness)
    (hx : out.x = R.stateHash (inp.next out)) (hi : 0 < inp.iteration)
    (hout : R.scheme.out inp.fresh = R.stateHash inp.prior)
    (hv : TwoSlot.verify X.cap X.folds inp.key inp.running.1 inp.fresh inp.proof.1 =
      some out.runningNext.1)
    (hnext : out.runningNext.2 = R.next inp.running.1 inp.running.2 inp.fresh inp.proof.2) :
    R.scheme.Transition inp out := by
  refine (Scheme.extend_transition X.schemeWithRest R.extension inp out).mpr
    ⟨valid, hz, ?_, Or.inr ⟨hi, ?_, hv, hnext⟩⟩
  · rw [R.extension_hash]
    exact hx
  · rw [R.extension_hash]
    exact hout

/-- **The invariant of the honest run** after step `i ≥ 1` from `z_0`, on `O` with the base
code `C₀` and the lattice openings of the layouts `lat`. The books follow the state and are
correct, each kind has as many certificates as refresh folds refreshed it, the schedule is the
one after `i − 1` folds, both slots open at the honest bounds, the fresh instance opens, the
assignment `z` of the circuit that wrote it has `1` in column `0` and satisfies that circuit's
CCS, and the fresh instance carries the hash of `(vk, i, z_0, z_i, U_i)`. -/
structure ProverState.Honest (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)) (lat : ∀ kind, X.Layout kind)
    (z0 : X.shape.State) (i : ℕ) (ps : R.ProverState) : Prop where
  tracks : ps.Tracks R
  books : ∀ kind, (ps.book kind).Correct R O C₀
  count : ∀ kind, (ps.book kind).exports.length = refreshCount X.cap kind (i - 1)
  schedule : ps.running.1.schedule = afterFolds X.cap (i - 1)
  opens : (X.opens (X.b - 1) 0 lat).slots X.cap (limit X.K) ps.running.1 ps.witness
  fresh : (X.opens (X.b - 1) 0 lat).fresh ps.fresh.kind ps.fresh.inst ps.w
  one : ∀ j : Fin (2 ^ ℓz), j.val = 0 → ps.z j = 1
  sat : (X.cs ps.fresh.kind).satC ps.z = true
  out : R.scheme.out ps.fresh = R.stateHash ⟨X.ppElems, i, z0, ps.zi, ps.running⟩

section Run

variable {H : TwoSlot.Prover X.shape} {G : R.Certifier} {lay : ∀ kind, R.Layout kind}
  {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}

/-- A witness valid for the kind of step `i` of a whole run is valid for the kind that the
honest state's schedule selects after step `i ≥ 1`. -/
theorem ProverState.Honest.kindValid {i : ℕ} {ps : R.ProverState}
    (h : ps.Honest R O C₀ lat z0 i) (hi : 1 ≤ i) {ω : X.shape.Witness}
    (valid : X.kindValid (afterFolds X.cap i).previous ps.zi ω) :
    X.kindValid (ps.running.1.schedule.kind X.cap) ps.zi ω := by
  obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
  rw [h.schedule]
  exact valid

/-- **The honest lattice fold is accepted** from slots that open at the honest bounds and a
fresh instance of the selected slot's kind that opens, for a lattice prover with complete
folds, and its result opens at the honest bounds of the advanced schedule. -/
theorem latticeFold_honest
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0) {ps : R.ProverState}
    (hopens : (X.opens (X.b - 1) 0 lat).slots X.cap (limit X.K) ps.running.1 ps.witness)
    (hkind : ps.fresh.kind = ps.running.1.schedule.previous)
    (hfresh : (X.opens (X.b - 1) 0 lat).fresh ps.fresh.kind ps.fresh.inst ps.w) :
    TwoSlot.verify X.cap X.folds X.ppElems ps.running.1 ps.fresh (R.latticeFold H ps).1 =
        some (R.latticeFold H ps).2.1 ∧
      (X.opens (X.b - 1) 0 lat).slots X.cap (limit X.K) (R.latticeFold H ps).2.1
        (R.latticeFold H ps).2.2 := by
  have active : ps.running.1.schedule.activeDepth ≤ X.cap := hopens.1 _
  have before : (X.opens (X.b - 1) 0 lat).acc ps.fresh.kind
      (limit X.K ps.running.1.schedule.activeDepth) ps.running.1.active
      (ps.witness.get ps.running.1.schedule.previous) := by
    rw [hkind]
    exact hopens.2 _
  simp only [latticeFold, Prover.fold]
  split
  · next selects =>
    obtain ⟨accepted, opens⟩ := correct.light ps.fresh.kind ps.running.1.active
      (ps.witness.get ps.running.1.schedule.previous) ps.fresh.inst ps.w _
      ((Schedule.kind_light_iff ..).mp selects) before hfresh
    refine ⟨(TwoSlot.verify_eq_some_iff ..).mpr ⟨hkind, selects.symm, active, _, accepted, rfl⟩,
      Opens.slots_next _ hopens ?_⟩
    rw [show (ps.running.1.schedule.advance X.cap).depths.get _ = _ from
      Schedule.advance_light selects]
    exact hkind ▸ opens
  · next selects =>
    have full : ps.running.1.schedule.activeDepth = X.config.cap :=
      le_antisymm active ((Schedule.kind_refresh_iff ..).mp selects)
    rw [full] at before
    obtain ⟨accepted, opens⟩ := correct.refresh ps.fresh.kind ps.running.1.active
      (ps.witness.get ps.running.1.schedule.previous) ps.fresh.inst ps.w before hfresh
    rw [← full] at accepted opens
    refine ⟨(TwoSlot.verify_eq_some_iff ..).mpr ⟨hkind, selects.symm, active, _, accepted, rfl⟩,
      Opens.slots_next _ hopens ?_⟩
    rw [show (ps.running.1.schedule.advance X.cap).depths.get _ = _ from
      Schedule.advance_refresh selects]
    exact hkind ▸ opens

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The honest fold keeps the books correct**, for a correct certifier: from correct books
and a folded instance that satisfies its kind's system, every book after the fold is correct,
and a refresh fold adds one certificate to the book of the kind it refreshes and none to the
other. -/
theorem fold_books (hG : G.Correct R O C₀) {ps : R.ProverState}
    (hbooks : ∀ kind, (ps.book kind).Correct R O C₀)
    (hentry : (R.steps ps.running.1.schedule.previous).step.system.Sat
      (R.entryOf ps.running.1.schedule.previous ps.z).1
      (R.entryOf ps.running.1.schedule.previous ps.z).2) (kind : CircuitKind) :
    ((R.fold G O ps).2 kind).Correct R O C₀ ∧
      ((R.fold G O ps).2 kind).exports.length = (ps.book kind).exports.length +
        if ps.running.1.schedule.kind X.cap = .refresh ∧ ps.running.1.schedule.previous = kind
          then 1 else 0 := by
  have hset : ∀ e ∈ (ps.book ps.running.1.schedule.previous).pending ++
      [R.entryOf ps.running.1.schedule.previous ps.z],
      (R.steps ps.running.1.schedule.previous).step.system.Sat e.1 e.2 := fun e he => by
    rcases List.mem_append.mp he with he | he
    · exact (hbooks _).pending e he
    · obtain rfl := List.mem_singleton.mp he
      exact hentry
  cases hkind : ps.running.1.schedule.kind X.cap with
  | light =>
    rw [R.fold_light G O hkind]
    dsimp only
    by_cases hk : kind = ps.running.1.schedule.previous
    · subst hk
      rw [Function.update_self]
      exact ⟨⟨hset, (hbooks _).acc, (hbooks _).exports⟩, by simp⟩
    · rw [Function.update_of_ne hk]
      exact ⟨hbooks kind, by simp⟩
  | refresh =>
    rw [R.fold_refresh G O hkind]
    dsimp only
    by_cases hk : kind = ps.running.1.schedule.previous
    · subst hk
      rw [Function.update_self]
      obtain ⟨-, -, -, hgood, W, hbook⟩ := Book.certify_correct R hG _ (hbooks _)
        (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _)) hset
      refine ⟨hgood, ?_⟩
      rw [hbook]
      simp
    · rw [Function.update_of_ne hk, ite_eq_right fun h => hk h.2.symm]
      exact ⟨hbooks kind, rfl⟩

variable (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
  (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
  (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
  (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)

include hb hlay correct in
/-- **The base step is honest**: step `0` with a witness valid at `z_0` leaves the invariant
after step `1`, for a light circuit that is complete for its layout and `1 < q`. -/
theorem first_honest (hq : 1 < q) (ω : X.shape.Witness) (valid : X.kindValid .light z0 ω) :
    (R.first H lay z0 ω).Honest R O C₀ lat z0 1 := by
  have htr : R.scheme.Transition
      ⟨X.ppElems, 0, z0, z0, R.scheme.default, H.blank, ω, (H.blankProof, R.blankStmt)⟩
      ⟨X.F z0 ω, R.scheme.default, R.stateHash ⟨X.ppElems, 1, z0, X.F z0 ω, R.scheme.default⟩⟩ :=
    (Scheme.extend_transition X.schemeWithRest R.extension _ _).mpr
      ⟨Or.inl valid, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩
  have hbinds := R.binds_of_transition (kind := .light) htr valid
    (fun h => absurd h (lt_irrefl 0)) nofun
  obtain ⟨h0, hsat, hout, -, henc⟩ := hlay .light _ _ hbinds hq (Or.inl rfl) nofun
  dsimp only at hout
  exact
    { tracks := R.first_tracks H lay z0 ω
      books := fun _ => ⟨nofun, nofun, nofun⟩
      count := fun _ => rfl
      schedule := rfl
      opens := ⟨fun slot => by cases slot <;> exact Nat.zero_le _,
        fun slot => by cases slot <;> exact correct.init _⟩
      fresh := R.commit_opens hb 0 lat .light h0 hsat henc
      one := h0
      sat := hsat
      out := (R.out_commit _ _).trans hout }

include hsys hG hwidth correct in
/-- **The selected circuit binds the honest step's input and output**: at step `i ≥ 1` from an
honest state with a witness valid at `z_i`, the input with the honest lattice fold's proof and
the honest fold's statement, and the output with `U_{i+1}` and its state hash, are bound by the
circuit that the schedule selects; and at a refresh fold the statement is certified on `O`. -/
theorem advance_binds {i : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 i)
    (hi : 1 ≤ i) (ω : X.shape.Witness) (valid : X.kindValid (ps.running.1.schedule.kind X.cap) ps.zi ω) :
    R.Binds (ps.running.1.schedule.kind X.cap)
        ⟨X.ppElems, i, z0, ps.zi, ps.running, ps.fresh, ω,
          ((R.latticeFold H ps).1, (R.fold G O ps).1)⟩
        ⟨X.F ps.zi ω,
          ((R.latticeFold H ps).2.1,
            R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1),
          R.stateHash ⟨X.ppElems, i + 1, z0, X.F ps.zi ω,
            ((R.latticeFold H ps).2.1,
              R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1)⟩⟩ ∧
      (ps.running.1.schedule.kind X.cap = .refresh →
        R.Certified O ps.running.1.schedule.previous (R.fold G O ps).1) := by
  obtain ⟨accepted, -⟩ := R.latticeFold_honest correct h.opens h.tracks.kind h.fresh
  have hentry : (R.steps ps.running.1.schedule.previous).step.system.Sat
      (R.entryOf ps.running.1.schedule.previous ps.z).1
      (R.entryOf ps.running.1.schedule.previous ps.z).2 := by
    have hfresh := R.entry_sat hsys ps.fresh.kind h.one h.sat
    rwa [h.tracks.kind] at hfresh
  have hchk : ps.running.1.schedule.kind X.cap = .refresh →
      R.RefreshChecks ps.running ps.fresh (R.fold G O ps).1 ∧
        R.Certified O ps.running.1.schedule.previous (R.fold G O ps).1 := fun hk => by
    obtain ⟨hxs, hold, hver, -, -⟩ := Book.certify_correct R hG
      (ps.book ps.running.1.schedule.previous) (h.books _)
      (set := (ps.book ps.running.1.schedule.previous).pending ++
        [R.entryOf ps.running.1.schedule.previous ps.z])
      (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _)) fun e he => by
        rcases List.mem_append.mp he with he | he
        · exact (h.books _).pending e he
        · obtain rfl := List.mem_singleton.mp he
          exact hentry
    rw [R.fold_refresh G O hk]
    exact ⟨R.refreshChecks_of_tracks h.tracks hk (hwidth _) hxs hold, _, rfl, hver⟩
  have htr := R.transition_of_fold
    (inp := ⟨X.ppElems, i, z0, ps.zi, ps.running, ps.fresh, ω,
      ((R.latticeFold H ps).1, (R.fold G O ps).1)⟩)
    (out := ⟨X.F ps.zi ω,
      ((R.latticeFold H ps).2.1, R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1),
      R.stateHash ⟨X.ppElems, i + 1, z0, X.F ps.zi ω,
        ((R.latticeFold H ps).2.1,
          R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1)⟩⟩)
    (X.kindValid_stepOrRest valid) rfl (by dsimp only [Input.next]) hi h.out accepted rfl
  have hbinds := R.binds_of_transition (kind := ps.running.1.schedule.kind X.cap) htr valid
    (fun _ => rfl) fun hk _ => (hchk hk).1
  exact ⟨hbinds, fun hk => (hchk hk).2⟩

include hb hsys hG hwidth hlay correct in
/-- **A step of the honest prover keeps the invariant**: step `i ≥ 1` with `i + 1 < q` and a
witness valid at `z_i`. The lattice fold is accepted. At a refresh fold the honest certificate
over the pending instances with the folded one is accepted by the compiled verifier, because
those instances satisfy their circuits, and its statement passes the refresh circuit's checks.
So the selected circuit, complete for its layout, writes an assignment that satisfies it. -/
theorem advance_honest {i : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 i)
    (hi : 1 ≤ i) (hlt : i + 1 < q) (ω : X.shape.Witness) (valid : X.kindValid (ps.running.1.schedule.kind X.cap) ps.zi ω) :
    (R.advance H G lay O z0 i ps ω).Honest R O C₀ lat z0 (i + 1) := by
  obtain ⟨accepted, opens⟩ := R.latticeFold_honest correct h.opens h.tracks.kind h.fresh
  have hsched := R.latticeFold_schedule H ps
  have hentry : (R.steps ps.running.1.schedule.previous).step.system.Sat
      (R.entryOf ps.running.1.schedule.previous ps.z).1
      (R.entryOf ps.running.1.schedule.previous ps.z).2 := by
    have hfresh := R.entry_sat hsys ps.fresh.kind h.one h.sat
    rwa [h.tracks.kind] at hfresh
  have hbooks := R.fold_books hG h.books hentry
  obtain ⟨hbinds, hcert⟩ := R.advance_binds hsys hG hwidth correct h hi ω valid
  obtain ⟨h0, hsat, hout, -, henc⟩ := hlay _ _ _ hbinds hlt (Or.inr rfl)
    fun hk _ => hcert hk
  dsimp only at hout
  obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
  exact
    { tracks := R.advance_tracks H G lay O z0 (j + 1) h.tracks ω
      books := fun kind => (hbooks kind).1
      count := fun kind => by
        show ((R.fold G O ps).2 kind).exports.length = refreshCount X.cap kind (j + 1)
        rw [(hbooks kind).2, h.count, refreshCount_succ, h.schedule]
        rfl
      schedule := by
        show (R.latticeFold H ps).2.1.schedule = afterFolds X.cap (j + 1)
        rw [hsched, h.schedule]
        rfl
      opens := opens
      fresh := R.commit_opens hb 0 lat _ h0 hsat henc
      one := h0
      sat := hsat
      out := (R.out_commit _ _).trans hout }

include hb hsys hG hwidth hlay correct in
/-- **Every step of the honest run satisfies its step circuit**: the honest steps from an
honest state after step `i ≥ 1`, with witnesses valid along the run from `z_i`, keep the
invariant while the step count stays below `q`, and take `z_i` through the application. -/
theorem run_honest : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
    ps.Honest R O C₀ lat z0 i → 1 ≤ i → i + ωs.length < q → R.ScheduledRun (afterFolds X.cap i) ps.zi ωs →
      (R.run H G lay O z0 i ps ωs).Honest R O C₀ lat z0 (i + ωs.length) ∧
        (R.run H G lay O z0 i ps ωs).zi = ωs.foldl R.scheme.step ps.zi
  | [], _, _, h, _, _, _ => ⟨h, rfl⟩
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩ => by
    have next := R.advance_honest hb hsys hG hwidth hlay correct h hi
      (by simp only [List.length_cons] at fits; omega) ω (h.kindValid R hi valid)
    obtain ⟨honest, state⟩ := run_honest ωs (i + 1) _ next (by omega)
      (by simp only [List.length_cons] at fits; omega) later
    rw [show i + 1 + ωs.length = i + (ω :: ωs).length by simp only [List.length_cons]; omega]
      at honest
    exact ⟨honest, state⟩

include hb hsys hG hwidth hlay correct in
/-- **The honest prover's last state is honest**: after a run on the schedule of `n ≥ 1` steps with
`n < q`, the state that the final proof is built from has the invariant at `n`, and its `z_n`
is the application's. -/
theorem prove_honest (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q) :
    (R.run H G lay O z0 1 (R.first H lay z0 ω) ωs).Honest R O C₀ lat z0 (ω :: ωs).length ∧
      (R.run H G lay O z0 1 (R.first H lay z0 ω) ωs).zi = (ω :: ωs).foldl R.scheme.step z0 := by
  have hlen : (ω :: ωs).length = 1 + ωs.length := by simp only [List.length_cons]; omega
  have start := R.first_honest (O := O) (C₀ := C₀) hb hlay correct (z0 := z0) (by omega) ω valid.1
  have hrun := R.run_honest hb hsys hG hwidth hlay correct ωs 1 _ start le_rfl (by omega)
    valid.2
  rw [hlen]
  exact hrun

end Run

section Final

variable {G : R.Certifier} {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}

omit [Fact (NonSquare q r)] [NeZero N] in
/-- Every step instance of a kind that no refresh step certified satisfies the kind's system,
for books that follow the state and are correct and a last assignment that satisfies its
circuit. -/
theorem tailSet_sat (hsys : X.Compiles R.steps) {ps : R.ProverState} (htracks : ps.Tracks R)
    (hbooks : ∀ kind, (ps.book kind).Correct R O C₀)
    (hone : ∀ j : Fin (2 ^ ℓz), j.val = 0 → ps.z j = 1)
    (hsat : (X.cs ps.fresh.kind).satC ps.z = true) (kind : CircuitKind) :
    ∀ e ∈ R.tailSet ps kind, (R.steps kind).step.system.Sat e.1 e.2 := by
  intro e he
  rcases List.mem_append.mp he with he | he
  · exact (hbooks kind).pending e he
  · split_ifs at he with hk
    · obtain rfl := List.mem_singleton.mp he
      subst hk
      have hfresh := R.entry_sat hsys ps.fresh.kind hone hsat
      rwa [htracks.kind] at hfresh
    · exact absurd he List.not_mem_nil

omit [Fact (NonSquare q r)] [NeZero N] in
/-- At most `cap + 1` step instances of a kind have no certificate at the end of a run. -/
theorem length_tailSet_le {ps : R.ProverState} (htracks : ps.Tracks R) (kind : CircuitKind) :
    (R.tailSet ps kind).length ≤ X.cap + 1 := by
  have hle : ps.running.1.schedule.depths.get kind ≤ X.cap := htracks.within kind
  rw [tailSet, List.length_append, htracks.count]
  split_ifs <;> simp only [List.length_cons, List.length_nil] <;> omega

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The public inputs that the final verifier asks the tail certificate of a kind to hold are
those of the honest prover's uncertified step instances of that kind. -/
theorem tailInputs_final {ps : R.ProverState} (htracks : ps.Tracks R)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (kind : CircuitKind) :
    R.tailInputs ps.running ps.fresh (R.final G O ps) kind =
      (R.tailSet ps kind).map Prod.fst := by
  rw [tailInputs, tailSet, List.map_append]
  refine congrArg _ ?_
  split_ifs with hk
  · subst hk
    rw [htracks.fresh, htracks.kind]
    rfl
  · rfl

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The honest final proof opens the last state's digests**, at a certificate width of
`cap + 1`: for a correct certifier, books that follow the state and are correct, and a last
assignment that satisfies its circuit. A kind's tail certificate holds every uncertified public
input of the kind, none repeated beyond the filling, and folds the accumulator whose digest
the state holds. -/
theorem final_opens (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1) {ps : R.ProverState}
    (htracks : ps.Tracks R) (hbooks : ∀ kind, (ps.book kind).Correct R O C₀)
    (hone : ∀ j : Fin (2 ^ ℓz), j.val = 0 → ps.z j = 1)
    (hsat : (X.cs ps.fresh.kind).satC ps.z = true) :
    (R.final G O ps).Opens R ps.running ps.fresh := by
  refine ⟨htracks.pending, fun kind C hC => ?_, fun kind hnone => ?_⟩
  · by_cases hne : R.tailSet ps kind = []
    · simp only [final, hne, ite_true, reduceCtorEq] at hC
    · obtain ⟨hxs, hold, -, -, W, hbook⟩ := Book.certify_correct R hG (ps.book kind)
        (hbooks kind) hne (R.tailSet_sat hsys htracks hbooks hone hsat kind)
      have hCeq : ((ps.book kind).certify G O (R.tailSet ps kind)).1 = C := by
        simpa only [final, hne, ite_false, Option.some.injEq] using hC
      subst hCeq
      refine ⟨fun x hx => ?_, fun d hd => ?_, W, ?_⟩
      · rw [R.tailInputs_final htracks O kind] at hx
        rw [certInputs, hxs]
        exact mem_ofFn_family (by
          rw [List.length_map, hwidth]
          exact R.length_tailSet_le htracks kind) 0 hx
      · rw [htracks.acc] at hd
        obtain ⟨aW, hacc, rfl⟩ := Option.map_eq_some_iff.mp hd
        rw [hold aW hacc]
      · simp only [final, hne, ite_false, hbook]
  · have hnil : R.tailSet ps kind = [] := by
      by_contra hne
      simp only [final, hne, ite_false, reduceCtorEq] at hnone
    refine ⟨by rw [R.tailInputs_final htracks O kind, hnil, List.map_nil], fun d hd => ?_⟩
    rw [htracks.acc] at hd
    obtain ⟨aW, hacc, rfl⟩ := Option.map_eq_some_iff.mp hd
    exact ⟨aW.1, aW.2, by simp only [final, hnil, ite_true, hacc], rfl⟩

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The honest final proof's pending lists hold at most `cap` public inputs a kind**: a
kind's book has as many pending instances as its slot's depth, which is within the cap. -/
theorem final_short (G : R.Certifier) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    {ps : R.ProverState} (htracks : ps.Tracks R) : (R.final G O ps).Short R := fun kind => by
  show ((ps.book kind).pending.map Prod.fst).length ≤ X.cap
  rw [List.length_map, htracks.count]
  exact htracks.within kind

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The honest final proof passes the final verifier's calls** on `O`: the compiled verifier
accepts each kind's tail certificate, and the decider accepts the accumulator it reads, for
compiled steps whose codes extend `C₀` on trees of at least `2^ν` leaves. -/
theorem final_checks (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    {ps : R.ProverState} (htracks : ps.Tracks R)
    (hbooks : ∀ kind, (ps.book kind).Correct R O C₀)
    (hone : ∀ j : Fin (2 ^ ℓz), j.val = 0 → ps.z j = 1)
    (hsat : (X.cs ps.fresh.kind).satC ps.z = true) :
    (R.finalCheckM (R.final G O ps)).run O = true := by
  rw [R.run_finalCheckM]
  intro kind
  rw [run_tailCheckM]
  by_cases hne : R.tailSet ps kind = []
  · refine ⟨fun C hC => ?_, fun a W hlast => ?_⟩
    · simp only [final, hne, ite_true, reduceCtorEq] at hC
    · have hacc : (ps.book kind).acc = some (a, W) := by
        simpa only [final, hne, ite_true] using hlast
      exact decideM_complete C₀ (hcode kind) (hnA kind) ((hbooks kind).acc _ hacc)
  · obtain ⟨-, -, hver, hgood, W', hbook⟩ := Book.certify_correct R hG (ps.book kind)
      (hbooks kind) hne (R.tailSet_sat hsys htracks hbooks hone hsat kind)
    refine ⟨fun C hC => ?_, fun a W hlast => ?_⟩
    · have hCeq : ((ps.book kind).certify G O (R.tailSet ps kind)).1 = C := by
        simpa only [final, hne, ite_false, Option.some.injEq] using hC
      subst hCeq
      exact ((R.steps kind).verify_run O _ _ _).mpr hver
    · have hacc : ((ps.book kind).certify G O (R.tailSet ps kind)).2.acc = some (a, W) := by
        simpa only [final, hne, ite_false] using hlast
      exact decideM_complete C₀ (hcode kind) (hnA kind) (hgood.acc _ hacc)

/-- **The final proof of an honest state is accepted.** From the invariant after `n` steps with
`1 ≤ n < q`, the deployed final verifier accepts on `O` the claim that `n` steps from `z_0`
reach the state's `z_n`, with the state's running and fresh instances, the honest last lattice
fold with the blank statement, the lattice witnesses of its result, and the honest certificate
part. -/
theorem honest_accepts {H : TwoSlot.Prover X.shape} (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0) {n : ℕ}
    {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n) (hn : 0 < n) (short : n < q) :
    R.RAccepts O ⟨n, z0, ps.zi, some ⟨ps.running, ps.fresh,
      ((R.latticeFold H ps).1, R.blankStmt), ((R.latticeFold H ps).2.2, R.final G O ps)⟩⟩ := by
  obtain ⟨accepted, opens⟩ := R.latticeFold_honest correct h.opens h.tracks.kind h.fresh
  have hout : R.scheme.out ps.fresh = R.scheme.hash ⟨X.ppElems, n, z0, ps.zi, ps.running⟩ := by
    rw [R.scheme_hash]
    exact h.out
  refine ⟨⟨hn, hout, ((R.latticeFold H ps).2.1,
      R.next ps.running.1 ps.running.2 ps.fresh R.blankStmt),
      (R.verify_eq_some_iff ..).mpr ⟨accepted, rfl⟩, opens⟩, ?_, ?_, short⟩
  · exact R.final_checks hsys hG hcode hnA h.tracks h.books h.one h.sat
  · intro p hp
    obtain rfl := Option.some.inj hp
    exact ⟨R.final_opens hsys hG hwidth h.tracks h.books h.one h.sat, R.final_short G O h.tracks⟩

end Final

section Complete

variable {H : TwoSlot.Prover X.shape} {G : R.Certifier} {lay : ∀ kind, R.Layout kind}
  {lat : ∀ kind, X.Layout kind}

/-- **Completeness of deployed variant R for a correct certifier.** Let the lattice prover's
folds be complete at the honest bounds, the certifier correct on `O`, both step circuits
complete for their layouts with a refresh circuit's statement certified on `O`, the compiled
steps on the kinds' systems with codes that extend `C₀`, accumulator trees of at least `2^ν`
leaves and certificates of `cap + 1` step instances. Then for every run on the schedule of fewer
than `q` steps the deployed final verifier accepts the honest prover's claim on `O`. -/
theorem complete_of_correct (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    R.RAccepts O ⟨ωs.length, z0, ωs.foldl R.scheme.step z0, R.prove H G lay O z0 ωs⟩ := by
  cases ωs with
  | nil =>
    exact ⟨⟨rfl, rfl⟩, by simp only [claimCheckM, prove, OracleComp.run_pure'], nofun, short⟩
  | cons ω ωs =>
    obtain ⟨honest, state⟩ := R.prove_honest hb hsys hG hwidth hlay correct ω ωs valid short
    rw [← state]
    exact R.honest_accepts hsys hG hcode hnA hwidth correct honest
      (by simp only [List.length_cons]; omega) short

/-- **The honest prover with its certificates is accepted by the ideal final verifier**, for a
correct certifier: under the hypotheses of `complete_of_correct`, at every bound that is at
least each kind's number of refresh folds among the run's `n − 1` folds. The ideal final proof
holds one certificate a refresh fold, and the compiled verifier accepts each on `O`. -/
theorem ideal_complete_of_correct (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.IdealAccepts O bound
      ⟨ωs.length, z0, ωs.foldl R.scheme.step z0, R.proveIdeal H G lay O z0 ωs⟩ := by
  have hacc := R.complete_of_correct hb hsys hG hcode hnA hwidth hlay correct z0 ωs valid short
  cases ωs with
  | nil =>
    exact (R.idealAccepts_withExports_iff O bound (fun _ => []) _).mpr ⟨hacc, nofun⟩
  | cons ω ωs =>
    obtain ⟨honest, -⟩ := R.prove_honest hb hsys hG hwidth hlay correct ω ωs valid short
    refine (R.idealAccepts_withExports_iff O bound
      (fun kind => ((R.run H G lay O z0 1 (R.first H lay z0 ω) ωs).book kind).exports) _).mpr
      ⟨hacc, fun p hp => ?_⟩
    obtain rfl := Option.some.inj hp
    refine ⟨fun kind => ?_, fun kind => (honest.books kind).exports, honest.tracks.exports⟩
    rw [honest.count]
    exact hbound kind

omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **The lattice prover's folds are complete at the honest bounds**, under the hypotheses of
the two-slot IVC's completeness on the lattice. Its step circuits are not asked anything: the
bound on the iterations they serve is `0`. -/
theorem folds_correct [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
    (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) :
    (X.prover lat).Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0 where
  init kind := laneDecide_mono _ _ _ _ _ (Nat.zero_le _)
    (laneDecide_init (X.lay kind) X.idx X.bits (X.cs kind) X.key)
  light kind a W x w d := X.light_correct hq h5 hM hb Ch hC hT 0 lat kind a W x w d
  refresh kind a W x w := X.refresh_correct hq h5 hM hb Ch hC hT 0 lat hcap fits kind a W x w
  write _ _ _ _ hi := absurd hi (Nat.not_lt_zero _)

variable [Fintype K] [DecidableEq K]

/-- **Completeness of deployed variant R.** Take the hypotheses of the two-slot IVC's
completeness on the lattice (`LaneTwoSlotIVC.complete`) with, in place of its step circuits,
both step circuits of variant R complete for their layouts when a refresh circuit's statement
is certified on `O`. Take compiled steps on the kinds' systems whose codes extend one base code
`C₀`, whose systems have at most their steps' degrees, with trees of at least `2^ν` leaves and
certificates of `cap + 1` step instances. For every run on the schedule of fewer than `q` steps from
`z_0` on the witnesses `ωs`, the deployed final verifier accepts on `O` the honest prover's
claim that the steps reach `F^n(z_0)`. The final proof holds no exported certificate and at most
one tail certificate a kind, and no hypothesis reads the run's length but `n < q`. The lattice
folds are those of `X.prover lat`, whose layouts `lat` no fold reads.

The function `O` on the sponge's states is free in the statement, and `hlay` is what restricts
it. Circuits whose refresh circuit runs the compiled verifier on a fixed function are
complete only for statements certified on that function, so they meet `hlay` at that `O`
alone: `r_complete_poseidon` is the statement at the deployed circuits' function. -/
theorem r_complete (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : ∀ kind, R.Layout kind)
    (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    R.RAccepts O ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.prove (X.prover lat) (R.certifier O C₀) lay O z0 ωs⟩ :=
  R.complete_of_correct hb hsys
    (R.certifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnF hnA) hcode
    hnA hwidth hlay
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat)
    z0 ωs valid short

/-- **The honest prover of variant R with its certificates is accepted by the ideal final
verifier**: under the hypotheses of `r_complete`, at every bound that is at least each kind's
number of refresh folds among the run's `n − 1` folds (`refreshCount`).

The function `O` is free in the statement, and `hlay` is what restricts it: it asks the step
circuits to be complete when a refresh circuit's statement is certified on `O`. Circuits that
run the compiled verifier on a fixed permutation meet it at that permutation alone, so over the
deployed circuits this is a statement at Poseidon2 and not on a random permutation. Circuits
that run no compiled verifier can meet it on every `O`; the ideal circuits of
`Proofs.FPrime.TwoSlot.RStepIdealComplete` do, and `idealScheme_complete` there is this theorem
over them with no `hlay`. -/
theorem ideal_complete (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : ∀ kind, R.Layout kind)
    (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveIdeal (X.prover lat) (R.certifier O C₀) lay O z0 ωs⟩ :=
  R.ideal_complete_of_correct hb hsys
    (R.certifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnF hnA) hcode
    hnA hwidth hlay
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat)
    z0 ωs valid short bound hbound

/-- **`ideal_complete` for a run of the application.** The honest prover puts a rest at every
refresh step that the schedule places (`withRests`). For a positive cap and every valid run `ωs`
of the application whose run with rests has fewer than `q` steps, the certificate-checking final
verifier accepts on `O` the honest claim from `z_0` to the application's last state, and the
claim's steps less the schedule's refresh steps are the application's. -/
theorem ideal_complete_application (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : ∀ kind, R.Layout kind)
    (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hpos : 0 < X.cap) (z0 : X.shape.State) (ωs : List X.shape.Witness)
    (valid : X.scheme.ValidRun z0 ωs) (short : (X.withRests z0 ωs).length < q)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind ((X.withRests z0 ωs).length - 1) ≤ bound kind) :
    R.IdealAccepts O bound ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
        R.proveIdeal (X.prover lat) (R.certifier O C₀) lay O z0 (X.withRests z0 ωs)⟩ ∧
      (X.withRests z0 ωs).length - restCount X.cap base (X.withRests z0 ωs).length =
        ωs.length := by
  obtain ⟨hrun, -, hend⟩ := X.scheduledRun_withRests hpos valid
  refine ⟨?_, X.withRests_length hpos z0 ωs⟩
  have h := R.ideal_complete hq h5 hM hb Ch hC hT hcap fits lat lay hlay hsys C₀ hcode hdeg hnF
    hnA hwidth z0 (X.withRests z0 ωs) hrun short bound hbound
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **Completeness of deployed variant R on DR-008's Poseidon2**: `r_complete` at
`O := Duplex.poseidonZ q`, the function that the deployed refresh circuit computes, for a
sponge of rate `12` and capacity `4`. It is stated for any prime `q` and is a permutation at
v1's `q`. The step circuits are asked to be complete when a refresh circuit's statement is
certified on that function. -/
theorem r_complete_poseidon (D : X.VariantR K 4 ν lam l₂ sp tq ρ) (hq : q ≤ 2 ^ 64)
    (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : ∀ kind, D.Layout kind)
    (hlay : ∀ kind, D.StepComplete kind (lay kind) (D.Certified (Duplex.poseidonZ q)))
    (hsys : X.Compiles D.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (D.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (D.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (D.steps kind).fresh.arity ^ (D.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (D.steps kind).acc.arity ^ (D.steps kind).accHeight)
    (hwidth : ∀ kind, (D.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : D.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    D.RAccepts (Duplex.poseidonZ q) ⟨ωs.length, z0, ωs.foldl D.scheme.step z0,
      D.prove (X.prover lat) (D.certifier (Duplex.poseidonZ q) C₀) lay (Duplex.poseidonZ q) z0
        ωs⟩ :=
  D.r_complete hq h5 hM hb Ch hC hT hcap fits lat lay hlay hsys C₀ hcode hdeg hnF hnA hwidth z0
    ωs valid short

/-- **Completeness of deployed variant R on Poseidon2 for a run of the application**
(DR-046): under the hypotheses of `r_complete_poseidon` with a positive cap, for every valid run
of the application whose run with rests has fewer than `q` steps, the final verifier accepts
the honest prover's claim from `z_0` to the application's last state, and the claim's steps
less the schedule's refresh steps are the application's steps. -/
theorem r_complete_poseidon_application (D : X.VariantR K 4 ν lam l₂ sp tq ρ) (hq : q ≤ 2 ^ 64)
    (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : ∀ kind, D.Layout kind)
    (hlay : ∀ kind, D.StepComplete kind (lay kind) (D.Certified (Duplex.poseidonZ q)))
    (hsys : X.Compiles D.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (D.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (D.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (D.steps kind).fresh.arity ^ (D.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (D.steps kind).acc.arity ^ (D.steps kind).accHeight)
    (hwidth : ∀ kind, (D.steps kind).fresh.width = X.cap + 1)
    (hpos : 0 < X.cap) (z0 : X.shape.State) (ωs : List X.shape.Witness)
    (valid : X.scheme.ValidRun z0 ωs) (short : (X.withRests z0 ωs).length < q) :
    D.RAccepts (Duplex.poseidonZ q) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
        D.prove (X.prover lat) (D.certifier (Duplex.poseidonZ q) C₀) lay (Duplex.poseidonZ q) z0
          (X.withRests z0 ωs)⟩ ∧
      (X.withRests z0 ωs).length - restCount X.cap base (X.withRests z0 ωs).length =
        ωs.length := by
  obtain ⟨hrun, -, hend⟩ := X.scheduledRun_withRests hpos valid
  refine ⟨?_, X.withRests_length hpos z0 ωs⟩
  have h := D.r_complete_poseidon hq h5 hM hb Ch hC hT hcap fits lat lay hlay hsys C₀ hcode hdeg
    hnF hnA hwidth z0 (X.withRests z0 ωs) hrun short
  have e : (X.withRests z0 ωs).foldl D.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

end Complete

end VariantR

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
