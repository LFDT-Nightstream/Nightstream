import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRProverExplicit
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRComplete
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Prover

/-!
# Completeness of variant R for the honest prover as a function

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`Proofs.IVC.Scheme.TwoSlotRComplete` proves completeness for a certifier chosen among the
accepted certificates and for layouts that choose a refresh circuit's certificate. This module
proves it for the prover of `Spec.IVC.Scheme.TwoSlotRProverExplicit`: the certifier
`honestCertifier`, the output of `CompiledStep.prove`, and the run `runWith`, whose circuits are
handed the certificate of the fold.

* `honestCertificate_correct`, `honestCertifier_correct`: **the certifier `honestCertifier` is
  correct**, when the nodes `0, …, roundDegree` of each kind's step are distinct.
* `exists_layout`: for given certificates, layouts that are complete in the sense of
  `StepComplete` and write what the layouts of those certificates write wherever a refresh
  circuit past the base step exports the given certificate's statement.
* `foldCert_good`, `foldCert_stmt`: the certificates of a fold meet `Good`, and at a refresh
  fold the one of the refreshed kind has the exported statement.
* `firstWith_honest`, `advanceWith_honest`, `runWith_honest`, `proveWith_honest`: the invariant
  of `TwoSlotRComplete` along `runWith`.
* `completeWith_of_correct`, `idealCompleteWith_of_correct`: both final verifiers accept
  `proveWith` and `proveIdealWith`, for any correct certifier and lattice prover.
* `exportsWith_of_correct`, `ideal_exports_explicit`: the ideal final proof holds one
  certificate for each refresh fold.
* `r_complete_explicit`, `ideal_complete_explicit`, `r_complete_poseidon_explicit`:
  **completeness of variant R for the honest prover as a function.**
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) (O : Block F r c → Block F r c)

/-- **The honest certificate, as a function, is accepted.** Under the hypotheses of
`prove_accepts`, for a family that satisfies the system and an accumulator in the tree relation
with its witness: the statement of `honestCertificate` holds the family's public inputs, the
commitment to the witnesses' base codewords and the accumulator in every old place, the
compiled verifier accepts the certificate on `O`, and its new accumulator is in the tree
relation with the returned witness. `O` is any function on the sponge's states. -/
theorem honestCertificate_correct (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hD : Function.Injective fun j : Fin (Z.step.roundDegree + 1) => (j.val : K))
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (xs : Fin Z.fresh.width → Fin κ → F) (ws : Fin Z.fresh.width → Fin k → F)
    (hsat : Z.step.system.FamilySat xs ws) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : AccWitness K k ν)
    (hR : treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system a W) :
    (Z.honestCertificate O C₀ xs ws a W).1.1 =
        ⟨xs, freshCommit Z.fresh O Z.freshHeight C₀ ws, fun _ => a⟩ ∧
      Z.AcceptsOn O (Z.honestCertificate O C₀ xs ws a W).1.1
        (Z.honestCertificate O C₀ xs ws a W).1.2.1 (Z.honestCertificate O C₀ xs ws a W).1.2.2 ∧
      treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
        (Z.honestCertificate O C₀ xs ws a W).1.2.1 (Z.honestCertificate O C₀ xs ws a W).2 :=
  ⟨rfl, Z.prove_accepts O C₀ hcode hdeg hD hnF hnA xs ws hsat (fun _ => a) (fun _ => W)
    fun _ => hR⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}

omit [NeZero q] in
/-- **The honest certifier of variant R, as a function, is correct** on every function `O` on
the sponge's states: for compiled steps whose codes extend one base code `C₀`, whose systems
have at most their steps' degrees, whose round nodes `0, …, roundDegree` are distinct in `K`,
and whose trees have at least `2^ν` leaves. -/
theorem honestCertifier_correct
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (R.steps kind).step.system.degree ≤ (R.steps kind).step.degree)
    (hD : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight) :
    (R.honestCertifier O C₀).Correct R O C₀ := fun kind xs ws a W hsat hR =>
  (R.steps kind).honestCertificate_correct O C₀ (hcode kind) (hdeg kind) (hD kind) (hnF kind)
    (hnA kind) xs ws hsat a W hR

variable [Fact (NonSquare q r)] [NeZero N]

section Layout

variable {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {Good : ∀ k, R.Cert k → Prop}

open Classical in
/-- **Layouts that read no certificate, from layouts that are given certificates.** Let both
step circuits be complete for layouts that are given certificates that meet `Good`, which every
certificate that the compiled verifier accepts on `O` meets. For certificates `C` that meet
`Good` there are layouts, complete when a refresh circuit's statement is certified on `O`, that
write what the layouts of `C` write at every input where a refresh circuit past the base step
exports the statement of `C`'s certificate of the refreshed kind. Elsewhere they write with a
certificate of the exported statement that `Certified O` gives. They are a device of the
proofs: no prover of this module runs them. -/
theorem exists_layout (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (C : ∀ k, R.Cert k)
    (hC : ∀ k, Good k (C k)) :
    ∃ lay' : ∀ kind, R.Layout kind,
      (∀ kind, R.StepComplete kind (lay' kind) (R.Certified O)) ∧
        ∀ kind inp out,
          (kind = .refresh → 0 < inp.iteration →
            R.stmt (C inp.running.1.schedule.previous) = inp.proof.2) →
          (lay' kind).write inp out = (lay C kind).write inp out := by
  let pick : CircuitKind → Input R.types → ∀ k, R.Cert k := fun kind inp =>
    if kind = .refresh → 0 < inp.iteration →
        R.stmt (C inp.running.1.schedule.previous) = inp.proof.2 then C
    else if h : R.Certified O inp.running.1.schedule.previous inp.proof.2 then
      Function.update C inp.running.1.schedule.previous h.choose
    else C
  refine ⟨fun kind => ⟨(lay C kind).read, fun inp out => (lay (pick kind inp) kind).write inp out,
    (lay C kind).read_priv⟩, fun kind inp out hb hi hk hchk => ?_, fun kind inp out h => ?_⟩
  · refine hlay kind (pick kind inp) inp out hb hi hk ?_ ?_
    · intro k
      dsimp only [pick]
      split_ifs with h₁ h₂
      · exact hC k
      · by_cases hk' : k = inp.running.1.schedule.previous
        · subst hk'
          rw [Function.update_self]
          exact hgood _ _ h₂.choose_spec.2
        · rw [Function.update_of_ne hk']
          exact hC k
      · exact hC k
    · intro hr hp
      dsimp only [pick]
      split_ifs with h₁ h₂
      · exact h₁ hr hp
      · rw [Function.update_self]
        exact h₂.choose_spec.1
      · exact absurd (hchk hr hp) h₂
  · show (lay (pick kind inp) kind).write inp out = _
    dsimp only [pick]
    rw [ite_eq_left h]

end Layout

section Run

variable {H : TwoSlot.Prover X.shape} {G : R.Certifier}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}

omit [Fact (NonSquare q r)] [NeZero N] in
/-- At a refresh fold, the certificate that `foldCert` holds for the refreshed kind has the
statement that `fold` exports. -/
theorem foldCert_stmt {ps : R.ProverState} (h : ps.running.1.schedule.kind X.cap = .refresh) :
    R.stmt (R.foldCert G D O ps ps.running.1.schedule.previous) = (R.fold G O ps).1 := by
  rw [R.fold_refresh G O h]
  simp only [foldCert, h, Function.update_self]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The certificates of a fold meet `Good`**, when the defaults do and every certificate that
the compiled verifier accepts on `O` does: for a correct certifier, correct books and a folded
instance that satisfies its kind's system. -/
theorem foldCert_good (hG : G.Correct R O C₀) (hgood : ∀ k C, R.Verified O k C → Good k C)
    (hD : ∀ k, Good k (D k)) {ps : R.ProverState}
    (hbooks : ∀ kind, (ps.book kind).Correct R O C₀)
    (hentry : (R.steps ps.running.1.schedule.previous).step.system.Sat
      (R.entryOf ps.running.1.schedule.previous ps.z).1
      (R.entryOf ps.running.1.schedule.previous ps.z).2) (k : CircuitKind) :
    Good k (R.foldCert G D O ps k) := by
  cases hkind : ps.running.1.schedule.kind X.cap with
  | light =>
    simp only [foldCert, hkind]
    exact hD k
  | refresh =>
    simp only [foldCert, hkind]
    by_cases hk : k = ps.running.1.schedule.previous
    · subst hk
      rw [Function.update_self]
      refine hgood _ _ (Book.certify_correct R hG _ (hbooks _)
        (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _)) fun e he => ?_).2.2.1
      rcases List.mem_append.mp he with he | he
      · exact (hbooks _).pending e he
      · obtain rfl := List.mem_singleton.mp he
        exact hentry
    · rw [Function.update_of_ne hk]
      exact hD k

variable (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
  (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
  (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
  (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
  (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)

include hb hlay hgood hD correct in
/-- **The base step of `runWith` is honest**: the invariant of `TwoSlotRComplete` after step
`1`, for a witness valid at `z_0` and `1 < q`. -/
theorem firstWith_honest (hq : 1 < q) (ω : X.shape.Witness) (valid : X.kindValid .light z0 ω) :
    (R.firstWith H lay D z0 ω).Honest R O C₀ lat z0 1 := by
  obtain ⟨lay', hcomp, hwrite⟩ := R.exists_layout hlay hgood D hD
  have heq : R.firstWith H lay D z0 ω = R.first H lay' z0 ω := by
    unfold firstWith first
    simp only [hwrite .light _ _ nofun]
  rw [heq]
  exact R.first_honest hb hcomp correct hq ω valid

include hb hsys hG hwidth hlay hgood hD correct in
/-- **A step of `runWith` keeps the invariant**: step `i ≥ 1` with `i + 1 < q` and a witness
valid at `z_i`. The circuit of the step is handed the certificates of the fold, which meet
`Good`, and at a refresh fold the one whose statement the fold exports. -/
theorem advanceWith_honest {i : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 i)
    (hi : 1 ≤ i) (hlt : i + 1 < q) (ω : X.shape.Witness) (valid : X.kindValid (ps.running.1.schedule.kind X.cap) ps.zi ω) :
    (R.advanceWith H G lay D O z0 i ps ω).Honest R O C₀ lat z0 (i + 1) := by
  have hentry : (R.steps ps.running.1.schedule.previous).step.system.Sat
      (R.entryOf ps.running.1.schedule.previous ps.z).1
      (R.entryOf ps.running.1.schedule.previous ps.z).2 := by
    have hfresh := R.entry_sat hsys ps.fresh.kind h.one h.sat
    rwa [h.tracks.kind] at hfresh
  obtain ⟨lay', hcomp, hwrite⟩ := R.exists_layout hlay hgood (R.foldCert G D O ps)
    (R.foldCert_good hG hgood hD h.books hentry)
  have heq : R.advanceWith H G lay D O z0 i ps ω = R.advance H G lay' O z0 i ps ω := by
    unfold advanceWith advance
    dsimp only
    rw [hwrite (ps.running.1.schedule.kind X.cap)
      ⟨X.ppElems, i, z0, ps.zi, ps.running, ps.fresh, ω,
        ((R.latticeFold H ps).1, (R.fold G O ps).1)⟩ _ fun hk _ => R.foldCert_stmt hk]
  rw [heq]
  exact R.advance_honest hb hsys hG hwidth hcomp correct h hi hlt ω valid

include hb hsys hG hwidth hlay hgood hD correct in
/-- **Every step of `runWith` satisfies its step circuit**: from an honest state after step
`i ≥ 1`, with witnesses valid along the run from `z_i`, the steps keep the invariant while the
step count stays below `q`, and take `z_i` through the application. -/
theorem runWith_honest : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
    ps.Honest R O C₀ lat z0 i → 1 ≤ i → i + ωs.length < q → R.ScheduledRun (afterFolds X.cap i) ps.zi ωs →
      (R.runWith H G lay D O z0 i ps ωs).Honest R O C₀ lat z0 (i + ωs.length) ∧
        (R.runWith H G lay D O z0 i ps ωs).zi = ωs.foldl R.scheme.step ps.zi
  | [], _, _, h, _, _, _ => ⟨h, rfl⟩
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩ => by
    have next := R.advanceWith_honest hb hsys hG hwidth hlay hgood hD correct h hi
      (by simp only [List.length_cons] at fits; omega) ω (h.kindValid R hi valid)
    obtain ⟨honest, state⟩ := runWith_honest ωs (i + 1) _ next (by omega)
      (by simp only [List.length_cons] at fits; omega) later
    rw [show i + 1 + ωs.length = i + (ω :: ωs).length by simp only [List.length_cons]; omega]
      at honest
    exact ⟨honest, state⟩

include hb hsys hG hwidth hlay hgood hD correct in
/-- **The last state of `runWith` is honest**: after a run on the schedule of `n ≥ 1` steps with `n
< q`, the state has the invariant after step `n` and holds `F^n(z_0)`. -/
theorem proveWith_honest (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q) :
    (R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs).Honest R O C₀ lat z0
        (ω :: ωs).length ∧
      (R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs).zi =
        (ω :: ωs).foldl R.scheme.step z0 := by
  have hlen : (ω :: ωs).length = 1 + ωs.length := by simp only [List.length_cons]; omega
  have start := R.firstWith_honest (O := O) (C₀ := C₀) hb hlay hgood hD correct (z0 := z0)
    (by omega) ω valid.1
  have hrun := R.runWith_honest hb hsys hG hwidth hlay hgood hD correct ωs 1 _ start le_rfl
    (by omega) valid.2
  rw [hlen]
  exact hrun

end Run

section Complete

variable {H : TwoSlot.Prover X.shape} {G : R.Certifier}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {lat : ∀ kind, X.Layout kind}

/-- **The deployed final verifier accepts `proveWith`**, for a correct certifier and a lattice
prover with complete folds: let both step circuits be complete for layouts that are given
certificates that meet `Good`, which the defaults `D` and every certificate that the compiled
verifier accepts on `O` meet. For every run on the schedule of fewer than `q` steps the deployed
final verifier accepts on `O` the claim with the final proof `proveWith`. -/
theorem completeWith_of_correct (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    R.RAccepts O ⟨ωs.length, z0, ωs.foldl R.scheme.step z0, R.proveWith H G lay D O z0 ωs⟩ := by
  cases ωs with
  | nil =>
    exact ⟨⟨rfl, rfl⟩, by simp only [claimCheckM, proveWith, OracleComp.run_pure'], nofun, short⟩
  | cons ω ωs =>
    obtain ⟨honest, state⟩ := R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs
      valid short
    rw [← state]
    exact R.honest_accepts hsys hG hcode hnA hwidth correct honest
      (by simp only [List.length_cons]; omega) short

/-- **The ideal final verifier accepts `proveIdealWith`**, under the hypotheses of
`completeWith_of_correct`, at every bound that is at least each kind's number of refresh folds
among the run's `n − 1` folds. -/
theorem idealCompleteWith_of_correct (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.IdealAccepts O bound
      ⟨ωs.length, z0, ωs.foldl R.scheme.step z0, R.proveIdealWith H G lay D O z0 ωs⟩ := by
  have hacc := R.completeWith_of_correct hb hsys hG hcode hnA hwidth hlay hgood hD correct z0 ωs
    valid short
  cases ωs with
  | nil =>
    exact (R.idealAccepts_withExports_iff O bound (fun _ => []) _).mpr ⟨hacc, nofun⟩
  | cons ω ωs =>
    obtain ⟨honest, -⟩ := R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs valid
      short
    refine (R.idealAccepts_withExports_iff O bound
      (fun kind => ((R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs).book
        kind).exports) _).mpr ⟨hacc, fun p hp => ?_⟩
    obtain rfl := Option.some.inj hp
    refine ⟨fun kind => ?_, fun kind => (honest.books kind).exports, honest.tracks.exports⟩
    rw [honest.count]
    exact hbound kind

/-- **`proveIdealWith` holds one certificate for each refresh fold**, under the hypotheses of
`completeWith_of_correct`: after a run on the schedule of `n < q` steps, each kind's exported
certificates in the ideal final proof are as many as the refresh folds of that kind among the run's
`n − 1` folds. -/
theorem exportsWith_of_correct (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q)
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.IdealFinal)}
    (hp : R.proveIdealWith H G lay D O z0 ωs = some p) (kind : CircuitKind) :
    (p.decider.2.exports kind).length = refreshCount X.cap kind (ωs.length - 1) := by
  cases ωs with
  | nil => cases hp
  | cons ω ωs =>
    obtain ⟨honest, -⟩ := R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs valid
      short
    obtain rfl := Option.some.inj hp
    exact honest.count kind

/-- **Completeness of deployed variant R for the honest prover as a function.** Take the
hypotheses of `r_complete` with two changes. The step circuits are complete for layouts that are
given certificates that the compiled verifier accepts on `O` (`StepCompleteWith`), and the
compiled verifier accepts each default certificate of `D` on `O`. The round nodes
`0, …, roundDegree` of each kind's step are distinct in `K`. For every run on the schedule of fewer
than `q` steps, the deployed final verifier accepts on `O` the claim with the final proof
`proveWith` of the certifier `honestCertifier`. Every part of that proof is a function of the run,
the layouts, `D` and `O`: the certificates are the outputs of `CompiledStep.prove`, and a refresh
circuit is handed the certificate whose statement it exports. -/
theorem r_complete_explicit (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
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
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    R.RAccepts O ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveWith (X.prover lat) (R.honestCertifier O C₀) lay D O z0 ωs⟩ :=
  R.completeWith_of_correct hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hcode hnA hwidth hlay (fun _ _ h => h) hD
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ωs valid short

/-- **The ideal final verifier accepts the honest prover as a function, with its
certificates**: under the hypotheses of `r_complete_explicit` with any predicate `Good` on
certificates that the defaults `D` and every certificate that the compiled verifier accepts on
`O` meet, at every bound that is at least each kind's number of refresh folds among the run's
`n − 1` folds. Step circuits that run no compiled verifier meet `hlay` with `Good` true of
every certificate, and then `D` is any certificates and `O` any function. -/
theorem ideal_complete_explicit (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
    (Good : ∀ k, R.Cert k → Prop)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveIdealWith (X.prover lat) (R.honestCertifier O C₀) lay D O z0 ωs⟩ :=
  R.idealCompleteWith_of_correct hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hcode hnA hwidth hlay hgood hD
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ωs valid short bound hbound

/-- **The ideal final proof of the honest prover as a function holds one certificate for each
refresh fold**, under the hypotheses of `ideal_complete_explicit`: each kind's exported
certificates are as many as the refresh folds of that kind among the run's `n − 1` folds. -/
theorem ideal_exports_explicit (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
    (Good : ∀ k, R.Cert k → Prop)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q)
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.IdealFinal)}
    (hp : R.proveIdealWith (X.prover lat) (R.honestCertifier O C₀) lay D O z0 ωs = some p)
    (kind : CircuitKind) :
    (p.decider.2.exports kind).length = refreshCount X.cap kind (ωs.length - 1) :=
  R.exportsWith_of_correct hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hwidth hlay hgood hD (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ωs valid short
    hp kind

/-- **Completeness of deployed variant R on DR-008's Poseidon2 for the honest prover as a
function**: `r_complete_explicit` at `O := Duplex.poseidonZ q`, the function that the deployed
refresh circuit computes, for a sponge of rate `12` and capacity `4`. It is stated for any prime
`q` and is a permutation at v1's `q`. -/
theorem r_complete_poseidon_explicit (P : X.VariantR K 4 ν lam l₂ sp tq ρ) (hq : q ≤ 2 ^ 64)
    (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : (∀ k, P.Cert k) → ∀ kind, P.Layout kind)
    (D : ∀ k, P.Cert k)
    (hlay : ∀ kind, P.StepCompleteWith kind (fun C => lay C kind)
      (P.Verified (Duplex.poseidonZ q)))
    (hD : ∀ k, P.Verified (Duplex.poseidonZ q) k (D k))
    (hsys : X.Compiles P.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (P.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (P.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((P.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (P.steps kind).fresh.arity ^ (P.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (P.steps kind).acc.arity ^ (P.steps kind).accHeight)
    (hwidth : ∀ kind, (P.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : P.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    P.RAccepts (Duplex.poseidonZ q) ⟨ωs.length, z0, ωs.foldl P.scheme.step z0,
      P.proveWith (X.prover lat) (P.honestCertifier (Duplex.poseidonZ q) C₀) lay D
        (Duplex.poseidonZ q) z0 ωs⟩ :=
  P.r_complete_explicit hq h5 hM hb Ch hC hT hcap fits lat lay D hlay hD hsys C₀ hcode hdeg
    hnodes hnF hnA hwidth z0 ωs valid short

end Complete

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
