import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRWalk
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRProverExplicit

/-!
# The ideal scheme's extractor on the honest prover's claim returns the run

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". On the claim of the honest prover as a function
(`VariantR.proveIdealWith`) no check of the extractor's walk fails: the walk's position follows
the prover's books (`Proofs.IVC.Scheme.TwoSlotRWalk`), and its result is the run's witnesses.
This needs a reading layout that reads back what the layouts of given certificates write
(`StepReadsWith`) and an extractor of one certificate that recovers the witnesses the honest
certificate holds (`Recovers`).

* `StepReadsWith`: a layout reads back what the layout of given certificates writes.
* `trailWith`, `runWith_mem_trailWith`: the honest prover's states along a run.
* `exports_fold`, `exports_advanceWith`, `exports_runWith`, `certify_mem_exports`: a book keeps
  its certificates along a run, and a refresh fold adds its certificate.
* `walk_firstWith`, `walk_advanceWith`, `walk_runWith`: the walk at the base step, below a step
  of the honest prover and along a run.
* `extractionWith_honest`: **the extraction of the honest prover's claim is the run's
  witnesses.**
-/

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
  [Fact (NonSquare q r)] [NeZero N]

/-- **A layout reads back what the layout of given certificates writes**: for every certificate
of each kind, at every input and output that the circuit binds and serves, with an iteration
`i` such that `i + 1 < q` and both depths below `q`, where a refresh circuit past the base step
exports the statement of the given certificate of the kind it refreshes, the reading by `rd` of
the assignment written by the layout of those certificates has the written hash input after
the step, state `z_i`, running instance, witness and public input of the fresh instance, and
past the base step a refresh circuit's reading exports the written statement. -/
def StepReadsWith (kind : CircuitKind) (lay : (∀ k, R.Cert k) → R.Layout kind)
    (rd : R.Layout kind) : Prop :=
  ∀ (C : ∀ k, R.Cert k) inp out, R.Binds kind inp out → inp.iteration + 1 < q →
    (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
    (kind = .refresh → 0 < inp.iteration →
      R.stmt (C inp.running.1.schedule.previous) = inp.proof.2) →
    (∀ slot, inp.running.1.schedule.depths.get slot < q) →
    (rd.read ((lay C).write inp out)).1.next (rd.read ((lay C).write inp out)).2 =
        inp.next out ∧
      (rd.read ((lay C).write inp out)).1.zi = inp.zi ∧
      (rd.read ((lay C).write inp out)).1.running = inp.running ∧
      (rd.read ((lay C).write inp out)).1.witness = inp.witness ∧
      pub (X := X) (rd.read ((lay C).write inp out)).1.fresh = pub (X := X) inp.fresh ∧
      (kind = .refresh → 0 < inp.iteration →
        (rd.read ((lay C).write inp out)).1.proof.2 = inp.proof.2)

/-- The states of the honest prover as a function along a run from `ps` after step `i`: `ps`
and the state after each further step. -/
noncomputable def trailWith (H : TwoSlot.Prover X.shape) (G : R.Certifier)
    (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (z0 : X.shape.State) :
    ℕ → R.ProverState → List X.shape.Witness → List R.ProverState
  | _, ps, [] => [ps]
  | i, ps, ω :: ωs =>
    ps :: trailWith H G lay D O z0 (i + 1) (R.advanceWith H G lay D O z0 i ps ω) ωs

/-- The last state of a run is on its trail. -/
theorem runWith_mem_trailWith (H : TwoSlot.Prover X.shape) (G : R.Certifier)
    (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (z0 : X.shape.State) :
    ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
      R.runWith H G lay D O z0 i ps ωs ∈ R.trailWith H G lay D O z0 i ps ωs
  | [], _, _ => List.mem_singleton.mpr rfl
  | _ :: ωs, i, _ => List.mem_cons_of_mem _ (runWith_mem_trailWith H G lay D O z0 ωs (i + 1) _)

section Exports

variable {H : TwoSlot.Prover X.shape} {G : R.Certifier}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k} {z0 : X.shape.State}

omit [Fact (NonSquare q r)] [NeZero N] in
/-- A fold keeps every certificate of a book. -/
theorem exports_fold (ps : R.ProverState) {kind : CircuitKind} {C : R.Cert kind}
    (hC : C ∈ (ps.book kind).exports) : C ∈ ((R.fold G O ps).2 kind).exports := by
  cases h : ps.running.1.schedule.kind X.cap with
  | light =>
    rw [R.fold_light G O h]
    dsimp only
    by_cases hk : kind = ps.running.1.schedule.previous
    · subst hk
      rw [Function.update_self]
      exact hC
    · rw [Function.update_of_ne hk]
      exact hC
  | refresh =>
    rw [R.fold_refresh G O h]
    dsimp only
    by_cases hk : kind = ps.running.1.schedule.previous
    · subst hk
      rw [Function.update_self]
      exact List.mem_append_left _ hC
    · rw [Function.update_of_ne hk]
      exact hC

omit [Fact (NonSquare q r)] [NeZero N] in
/-- A refresh fold adds the certificate over the uncertified step instances of the folded
instance's kind to that kind's book. -/
theorem certify_mem_exports {ps : R.ProverState}
    (h : ps.running.1.schedule.kind X.cap = .refresh) :
    ((ps.book ps.running.1.schedule.previous).certify G O
        (R.tailSet ps ps.running.1.schedule.previous)).1 ∈
      ((R.fold G O ps).2 ps.running.1.schedule.previous).exports := by
  rw [R.fold_refresh G O h, R.tailSet_previous]
  dsimp only
  rw [Function.update_self]
  exact List.mem_append_right _ (List.mem_singleton.mpr rfl)

/-- A step of the honest prover keeps every certificate of a book. -/
theorem exports_advanceWith (i : ℕ) (ps : R.ProverState) (ω : X.shape.Witness)
    {kind : CircuitKind} {C : R.Cert kind} (hC : C ∈ (ps.book kind).exports) :
    C ∈ ((R.advanceWith H G lay D O z0 i ps ω).book kind).exports :=
  R.exports_fold ps hC

/-- A run of the honest prover keeps every certificate of a book. -/
theorem exports_runWith {kind : CircuitKind} {C : R.Cert kind} :
    ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState), C ∈ (ps.book kind).exports →
      C ∈ ((R.runWith H G lay D O z0 i ps ωs).book kind).exports
  | [], _, _, hC => hC
  | ω :: ωs, i, ps, hC =>
    exports_runWith ωs (i + 1) _ (R.exports_advanceWith i ps ω hC)

end Exports

section Run

variable [DecidableEq K] {H : TwoSlot.Prover X.shape} {G : R.Certifier}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {rd : ∀ kind, R.Layout kind}
  {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}
  {ext : ∀ kind, R.Cert kind → R.Word → List (Fin (2 ^ ℓz) → ZMod q) × R.Word}
  {Rel : ∀ kind, R.Acc kind → R.Word → Prop} {Chk : ∀ kind, R.Cert kind → Prop}

variable (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
  (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
  (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
  (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
  (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
  (hcapq : X.cap < q) (hread : ∀ kind, R.StepReadsWith kind (fun C => lay C kind) (rd kind))

include hlay hD hread in
/-- **The walk at the base step of the honest run** ends with the step's witness and the
witnesses found. -/
theorem walk_firstWith (hq : 1 < q) (ω : X.shape.Witness) (valid : X.kindValid .light z0 ω)
    (w : IdealWalk R.shape) (ws : List X.shape.Witness)
    (hF : R.Follows Rel (R.firstWith H lay D z0 ω) w) :
    (R.ideal rd).walk ext 1 z0 (R.firstWith H lay D z0 ω).zi
        (R.firstWith H lay D z0 ω).running w ws = .history (ω :: ws) := by
  have htr : R.scheme.Transition
      ⟨X.ppElems, 0, z0, z0, R.scheme.default, H.blank, ω, (H.blankProof, R.blankStmt)⟩
      ⟨X.F z0 ω, R.scheme.default, R.stateHash ⟨X.ppElems, 1, z0, X.F z0 ω, R.scheme.default⟩⟩ :=
    (Scheme.extend_transition X.schemeWithRest R.extension _ _).mpr
      ⟨Or.inl valid, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩
  have hbinds := R.binds_of_transition (kind := .light) htr valid
    (fun h => absurd h (lt_irrefl 0)) nofun
  obtain ⟨h0, -⟩ := hlay .light D _ _ hbinds hq (Or.inl rfl) hD nofun
  obtain ⟨rnext, -, -, rwit, -, -⟩ := hread .light D _ _ hbinds hq (Or.inl rfl) nofun
    (fun slot => by cases slot <;> exact Nat.pos_of_ne_zero (NeZero.ne q))
  have hqlast : (w.queue .light).getLast? =
      some ((R.entryOf .light (R.firstWith H lay D z0 ω).z).1,
        (R.entryOf .light (R.firstWith H lay D z0 ω).z).2) := by
    rw [hF.queue, tailSet, ite_eq_left (show CircuitKind.light =
      (R.firstWith H lay D z0 ω).running.1.schedule.previous from rfl), List.getLast?_concat]
  have e : ((rd .light).read (R.firstWith H lay D z0 ω).z).1.witness = ω := rwit
  refine ((R.ideal rd).walk_one ext (k := .light) rfl hqlast
    (R.ideal_read_entry rd .light h0) rnext).trans ?_
  rw [e]

include hb hsys hG hwidth hlay hgood hD correct hcapq hread in
/-- **The walk below a step of the honest prover**: from a position that follows the state
after step `i ≥ 1`, the walk from step `i + 1` is the walk from step `i` at a position that
follows the state before, with the step's witness found, when at a refresh fold the extractor
of one certificate recovers the certificate over the folded instance's kind. -/
theorem walk_advanceWith {i : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 i)
    (hi : 1 ≤ i) (hlt : i + 1 < q) (ω : X.shape.Witness) (valid : X.kindValid (ps.running.1.schedule.kind X.cap) ps.zi ω)
    (hrec : ps.running.1.schedule.kind X.cap = .refresh →
      R.Recovers ext Rel G O ps ps.running.1.schedule.previous)
    (w : IdealWalk R.shape) (ws : List X.shape.Witness)
    (hF : R.Follows Rel (R.advanceWith H G lay D O z0 i ps ω) w) :
    ∃ w', R.Follows Rel ps w' ∧
      (R.ideal rd).walk ext (i + 1) z0 (R.advanceWith H G lay D O z0 i ps ω).zi
          (R.advanceWith H G lay D O z0 i ps ω).running w ws =
        (R.ideal rd).walk ext i z0 ps.zi ps.running w' (ω :: ws) := by
  have h' := R.advanceWith_honest hb hsys hG hwidth hlay hgood hD correct h hi hlt ω valid
  obtain ⟨hbinds, -⟩ := R.advance_binds hsys hG hwidth correct h hi ω valid
  obtain ⟨rnext, rzi, rrun, rwit, rpub, rst⟩ := hread _ (R.foldCert G D O ps) _ _ hbinds hlt
    (Or.inr rfl) (fun hk _ => R.foldCert_stmt hk)
    (fun slot => lt_of_le_of_lt (h.tracks.within slot) hcapq)
  refine R.walk_back hG hwidth rd (Nat.pos_iff_ne_zero.mp hi) rfl ?_ rfl h'.one rnext rzi rrun
    rwit rpub (fun hk => rst hk hi) h.tracks h.books
    (R.tailSet_sat hsys h.tracks h.books h.one h.sat _) hrec w ws hF
  show (R.latticeFold H ps).2.1.schedule.previous = _
  rw [R.latticeFold_schedule H ps]
  rfl

include hb hsys hG hwidth hlay hgood hD correct hcapq hread in
/-- **The walk along the honest run**: from a position that follows the run's last state, the
walk from the last step is the walk from step `i` at a position that follows the state after
step `i`, with the run's witnesses found, when the extractor of one certificate recovers the
certificate of every state on the trail and kind whose certificate meets `Chk`, which every
certificate of the last state's books does. -/
theorem walk_runWith : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
    ps.Honest R O C₀ lat z0 i → 1 ≤ i → i + ωs.length < q → R.ScheduledRun (afterFolds X.cap i) ps.zi ωs →
    (∀ kind, ∀ C ∈ ((R.runWith H G lay D O z0 i ps ωs).book kind).exports, Chk kind C) →
    (∀ p ∈ R.trailWith H G lay D O z0 i ps ωs, ∀ kind, R.tailSet p kind ≠ [] →
      Chk kind ((p.book kind).certify G O (R.tailSet p kind)).1 →
      R.Recovers ext Rel G O p kind) →
    ∀ (w : IdealWalk R.shape) (ws : List X.shape.Witness),
      R.Follows Rel (R.runWith H G lay D O z0 i ps ωs) w →
      ∃ w', R.Follows Rel ps w' ∧
        (R.ideal rd).walk ext (i + ωs.length) z0 (R.runWith H G lay D O z0 i ps ωs).zi
            (R.runWith H G lay D O z0 i ps ωs).running w ws =
          (R.ideal rd).walk ext i z0 ps.zi ps.running w' (ωs ++ ws)
  | [], _, _, _, _, _, _, _, _, w, _, hF => ⟨w, hF, rfl⟩
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩, hexp, hrec, w, ws, hF => by
    have hlt : i + 1 < q := by
      simp only [List.length_cons] at fits
      omega
    have next := R.advanceWith_honest hb hsys hG hwidth hlay hgood hD correct h hi hlt ω (h.kindValid R hi valid)
    obtain ⟨w₁, hF₁, e₁⟩ := walk_runWith ωs (i + 1) _ next (by omega)
      (by simp only [List.length_cons] at fits; omega) later hexp
      (fun p hp => hrec p (List.mem_cons_of_mem _ hp)) w ws hF
    obtain ⟨w₂, hF₂, e₂⟩ := R.walk_advanceWith hb hsys hG hwidth hlay hgood hD correct hcapq
      hread h hi hlt ω (h.kindValid R hi valid) (fun hk => hrec ps (List.mem_cons_self ..) _ (by
        rw [R.tailSet_previous]
        exact List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _))
        (hexp _ _ (R.exports_runWith ωs (i + 1) _ (R.certify_mem_exports hk)))) w₁ (ωs ++ ws) hF₁
    refine ⟨w₂, hF₂, ?_⟩
    rw [show i + (ω :: ωs).length = i + 1 + ωs.length by
      simp only [List.length_cons]
      omega]
    exact e₁.trans e₂

include hb hsys hG hwidth hlay hgood hD correct hcapq hread in
/-- **The extraction of the honest prover's claim is the run's witnesses.** Take the
hypotheses under which the run of the honest prover as a function satisfies its step circuits
(`proveWith_honest`), a cap below `q` and a reading layout that reads back what the layouts of
given certificates write (`StepReadsWith`). Let `ext` recover, for accumulator witnesses `Rel`,
the honest certificate of every state on the run's trail and kind whose certificate the final
verifier checks (`Recovers`); let the decider's witnesses of the final proof be in `Rel`; and
let no kind's uncertified step instances at the end repeat a public input. Then the extractor
of the ideal scheme with `ext`, on the honest prover's claim of a run on the schedule of `n ≥ 1`
steps with `n < q`, returns the run's witnesses: no check of its walk fails, so it returns no two
inputs of a hash. -/
theorem extractionWith_honest (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    (hrec : ∀ p ∈ R.trailWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs, ∀ kind,
      R.tailSet p kind ≠ [] →
      ((p.book kind).certify G O (R.tailSet p kind)).1 ∈
        ((R.final G O (R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs)).withExports R
          fun kind =>
            ((R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs).book kind).exports).checked
          kind →
      R.Recovers ext Rel G O p kind)
    (hlast : ∀ kind aW,
      (R.final G O (R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs)).last kind =
        some aW → Rel kind aW.1 aW.2)
    (hnodup : ∀ kind, ((R.tailSet
      (R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs) kind).map Prod.fst).Nodup) :
    (R.ideal rd).extraction ext ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl R.scheme.step z0,
      R.proveIdealWith H G lay D O z0 (ω :: ωs)⟩ = .history (ω :: ωs) := by
  have hlen : (ω :: ωs).length = 1 + ωs.length := by
    simp only [List.length_cons]
    omega
  have hq : 1 < q := by omega
  have start := R.firstWith_honest (O := O) (C₀ := C₀) hb hlay hgood hD correct (z0 := z0) hq ω
    valid.1
  obtain ⟨honest, state⟩ := R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs
    valid short
  have hF := R.start_follows (ext := ext) (Rel := Rel) hsys hG hwidth rd honest.tracks
    honest.books honest.one honest.sat hnodup
    (fun kind hne => hrec _ (R.runWith_mem_trailWith H G lay D O z0 ωs 1 _) kind hne
      (List.mem_append_right _ (by
        show _ ∈ (if R.tailSet _ kind = [] then none else some _ : Option (R.Cert kind)).toList
        rw [ite_eq_right hne]
        exact List.mem_singleton.mpr rfl))) hlast
  obtain ⟨w₁, hF₁, e₁⟩ := R.walk_runWith hb hsys hG hwidth hlay hgood hD correct hcapq hread ωs
    1 _ start le_rfl (by omega) valid.2
    (fun kind C hC => List.mem_append_left _ hC) hrec _ [] hF
  show (R.ideal rd).walk ext (ω :: ωs).length z0 ((ω :: ωs).foldl R.scheme.step z0)
    (R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs).running _ [] = _
  rw [← state, hlen, e₁,
    R.walk_firstWith hlay hD hread hq ω valid.1 w₁ (ωs ++ []) hF₁, List.append_nil]

end Run

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
