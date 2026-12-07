import ProtogaLattice.Implementation.IVC.Verifier.Final
import ProtogaLattice.Proofs.IVC.Scheme.Knowledge
import ProtogaLattice.Spec.IVC.Scheme.Experiment

/-!
# Joint one-step extraction on heterogeneous lane circuits

The runs share a ring and a key seed. Each keeps its native circuit and sum-check dimensions.
The argument authenticates one table and the extractor reads every witness on one restoration tape.
The game has ideal openings. A concrete package, wire codec and real Akita opening reduction
require a separate binding to this game.
-/

namespace ProtogaLattice.Exec.IVC.HeterogeneousFresh

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Lib ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
open scoped Matrix

noncomputable def collect : (k : ℕ) → {α : Fin k → Type} →
    (∀ c, Game (Option (α c))) → Game (Option (∀ c, α c))
  | 0, _, _ => .pure (some (fun c => c.elim0))
  | k + 1, _, g => Game.bind (g 0) fun r => match r with
    | none => .pure none
    | some a => Game.bind (collect k fun c => g c.succ) fun rest =>
        .pure (rest.map (Fin.cons a))

theorem collect_avoids :
    ∀ (k : ℕ) {α : Fin k → Type} (g : ∀ c, Game (Option (α c)))
      (P : ∀ c, α c → Prop), (∀ c, (g c).Avoids fun r => ∀ a, r = some a → P c a) →
      (collect k g).Avoids fun r => ∀ f, r = some f → ∀ c, P c (f c)
  | 0, _, _, _, _ => fun _ _ c => c.elim0
  | k + 1, _, g, P, each => by
    simp only [collect]
    rw [avoids_bind]
    refine (each 0).mono fun r first => ?_
    rcases r with _ | a
    · intro f hf
      cases hf
    · rw [avoids_bind]
      refine (collect_avoids k (fun c => g c.succ) (fun c => P c.succ)
        fun c => each c.succ).mono fun rest later f hf c => ?_
      rcases rest with _ | rest
      · cases hf
      · simp only [Option.map_some, Option.some.injEq] at hf
        subst hf
        refine Fin.cases ?_ (fun c => ?_) c
        · exact first a rfl
        · exact later rest rfl c

theorem collect_densityLe {ε : ℝ} :
    ∀ (k : ℕ) {α : Fin k → Type} (g : ∀ c, Game (Option (α c))),
      (∀ c, (g c).DensityLe ε) → (collect k g).DensityLe ε
  | 0, _, _, _ => trivial
  | k + 1, _, g, each => by
    simp only [collect]
    refine densityLe_bind (each 0) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
      fun r _ => ?_
    rcases r with _ | a
    · trivial
    · exact densityLe_bind (collect_densityLe k _ fun c => each c.succ)
        (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

abbrev OneStepEvidence (T : Types) := T.Witness ⊕ HashInput T × HashInput T

def evidenceValid {T : Types} (S : Scheme T) (z0 zn : T.State) :
    OneStepEvidence T → Prop
  | .inl ω => S.valid z0 ω ∧ S.step z0 ω = zn
  | .inr (a, b) => a ≠ b ∧ S.hash a = S.hash b

def oneStepEvidence {T : Types} (S : Scheme T) (R : Relations T)
    (z0 zn : T.State) (U : T.Running) (w : T.FreshWitness) : OneStepEvidence T :=
  let (inp, out) := R.read w
  let expected : HashInput T := ⟨S.key, 1, z0, zn, U⟩
  @ite _ (inp.next out = expected) (S.decEq _ _) (.inl inp.witness)
    (.inr (inp.next out, expected))

theorem oneStepEvidence_valid {T : Types} (S : Scheme T) (R : Relations T)
    (circuit : S.CircuitSound R) {z0 zn : T.State} {U : T.Running} {u : T.Fresh} {w : T.FreshWitness}
    (fresh : R.fresh u w) (binds : S.out u = S.hash ⟨S.key, 1, z0, zn, U⟩) :
    evidenceValid S z0 zn (oneStepEvidence S R z0 zn U w) := by
  obtain ⟨⟨valid, step, hash, branch⟩, output⟩ := circuit u w fresh
  unfold oneStepEvidence
  generalize hr : R.read w = pair at *
  rcases pair with ⟨inp, out⟩
  dsimp only at output valid step hash branch ⊢
  let expected : HashInput T := ⟨S.key, 1, z0, zn, U⟩
  by_cases h : inp.next out = expected
  · rw [ite_eq_left h]
    have i : inp.iteration = 0 := by
      have same := congrArg HashInput.iteration h
      change inp.iteration + 1 = 1 at same
      omega
    have hz0 : inp.z0 = z0 := congrArg HashInput.z0 h
    have hzn : out.zNext = zn := congrArg HashInput.current h
    rcases branch with ⟨_, hz, _⟩ | ⟨pos, _, _⟩
    · simp only [evidenceValid]
      rw [← hz0, ← hz]
      exact ⟨valid, step.symm.trans hzn⟩
    · exact (by omega : False).elim
  · rw [ite_eq_right h]
    exact ⟨h, hash.symm.trans (output.symm.trans binds)⟩

open ProtogaLattice.Exec.IVC.Lane

section Geometry

variable {q r κ ℓ₀ s k : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  {blockVars columnVars stackVars repeats : Fin k → ℕ}

structure Profile (X : ∀ c, LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀
    (blockVars c) (columnVars c) s (stackVars c) (repeats c)) where
  key : ℕ → ℕ → ℕ → ZMod q
  key_prefix : ∀ c i j h, j < 2 ^ blockVars c → h < 2 ^ ℓ₀ →
    key i j h = keyOf ((X c).key.map RqC.toRq) i j h
  layout : ProtogaLattice.Exec.Compress.Layout k
  rowVars : ℕ
  lookups : ℕ
  lookupVars : ℕ
  zeros : ℕ

variable {X : ∀ c, LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀
    (blockVars c) (columnVars c) s (stackVars c) (repeats c)} (P : Profile X)

namespace Profile

noncomputable def ofSeed
    (seed : List UInt8) (sameSeed : ∀ c, (X c).dk.seed = seed)
    (layout : ProtogaLattice.Exec.Compress.Layout k) (rowVars lookups lookupVars zeros : ℕ) :
    Profile X where
  key i j h := if i < κ then cells ((keyElement q (2 ^ ℓ₀) seed i j).toRq) h else 0
  key_prefix c i j h hj _ := by
    by_cases hi : i < κ
    · simp only [ite_eq_left hi, keyOf, dite_eq_left hi, dite_eq_left hj, LaneIVC.key, sameSeed c]
      rfl
    · simp only [ite_eq_right hi, keyOf, dite_eq_right hi]
  layout := layout
  rowVars := rowVars
  lookups := lookups
  lookupVars := lookupVars
  zeros := zeros

noncomputable def rowsAt (c : Fin k) :=
  runRows (X c).lay.span ((X c).dk.cs.toSpec.priv (X c).dk.cs.pubSet)

noncomputable def rowsOf (i : ℕ) :=
  if h : i < k then rowsAt (X := X) ⟨i, h⟩ else ⟨0, 0, fun _ _ => [], id, fun _ => 1, 1⟩

noncomputable abbrev paramsOf : Compression.Verifier.Params (ZMod q) (Fq2 q r) where
  claims := k
  shape c := ⟨2 ^ blockVars c, P.layout.witness c, 0, false, 0, P.layout.counts c⟩
  witnessVars := P.layout.witnessVars
  spanVars := P.layout.spanVars
  lookups := P.lookups
  laneVars := ℓ₀
  rows := κ
  rowVars := P.rowVars
  keyBlockVars := P.layout.keyBlockVars
  key := P.key
  matrices := s
  matrixForm c := (rowsOf (X := X) c).matrices.form (2 ^ ℓ₀)

noncomputable def verifierData : VerifierData P.paramsOf :=
  ⟨matrixPass _ (rowsOf (X := X)) Fin.val, P.lookupVars, P.zeros⟩

theorem verifierData_matrix : MatrixSpec P.verifierData :=
  matrixPass_spec _ _ _ (fun _ => rfl)
    (fun _ _ eq => congrArg (fun c => (P.paramsOf.shape c).blocks) (Fin.ext eq)) _ _

private def localLayout (c : Fin k) : ProtogaLattice.Exec.Compress.Layout 1 :=
  ⟨fun _ => P.layout.witness c, fun _ => P.layout.counts c, P.layout.witnessVars,
    P.layout.spanVars, P.layout.keyBlockVars⟩

private noncomputable abbrev localParams (c : Fin k) : Compression.Verifier.Params (ZMod q) (Fq2 q r) :=
  params ((X c).key.map RqC.toRq) (fun _ => (X c).lay.span)
    (fun _ => (X c).dk.cs.toSpec.priv (X c).dk.cs.pubSet)
    (fun _ => 0) (fun _ => false) P.lookups P.rowVars (P.localLayout c)

theorem localMatrix (c : Fin k) (i : Fin (P.localParams c).claims) :
    (P.localParams c).matrixForm i = P.paramsOf.matrixForm c := by
  have i0 : i.val = 0 := Nat.lt_one_iff.mp i.isLt
  simp [localParams, params, Exec.Compress.Lane.laneForm, laneRows, rowsOf, rowsAt, i0]

theorem localRelation (st : Statement P.paramsOf) (W : ℕ → ZMod q)
    (relation : Relation P.paramsOf st W) (c : Fin k) :
    Relation (P.localParams c) (fun _ => st c) W := by
  intro i
  obtain ⟨ring, _, _⟩ := relation c
  refine ⟨fun e he h hh => ?_, by simp [localParams, params], by simp [localParams, params]⟩
  change _ = P.paramsOf.right (st c) e h
  rw [← ring e he h hh]
  have form : ∀ j < 2 ^ blockVars c, ∀ l < 2 ^ ℓ₀,
      (P.localParams c).form i (st c).point e j l = P.paramsOf.form c (st c).point e j l := by
    intro j hj l hl
    have localRows : (P.localParams c).rows = κ := rfl
    unfold Compression.Verifier.Params.form
    rw [localRows]
    by_cases hr : e < κ
    · simp only [ite_eq_left hr]
      exact congrArg (algebraMap (ZMod q) (Fq2 q r)) (P.key_prefix c e j l hj hl).symm
    · by_cases hK : e = κ
      · simp only [ite_eq_right hr, ite_eq_left hK]
        rfl
      · simp only [ite_eq_right hr, ite_eq_right hK]
        exact congrFun (congrFun (congrFun (congrFun (P.localMatrix c i) (st c).point)
          (e - κ - 1)) j) l
  unfold Compression.Algebra.ringLeft
  apply Finset.sum_congr rfl
  intro j hj
  exact mul_congr_left hh (form j (Finset.mem_range.mp hj)) _

private abbrev Headers := ∀ c, RunProof (X c)

private abbrev FreshResults := ∀ c : Fin k, FreshOut (Fq2 q r) (ℓ₀ + blockVars c)

private noncomputable abbrev tableWitness (W : ℕ → ZMod q) (c : Fin k) :
    Fin (2 ^ blockVars c) → NegaQ q (2 ^ ℓ₀) :=
  sliceWitness W (P.layout.witness c)

private noncomputable abbrev wOf (W : ℕ → ZMod q) (c : Fin k) :
    Fin (2 ^ blockVars c) → RqC q (2 ^ ℓ₀) :=
  sliceWitnessC W (P.layout.witness c)

private noncomputable abbrev tables (runs : Headers (X := X)) (W : ℕ → ZMod q) (c : Fin k) :=
  freshTables (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
    ((X c).dk.cs.pubVals (runs c).fresh.2) (X c).lay.span (P.tableWitness W c)

private noncomputable def freshRun (runs : Headers (X := X)) (W : ℕ → ZMod q) (c : Fin k) :
    Game (Option (FreshOut (Fq2 q r) (ℓ₀ + blockVars c))) :=
  freshGame (ℓ₀ + blockVars c) (freshDegree (X c))
    (freshNCTable (X c).b (P.tableWitness W c))
    (freshCCSTable (X c).dk.cs.toSpec (X c).dk.cs.pubSet
      ((X c).dk.cs.pubVals (runs c).fresh.2) (X c).lay.span (P.tableWitness W c))
    (P.tables runs W c) (freshComb (X c).dk.cs.toSpec (X c).b)

private def FreshReady (runs : Headers (X := X)) (W : ℕ → ZMod q) (c : Fin k)
    (f : FreshOut (Fq2 q r) (ℓ₀ + blockVars c)) : Prop :=
  f.2.2.1.length = ℓ₀ + blockVars c ∧
      (f.2.2.2 = combTruth (ℓ₀ + blockVars c) (P.tables runs W c f.1)
        (freshComb (X c).dk.cs.toSpec (X c).b f.2.1) f.2.2.1 →
      (∀ i < 2 ^ (ℓ₀ + blockVars c), freshNCTable (E := Fq2 q r) (X c).b
        (P.tableWitness W c) i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + blockVars c), freshCCSTable (E := Fq2 q r) (X c).dk.cs.toSpec
        (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
        (X c).lay.span (P.tableWitness W c) i = 0)

theorem freshRun_avoids (runs : Headers (X := X)) (W : ℕ → ZMod q) (c : Fin k) :
    (P.freshRun runs W c).Avoids fun res => ∀ f, res = some f → P.FreshReady runs W c f := by
  have valid := freshGame_avoids (E := Fq2 q r) (freshTruth (X c).dk.cs.toSpec
    (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2) (X c).lay.span
    (X c).b (P.tableWitness W c))
  exact (Avoids.and_ends valid freshGame_ends).mono fun res both f hf => ⟨both.2 f hf, both.1 f hf⟩

private def checked (runs : Headers (X := X)) (f : FreshResults (q := q) (r := r) (ℓ₀ := ℓ₀)
    (blockVars := blockVars)) (st : Statement P.paramsOf) : Prop :=
  ∀ c, FreshCheck (X c).b (X c).dk.cs.toSpec (X c).dk.cs.pubSet
      ((X c).dk.cs.pubVals (runs c).fresh.2) (fun i => RqC.toRq ((runs c).fresh.1 i)) (f c).1
      (f c).2.1 (pointFn (ℓ₀ + blockVars c) (f c).2.2.1) (f c).2.2.2 (st c)

abbrev Outcome (X : ∀ c, LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀
    (blockVars c) (columnVars c) s (stackVars c) (repeats c)) :=
  Headers (X := X) × (ℕ → ZMod q)

noncomputable def game : Game (Option (Outcome X)) :=
  .recv (Headers (X := X)) fun runs => by
    classical
    exact if ∀ c, (runs c).Pre ∧ (runs c).steps = 1 then
      .recv (ℕ → ZMod q) fun W =>
        Game.bind (collect k (P.freshRun runs W)) fun
          | none => .pure none
          | some f => .recv (Statement P.paramsOf) fun st =>
            Game.bind (afterTables P.verifierData st W) fun res =>
              .pure (res.bind fun o => if P.checked runs f st ∧ o = (st, W)
                then some (runs, W) else none)
    else .pure none

structure Fits (ε : ℝ) : Prop where
  wf : WellFormed P.paramsOf
  columns : P.lookups ≤ 2 ^ P.lookupVars
  rows : κ ≤ 2 ^ P.rowVars
  key_fits : ∀ c, (P.layout.witness c).vars - ℓ₀ ≤ P.layout.keyBlockVars
  error_le : error P.verifierData ≤ ε
  fresh_le : ∀ c, ((ℓ₀ + blockVars c + freshDegree (X c) : ℕ) : ℝ) / Fintype.card (Fq2 q r) ≤ ε

theorem countsNonzero : CountsNonzero P.paramsOf := by
  intro c h
  cases h

theorem game_densityLe {ε : ℝ} (fits : P.Fits ε) : P.game.DensityLe ε := by
  intro runs
  dsimp only
  split_ifs
  · intro W
    refine densityLe_bind (collect_densityLe k _ fun c =>
      (freshGame_densityLe (freshTruth (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (X c).lay.span (X c).b (P.tableWitness W c))
        (Nat.le_add_right 1 _)).mono (fits.fresh_le c))
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun fo _ => ?_
    rcases fo with _ | f
    · trivial
    · intro st
      exact densityLe_bind
        (((Compression.Verifier.game_densityLe P.verifierData fits.wf).mono fits.error_le) st W)
        (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial
  · trivial

private abbrev finalRelation (read : ∀ c, (X c).Layout) (c : Fin k) :=
  (X c).relations (fun _ => 0) ((X c).b - 1) 0 (read c)

noncomputable def evidence (read : ∀ c, (X c).Layout) (out : Outcome X) (c : Fin k) :
    OneStepEvidence (X c).types :=
  oneStepEvidence (X c).scheme (finalRelation read c) (out.1 c).z0 (out.1 c).zn
    (out.1 c).running (P.wOf out.2 c)

theorem clearOne (read : ∀ c, (X c).Layout) (circuits : ∀ c, (X c).FPrimeSound (read c))
    (runs : Headers (X := X)) (f : FreshResults (q := q) (r := r) (ℓ₀ := ℓ₀) (blockVars := blockVars))
    (st : Statement P.paramsOf) (W : ℕ → ZMod q) (c : Fin k)
    (pre : (runs c).Pre ∧ (runs c).steps = 1) (check : P.checked runs f st)
    (rel : Relation P.paramsOf st W)
    (fresh : P.FreshReady runs W c (f c)) :
    evidenceValid (X c).scheme (runs c).z0 (runs c).zn (P.evidence read (runs, W) c) := by
  obtain ⟨length, transfer⟩ := fresh
  obtain ⟨commit, final⟩ := freshCheck_truth ((X c).key.map RqC.toRq) (n := 1)
    (fun _ => (X c).lay.span) (fun _ => (X c).dk.cs.toSpec.priv (X c).dk.cs.pubSet)
    (fun _ => 0) (fun _ => false) P.lookups P.rowVars (P.localLayout c) (fun _ => st c) W
    (P.localRelation st W rel c) 0 (X c).b (X c).dk.cs.toSpec (X c).dk.cs.pubSet
    ((X c).dk.cs.pubVals (runs c).fresh.2) (X c).lay.span rfl rfl
    (fun i => RqC.toRq ((runs c).fresh.1 i)) (f c).1 (f c).2.1
    (pointFn (ℓ₀ + blockVars c) (f c).2.2.1) (f c).2.2.2 (check c)
  rw [ofFn_pointFn length] at final
  obtain ⟨hNC, hCCS⟩ := transfer final
  obtain ⟨norm, sat⟩ := fresh_valid _ _ _ _ _ _ hNC hCCS
  have same : (fun j => RqC.toRq (P.wOf W c j)) = P.tableWitness W c :=
    funext fun j => toRq_sliceWitnessC W _ j
  have opens : FreshOK (X c) (runs c).fresh (P.wOf W c) := by
    refine freshOK_of (X c) _ _ ?_ ?_ ?_
    · rw [same]
      exact commit
    · rw [same]
      exact norm
    · rw [same]
      exact sat
  have binds := pre.1.2.2.1
  rw [RunProof.stateLink, pre.2] at binds
  exact oneStepEvidence_valid _ _ ((X c).circuitSound (read c) _ _ _ (circuits c)) opens binds

theorem game_avoids {ε : ℝ} (fits : P.Fits ε) (read : ∀ c, (X c).Layout)
    (circuits : ∀ c, (X c).FPrimeSound (read c)) :
    P.game.Avoids fun res => ∀ o, res = some o → ∀ c,
      evidenceValid (X c).scheme (o.1 c).z0 (o.1 c).zn (P.evidence read o c) := by
  intro runs
  dsimp only
  split_ifs with pre
  · intro W
    rw [avoids_bind]
    refine (collect_avoids k (P.freshRun runs W) _
      (fun c => P.freshRun_avoids runs W c)).mono fun fo hfo => ?_
    rcases fo with _ | f
    · intro o ho
      cases ho
    · intro st
      rw [avoids_bind]
      have main := Compression.Verifier.game_avoids P.verifierData fits.wf
        P.countsNonzero P.verifierData_matrix fits.columns fits.rows fits.key_fits st W
      refine main.mono fun res hres o ho c => ?_
      rcases res with _ | a
      · cases ho
      · simp only [Option.bind_some] at ho
        split_ifs at ho with accepted
        cases ho
        obtain ⟨check, same⟩ := accepted
        have rel := hres a rfl
        rw [same] at rel
        exact P.clearOne read circuits runs f st W c (pre c) check rel
          (hfo f rfl c)
  · intro o ho
    cases ho

abbrev Result (X : ∀ c, LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀
    (blockVars c) (columnVars c) s (stackVars c) (repeats c)) :=
  Option (Option (Outcome X))

noncomputable def extractOn (read : ∀ c, (X c).Layout) (st : Strategy (Result X)) (Q : ℕ)
    (tape : Draws st (restore P.game Q [])) :
    Option (∀ c, OneStepEvidence (X c).types) :=
  (play st (restore P.game Q []) tape).join.map (P.evidence read)

theorem extractOn_of_accepts (read : ∀ c, (X c).Layout) (st : Strategy (Result X))
    (Q : ℕ) (tape : Draws st (restore P.game Q [])) {out : Outcome X}
    (accepted : play st (restore P.game Q []) tape = some (some out)) :
    P.extractOn read st Q tape = some (P.evidence read out) := by
  simp [extractOn, accepted]

def Failed (read : ∀ c, (X c).Layout) (res : Result X) : Prop :=
  ∃ o, res = some (some o) ∧
    ¬ ∀ c, evidenceValid (X c).scheme (o.1 c).z0 (o.1 c).zn (P.evidence read o c)

theorem extraction_probability {ε : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (read : ∀ c, (X c).Layout) (circuits : ∀ c, (X c).FPrimeSound (read c))
    (st : Strategy (Result X)) (Q : ℕ) :
    prob st (restore P.game Q []) (P.Failed read) ≤ Q * ε := by
  refine (prob_mono st _ ?_).trans
    (restore_sound P.game st
      (fun res => ∀ o, res = some o → ∀ c,
        evidenceValid (X c).scheme (o.1 c).z0 (o.1 c).zn (P.evidence read o c))
      ε (P.game_avoids fits read circuits) (P.game_densityLe fits) nonneg Q)
  rintro res ⟨o, accepted, bad⟩ good
  exact bad (good (some o) accepted o rfl)

/-- With ideal openings, a single restoration tape supplies all one-step witnesses or collisions. -/
theorem extraction_common_tape {ε : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (read : ∀ c, (X c).Layout) (circuits : ∀ c, (X c).FPrimeSound (read c))
    (st : Strategy (Result X)) (Q : ℕ) :
    let g := restore P.game Q []
    (Nat.card {tape : Draws st g // P.Failed read (play st g tape)} : ℝ) ≤
      Q * ε * Nat.card (Draws st g) := by
  dsimp only
  rw [natCard_play]
  exact mul_le_mul_of_nonneg_right (P.extraction_probability nonneg fits read circuits st Q)
    (Nat.cast_nonneg _)

end Profile

end Geometry

end ProtogaLattice.Exec.IVC.HeterogeneousFresh
