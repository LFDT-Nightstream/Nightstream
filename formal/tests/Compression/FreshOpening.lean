import ProtogaLattice.Claims.Compression.Nightstream.FreshOpening
import K30FreshDecision
import K30FreshObstruction
import K30FreshJointRate
import K30FreshRepeat
import K30FreshSharedLog
import K30FreshAuthenticated
import tests.Meta.AxiomAudit

/-! # DR-045. Joint risk for the original adaptive transcript -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Tests.FreshOpening

open Exec Math Akita.K30 Akita.K30.Fresh Akita.K30.Fresh.Arithmetic
open Akita.K30.Fresh.Arithmetic.Lane
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 cubeOrder pointSpace
open Classical

/-- Under the DR-045 query limit and joint report cap, this test bounds the probability
that the verifier and folded witness checks pass and the reader misses a short opening. -/
def AcceptedFold : Prop :=
  ∀ {Root Proof Link K Tape : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    {r : Change.Programs} (D : Setup Root Proof Link K m)
    (b : ChangeLane.Model r Root Proof Link (D.acc 0)) (c : Fin 4)
    (p : ∀ s, Tape → Tree (PCS.Input Root Proof Link) (Wire K m) K (Option (Fold D b c s))),
    (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 1099511627776 →
    foldRate D b c p q ≤ 5 / 8388608 →
    let loss : ℝ := 𝔼 w : Seed × Tape, 𝔼 h : H Root Proof Link, 𝔼 M : Randomness K m,
      let u := p w.1 w.2
      let S := verifier D b c w.1
      let R := relationsAt D b c w.1 h M
      if ∃ f, u.run h (D.oracle M h) = some f ∧
        (S.verify S.key f.folds f.running f.fresh f.proof = some f.folded ∧
         R.running (f.folds + 1) f.folded f.witness) ∧
        let v := Lane.read D b c w.1 (u.queries h (D.oracle M h)) f
        ¬ ((negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧
          ((ChangeLane.app r w.1 c).lane (List.ofFn w.1)).key.map RqC.toRq *ᵥ v =
            fun i => RqC.toRq (f.fresh.1 i)) then (1 : ℝ) else 0
    loss ≤ 41 / 67108864 ∧ loss < 1 / 1048576

theorem acceptedFold : AcceptedFold := by
  intro Root Proof Link K Tape m q _ _ _ _ _ _ _ _ r D b c p count budget cap
  norm_num at budget
  have h := Claims.Nightstream.fresh_fold D b c p count
    (by norm_num; exact budget) (by norm_num; exact cap)
  norm_num at h
  refine ⟨le_trans (le_of_eq ?_) h.1, lt_of_eq_of_lt ?_ h.2⟩ <;>
    refine Finset.expect_congr rfl fun w _ => Finset.expect_congr
      (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun a _ =>
      Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun M _ => ?_
  all_goals
    simp only [foldMiss, Protocols.IVC.FoldClaim.Accepted, validOpening, key]
    congr 1

/-- This DR-045 test bounds the probability that honest attachment fails to preserve
the base fold, produce an accepted fold with a nonempty pending state or recover the
supplied opening. -/
def AttachedFold : Prop :=
  ∀ {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0))
    (c : Fin 4) (s : Seed) (f : BaseFold r c s) (v : Unmix.Vector),
    let lane := ChangeLane.app r s c
    m ≤ 196608 → f.Accepted (lane.scheme (List.ofFn s)) (lane.relation (List.ofFn s)) →
    (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 →
    (lane.lane (List.ofFn s)).key.map RqC.toRq *ᵥ v = (fun i => RqC.toRq (f.fresh.1 i)) →
    (∀ a, (Lane.attach D b c s f v a).Bounded (2 ^ 29 + (32 * m + 1))) ∧
    let ok := fun (h : H Root Proof Link) =>
      ∀ (a : Curve.State K m) (M : Randomness K m), Curve.accepts (D.oracle M h) a →
        let t := Lane.attach D b c s f v a
        ∃ z, t.run h (D.oracle M h) = some z ∧ Lane.project D b c s z = f ∧
          z.running.2 = a ∧ z.folded.2 ≠ none ∧
          z.Accepted (verifier D b c s) (relationsAt D b c s h M) ∧
          Lane.read D b c s (t.queries h (D.oracle M h)) z = v
    chance (fun h => ¬ ok h) ≤ 5 / 268435456

theorem attachedFold : AttachedFold := by
  intro Root Proof Link K m _ _ _ _ _ r D b c s f v lane small valid short same
  have h := Claims.Nightstream.fresh_attach D b c s f v (by norm_num; exact small) valid short same
  rw [show (2 : ℝ)^28 = 268435456 by norm_num] at h
  exact ⟨attach_bound D b c s f v, h⟩

/-- DR-045 fixes the opener before the tape, producer, lane position and oracle tables.
A failure is a norm or Ajtai equation failure on an actual reached request. -/
def OriginalLogBound : Prop :=
  ∀ {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0)),
    ∃ extract : ∀ c s, List (PCS.Input Root Proof Link ⊕ Wire K m) → Fold D b c s → Unmix.Vector,
      ∀ {Tape : Type} [Fintype Tape] [Nonempty Tape] (c : Fin 4) (k : Fin 2)
        (p : Source D b c Tape) {q : ℕ},
        (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 1099511627776 →
        probability (curveConflict D b c k p) ≤ 1 / 8388608 →
        probability (agreement D b c k p) ≤ 1 / 8388608 →
        probability (doubleAnswer D b c k p) ≤ 1 / 8388608 →
        probability (rebind D b c k p) ≤ 1 / 8388608 →
        probability (linear D b c k p) ≤ 1 / 8388608 →
        let loss : ℝ := 𝔼 w : Seed × Tape, 𝔼 h : H Root Proof Link, 𝔼 M : Randomness K m,
          let u := p w.1 w.2
          if ∃ f, reached D b c w.1 k u h M f ∧
            let v := extract c w.1 (u.queries h (D.oracle M h)) f
            ¬ ((negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧
              ((ChangeLane.app r w.1 c).lane (List.ofFn w.1)).key.map RqC.toRq *ᵥ v =
                fun i => RqC.toRq (f.fresh.1 i)) then (1 : ℝ) else 0
        loss ≤ 41 / 67108864 ∧ loss < 1 / 1048576

theorem originalLogBound : OriginalLogBound := by
  intro Root Proof Link K m _ _ _ _ _ _ r D b
  obtain ⟨extract, bound⟩ := Claims.Nightstream.fresh_opening D b
  refine ⟨extract, ?_⟩
  intro Tape _ _ c k p q queries budget curve challenge point interpolation image
  norm_num at budget
  have h := bound c k p queries (by norm_num; exact budget)
    (by norm_num; exact curve) (by norm_num; exact challenge) (by norm_num; exact point)
    (by norm_num; exact interpolation) (by norm_num; exact image)
  norm_num at h
  exact h

/-- DR-045 verifies this public condition without imposing a terminal or circuit relation. -/
def PublicGate : Prop :=
  ∀ {Root Proof Link K Tape : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    (D : Setup Root Proof Link K m) (C : Seed → Local.Pcs Root Proof Link)
    (A : Seed → Key) (c : Fin 4) (p : Seed → Tape → Local.Algorithm D) {q : ℕ},
    (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 2 ^ 40 →
    probability (Local.curveConflict D p) ≤ 1 / 2 ^ 23 →
    probability (Local.curveAgreement D p) ≤ 1 / 2 ^ 23 →
    Local.risk D C A c p (Local.doubleAnswer D) ≤ 1 / 2 ^ 23 →
    Local.risk D C A c p (Local.rebind D) ≤ 1 / 2 ^ 23 →
    Local.risk D C A c p (Local.linear D) ≤ 1 / 2 ^ 23 →
    let failure := fun (w : Seed × Tape) (h : H Root Proof Link) (M : Randomness K m) =>
      let V := D.oracle M h
      let t := p w.1 w.2
      ∃ u, t.run h V = some u ∧
        ((admissible (scopedTest (PCS.test (C w.1)) (w.1, c)) (A w.1) u.image u.receipt ∧
          Compact.update D.curve D.address D.challenge u.prior (keys u.image u.receipt)
            u.certificate = some u.next) ∧ Curve.accepts V u.next) ∧
        let v := Local.read D C A c w.1 (t.queries h V) u.image u.receipt
        ¬ ((negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧ A w.1 *ᵥ v = u.image)
    probability failure ≤ 41 / 2 ^ 26 ∧ probability failure < 1 / 2 ^ 20

theorem publicGate : PublicGate := by
  intro Root Proof Link K Tape m _ _ _ _ _ _ _ _ D C A c p q count budget x y z a b
  exact Claims.Nightstream.fresh_gate D C A c p count budget x y z a b

/-- DR-045 charges one extra sample table to test all five reports against a single run. -/
def ReportBudget : Prop :=
  ∀ {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0))
    (c : Fin 4) (s : Seed) (k : Fin 2) (t : Producer D b c s)
    (h : H Root Proof Link) (M : Randomness K m) {q : ℕ}, t.Bounded q →
    (reporter D b c s k t).Bounded (q + (32 * m + 1)) ∧
    (t.queries h (D.oracle M h)).IsPrefix ((reporter D b c s k t).queries h (D.oracle M h))

theorem reportBudget : ReportBudget := by
  intro Root Proof Link K m _ r D b c s k t h M q count
  exact ⟨reporter_bounded D b c s k t count, reporter_prefix D b c s k t h M⟩

open Profile

/-- DR-045 bounds joint rejection for the supplied image and counts both kinds of query. -/
def HonestProfile : Prop :=
  ∀ {Root Proof Link : Type} [Finite Root] [Finite Proof] [Finite Link]
    (params : Parameters Root Proof Link) (P : Local.Pcs Root Proof Link) (id : Scope)
    (A : Key) (v : Unmix.Vector) (prior : Curve.State E Bits) (M : Randomness E Bits),
    (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 →
    let D := params.setup
    let t := Local.prove D P id A v prior
    t.Bounded (2^29 + 6291457) ∧
    (𝔼 h, ((t.queries h (D.oracle M h)).length : ℝ)) ≤ 23068673 ∧
    (𝔼 h, if Curve.accepts (D.oracle M h) prior ∧ ¬ Local.succeeds D P id A v prior h M
      then (1 : ℝ) else 0) ≤ 1 / 2 ^ 28 ∧
    (∃ h, ∀ N, Local.succeeds D P id A v none h N)

theorem honestProfile : HonestProfile := by
  intro Root Proof Link _ _ _ params P id A v prior M short
  exact Local.honest_cost params P id A v prior M short

/-- DR-045 bounds failure of acceptance or exact recovery for a fixed short input
uniformly over masks and accepted prior states. -/
def HonestRead : Prop :=
  ∀ {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link]
    (D : Setup Root Proof Link K m) (P : Local.Pcs Root Proof Link) (id : Scope)
    (A : Key) (v : Unmix.Vector), m ≤ 196608 →
    (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 →
    let ok := fun (h : H Root Proof Link) =>
      ∀ (a : Curve.State K m) (M : Randomness K m), Curve.accepts (D.oracle M h) a →
        let t := Local.prove D P id A v a
        ∃ u, t.run h (D.oracle M h) = some u ∧ u.image = A *ᵥ v ∧ u.prior = a ∧
          Local.accepts D P id A u (D.oracle M h) ∧
          Local.recover D P id A (t.queries h (D.oracle M h)) u.image u.receipt = v
    chance (fun h => ¬ ok h) ≤ 5 / 268435456

theorem honestRead : HonestRead := by
  intro Root Proof Link K m _ _ _ _ _ D P id A v small short
  have h := Claims.Nightstream.fresh_honest D P id A v (by norm_num; exact small) short
  rw [show (2 : ℝ)^28 = 268435456 by norm_num] at h
  simpa only [Local.roundTrip, Local.output, Local.packetLog] using h

/-- DR-045 reads both fixed inputs from the same log using each image and receipt.
Distinct short inputs with the same image yield a nonzero short kernel vector. -/
def SharedRead : Prop :=
  ∀ {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] (D : Setup Root Proof Link K m)
    (P : Local.Pcs Root Proof Link) (id : Scope) (A : Key) (v w : Unmix.Vector),
    m ≤ 196608 → (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 →
    (negaNorm Params.v1Modulus 64).vecNorm w ≤ 1 →
    let ok := fun (h : H Root Proof Link) (M : Randomness K m) =>
      let u := Local.prove D P id A v none
      let oracle := D.oracle M h
      ∃ a b, u.run h oracle = some a ∧
        let t := Local.prove D P id A w a.next
        let all := u.queries h oracle ++ t.queries h oracle
        t.run h oracle = some b ∧ a.image = A *ᵥ v ∧ b.image = A *ᵥ w ∧
        a.prior = none ∧ b.prior = a.next ∧ a.next ≠ none ∧ b.next ≠ none ∧
        Local.accepts D P id A a oracle ∧ Local.accepts D P id A b oracle ∧
        Local.recover D P id A all a.image a.receipt = v ∧
        Local.recover D P id A all b.image b.receipt = w
    (v - w ≠ 0 ∧ A *ᵥ (v - w) = 0 ∧ (negaNorm Params.v1Modulus 64).vecNorm (v - w) ≤ 2) ∨
      chance (fun h => ¬ ∀ M, ok h M) ≤ 5 / 134217728

theorem sharedRead : SharedRead := by
  intro Root Proof Link K m _ _ _ _ _ D P id A v w small sv sw
  have h := Local.both_read D P id A v w (by norm_num; exact small) sv sw
  rw [show (2 : ℝ)^27 = 134217728 by norm_num] at h
  simpa only [Relations.IsMSISSolution, Local.joint, Local.output, Local.packetLog] using h

open NightstreamFPrime.Spec.RandomOracle

/-- For each fixed ticket table the DR-045 sampler matches the joint distribution of
the output and ordered query log using q uniform field elements and at most q ticket lookups. -/
def SamplingLaw : Prop :=
  ∀ {Addr K Out : Type} {m q : ℕ} [Field K] [DecidableEq K] [Fintype K]
    (decode : Cube m → Option Addr) (t : Tree Addr (Wire K m) K Out), t.Bounded q →
    ∃ draw : (Fin q → K) → OracleComp Addr Ticket (Out × List (Addr ⊕ Wire K m)),
      (∀ coins, (draw coins).QueryBound q) ∧
      (∀ coins h, (draw coins).queries h =
        (Basis.empty K m).access decode ((draw coins).run h).2) ∧
      ∀ (h : Addr → Ticket) (f : Out → List (Addr ⊕ Wire K m) → ℝ),
        (𝔼 M : Mask (Cube m) K,
          let V := evaluate M (diagonal K decode h)
          f (t.run h V) (t.queries h V)) =
        𝔼 coins, f ((draw coins).run h).1 ((draw coins).run h).2

theorem samplingLaw : SamplingLaw := by
  intro Addr K Out m q _ _ _ decode t bound
  exact ⟨Sampling.sampler decode (Sampling.logged t []),
    Sampling.sampler_bound decode (Sampling.logged_bound bound),
    fun coins h => Sampling.access decode h t coins, fun h => Sampling.original decode h bound⟩

/-- DR-045 keeps the original transcript and fold when checking the pending point.
The loss experiment needs at most q + 1 ticket lookups. -/
def FoldInspection : Prop :=
  ∀ {Root Proof Link K : Type} {m q : ℕ} [Field K] [DecidableEq K] [Fintype K]
    {r : Change.Programs} (D : Setup Root Proof Link K m)
    (b : ChangeLane.Model r Root Proof Link (D.acc 0)) (c : Fin 4) (s : Seed)
    (p : FoldProgram D b c s), p.Bounded q →
    let test := inspectFold D b c s p
    let draw : (Fin (q + 1) → K) →
        OracleComp (PCS.Input Root Proof Link) Ticket (Option (Inspection D b c s)) :=
      finiteFold D b c s p q
    (∀ coins, (draw coins).QueryBound (q + 1)) ∧
    (∀ (h : H Root Proof Link) (M : Randomness K m),
      let V := D.oracle M h
      ((test.run h V).map fun o => (o.claim, o.transcript)) =
        (p.run h V).map (fun f => (f, p.queries h V))) ∧
    ∀ (h : H Root Proof Link),
      (𝔼 coins, if inspectionMiss D b c s ((draw coins).run h) then (1 : ℝ) else 0) =
      𝔼 M : Randomness K m,
        let V := D.oracle M h
        if ∃ f, p.run h V = some f ∧ f.Accepted (verifier D b c s) (relationsAt D b c s h M) ∧
            ¬ validOpening D b c s f (Lane.read D b c s (p.queries h V) f)
          then (1 : ℝ) else 0

theorem foldInspection : FoldInspection := by
  intro Root Proof Link K m q _ _ _ r D b c s p count
  refine ⟨finiteFold_bound D b c s p count, ?_, ?_⟩
  · intro h M
    simp only [inspectFold, Tree.observe_run, List.reverse_nil, List.nil_append]
    cases p.run h (D.oracle M h) with
    | none => rfl
    | some f =>
      rw [Lane.finish]
      split <;> rfl
  · intro h
    refine (inspection_law D b c s p h count (fun o =>
      if inspectionMiss D b c s o then (1 : ℝ) else 0)).symm.trans ?_
    refine Finset.expect_congr rfl fun M _ => ?_
    simp only [inspectFold, Tree.observe_run, List.reverse_nil, List.nil_append]
    cases p.run h (D.oracle M h) with
    | none => simp [Lane.finish, Tree.run, inspectionMiss]
    | some f => simp only [Lane.finish_iff, Option.some.injEq, exists_eq_left']

/-- The DR-045 monitor counts a run once if any of the five tests fires. It uses
a field tape and ticket replies without receiving the polynomial table. -/
def OneMonitor : Prop :=
  ∀ {Root Proof Link K Tape : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    {r : Change.Programs} (D : Setup Root Proof Link K m)
    (b : ChangeLane.Model r Root Proof Link (D.acc 0))
    (c : Fin 4) (k : Fin 2) (p : Source D b c Tape),
    (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 2 ^ 40 →
    let total := q + (32 * m + 1)
    let check : Seed → Tape → (Fin total → K) →
        OracleComp (PCS.Input Root Proof Link) Ticket (Option (Local.Record D)) :=
      fun s ω => Sampling.sampler D.decode (reporter D b c s k (p s ω))
    (∀ s ω coins, (check s ω coins).QueryBound total) ∧
    (∀ (s : Seed) (out : Option (Local.Record D)),
      let P := b.pcs s c
      let A := key (ChangeLane.app r s c) (List.ofFn s)
      Local.notice D P (s, c) A out ↔ ∃ u, out = some u ∧
        (Local.conflictTest D u ∨ Local.agreementTest D u ∨
          Local.pcsTest D P (s, c) A (PCS.duplicates P) u ∨
          Local.pcsTest D P (s, c) A (PCS.altered P) u ∨
          Local.pcsTest D P (s, c) A (fun g a => PCS.mismatch P g a A) u)) ∧
    let rate : ℝ := 𝔼 w : Seed × Tape, 𝔼 h : H Root Proof Link, 𝔼 coins : Fin total → K,
      let P := b.pcs w.1 c
      let A := key (ChangeLane.app r w.1 c) (List.ofFn w.1)
      if Local.notice D P (w.1, c) A ((check w.1 w.2 coins).run h)
        then (1 : ℝ) else 0
    probability (miss D b c k p (Lane.read D b c)) ≤ rate + 1 / 2 ^ 26 ∧
      rate ≤ probability (curveConflict D b c k p) +
        (probability (agreement D b c k p) + (probability (doubleAnswer D b c k p) +
        (probability (rebind D b c k p) + probability (linear D b c k p))))

theorem oneMonitor : OneMonitor := by
  intro Root Proof Link K Tape m q _ _ _ _ _ _ _ _ r D b c k p count budget
  exact ⟨fun s ω => Sampling.sampler_bound D.decode
    (reporter_bounded D b c s k (p s ω) (count s ω)),
    fun _ _ => Iff.rfl, Lane.single_run D b c k p count budget,
    jointRate_le D b c k p count⟩

/-- DR-045 checks all eight possible positions against one execution. The bounds use a
cap at each position or one cap on the union of reports for the entire run. -/
def SharedPositions : Prop :=
  ∀ {Root Proof Link K Tape : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    {r : Change.Programs} (D : Setup Root Proof Link K m)
    (b : ChangeLane.Model r Root Proof Link (D.acc 0))
    (p : ∀ s, Tape → Tree (PCS.Input Root Proof Link) (Wire K m) K (∀ c, Output D b c s)),
    (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 2 ^ 40 →
    let bad : Event Root Proof Link K m Tape := fun w h M =>
      let V := D.oracle M h
      let t := p w.1 w.2
      ∃ i : Fin 4 × Fin 2, ∃ z f,
        let S := verifier D b i.1 w.1
        let R := relationsAt D b i.1 w.1 h M
        t.run h V i.1 = some z ∧ z.1.steps = 3 ∧ Route.valid S R z.1 ∧
        Route.checked S R z.2 i.2.val 2 (Route.start S R z.1) = some f ∧
        ¬ validOpening D b i.1 w.1 f (Lane.read D b i.1 w.1 (t.queries h V) f)
    let n := q + 8 * (32 * m + 1)
    let draw : Seed → Tape → (Fin n → K) →
        OracleComp (PCS.Input Root Proof Link) Ticket ((Fin 4 × Fin 2) → Option (Local.Record D)) :=
      fun s ω => Batch.draw D b s (p s ω) q
    let reports : ℝ := 𝔼 w : Seed × Tape, 𝔼 h : H Root Proof Link, 𝔼 coins : Fin n → K,
      let records := (draw w.1 w.2 coins).run h
      if ∃ i : Fin 4 × Fin 2, Local.notice D (b.pcs w.1 i.1) (w.1, i.1)
        (key (ChangeLane.app r w.1 i.1) (List.ofFn w.1)) (records i)
        then (1 : ℝ) else 0
    (∀ s ω coins, (draw s ω coins).QueryBound n) ∧
    (∀ (w : Seed × Tape) (h : H Root Proof Link) (M : Randomness K m) (i : Fin 4 × Fin 2),
      let t := Batch.lane D b p i.1 w.1 w.2
      let V := D.oracle M h
      (Batch.monitor D b w.1 (p w.1 w.2)).run h V i =
        (reporter D b i.1 w.1 i.2 t).run h V) ∧
    probability bad ≤ reports + 1 / 2 ^ 23 ∧
    ((∀ c k, jointRate D b c k (Batch.lane D b p c) q ≤ 5 / 2 ^ 23) →
      probability bad ≤ 41 / 2 ^ 23 ∧ probability bad < 1 / 2 ^ 17) ∧
    (reports ≤ 5 / 2 ^ 23 → probability bad ≤ 6 / 2 ^ 23 ∧ probability bad < 1 / 2 ^ 20)

attribute [local irreducible] Exec.IVC.AdaptiveFoldGame.Application.lane in
theorem sharedPositions : SharedPositions := by
  intro Root Proof Link K Tape m q _ _ _ _ _ _ _ _ r D b p count budget bad n draw reports
  have same : reports = Batch.rate D b p q := by
    refine Finset.expect_congr rfl fun w _ =>
      Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun h _ =>
      Finset.expect_congr rfl fun coins _ => ?_
    exact if_congr Iff.rfl rfl rfl
  rw [same]
  refine ⟨fun s ω => Batch.draw_bound D b s (p s ω) (count s ω), ?_, ?_, ?_, ?_⟩
  · exact Batch.record_at D b p
  · exact Claims.Nightstream.fresh_batch D b p count budget
  · exact Batch.per_position D b p count budget
  · exact Batch.bound D b p count budget

set_option synthInstance.maxSize 1024

/-- DR-045 uses the same verifier, reader and oracle tables for two consecutive local
updates. The second short input may depend on the first packet and its ordered log. -/
def AdaptivePair : Prop :=
  ∀ {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K]
    (D : Setup Root Proof (Fin (2 ^ 64) × Link) K m) (P : Local.Pcs Root Proof Link)
    (id : Scope) (A : Key) (v : Unmix.Vector)
    (choose : Nonce.Log Root Proof Link K m → Local.Packet D → Unmix.Vector),
    m ≤ 196608 → (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 →
    (∀ xs u, (negaNorm Params.v1Modulus 64).vecNorm (choose xs u) ≤ 1) →
    let ok := fun (h : H Root Proof (Nonce.Value × Link)) (M : Randomness K m) (n : Fin (2 ^ 64)) =>
      let registered := Nonce.wrap P 0
      let t := Local.prove D registered id A v none
      let xs := Local.packetLog D t h M
      let w := choose xs (Local.output D t h M)
      ∃ a b, Local.output D t h M = some a ∧
        let u := Local.prove D (Nonce.wrap P n) id A w a.next
        let log := xs ++ Local.packetLog D u h M
        Local.output D u h M = some b ∧ a.image = A *ᵥ v ∧ b.image = A *ᵥ w ∧
        a.prior = none ∧ b.prior = a.next ∧ a.next ≠ none ∧ b.next ≠ none ∧
        Local.accepts D registered id A a (D.oracle M h) ∧
        Local.accepts D registered id A b (D.oracle M h) ∧
        Local.recover D registered id A log a.image a.receipt = v ∧
        Local.recover D registered id A log b.image b.receipt = w
    (𝔼 h, 𝔼 M, 𝔼 n, if ¬ ok h M n then (1 : ℝ) else 0) < 11 / 268435456

theorem adaptivePair : AdaptivePair := by
  intro Root Proof Link K m _ _ _ _ _ _ D P id A v choose small short follows ok
  have h := Claims.Nightstream.fresh_pair D P id A v choose (by norm_num; exact small) short follows
  rw [show (2 : ℝ) ^ 28 = 268435456 by norm_num] at h
  exact h

/-- DR-045 accounts for prior requests and attachment in one budget. Given a valid base
fold, opening and prior, the test checks the projection, next state and full-log read. -/
def AdaptiveAttachment : Prop :=
  ∀ {Root Proof Link K : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K]
    {r : Change.Programs} (D : Setup Root Proof (Nonce.Value × Link) K m)
    (b : ChangeLane.Model r Root Proof (Nonce.Value × Link) (D.acc 0))
    (P : Local.Pcs Root Proof Link) (c : Fin 4) (s : Seed)
    (t : Nonce.Prepare Root Proof Link K m r c s),
    b.pcs s c = Nonce.wrap P 0 → m ≤ 196608 → t.Bounded q →
    q + (2 ^ 29 + (32 * m + 1)) + 16 ≤ 2 ^ 40 →
    (∀ n, (Nonce.attach D b P c s t n).Bounded (q + (2 ^ 29 + (32 * m + 1)))) ∧
    let ok := fun (h : H Root Proof (Nonce.Value × Link)) (M : Randomness K m) (n : Fin (2 ^ 64)) =>
      let V := D.oracle M h
      let i := t.run h V
      let A := key (ChangeLane.app r s c) (List.ofFn s)
      baseAccepted r c s i.1 → solves A (baseImage r c s i.1) i.2.1 → Curve.accepts V i.2.2 →
        let g := Nonce.attach D b P c s t n
        ∃ f, g.run h V = some f ∧ Lane.project D b c s f = i.1 ∧
          f.running.2 = i.2.2 ∧ f.folded.2 ≠ none ∧
          f.Accepted (verifier D b c s) (relationsAt D b c s h M) ∧
          Lane.read D b c s (g.queries h V) f = i.2.1
    (𝔼 h, 𝔼 M, 𝔼 n, if ¬ ok h M n then (1 : ℝ) else 0) ≤ 21 / 268435456

attribute [local irreducible] Exec.IVC.AdaptiveFoldGame.Application.lane in
theorem adaptiveAttachment : AdaptiveAttachment := by
  intro Root Proof Link K m q _ _ _ _ _ _ r D b P c s t reg small count budget
  have h := Claims.Nightstream.fresh_adaptive_attach D b P c s t reg
    (by norm_num; exact small) count budget
  rw [show (2 : ℝ) ^ 28 = 268435456 by norm_num] at h
  refine ⟨fun n => Nonce.attach_bound D b P c s t n count, le_trans (le_of_eq ?_) h⟩
  refine Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun a _ =>
    Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun M _ =>
      Finset.expect_congr rfl fun n _ => ?_
  dsimp only [Nonce.preserved]
  congr 1

/-- DR-045. Joint loss counts a matching short input and a missing output, changed base
fold or inexact reading after honest attachment, regardless of acceptance. -/
def SuppliedOpening : Prop :=
  ∀ {Root Proof Link K Tape : Type} {m q : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    {r : Change.Programs} (D : Setup Root Proof (Nonce.Value × Link) K m)
    (b : ChangeLane.Model r Root Proof (Nonce.Value × Link) (D.acc 0)) (c : Fin 4)
    (row : Seed → Local.Pcs Root Proof Link)
    (prep : ∀ s, Tape → Nonce.Prepare Root Proof Link K m r c s),
    (∀ s, b.pcs s c = Nonce.wrap (row s) 0) → m ≤ 196608 →
    (∀ s ω, (prep s ω).Bounded q) →
    let valid := fun (w : Seed × Tape × Nonce.Value) h M =>
      let i := (prep w.1 w.2.1).run h (D.oracle M h)
      let A := key (ChangeLane.app r w.1 c) (List.ofFn w.1)
      (negaNorm Params.v1Modulus 64).vecNorm i.2.1 ≤ 1 ∧
        A *ᵥ i.2.1 = (fun j => RqC.toRq (i.1.fresh.1 j))
    let issue := fun s (ω : Tape × Nonce.Value) => Nonce.attach D b (row s) c s (prep s ω.1) ω.2
    let loss := fun (w : Seed × Tape × Nonce.Value) h M =>
      let V := D.oracle M h
      let i := (prep w.1 w.2.1).run h V
      let g := issue w.1 w.2
      valid w h M ∧ ¬ ∃ f, g.run h V = some f ∧ Lane.project D b c w.1 f = i.1 ∧
        Lane.read D b c w.1 (g.queries h V) f = i.2.1
    let bound := (q : ℝ) / 2 ^ 64 + 5 / 2 ^ 28
    probability loss ≤ bound ∧
      probability (fun w h M => valid w h M ∧ foldMiss D b c issue w h M) ≤ bound

attribute [local irreducible] Exec.IVC.AdaptiveFoldGame.Application.lane in
theorem suppliedOpening : SuppliedOpening := by
  intro Root Proof Link K Tape m q _ _ _ _ _ _ _ _ r D b c row prep reg small count
  have size : m ≤ 3 * 2 ^ 16 := by norm_num; exact small
  refine ⟨le_trans (probability_mono ?_) (Nonce.readLoss_le D b c row prep reg size count),
    Nonce.missed D b c row prep reg size count⟩
  rintro w h M ⟨known, failed⟩
  refine ⟨known, ?_⟩
  rintro ⟨f, out, same, read, _⟩
  exact failed ⟨f, out, same, read⟩

end ProtogaLattice.Tests.FreshOpening

#audit_axioms ProtogaLattice.Tests.FreshOpening.suppliedOpening

#audit_axioms ProtogaLattice.Tests.FreshOpening.adaptiveAttachment
#audit_axioms ProtogaLattice.Tests.FreshOpening.adaptivePair
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.fixed_check
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.fixed_reader
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.adaptive_read
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.submitted_tag
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.nonceSpace
#audit_axioms ProtogaLattice.Tests.FreshOpening.sharedPositions
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.original_prefix
#audit_axioms ProtogaLattice.Tests.FreshOpening.foldInspection
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finiteLoss_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.finite_reduction
#audit_axioms ProtogaLattice.Tests.FreshOpening.acceptedFold
#audit_axioms ProtogaLattice.Tests.FreshOpening.attachedFold
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reconstruct_subset
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reconstruct_first
#audit_axioms ProtogaLattice.Tests.FreshOpening.publicGate
#audit_axioms ProtogaLattice.Tests.FreshOpening.reportBudget
#audit_axioms ProtogaLattice.Tests.FreshOpening.honestProfile
#audit_axioms ProtogaLattice.Tests.FreshOpening.honestRead
#audit_axioms ProtogaLattice.Tests.FreshOpening.sharedRead
#audit_axioms ProtogaLattice.Tests.FreshOpening.samplingLaw
#audit_axioms ProtogaLattice.Tests.FreshOpening.oneMonitor
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.joint_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.preserves
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.preserves
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.five_reports
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.misses
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.two_steps
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.reached_accepts
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.live_readback
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.advice_size

#audit_axioms ProtogaLattice.Tests.FreshOpening.originalLogBound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.same_opening
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.position
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.first_or_collision
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.unique_or_msis
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reject_wrong_key
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rekey_disjoint
#audit_axioms ProtogaLattice.Akita.K30.Fresh.direct_requires_oracle
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.FullHint.cannotRegister
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.native_readback
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.recursive
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.space
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.read_or_msis
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.altered
