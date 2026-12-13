import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Implementation.Compression.Akita.Registered.Replay
import ProtogaLattice.Proofs.Compression.Akita.Registered.Join
import ProtogaLattice.Proofs.Compression.Transfer.RegisteredBatch
import ProtogaLattice.Proofs.Cost.TabulatedLiteral

/-! # From executable opening replay to acceptance of the original registered bytes -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay

open CompressedArgument CompressedVerifiedFile CompressedTranscript AkitaRegisteredJoin
  Circuit Compression Compression.Game Compression.Verifier Compression.Algebra
  Protocols.IVC AdaptiveFoldGame
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC Duplex.hash LaneIVC.pp deriveKey
set_option maxRecDepth 4096

variable {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4 < 2^e)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
  (S : CompressSetup (v1Runs h8 ScheduledFile.pinnedSeed B spans))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
    tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
  (key : Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "plan" => AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)
local notation "runsOf" => File.runs st h8 seed B spans
local notation "pathOf" => File.path st h8 seed B spans S four span
local notation "verifier" => verifyRegisteredBits st h8 seed B spans S four span key false plan 0 budget

def Remaining (f : File st) : Prop :=
  let r := runsOf f
  let d := pathOf f
  let statement := d.statement h8 seed B spans S r f.arg
  let params := S.argParams ns
  S.rowVars = 5 ∧
  (S.vf ns).zeros = f.row.2 - tableSpan (List.ofFn ns) - 2 ∧
  CompressSetup.Checks r (d.freshOutput h8 seed B spans S r f.arg) statement ∧
  f.arg.rounds.1.val = params.witnessVars ∧
  f.arg.keyRounds.1.val = params.laneVars + params.keyBlockVars ∧
  ScalarChecks (S.vf ns) f.arg four statement d.aggregate.tau d.aggregate.challenges
    (List.ofFn d.aggregate.rho) (List.ofFn d.aggregate.zeta) d.mainValue d.keyFinal

attribute [local irreducible] Argument.openings rowPoint tableSpan

theorem draw_fields {n u v l m : ℕ} (d : CompressedTranscript.Draws k n l u v) (h : m = l) :
    (atSpan d h).omega = d.omega ∧ (atSpan d h).rho = d.rho ∧
    (atSpan d h).zeta = d.zeta ∧ (atSpan d h).column = d.column ∧ (atSpan d h).fresh = d.fresh :=
  ⟨rfl,rfl,rfl,rfl,rfl⟩

open Compress Compress.Lane ProtogaLattice.Math

theorem cell_eq (f : File st) (i : Fin (claimCount ns)) {e x : ℕ} (he : e < 22) (hx : x < 64) :
    (S.argParams ns).right ((pathOf f).statement h8 seed B spans S (runsOf f) f.arg i) e x = cell f i e x := by
  unfold Verifier.Params.right
  change (if e < 17 then _ else if e = 17 then _ else _ : ℕ → E) x = _
  rw [cell]
  rw [dite_eq_left hx]
  by_cases hr : e < 17
  · rw [ite_eq_left hr,dite_eq_left hr]
    change algebraMap Base E (if h : e < 17 then
      cells (CompressSetup.claimCm (runsOf f) (claimAt ns i) ⟨e,h⟩) x else 0) = _
    rw [dite_eq_left hr,cells,dite_eq_left (show x < 2^6 from hx)]
    generalize claimAt ns i = j
    rcases j with ⟨c,b⟩
    cases b <;> change algebraMap Base E (Nega.cf _ _ (RqC.toRq _) _) = _ <;>
      rw [RqC.cf_toRq,RqC.zcoeff,Fq2.algebraMap_eq,ofZ_toZ] <;> rfl
  rw [ite_eq_right hr,dite_eq_right hr,dite_eq_left (show e-17 < 5 by omega)]
  by_cases eq : e = 17
  · subst e
    rw [ite_eq_left rfl]
    change (if h : x < 64 then f.arg.named i 0 ⟨x,h⟩ else 0) = _
    rw [dite_eq_left hx]
    rfl
  rw [ite_eq_right eq]
  change (if h : e-17-1 < 4 ∧ x < 64 then f.arg.named i ⟨e-17-1+1,by omega⟩ ⟨x,h.2⟩ else 0) = _
  rw [dite_eq_left (by omega)]
  congr 2
  omega

theorem target_draws {n u v l m : ℕ} (a : CompressedTranscript.Draws k n l u v) (h : m = l) :
      (atSpan a h).mu = a.mu ∧ (atSpan a h).omega = a.omega ∧ (atSpan a h).delta = a.delta ∧
        (atSpan a h).psi = a.psi ∧ (atSpan a h).xi = a.xi := ⟨rfl,rfl,rfl,rfl,rfl⟩

attribute [local irreducible] atSpan
theorem target_eq (f : File st) :
    claimedSum (S.argParams ns) ((pathOf f).statement h8 seed B spans S (runsOf f) f.arg)
      (pathOf f).aggregate.challenges = target f := by
  have h := target_draws f.draws span
  have mu : (pathOf f).aggregate.challenges.mu = (atSpan f.draws span).mu := rfl
  have om : (pathOf f).aggregate.challenges.omega = (atSpan f.draws span).omega := rfl
  have de : (pathOf f).aggregate.challenges.delta = (atSpan f.draws span).delta := rfl
  have psi (i : Fin S.lookups) : (pathOf f).aggregate.challenges.psi i = (atSpan f.draws span).psi (Fin.cast four i) := rfl
  have xi (i : Fin (claimCount ns)) : (pathOf f).aggregate.challenges.xi i = (atSpan f.draws span).xi i := rfl
  unfold claimedSum target
  apply congrArg₂ (· + ·)
  · apply Finset.sum_congr rfl
    intro i _
    erw [show (pathOf f).aggregate.challenges.mu = f.draws.mu from mu.trans h.1,
      show (pathOf f).aggregate.challenges.omega = f.draws.omega from om.trans h.2.1,
      show (pathOf f).aggregate.challenges.delta = f.draws.delta from de.trans h.2.2.1]
    apply congrArg (_ * ·)
    unfold claimTarget
    simp only [show ((S.argParams ns).shape i).publicCells = 0 from rfl,Finset.range_zero,
      Finset.sum_empty,mul_zero,add_zero]
    apply Finset.sum_congr rfl
    intro row hr
    apply congrArg (_ * ·)
    unfold value
    apply Finset.sum_congr rfl
    intro x hx
    exact congrArg (· * _) (cell_eq st h8 B spans S four span f i (Finset.mem_range.mp hr) (Finset.mem_range.mp hx))
  apply congrArg₂ (· * ·)
  · apply Fintype.sum_equiv (finCongr four)
    intro i
    exact (psi i).trans (congrFun h.2.2.2.1 _)
  · apply Finset.sum_congr rfl
    intro i _
    erw [show (pathOf f).aggregate.challenges.xi i = f.draws.xi i from (xi i).trans (congrFun h.2.2.2.2 _)]
    change (if (claimAt ns i).2 then (1:E) else 0) * f.draws.xi i = _
    split <;> simp

theorem request_eq (f : File st) (rows : S.rowVars = 5)
    (zeros : (S.vf ns).zeros = f.row.2 - tableSpan (List.ofFn ns) - 2) :
    f.requests st h8 seed B spans S four span key = requests key f := by
  have eq1 : (pathOf f).aggregate.challenges.omega = (atSpan f.draws span).omega := rfl
  have eq2 : (pathOf f).aggregate.rho = (atSpan f.draws span).rho := rfl
  have eq3 : (pathOf f).aggregate.zeta = (atSpan f.draws span).zeta := rfl
  have eq4 : (pathOf f).aggregate.column = (atSpan f.draws span).column := rfl
  have i : (S.argParams (stepsOf (runsOf f))).rowVars = S.rowVars := rfl
  have j : (S.argParams (stepsOf (runsOf f))).spanVars = (S.layout ns).spanVars := rfl
  have fields := draw_fields f.draws span
  unfold File.requests
  dsimp only
  rw [eq1.trans fields.1,eq2.trans fields.2.1,eq3.trans fields.2.2.1,eq4.trans fields.2.2.2.1,
    i.trans rows,j.trans span,zeros]
  rfl

attribute [local irreducible] File.requests requests AkitaRegisteredCubic.verify
  ScheduledFile.pinnedSeed AkitaTerminalReplay.terminalPlan key30Bytes

theorem accepted_iff (f : File st) :
    CompressedVerifiedFile.accepted st h8 seed B spans S four span key (AkitaRegisteredCubic.verify false plan 0 budget) f = true ↔
      (rounds f && opening key budget f) = true ∧ Remaining st h8 B spans S four span f := by
  classical
  simp only [CompressedVerifiedFile.accepted,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,rounds]
  obtain ⟨_,rho,zeta,_,freshEq⟩ := draw_fields f.draws span
  rw [← freshEq,← rho,← zeta,← target_eq st h8 B spans S four span f]
  constructor
  · rintro ⟨⟨⟨⟨_,rows⟩,zeros⟩,pass⟩,ok⟩
    rw [request_eq st h8 B spans S four span key f rows zeros] at ok
    have agg := pass.aggregate
    exact ⟨⟨⟨⟨pass.freshRounds,agg.witnessRounds⟩,agg.keyRounds⟩,ok⟩,rows,zeros,pass.named,agg.witnessCount,
      agg.keyCount,agg.terminal⟩
  · rintro ⟨⟨⟨⟨fresh,checked⟩,keyRounds⟩,ok⟩,rows,zeros,named,wcount,kcount,terminal⟩
    rw [request_eq st h8 B spans S four span key f rows zeros]
    exact ⟨⟨⟨⟨trivial,rows⟩,zeros⟩,fresh,named,wcount,kcount,checked,keyRounds,terminal⟩,ok⟩

attribute [local irreducible] CompressedVerifiedFile.read rounds opening Remaining
  CompressedVerifiedFile.accepted

theorem verified_iff (bs : Bytes) (runs : Runs (v1Runs h8 seed B spans)) :
    verifier (seedBits bs) = some runs ↔
      ∃ f, read st (fun c => (v1Runs h8 seed B spans c).ppElems) key budget bs = some f ∧
        Remaining st h8 B spans S four span f ∧ runsOf f = runs := by
  unfold verifyRegisteredBits read
  by_cases pinned : key.bytes = key30Bytes
  · simp only [pinned,ite_true,readOctets_seedBits,Option.bind_some,CompressedVerifiedFile.checked,
      Option.map_eq_some_iff,Option.filter_eq_some_iff,accepted_iff,and_assoc]
  · simp [pinned]

theorem preset_admission (bs : Bytes) (profile : MachineProfile)
    (control : 24 * bs.length + 32 ≤ profile.control)
    (time : ∀ n, n + 2 ≤ profile.time.eval n) :
    TabulatedControl.Admits profile (fun _ => 0) (fun _ _ => seedBits bs) := by
  obtain ⟨_,cert,bound⟩ := ConstantOutput.preset_admitted (seedBits bs)
  refine ⟨fun _ => Nat.zero_le _,⟨cert.machine,cert.finiteAlphabet,cert.steps,cert.computes,?_⟩,?_⟩
  · intro x
    refine (cert.expected x).trans (Nat.mul_le_mul_right _ ?_)
    simpa [ConstantOutput.tabulated,Polynomial.eval_add] using time x.length
  · refine bound.trans ?_
    simp only [ConstantOutput.tabulated,seedBits_length]
    omega

theorem recorded (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (preprocessing : ℕ) (f : CompressedVerifiedFile.File st)
    (replayed : RegisteredReplay.read st (fun c => (v1Runs h8 seed B spans c).ppElems)
        key budget bs = some f) :
    let producer : Run (fun _ => 0) := fun _ _ => seedBits bs
    let price := ConstantOutput.tabulated 944984
    TabulatedControl.Admits price (fun _ => 0) producer ∧
    BatchHistory.work price preprocessing = preprocessing + 2835242 ∧
    (chance (fun r => verifier
      (producer (seedBits seed) r) = some (f.runs st h8 seed B spans)) = 1 ↔
      RegisteredReplay.Remaining st h8 B spans S four span f) := by
  classical
  refine ⟨preset_admission bs _ ?_ ?_,?_,?_⟩
  · simp [size,ConstantOutput.tabulated]
  · simp [ConstantOutput.tabulated,Polynomial.eval_add]
  · simp [BatchHistory.work,ConstantOutput.tabulated,Polynomial.eval_add,Nat.add_assoc]
  have eq := verified_iff st h8 B spans S four span key budget bs (runsOf f)
  simp only [replayed,Option.some.injEq,exists_eq_left',eq_self,and_true] at eq
  simp only [chance,Fintype.expect_const]
  split
  · exact iff_of_true rfl (eq.mp (by assumption))
  · exact iff_of_false zero_ne_one (mt eq.mpr (by assumption))

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
