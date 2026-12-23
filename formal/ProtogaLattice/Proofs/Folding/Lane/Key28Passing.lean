import ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
import ProtogaLattice.Proofs.Compression.Files.Key28VerifiedFile

/-!
# Equivalence of executable key28 passing checks with `Key28File.Passing` and clear witness extraction

Proves `passingExec_iff`, `accepted_iff`, `checked_iff`, and `passingExec_clear`, connecting executable two-step key28 verification directly to `S.Clear` under the opened-value and outside-table conditions.
-/

namespace ProtogaLattice.Exec.IVC.Lane.Key28Checks

open ProtogaLattice.Compression
open Circuit CompressedArgument Key28File Key28Transcript Compress Compress.Lane Finset
open CompressedVerifiedFile (lastRound)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey Circuit.Key28.ops ScheduledFile.pinnedSeed

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "ι" => algebraMap Base E

private theorem rounds_any {n d : ℕ} (msgs : Fin n → Chunk (d+1)) (draws : Fin n → E)
    (start : E) (positive : 0 < n) (p : E → Bool) :
    (checkRounds msgs draws start).any p = true ↔
      checkRounds msgs draws start = some (lastRound msgs draws) ∧ p (lastRound msgs draws) = true := by
  induction n generalizing start with
  | zero => contradiction
  | succ n ih =>
    rw [checkRounds]
    split
    · cases n with
      | zero => exact (and_iff_right rfl).symm
      | succ n => exact ih (fun i => msgs i.succ) (fun i => draws i.succ) _ (by omega)
    · simp

private theorem scale_ne_zero (n : ℕ) (ω : E) :
    Algebra.rowScale n ω ≠ 0 ↔ ∀ i < n, 1 + ω ^ 2 ^ i ≠ 0 := by
  induction n generalizing ω with
  | zero => simp [Algebra.rowScale]
  | succ n ih =>
    rw [Algebra.rowScale, mul_ne_zero_iff, ih]
    constructor
    · rintro ⟨first, rest⟩ (_ | i) hi
      · simpa using first
      · rw [pow_succ', pow_mul]
        exact rest i (by omega)
    · intro all
      refine ⟨by simpa using all 0 (by omega), fun i hi => ?_⟩
      rw [← pow_mul, ← pow_succ']
      exact all (i+1) (by omega)

private theorem eval_ofFn {n : ℕ} (f : Fin n → E) (x : E) :
    UPoly.eval x ⟨List.ofFn f⟩ = ∑ i, x ^ i.val * f i := by
  change roundValue f x = _
  rw [roundValue_eq, Lib.coeffPoly_eval]
  exact sum_congr rfl fun _ _ => mul_comm ..

private theorem value_eq (f : Fin 64 → E) (g : ℕ → E) (x : E)
    (h : ∀ i : Fin 64, f i = g i) : roundValue f x = Algebra.value 64 x g := by
  rw [roundValue_eq, Lib.coeffPoly_eval, Algebra.value, ← Fin.sum_univ_eq_sum_range]
  simp only [h]

private theorem histogram_loop (bad : ℕ → Bool) (term : ℕ → E) (vs : List ℕ) (acc : E) :
    forIn (m := Except Failure) vs acc (fun v total => do
      if bad v then throw Failure.lookup
      pure (.yield (total + term v))) =
    if vs.any bad then Except.error Failure.lookup else Except.ok (acc + (vs.map term).sum) := by
  induction vs generalizing acc with
  | nil => simp; rfl
  | cons v vs ih =>
    rw [List.forIn_cons, List.any_cons, List.map_cons, List.sum_cons]
    cases bad v
    · simp only [Bool.false_eq_true, ite_false, pure_bind, Bool.false_or, ih, add_assoc]
    · rfl

private theorem histogramTerm_eq (counts : Verifier.Slice) (bound : ℕ) (ρ : List E)
    (lam : E) (ψ τ : Fin 4 → E) (result : E) :
    histogramTerm counts bound ρ lam ψ τ = .ok result ↔
      (∀ i, ∀ v < 2 * bound + 1, τ i ≠ Verifier.tableValue bound v) ∧
      result = counts.selector ρ * ∑ v ∈ range (2 * bound + 1),
        Lib.eqAt (ρ.take counts.vars) v *
          (-(lam * ∑ i, ψ i / (τ i - Verifier.tableValue bound v))) := by
  let vs := List.range (2 * bound + 1)
  let bad := fun v => (List.ofFn τ).contains (Verifier.tableValue bound v)
  let term := fun v => Lib.eqAt (ρ.take counts.vars) v *
    (-(lam * ∑ i, ψ i / (τ i - Verifier.tableValue bound v)))
  have clean : vs.any bad = false ↔ ∀ i, ∀ v < 2 * bound + 1, τ i ≠ Verifier.tableValue bound v := by
    simp only [vs, bad, ← Bool.not_eq_true, List.any_eq_true, List.mem_range,
      List.contains_iff_mem, List.mem_ofFn]
    grind
  dsimp only [histogramTerm]
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simp only [Std.Legacy.Range.size, Nat.sub_zero, Nat.add_sub_cancel, Nat.div_one,
    List.range'_eq_map_range, Nat.zero_add, show (fun x : ℕ => x) = id from rfl, List.map_id]
  rw [histogram_loop bad term vs 0, ← clean, zero_add, ← List.sum_toFinset _ List.nodup_range,
    List.toFinset_range]
  cases vs.any bad
  · exact (Except.ok.injEq _ _).to_iff.trans (eq_comm.trans (and_iff_right rfl).symm)
  · simp [Bind.bind, Except.bind]

variable (h8 : 4 + 4 < 2^17) {z0 zn : State} (rf : ReplayedFile (twoStep z0 zn))
local notation "pinned" => ScheduledFile.pinnedSeed
local notation "chain" => chainApp.block
local notation "fields28" => chainApp.block.fields
local notation "lane28" => v2Key28LaneIVC h8 pinned chain fields28
local notation "width28" => Key28Schedule.tableSpan (List.ofFn steps)
local notation "st28" => twoStep z0 zn

variable (S : RadixCompressSetup 7 (Key28.lanes (v2Key28LaneIVC h8 pinned chain fields28) 1))
  (four : S.lookups = 4) (span : (S.layout steps).spanVars = width28)
  (layout : S.layout steps = Key28Schedule.placedLayout rf.row steps)
  (rows : S.rowVars = 4) (bound : S.boundFn steps 0 = 384)

local notation "params28" => S.argParams steps
local notation "vf" => S.vf steps
local notation "path" => ReplayedFile.path st28 h8 pinned chain fields28 S four span rf
local notation "d" => Replay.aggregate path
local notation "ch" => AggregateDraws.challenges d
local notation "claims" => Key28File.Replay.statement h8 pinned chain fields28 S rf.file path
local notation "ρ" => List.ofFn rf.draws.rho
local notation "ζ" => List.ofFn rf.draws.zeta

private theorem sum_two (f : Fin (params28).claims → E) :
    ∑ i, f i = f running + f fresh := Fin.sum_univ_two f

private theorem sum_four {n : ℕ} (eq : n = 4) (f : Fin n → E) :
    (∑ i, f i) = ∑ i : Fin 4, f (Fin.cast eq.symm i) :=
  (Equiv.sum_comp (finCongr eq.symm) f).symm

private theorem tau_eq (i : Fin 4) : ι ((d).tau (Fin.cast four.symm i)) = tauE rf i :=
  (ofBase_eq_algebraMap (rf.draws.tau i)).symm

include rows layout in
private theorem keyExpected_eq :
    keyExpected rf (rowScale rf) (keyWeight rf) =
      Algebra.rowScale (params28).rowVars (ch).omega * rf.file.keyValue *
        Algebra.weightAt (params28).lanes (params28).laneVars (Verifier.laneForm params28 ch ρ)
          (Verifier.uses params28 ch ρ) ζ := by
  have row : (params28).rowVars = 4 := rows
  rw [uses_eq h8 rf S four span layout, row]
  rfl

include layout in
private theorem mainExpected_eq (matrix closed : E) :
    mainExpected rf matrix closed =
      rf.file.mainFinal (fun i => (ch).psi (Fin.cast four.symm i))
        (fun i => ι ((d).tau (Fin.cast four.symm i)))
        (Verifier.lowAt params28 ρ) (Verifier.checkAt params28 ch ρ) (Verifier.sumAt params28 ch ρ)
        matrix closed := by
  have beta : Verifier.Challenges.beta (P := params28) ch = List.ofFn rf.draws.beta :=
    (List.ofFn_congr span.symm rf.draws.beta).symm
  have run : Verifier.lookupWeight params28 running = 1 := rfl
  have fr : Verifier.lookupWeight params28 fresh = 0 := rfl
  have wit : ((params28).shape running).witness =
      (Key28Schedule.placedLayout rf.row steps).witness running :=
    congrArg (fun l : Compress.Layout (claimCount steps) => l.witness running) layout
  rw [Verifier.checkAt, Verifier.sumAt, sum_two, sum_two]
  simp only [Verifier.lowAt, List.prod_eq_foldl, List.foldl_map, run, fr, one_mul, zero_mul,
    add_zero, beta, wit, show (params28).spanVars = width28 from span, tau_eq]
  rfl

private theorem target_eq (cm : Commitment) (named : Named) (δ ω : E) (Y : ℕ → ℕ → E)
    (commit : ∀ (j : Fin 16) (i : Fin 64), Y j i = ι (cells (lv := 6) (RqC.toRq (cm j)) i))
    (eval : ∀ (m : Fin 5) (i : Fin 64), Y (16 + m.val) i = named m i) :
    UPoly.eval ω ⟨(List.ofFn fun j : Fin 16 =>
      roundValue (fun i : Fin 64 => ⟨(cm j).coeff i, 0⟩) δ) ++
      List.ofFn fun m => roundValue (named m) δ⟩ =
    ∑ e ∈ range (16 + 5), ω ^ e * Algebra.value 64 δ (Y e) := by
  let f := fun e : Fin (16 + 5) => Algebra.value 64 δ (Y e)
  rw [← Fin.sum_univ_eq_sum_range, ← eval_ofFn f, List.ofFn_add]
  refine congrArg (fun l => UPoly.eval ω ⟨l⟩) (congrArg₂ (· ++ ·) ?_ ?_)
  · refine congrArg List.ofFn (funext fun j => value_eq _ (Y j) δ fun i => ?_)
    rw [commit, cells, dite_eq_left (show i.val < 2^6 from i.isLt), RqC.cf_toRq]
    exact ofBase_eq_algebraMap _
  · exact congrArg List.ofFn (funext fun m =>
      value_eq _ (Y (16 + m.val)) δ fun i => (eval m i).symm)

private theorem claimedSum_eq :
    claimedSum rf.file rf.draws = Verifier.claimedSum params28 claims ch := by
  unfold claimedSum Verifier.claimedSum
  dsimp only
  rw [eval_ofFn, List.sum_ofFn, List.sum_ofFn]
  refine congrArg₂ (· + ·) (sum_congr rfl fun i _ => congrArg (_ * ·) ?_) (congrArg₂ (· * ·) ?_ ?_)
  · let c := claimAt steps i
    let cm := if c.2 then (rf.file.parts c.1).running.cm else (rf.file.parts c.1).commitment
    let Y := (params28).right (claims i)
    have commit (j : Fin 16) (l : Fin 64) : Y j l = ι (cells (lv := 6) (RqC.toRq (cm j)) l) := by
      change (if j.val < 16 then fun h => ι ((claims i).commitment j h) else _) l = _
      rw [ite_eq_left j.isLt]
      change ι (if a : j.val < 16 then
        cells (lv := 6) (CompressSetup.claimCm (rf.file.runs h8 pinned chain fields28) c ⟨j.val,a⟩) l
        else 0) = _
      rw [dite_eq_left j.isLt]
      unfold cm
      cases c with
      | mk k b => cases b <;> rfl
    have named (m : Fin 5) (l : Fin 64) : Y (16 + m.val) l = rf.file.named i m l := by
      cases m using Fin.cases with
      | zero =>
        change (if a : l.val < 64 then rf.file.named i 0 ⟨l.val,a⟩ else 0) = _
        rw [dite_eq_left l.isLt]
      | succ m =>
        have matrix (j : Fin 4) : (claims i).evalA j l = rf.file.named i j.succ l := by
          change (if a : j.val < 4 ∧ l.val < 64 then
            rf.file.named i ⟨j.val+1,by omega⟩ ⟨l.val,a.2⟩ else 0) = _
          rw [dite_eq_left (And.intro j.isLt l.isLt)]
          rfl
        unfold Y Verifier.Params.right
        rw [show (params28).rows = 16 from rfl, Fin.val_succ, ite_eq_right (by omega),
          ite_eq_right (by omega), show 16 + (m.val + 1) - 16 - 1 = m.val by omega]
        exact matrix m
    rw [Algebra.claimTarget, show ((params28).shape i).publicCells = 0 from rfl,
      sum_range_zero, mul_zero, add_zero]
    exact target_eq cm (rf.file.named i) rf.draws.delta rf.draws.omega Y commit named
  · exact (sum_four four (ch).psi).symm
  · refine sum_congr rfl fun i _ => ?_
    change (if (claimAt steps i).2 then rf.draws.xi i else 0) =
      (if (claimAt steps i).2 then 1 else 0) * rf.draws.xi i
    split <;> simp

local notation "counts28" => Compress.Layout.counts (Key28Schedule.placedLayout rf.row steps) running
local notation "hist" => histogramTerm counts28 384 ρ (rf.draws.lambda running) rf.draws.psi (tauE rf)

private def Excludes (params : Verifier.Params Base E) (τ : Fin params.lookups → Base) : Prop :=
  ∀ c, (params.shape c).lookup = true → ∀ i, ∀ v < 2 * (params.shape c).bound + 1,
    τ i ≠ Verifier.tableValue (params.shape c).bound v

local notation "excludes" => Excludes params28 (AggregateDraws.tau d)

private theorem table_map (v : ℕ) :
    ι (Verifier.tableValue 384 v) = Verifier.tableValue 384 v := by
  rw [Verifier.tableValue, map_sub, map_natCast, map_natCast]
  rfl

include bound in
private theorem excludes_iff :
    excludes ↔ ∀ i, ∀ v < 2 * 384 + 1, tauE rf i ≠ Verifier.tableValue 384 v := by
  have b : ((params28).shape running).bound = 384 := bound
  have test (i : Fin 4) (v : ℕ) : tauE rf i ≠ Verifier.tableValue 384 v ↔
      (d).tau (Fin.cast four.symm i) ≠ Verifier.tableValue 384 v := by
    rw [← tau_eq h8 rf S four span, ← table_map, (ι).injective.ne_iff]
  constructor
  · intro all i v hv
    have lookup := all running rfl
    rw [b] at lookup
    exact (test i v).mpr (lookup _ _ hv)
  · intro all c hc i v hv
    have cases : c = running ∨ c = fresh :=
      (by decide : ∀ j : Fin (claimCount steps), j = running ∨ j = fresh) c
    rcases cases with rfl | rfl
    · rw [b] at hv ⊢
      exact (test (Fin.cast four i) v).mp (all _ _ hv)
    · exact absurd hc (by decide : false ≠ true)

include bound layout in
private theorem histogram_iff (result : E) :
    hist = .ok result ↔ excludes ∧
      result = ((params28).shape running).counts.selector ρ *
        ∑ v ∈ range (2 * ((params28).shape running).bound + 1),
          Lib.eqAt ((ρ).take ((params28).shape running).counts.vars) v *
            Verifier.countWeights params28 (d).tau ch running v := by
  have b : ((params28).shape running).bound = 384 := bound
  have counts : ((params28).shape running).counts = counts28 :=
    congrArg (fun l : Compress.Layout (claimCount steps) => l.counts running) layout
  rw [histogramTerm_eq, excludes_iff h8 rf S four span bound, counts, b]
  refine and_congr_right fun _ => iff_of_eq (congrArg (result = ·)
    (congrArg (_ * ·) (sum_congr rfl fun v hv => congrArg (_ * ·) ?_)))
  unfold Verifier.countWeights
  rw [b, ite_eq_left (mem_range.mp hv), sum_four (show (params28).lookups = 4 from four)]
  refine congrArg Neg.neg (congrArg (rf.draws.lambda running * ·) (sum_congr rfl fun i _ => ?_))
  rw [map_div₀, map_one, map_sub, table_map, ← tau_eq h8 rf S four span, ← mul_one_div]
  rfl

include layout in
private theorem shaped : Verifier.Shaped params28 claims := by
  have vars (c : Fin (params28).claims) : ((params28).shape c).witness.vars = 24 :=
    congrArg (fun l : Compress.Layout (claimCount steps) => (l.witness c).vars) layout
  refine ⟨fun c => ?_, fun c => ?_, fun c => ?_⟩
  · rw [vars]; exact (by decide : 6 ≤ 24)
  · change _ ≤ (List.ofFn (CompressSetup.claimPoint _ _ _)).length
    rw [vars, List.length_ofFn]
  · rw [vars]; exact le_rfl

local notation "runRow" => evalKTerm (laneForm rf) rf.draws.omega (uses rf running)
  (List.ofFn (LaneAccC.r (Part.running (rf.file.parts 0))))
local notation "freshRow" => evalKTerm (laneForm rf) rf.draws.omega (uses rf fresh)
  (List.ofFn (FreshDraws24.rho (rf.draws.fresh 0)))
local notation "closed28" => Verifier.closedPart params28 claims (AggregateDraws.tau d) ch ρ
local notation "matrix28" => Verifier.VerifierData.matrixPart vf claims ch ρ

include layout in
private theorem closed_model :
    closed28 = runRow + freshRow + ((params28).shape running).counts.selector ρ *
      ∑ v ∈ range (2 * ((params28).shape running).bound + 1),
        Lib.eqAt ((ρ).take ((params28).shape running).counts.vars) v *
          Verifier.countWeights params28 (d).tau ch running v := by
  have pts : (claims fresh).point = List.ofFn (rf.draws.fresh 0).rho :=
    ofFn_pointFn List.length_ofFn
  unfold Verifier.closedPart
  rw [sum_two, uses_eq h8 rf S four span layout,
    show Verifier.lookupWeight params28 running = 1 from rfl,
    show Verifier.lookupWeight params28 fresh = 0 from rfl,
    show ((params28).shape running).publicCells = 0 from rfl,
    show ((params28).shape fresh).publicCells = 0 from rfl]
  simp only [sum_range_zero, mul_zero, add_zero, one_mul, zero_mul, Verifier.evalLanes, pts]
  rw [add_right_comm, ← mul_assoc, ← mul_assoc (uses rf fresh).coefficient]
  rfl

include layout bound in
private theorem closedPart_iff (result : E) :
    closedPart rf = .ok result ↔ excludes ∧ result = closed28 := by
  change (do
    let t ← hist
    pure (runRow + freshRow + t)) = Except.ok result ↔ excludes ∧ result = closed28
  rw [closed_model h8 rf S four span layout]
  have spec := histogram_iff h8 rf S four span layout bound
  cases h : hist with
  | error err =>
    rw [h] at spec
    have bad : ¬ excludes := fun clean => by
      have fail := (spec _).mpr ⟨clean, rfl⟩
      contradiction
    simp [bad, Bind.bind, Except.bind]
  | ok t =>
    obtain ⟨clean, eq⟩ := (spec t).mp h
    rw [eq, and_iff_right clean]
    exact (Except.ok.injEq _ _).to_iff.trans eq_comm

local notation "out" => Key28File.Replay.freshOutput h8 pinned chain fields28 S rf.file path
local notation "runs28" => Key28File.File.runs h8 pinned chain fields28 rf.file
local notation "pp28" => LaneIVC.ppElems lane28
local notation "freshValue" => Key28File.Replay.freshValue path 0
local notation "namedOK" => CompressSetup.Checks runs28 out claims
local notation "pass28" => Passing h8 pinned chain fields28 S rf.file path four

private theorem checked_named (pp : State) (value : E) (a : NamedChecks × E)
    (ok : checkClaimsAndComputeMatrix rf pp value = .ok a) :
    let checks := namedChecks pinnedRows (twoStep z0 zn 0) pp (rf.file.parts 0) (rf.draws.fresh 0)
      value (uses rf running) (uses rf fresh)
    checks.running (rf.file.named running) = true ∧ checks.fresh (rf.file.named fresh) = true := by
  simp only [checkClaimsAndComputeMatrix] at ok
  split at ok
  · split at ok
    · split at ok
      · rename_i hr hf
        exact ⟨hr, hf⟩
      · cases ok
    · cases ok
  · cases ok

private theorem any_ok {α : Type} (x : Except Failure α) (p : α → Bool) :
    x.toOption.any p = true ↔ ∃ y, x = .ok y ∧ p y = true := by
  cases x <;> simp [Except.toOption]

variable (main : 24 ≤ rf.file.main.1.val)

include layout main in
private theorem matrix_any (p : E → Bool) :
    (checkClaimsAndComputeMatrix rf pp28 freshValue).toOption.any (fun a => p a.2) = true ↔
      namedOK ∧ p matrix28 = true := by
  have named := namedChecks_twoStep_iff h8 S rf.file path
    (uses rf running) (uses rf fresh)
  have matrix := matrixPart_twoStep_eq h8 rf S four span layout main pp28 freshValue
  rw [any_ok]
  constructor
  · rintro ⟨a, ok, hp⟩
    have checks := checked_named rf pp28 freshValue a ok
    have eq := Except.ok.inj ((matrix checks.1 checks.2).symm.trans ok)
    exact ⟨named.mp checks, (congrArg (fun x => p x.2) eq).trans hp⟩
  · rintro ⟨verified, hp⟩
    obtain ⟨hr, hf⟩ := named.mpr verified
    exact ⟨_, matrix hr hf, hp⟩

include layout bound in
private theorem closed_any (p : E → Bool) :
    (closedPart rf).toOption.any p = true ↔ excludes ∧ p closed28 = true := by
  rw [any_ok]
  simp only [closedPart_iff h8 rf S four span layout bound, and_assoc, exists_and_left,
    exists_eq_left]

private theorem freshRounds_any (p : E → Bool) :
    (freshRounds rf).any p = true ↔
      (∀ c, checkRounds (rf.file.fresh c) ((path).fresh c).rho 0 = some ((path).freshValue c)) ∧
      p freshValue = true := by
  unfold freshRounds
  rw [rounds_any _ _ _ (by decide)]
  exact and_congr_left fun _ => ⟨fun ok c => by rw [Subsingleton.elim c 0]; exact ok, fun all => all 0⟩

include main in
private theorem mainRounds_any (p : E → Bool) :
    (mainRounds rf (claimedSum rf.file rf.draws)).any p = true ↔
      checkRounds rf.file.main.2 (d).rho (Verifier.claimedSum params28 claims ch) =
        some (path).mainValue ∧
      p (path).mainValue = true := by
  rw [← claimedSum_eq h8 rf S four span]
  exact rounds_any _ _ _ (by omega) _

private theorem keyRounds_any (keyCount : rf.file.keyRounds.1.val = 24) (p : E → Bool) :
    (keyRounds rf).any p = true ↔
      checkRounds rf.file.keyRounds.2 (d).zeta rf.file.keyPart = some (path).keyFinal ∧
      p (path).keyFinal = true :=
  rounds_any _ _ _ (by omega) _

include layout rows bound main in
private theorem passingExec_iff_of_counts (witnessCount : rf.file.main.1.val = rf.row.1)
    (keyCount : rf.file.keyRounds.1.val = 24) :
    passingExec rf pp28 = true ↔ pass28 := by
  have wc : rf.file.main.1.val = (params28).witnessVars :=
    witnessCount.trans (congrArg Compress.Layout.witnessVars layout).symm
  have kc : rf.file.keyRounds.1.val = (params28).laneVars + (params28).keyBlockVars :=
    keyCount.trans (congrArg (fun l : Compress.Layout (claimCount steps) => 6 + l.keyBlockVars)
      layout).symm
  have scale : rowScale rf ≠ 0 ↔ ∀ i < (params28).rowVars, 1 + (ch).omega ^ 2 ^ i ≠ 0 := by
    rw [show (params28).rowVars = 4 from rows]
    exact scale_ne_zero 4 rf.draws.omega
  rw [passingExec, freshRounds_any h8 rf S four span, mainRounds_any h8 rf S four span main,
    keyRounds_any h8 rf S four span keyCount]
  simp only [Bool.and_eq_true, bne_iff_ne, beq_iff_eq]
  rw [scale, keyExpected_eq h8 rf S four span layout rows,
    closed_any h8 rf S four span layout bound,
    matrix_any h8 rf S four span layout main
      (fun m => (path).mainValue == mainExpected rf m closed28)]
  simp only [beq_iff_eq, mainExpected_eq h8 rf S four span layout]
  constructor
  · rintro ⟨fr, wm, km, ⟨regular, key⟩, lookup, named, eq⟩
    exact ⟨fr, named, wc, kc, wm, km, shaped h8 rf S four span layout, lookup, regular, key, eq⟩
  · rintro ⟨fr, named, _, _, wm, km, _, lookup, regular, key, eq⟩
    exact ⟨fr, wm, km, ⟨regular, key⟩, lookup, named, eq⟩

include layout rows bound main in
theorem passing_iff_exec_and_counts :
    pass28 ↔ passingExec rf pp28 = true ∧
      rf.file.main.1.val = rf.row.1 ∧ rf.file.keyRounds.1.val = 24 := by
  have checks := passingExec_iff_of_counts h8 rf S four span layout rows bound main
  constructor
  · intro pass
    have wc : rf.file.main.1.val = rf.row.1 :=
      pass.aggregate.witnessCount.trans (congrArg Compress.Layout.witnessVars layout)
    have kc : rf.file.keyRounds.1.val = 24 :=
      pass.aggregate.keyCount.trans
        (congrArg (fun l : Compress.Layout (claimCount steps) => 6 + l.keyBlockVars) layout)
    exact ⟨(checks wc kc).mpr pass, wc, kc⟩
  · rintro ⟨ok, wc, kc⟩
    exact (checks wc kc).mp ok

variable (key : Key)
  (replayed : Key28Transcript.replay key (rf.file.runWords (fun _ =>
    (v2Key28LaneIVC h8 pinned chain fields28).ppElems)) rf.row rf.file =
    some rf.draws)

include replayed in
private theorem replay_counts :
    24 ≤ rf.file.main.1.val ∧ rf.file.main.1.val = rf.row.1 ∧ rf.file.keyRounds.1.val = 24 := by
  unfold Key28Transcript.replay at replayed
  obtain ⟨_, picked, replayed⟩ := Option.bind_eq_some_iff.mp replayed
  obtain ⟨_, counts, _⟩ := Option.bind_eq_some_iff.mp replayed
  have selected : Key28Schedule.pick (List.ofFn steps) = some rf.row := by
    simpa [guard] using picked
  have lengths : rf.file.main.1.val = rf.row.1 ∧ rf.file.keyRounds.1.val = 24 := by
    simpa [guard] using counts
  refine ⟨?_, lengths⟩
  rw [lengths.1]
  unfold Key28Schedule.pick at selected
  split at selected
  · have member := List.mem_of_find?_eq_some selected
    exact (by decide : ∀ row ∈ Key28Schedule.registeredRows, 24 ≤ row.1) _ member
  · cases selected

include layout rows bound replayed in
theorem passingExec_iff : passingExec rf pp28 = true ↔ pass28 := by
  obtain ⟨hm, wc, kc⟩ := replay_counts h8 rf key replayed
  exact (and_iff_left (And.intro wc kc)).symm.trans
    (passing_iff_exec_and_counts h8 rf S four span layout rows bound hm).symm

variable (zeros : (S.vf steps).zeros = rf.row.2 - width28 - 2)
local notation "requests28" => ReplayedFile.requests st28 key h8 pinned chain fields28 S four span rf

include zeros in
theorem openingRequests_eq : openingRequests rf key.commitment = requests28 := by
  unfold openingRequests ReplayedFile.requests
  dsimp only
  rw [← zeros]
  rfl

variable (verifyOpening : VerifyOpening)

include layout rows bound replayed zeros in
theorem accepted_iff (size : key.commitmentBytes = 471) :
    Key28File.accepted st28 key key28Bytes h8 pinned chain fields28 S four span verifyOpening rf = true ↔
      passingExec rf pp28 = true ∧ verifyOpening key rf.row rf.draws.sessionBytes
        (openingRequests rf key.commitment) rf.file.opening.2.val = true := by
  have padding : (S.vf (CompressedPrefix.Statement.steps ∘ st28)).zeros =
      rf.row.2 - Key28Schedule.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st28)) - 2 :=
    zeros
  rw [passingExec_iff h8 rf S four span layout rows bound key replayed,
    openingRequests_eq h8 rf S four span key zeros]
  simp only [Key28File.accepted, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq,
    size, rows, padding, true_and]

include layout rows bound zeros in
theorem checked_iff (size : key.commitmentBytes = 471) (ranks : Fin 1 → ℕ) (bs : Bytes) :
    Key28File.checked st28 key key28Bytes ranks h8 pinned chain fields28 S four span
      verifyOpening bs = some rf ↔
    Key28File.replayRead st28 key key28Bytes ranks (fun _ => pp28) bs = some rf ∧
      passingExec rf pp28 = true ∧ verifyOpening key rf.row rf.draws.sessionBytes
        (openingRequests rf key.commitment) rf.file.opening.2.val = true := by
  rw [Key28File.checked, Option.filter_eq_some_iff]
  refine and_congr_right fun decoded => ?_
  have replay := ((Key28File.replayRead_iff st28 key key28Bytes ranks _ bs rf).mp decoded).2.2.2
  exact accepted_iff h8 rf S four span layout rows bound key replay zeros verifyOpening size

include layout rows bound replayed zeros in
theorem passingExec_clear (two : (S.vf steps).columnVars = 2)
    (wf : Verifier.WellFormed params28) (W V : Table)
    (ok : passingExec rf pp28 = true)
    (opening : ∀ i, let request := openingRequests rf key.commitment i
                    request.value = Lib.mle request.point (openingTable (P := params28) W V i))
    (outside : Outside h8 pinned chain fields28 S rf.file path two W V) :
    S.Clear ⟨runs28, out, claims, W⟩ := by
  have pass := (passingExec_iff h8 rf S four span layout rows bound key replayed).mp ok
  have opened : OpenedAt rf.file d vf key.commitment W V := by
    change ∀ i, let o := rf.file.openings key.commitment (Algebra.rowPoint S.rowVars (ch).omega)
                  ρ ζ (d).column (S.layout steps).spanVars (vf).zeros i
                o.value = Lib.mle o.point (openingTable (P := params28) W V i)
    rw [rows, span, zeros]
    exact opening
  have small : ∀ i, 2 ^ ((S.layout steps).witness i).vars < Q := by
    rw [layout]
    exact fun _ => (by decide : 2^24 < Q)
  have fits : ∀ i, ((S.layout steps).witness i).vars - 6 ≤ (S.layout steps).keyBlockVars := by
    rw [layout]
    exact fun _ => le_rfl
  have pre := Key28File.File.pre st28 h8 pinned chain fields28 rf.file (fun _ =>
    (by decide : 1 ≤ 2 ∧ 2 ≤ 64))
  exact Key28File.clear h8 pinned chain fields28 S rf.file path four two wf small
    (by rw [rows]; decide) fits pre key.commitment W V pass opened outside

end ProtogaLattice.Exec.IVC.Lane.Key28Checks
