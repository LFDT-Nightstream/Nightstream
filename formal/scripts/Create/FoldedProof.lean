import ProtogaLattice.Proofs.Compression.History.JointRegistration
import tests.Meta.AxiomAudit
import scripts.Create.FoldedCheck
import ProtogaLattice.Proofs.Compression.Akita.Registered.Join
import Batteries.Tactic.OpenPrivate

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedTranscript CompressedPrefix
open Compression.Algebra Compression.Lib
open private CachedWeights.get words project slotTable matrixCells coefficient publicWord
  weights weights_eq slot start width LaneData.circuit Named LaneData LaneData.statement LaneData.pp
  runningCheck freshValue layout scalars publicClaim namedStatement projections
  freshRounds namedCheck matrixSum lookupOK terminal verify from scripts.Create.FoldedCheck
attribute [local instance] Circuit.fact_nonSquare_v1

namespace CreateHistory.Folded
open Compression.Verifier (Shaped VerifierData)
open CompressedVerifiedFile (File lastRound)
open Circuit (Block)
open AdaptiveFoldGame (seedBits readOctets_seedBits)
section
open Compression.Verifier (Factored blockForm sum_form sum_entry sum_run blockForm_zero)
open Finset
local notation "W" => (Array (Fin Params.v1Modulus))

private def known (w : W) (c : Cell) : E :=
  if c.col ≤ 8 then coefficient c * publicWord w c.col else 0

private def unknown (columns : ℕ → E) (c : Cell) : E :=
  if c.col ≤ 8 then 0 else coefficient c * columns c.col

private def sparseRow (cs : List Cell) (f : Cell → E) (y : ℕ) :=
  (cs.map fun c => if c.row = y then f c else 0).sum

private theorem expanded (cs : List Cell) (f : Cell → E) (p : List E)
    (bound : ∀ c ∈ cs, c.row < 2^25) :
    (cs.map fun c => eqAt p c.row * f c).sum =
    ∑ y ∈ range (2^25), eqAt p y * sparseRow cs f y := by
  induction cs with
  | nil => simp [sparseRow]
  | cons c cs ih =>
    simp only [List.map_cons, List.sum_cons, sparseRow, mul_add, sum_add_distrib, mul_ite,
      mul_zero, sum_ite_eq, Finset.mem_range, ite_eq_left (bound c (by simp))]
    exact congrArg (_ + ·) (ih fun c h => bound c (by simp [h]))

private theorem projected (a : Assembly) (m : Fin 4) (p : Chunk 25) (w : W) (columns : ℕ → E)
    (bound : ∀ c ∈ (matrixCells a m).toList, c.row < 2^25) :
    ((project a columns p w).1 m, (project a columns p w).2 m) =
    (∑ y ∈ range (2^25), eqAt (List.ofFn p) y * sparseRow (matrixCells a m).toList (known w) y,
     ∑ y ∈ range (2^25), eqAt (List.ofFn p) y * sparseRow (matrixCells a m).toList (unknown columns) y) := by
  rw [← expanded _ _ _ bound, ← expanded _ _ _ bound]
  simp only [project, withTab, weights_eq, ← Array.foldl_toList, Prod.mk.eta]
  generalize (matrixCells a m).toList = cs
  suffices ∀ x y : E, cs.foldl (fun (v : E × E) c =>
      let t := eqAt (List.ofFn p) c.row * coefficient c
      if c.col ≤ 8 then (v.1 + t * publicWord w c.col, v.2) else (v.1,v.2 + t * columns c.col)) (x,y) =
    (x + (cs.map fun c => eqAt (List.ofFn p) c.row * known w c).sum,
     y + (cs.map fun c => eqAt (List.ofFn p) c.row * unknown columns c).sum) by
    simpa only [zero_add] using this 0 0
  induction cs with
  | nil => simp
  | cons c cs ih =>
    intro x y
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    split <;> rename_i h <;> rw [ih] <;> simp [h, known, unknown, add_assoc, mul_assoc]

private noncomputable def sparse (a : Assembly) : Factored Base where
  rows := 2^25
  columns := 64 * 2^19
  start := start a
  width := width a
  ratio := 3
  entries m row := (matrixCells a m).toList.map fun c =>
    (c.col, if c.row = row ∧ 8 < c.col then Exec.toZ (Fin.ofNat Params.v1Modulus c.value) else 0)

private def column (a : Assembly) (beta : List E) (u : ℕ → E) : ℕ → E :=
  CachedWeights.get (slotTable a (eqAt beta) (fun j => conjugate 64 u (Fin.ofNat 64 j)))

private theorem column_eq (a : Assembly) (beta : List E) (u : ℕ → E) (c : ℕ) :
    column a beta u c =
      ∑ k ∈ range (width a c), algebraMap Base E ((3 : Base) ^ k) *
        blockForm 64 (2^19) beta (conjugate 64 u) (start a c+k) := by
  unfold column slotTable withTab
  by_cases h : c < a.spans.size
  · simp only [dite_eq_left h, slot, map_pow, map_ofNat, blockForm, start]
    refine sum_congr rfl fun k _ => ?_
    simp only [Fin.val_ofNat,Nat.mod_mod]
    rfl
  · simp [h, width]

private theorem sparseEntry (a : Assembly) (beta : List E) (u : ℕ → E) (row m : ℕ) :
    sparseRow (matrixCells a m).toList (unknown (column a beta u)) row =
    ∑ x ∈ range (64 * 2^19), algebraMap Base E ((sparse a).matrices.entry m row x) *
      blockForm 64 (2^19) beta (conjugate 64 u) x := by
  rw [sum_entry]
  have applyRun := fun e => sum_run (sparse a) e (64 * 2^19)
    (blockForm 64 (2^19) beta (conjugate 64 u))
      (fun _ h => blockForm_zero (by decide) _ _ h)
  simp only [applyRun]
  simp only [sparse, sparseRow, List.map_map, Function.comp_def]
  apply congrArg List.sum
  refine List.map_congr_left fun c _ => ?_
  by_cases h : c.row = row <;> by_cases b : c.col ≤ 8 <;>
    simp only [unknown, h, b, ← not_le, ite_true, ite_false, and_false, true_and, false_and,
      not_true_eq_false, not_false_eq_true, map_zero, zero_mul, column_eq]
  simp only [Fq2.algebraMap_eq, ofZ_toZ, coefficient]

private theorem privateEq (a : Assembly) (m : Fin 4) (p : Chunk 25) (w : W)
    (beta : List E) (u : ℕ → E)
    (bound : ∀ c ∈ (matrixCells a m).toList, c.row < 2^25) :
    (project a (column a beta u) p w).2 m =
    ∑ j ∈ range (2^19), eqAt beta j *
      ∑ h ∈ range 64, u h * (sparse a).matrices.form 64 (List.ofFn p) m j h := by
  rw [sum_form _ (by decide)]
  rw [show (sparse a).matrices.rows = 2^25 from rfl]
  refine (congrArg Prod.snd (projected a m p w (column a beta u) bound)).trans ?_
  dsimp only
  apply sum_congr rfl
  intro y _
  rw [sparseEntry]

private theorem publicEq (a : Assembly) (m : Fin 4) (p : Chunk 25) (w : W)
    (columns : ℕ → E) (bound : ∀ c ∈ (matrixCells a m).toList, c.row < 2^25) :
    (project a columns p w).1 m =
    ∑ y, Protocols.eqVal (RoK.cube y) p *
      sparseRow (matrixCells a m).toList (known w) (binEquiv 25 y) := by
  refine (congrArg Prod.fst (projected a m p w columns bound)).trans ?_
  dsimp only
  rw [Compress.Lane.sum_range_rows (ℓ₀ := 6) (ℓ₁ := 19)]
  simp only [Compress.eqAt_binEquiv]
end
section
open Compress.Lane
open Protocols Relations
open Compression.Verifier (ClaimValues)
open Math
local notation "R" => (RqC Params.v1Modulus 64)

private theorem scalarCell (u : R) (h : Fin 64) :
    algebraMap Base E (Compress.cells (lv := 6) u.toRq h) = (⟨u.coeff h,0⟩ : E) := by
  simp only [Compress.cells, RqC.cf_toRq, Fq2.algebraMap_eq, RqC.zcoeff, ofZ_toZ,
    dite_eq_left (show h.val < 2^6 from h.isLt)]
  rfl

private theorem toNamed (v : Fin 64 → E) (a : Fin 2) :
    (RqC.ofFn fun j => if a == 0 then (v j).re else (v j).im).toRq =
    (Nega.cf Base 64).symm fun h => Fq2.basis.repr (v h) a := by
  apply (Nega.cf Base 64).injective
  rw [LinearEquiv.apply_symm_apply, RqC.cf_toRq]
  funext h
  rw [Fq2.basis_repr, RqC.zcoeff, RqC.coeff_ofFn, Fq2.coord]
  simp

variable {e : ℕ} (acc : Running) (v : Named) (cs : FieldCCS Base (6+19) e 4)
  (t : Fin 4 → E) (w : ClaimValues Base E)
local notation "inst" => (toLaneAcc (binEquiv 6) CreateHistory.Shape.bits acc)
local notation "g" => (laneScale (ℓ₀ := 6) (ℓ₁ := 19) CreateHistory.Shape.bits acc)
private theorem weight (i : Fin 5) :
    (fun j : Fin 64 =>
      if i == 0 then (if j == 0 then g else 0) else
      stackCfC CreateHistory.Shape.bits (laneCfOfC CreateHistory.Shape.idx
        (fun j => acc.r (Fin.castAdd 19 j)) acc.μ0 acc.K) acc.lam i j) =
    namedMult (ℓ₀ := 6) (ℓ₁ := 19) inst g i := by
  cases i using Fin.cases with
  | zero =>
    funext j
    simp [namedMult, scaleRead]
  | succ m =>
    simp only [beq_iff_eq, Fin.succ_ne_zero, ite_false, namedMult, Fin.cases_succ,
      stackCfC_eq, laneCfOfC_eq]
    rfl

private theorem pairEval {n : ℕ} (x y : Fin n → E) :
    eqEval (List.ofFn x) (List.ofFn y) = eqVal x y := by
  induction n with
  | zero => simp [eqEval, eqVal]
  | succ n ih =>
    rw [List.ofFn_succ, List.ofFn_succ, eqEval, ih, eqVal, eqVal, Fin.prod_univ_succ]

private theorem rowLanes
    (hK : ∀ j : Fin 64, w.evalK j = v 0 j)
    (hA : ∀ (m : Fin 4) (j : Fin 64), w.evalA m j = v m.succ j)
    (ht : ∀ (m : Fin 4), t m = colWeight cs acc.r m (fun _ => false))
    (i : Fin 5) (a : Fin 2) :
    let values : Fin 64 → E := fun (j : Fin 64) =>
      Fin.cases (v 0 j) (fun m => v m.succ j + t m * ⟨acc.u.coeff j,0⟩) i
    (RqC.ofFn fun j => if a == 0 then (values j).re else (values j).im).toRq =
    Protocols.claimOf (namedClaims Fq2.basis cs w acc.r acc.u.toRq) i a := by
  dsimp only
  rw [toNamed, Protocols.claimOf, namedClaims, Equiv.symm_apply_apply]
  congr 1
  funext j
  simp only [namedLanes, hK, hA, ht, scalarCell]

private theorem running_iff
    (hcm : ∀ e (row : e < 17), ∀ h < 2^6,
      w.commitment e h = Compress.cells (lv := 6) (acc.cm ⟨e,row⟩).toRq h)
    (hr : w.point = List.ofFn acc.r)
    (hK : ∀ j : Fin 64, w.evalK j = v 0 j)
    (hA : ∀ (m : Fin 4) (j : Fin 64), w.evalA m j = v m.succ j)
    (ht : ∀ (m : Fin 4), t m = colWeight cs acc.r m (fun _ => false)) :
    runningCheck acc t v = true ↔
      ClaimCheck Fq2.basis cs inst g w := by
  rw [runningCheck, decide_eq_true_iff, ClaimCheck]
  refine Iff.trans ?_ ((and_iff_right (show _ from hcm)).trans (and_iff_right hr)).symm
  rw [← RqC.toRq_injective.eq_iff, ← RqC.equivRq_apply, map_sum]
  simp only [map_mul, RqC.equivRq_apply, toRq_pow, Pi.sub_apply, Finset.sum_apply, RqC.toRq_sub]
  refine Eq.to_iff (congrArg (· = acc.e.toRq) ?_)
  refine Finset.sum_congr rfl fun a _ => congrArg (Relations.pow (fun j => (acc.β j).toRq) a * ·) ?_
  refine congrArg (· - (acc.Y a).toRq) ?_
  rw [← RqC.equivRq_apply, map_sum]
  simp only [RqC.equivRq_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [withTab, id_eq, weight]
  have coord := rowLanes acc v cs t w hK hA ht i
  refine Eq.trans (congrFun (mulCoordC_eq _ _) a) ?_
  rw [funext coord]
  rfl
private theorem smallNC (x : E) :
    ∏ a ∈ Finset.Ioo (-(2 : ℤ)) 2, (x-a) = x^3-x := by
  have values : Finset.Ioo (-(2 : ℤ)) 2 = {-1,0,1} := by decide
  rw [values, Finset.prod_insert (by decide), Finset.prod_insert (by decide), Finset.prod_singleton]
  push_cast
  ring

private theorem combine
    (terms : cs.terms = [(1,[0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])]) (y : Fin 4 → E) :
    cs.combine y = y 0 * y 1 - y 2 + y 3 ^ 7 := by
  simp [FieldCCS.combine, terms]
  ring

private theorem fresh_iff (p : Part) (d : FreshDraws)
    (P : Finset (Fin e → Bool)) (x : (Fin e → Bool) → Base) (value : E)
    (terms : cs.terms = [(1,[0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])])
    (hcm : ∀ e (row : e < 17), ∀ h < 2^6,
      w.commitment e h = Compress.cells (lv := 6) (p.commitment ⟨e,row⟩).toRq h)
    (hr : w.point = List.ofFn d.rho)
    (hK : ∀ j : Fin 64, w.evalK j = v 0 j)
    (hA : ∀ (m : Fin 4) (j : Fin 64), w.evalA m j = v m.succ j)
    (ht : ∀ m : Fin 4, t m =
      colWeight (cs.priv P) d.rho m (fun _ => false) + cs.pubEval P x m d.rho) :
    (value == freshValue d t v) = true ↔
      FreshCheck 2 cs P x (fun j => (p.commitment j).toRq) d.alpha d.gamma d.rho value w := by
  rw [beq_iff_eq, FreshCheck, and_iff_right hcm, and_iff_right hr, pairEval]
  have hh : ∀ m : Fin 4, w.evalA m 0 + colWeight (cs.priv P) d.rho m (fun _ => false) +
      cs.pubEval P x m d.rho = v m.succ 0 + t m := by
    intro m
    rw [ht, ← add_assoc]
    exact congrArg (· + _) (congrArg (· + _) (hA m 0))
  change value = _ ↔ value = _ * ((∏ a ∈ Finset.Ioo (-(2 : ℤ)) 2, (w.evalK 0 - a)) + _)
  rw [smallNC, show w.evalK 0 = _ from hK 0, funext hh, combine cs terms]
  rfl

private theorem v1terms {e : ℕ} (h8 : 4 + 4 < 2^e)
    (B : Circuit.Block Params.v1Modulus 4) (spans : List Span) :
    (v1LaneIVC h8 ScheduledFile.pinnedSeed B spans).dk.cs.toSpec.terms =
      [(1,[0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])] := by
  change [(Exec.toZ (1 : Fin Params.v1Modulus),[0,1]),
    (Exec.toZ (-1 : Fin Params.v1Modulus),[2]),
    (Exec.toZ (1 : Fin Params.v1Modulus),[3,3,3,3,3,3,3])] = _
  rw [toZ_neg,toZ_one]
end

private theorem continueCheck (b : Bool) (reason : String) (next : Except String Unit) :
    (if b then .error reason else next) = .ok () ↔ b = false ∧ next = .ok () := by
  cases b <;> simp

section

variable {k : Nat} {st : Fin k → Statement} (file : File st)
local notation "ns" => (Statement.steps ∘ st)
local notation "P" => (scalars ns)

private theorem shaped : Shaped P (namedStatement file) :=
  ⟨fun _ => by change 6 ≤ 25; decide,
   fun i => by
    change 25 ≤ (publicClaim _ _ _).point.length
    simp [publicClaim],
   fun _ => by change 2^19 ≤ 2^(25-6); decide⟩

private theorem lookup {t : Fin 4 → Base} (i : Fin (claimCount ns)) :
    lookupOK (st := st) t i = true ↔
    ((P).shape i).lookup = true → ∀ k, ∀ v < 2*((P).shape i).bound+1,
      t k ≠ Compression.Verifier.tableValue ((P).shape i).bound v := by
  unfold lookupOK
  cases e : ((P).shape i).lookup <;> simp [e]

private def projectedVF (lanes : Fin k → LaneData) : VerifierData P :=
  ⟨fun _ _ _ => matrixSum file (fun i => (projections file lanes i).2), 2, 0⟩

private theorem terminal_iff (lanes : Fin k → LaneData) :
    terminal file lanes = .ok () ↔
    (∀ c, freshRounds file c = true) ∧
    (∀ i, namedCheck file i (projections file lanes i).1 = true) ∧
    CheckedAggregate file.arg (file.draws.aggregate file.arg P rfl) (projectedVF file lanes)
      rfl (namedStatement file) (lastRound file.arg.rounds.2 file.draws.rho)
        (lastRound file.arg.keyRounds.2 file.draws.zeta) := by
  simp only [terminal, withTab, continueCheck, Bool.or_eq_false_iff, bne_eq_false_iff_eq,
    Bool.not_eq_false', List.all_eq_true, List.mem_finRange, forall_const, List.mem_range,
    and_true]
  simp only [bne_iff_ne]
  constructor
  · rintro ⟨⟨h₁,h₂⟩, hm, hk, nonzero, key, fresh, bounds, named, main⟩
    exact ⟨fresh, named, h₁, h₂, hm, hk, shaped file, fun i => (lookup i).mp (bounds i), nonzero, key, main⟩
  · rintro ⟨fresh, named, h₁, h₂, hm, hk, _, bounds, nonzero, key, main⟩
    exact ⟨⟨h₁,h₂⟩, hm, hk, nonzero, key, fresh, fun i => (lookup i).mpr (bounds i), named, main⟩
end

open CompressSetup
attribute [local irreducible] LaneIVC.pp deriveKey Duplex.hash LaneIVC.stateHash

local notation "seed" => ScheduledFile.pinnedSeed

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (B : Fin k → Circuit.Block Params.v1Modulus 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (source : CompressSetup (v1Runs h8 ScheduledFile.pinnedSeed B spans))

private noncomputable def standard {Y : Fin k → LaneIVC Params.v1Modulus 2 (2^6) (2^6) 17 6 19 e 4 3 1}
    (s : CompressSetup Y) : CompressSetup Y where
  A := s.A
  key := s.key
  idx := s.idx
  lookups := 4
  rowVars := 5
  layout := layout
  columnVars _ := 2
  zeros ns := ((CompressedSchedule.pick (List.ofFn ns)).getD (0,0)).2 -
    tableSpan (List.ofFn ns) - 2

local notation "S" => (standard source)

section
variable {st : Fin k → Statement} (f : File st)
local notation "ns" => (Statement.steps ∘ st)
local notation "P" => (scalars ns)
local notation "params" => (CompressSetup.argParams S ns)
local notation "runs" => (CompressedVerifiedFile.File.runs st h8 seed B spans f)
local notation "path" => (CompressedVerifiedFile.File.path st h8 seed B spans S rfl rfl f)
local notation "formal" => (Replay.statement h8 seed B spans S runs f.arg path)

private theorem freshPoint (rho : Chunk 25) :
    pointFn 25 (List.ofFn rho) = rho := by
  funext i
  rw [pointFn,List.getD_eq_getElem _ _ (by simp [i.isLt]),List.getElem_ofFn]

private theorem public_eq (c : Fin k) (r : Bool) :
    publicClaim (f.parts c) (f.draws.fresh c) r =
    ⟨fun row lane => if h : row < 17 then Compress.cells (claimCm runs (c,r) ⟨row,h⟩) lane else 0,
      fun _ => 0, List.ofFn (claimPoint runs ((path).freshOutput h8 seed B spans S runs f.arg) (c,r))⟩ := by
  cases r <;> simp only [publicClaim, claimCm, claimPoint, CompressedVerifiedFile.File.runs,
    CompressedPrefix.run, toLaneAcc, Compress.cells, RqC.cf_toRq, Replay.freshOutput, FreshDraws.output,
    CompressedVerifiedFile.File.path, CompressedVerifiedFile.atSpan, Bool.false_eq_true,
    ite_false, ite_true] <;> rfl

private theorem statement_eq : namedStatement f = formal := by
  unfold namedStatement Replay.statement
  funext i
  simp only [Argument.statement, public_eq h8 B spans source f]
  rfl

local notation "vf" => (CompressSetup.vf S ns)

private def MatrixAgrees (lanes : Fin k → LaneData) : Prop :=
  f.arg.rounds.1.val = (P).witnessVars →
  matrixSum f (fun i => (projections f lanes i).2) =
    (vf).matrixPart formal ((path).aggregate).challenges (List.ofFn ((path).aggregate).rho)

private def PrivateTerms (lanes : Fin k → LaneData) : Prop :=
  let g := (path).aggregate.challenges
  let rho := List.ofFn f.draws.rho
  ∀ i (m : Fin 4), (projections f lanes i).2 m =
    ∑ j ∈ Finset.range (2^19), eqAt (Compression.Verifier.uses params g rho i).point j *
      ∑ h ∈ Finset.range 64, Compression.Verifier.laneForm params g rho h *
        (params).matrixForm i (formal i).point m j h

private theorem matrix_agrees (lanes : Fin k → LaneData)
    (terms : PrivateTerms h8 B spans source f lanes) :
    MatrixAgrees h8 B spans source f lanes := by
  intro width
  have spec : Compression.Verifier.MatrixSpec vf :=
    Compress.Lane.matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _
  refine Eq.trans ?_ (spec formal (path).aggregate.challenges (List.ofFn f.draws.rho)
    (by rw [List.length_ofFn]; exact width)).symm
  unfold matrixSum Compression.Verifier.matrixTrue
  refine Finset.sum_congr rfl fun i _ => congrArg (_ * ·) ?_
  rw [← Fin.sum_univ_eq_sum_range]
  exact Finset.sum_congr rfl fun m _ => congrArg (_ * ·) (terms i m)

private theorem aggregate_iff (lanes : Fin k → LaneData)
    (agrees : MatrixAgrees h8 B spans source f lanes) :
    CheckedAggregate f.arg (f.draws.aggregate f.arg P rfl) (projectedVF f lanes)
      rfl (namedStatement f) (lastRound f.arg.rounds.2 f.draws.rho)
        (lastRound f.arg.keyRounds.2 f.draws.zeta) ↔
    CheckedAggregate f.arg (path).aggregate vf rfl formal (path).mainValue (path).keyFinal := by
  rw [statement_eq h8 B spans source f]
  unfold MatrixAgrees at agrees
  constructor
  · rintro ⟨w, k, main, key, shape, safe, nonzero, z, r⟩
    refine ⟨w,k,main,key,⟨shape.1,shape.2,shape.3⟩,safe,nonzero,z,?_⟩
    unfold projectedVF at r
    rw [← agrees w]
    exact r
  · rintro ⟨w, k, main, key, shape, safe, nonzero, z, r⟩
    refine ⟨w,k,main,key,⟨shape.1,shape.2,shape.3⟩,safe,nonzero,z,?_⟩
    rw [← agrees w] at r
    exact r

end

section
variable {st : Fin k → Statement} (f : File st)
local notation "ns" => (Statement.steps ∘ st)
local notation "runs" => (CompressedVerifiedFile.File.runs st h8 seed B spans f)
local notation "path" => (CompressedVerifiedFile.File.path st h8 seed B spans S rfl rfl f)
local notation "out" => (Replay.freshOutput h8 seed B spans S runs f.arg path)
local notation "formal" => (Replay.statement h8 seed B spans S runs f.arg path)

private def NamedAgrees (lanes : Fin k → LaneData) : Prop :=
  ∀ i, namedCheck f i (projections f lanes i).1 = true ↔
    ClaimOK runs out (claimAt ns i) (formal i)

private noncomputable def publicWeight (claim : Fin k × Bool) (m : Fin 4) : E :=
    let c := claim.1
    if claim.2 then
      Compress.Lane.colWeight (privOf X c) (f.parts c).running.r m (fun _ => false)
    else
      let cs := (X c).dk.cs
      let p := (f.draws.fresh c).rho
      Compress.Lane.colWeight (privOf X c) p m (fun _ => false) +
        cs.toSpec.pubEval cs.pubSet (cs.pubVals (runs c).fresh.2) m p

private def PublicTerms (lanes : Fin k → LaneData) : Prop :=
  ∀ i (m : Fin 4), (projections f lanes i).1 m =
    publicWeight h8 B spans f (claimAt ns i) m

set_option maxHeartbeats 1000000 in
private theorem named_agrees (lanes : Fin k → LaneData)
    (terms : PublicTerms h8 B spans f lanes) :
    NamedAgrees h8 B spans source f lanes := by
  intro i
  rw [← statement_eq h8 B spans source f]
  have hK : ∀ j : Fin 64, (namedStatement f i).evalK j = f.arg.named i 0 j := by
    intro j
    simp [namedStatement, Argument.statement, j.isLt]
    rfl
  have hA : ∀ (m : Fin 4) (j : Fin 64), (namedStatement f i).evalA m j = f.arg.named i m.succ j := by
    intro m j
    simp [namedStatement, Argument.statement, m.isLt, j.isLt, Fin.succ]
    rfl
  have ht := terms i
  unfold namedCheck
  obtain ⟨c,r,h⟩ : ∃ c r, claimAt ns i = (c,r) :=
    ⟨(claimAt ns i).1,(claimAt ns i).2,rfl⟩
  rw [h] at ht ⊢
  unfold publicWeight at ht
  cases r with
  | true =>
    simp only [ite_true, ClaimOK]
    refine running_iff (f.parts c).running (f.arg.named i) (privOf X c)
      (projections f lanes i).1 (namedStatement f i) ?_ ?_ hK hA ht
    · intro row hr j _
      simp only [namedStatement, Argument.statement, h, publicClaim, ite_true, dite_eq_left hr,
        Compress.cells, RqC.cf_toRq]
      rfl
    · simp only [namedStatement, Argument.statement, h, publicClaim, ite_true]
  | false =>
    simp only [Bool.false_eq_true, ite_false, ClaimOK, Replay.freshOutput, FreshDraws.output]
    rw [freshPoint]
    refine fresh_iff (f.arg.named i) (X c).dk.cs.toSpec (projections f lanes i).1
      (namedStatement f i) (f.parts c) (f.draws.fresh c)
      _ _ _ (v1terms h8 (B c) (spans c)) ?_ ?_ hK hA ht
    · intro row hr j _
      simp only [namedStatement, Argument.statement, h, publicClaim, Bool.false_eq_true,
        ite_false, dite_eq_left hr, Compress.cells, RqC.cf_toRq]
      rfl
    · simp only [namedStatement, Argument.statement, h, publicClaim, Bool.false_eq_true, ite_false]

private theorem passing_iff (lanes : Fin k → LaneData)
    (named : NamedAgrees h8 B spans source f lanes)
    (matrix : MatrixAgrees h8 B spans source f lanes) :
    terminal f lanes = .ok () ↔ Passing h8 seed B spans S runs f.arg path rfl := by
  rw [terminal_iff, aggregate_iff h8 B spans source f lanes matrix]
  constructor
  · rintro ⟨fresh,checked,agg⟩
    exact ⟨fun c => beq_iff_eq.mp (fresh c), fun i => (named i).mp (checked i), agg⟩
  · rintro ⟨fresh,checked,agg⟩
    exact ⟨fun c => beq_iff_eq.mpr (fresh c), fun i => (named i).mpr (checked i), agg⟩

private theorem read_row (key : Key) (pp : Fin k → State) (bytes : Bytes)
    (ok : CompressedVerifiedFile.read st key pp bytes = some f) :
    CompressedSchedule.pick (List.ofFn ns) = some f.row := by
  obtain ⟨⟨_,_⟩,_,h⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,pick,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,_,equal⟩ := Option.bind_eq_some_iff.mp h
  cases equal
  exact pick

private theorem read_zeros (key : Key) (pp : Fin k → State) (bytes : Bytes)
    (ok : CompressedVerifiedFile.read st key pp bytes = some f) :
    ((S).vf ns).zeros = f.row.2 - tableSpan (List.ofFn ns) - 2 := by
  change ((CompressedSchedule.pick (List.ofFn ns)).getD (0,0)).2 - tableSpan (List.ofFn ns) - 2 = _
  rw [read_row f key pp bytes ok]
  rfl

end

attribute [local irreducible] key30Bytes AkitaRegisteredCubic.verify CompressedVerifiedFile.read

private theorem some_iff {α : Type} (x : α) (b : Bool) :
    (if b then some x else none).isSome = true ↔ b = true := by
  cases b <;> simp

private theorem finish (t : Except String Unit) (b : Bool) (msg : String) :
    (do t; if b then pure () else throw msg) = (.ok () : Except String Unit) ↔
    t = .ok () ∧ b = true := by
  cases t <;> cases b <;> simp [Bind.bind, Except.bind, Pure.pure, Except.pure]

variable (lanes : Fin k → LaneData)
local notation "st" => (fun i => LaneData.statement (lanes i))
local notation "pp" => (fun i => LaneData.pp (lanes i))
local notation "ns" => (Statement.steps ∘ st)

private structure Registered : Prop where
  digest : pp = fun c => (X c).ppElems
  rows : ∀ c (m : Fin 4), ∀ x ∈ (matrixCells (LaneData.circuit (lanes c)) m).toList, x.row < 2^25
  matrices : ∀ c, (sparse (LaneData.circuit (lanes c))).matrices =
    (Compress.Lane.runRows (layOf X c) (privOf X c)).matrices
  running : ∀ c (m : Fin 4) y,
    sparseRow (matrixCells (LaneData.circuit (lanes c)) m).toList (known #[]) (binEquiv 25 y) =
      algebraMap Base E ((privOf X c).M m y (fun _ => false))
  fresh : ∀ c (p : Part) (m : Fin 4) y,
    let s := (LaneData.statement (lanes c))
    let cs := (X c).dk.cs
    let o := LaneCost.UpdateInput.Fresh.hash (LaneData.pp (lanes c)) s.steps s.z0 s.zn p.running
    let values := cs.pubVals (CompressedPrefix.run h8 seed B spans c s p).fresh.2
    sparseRow (matrixCells (LaneData.circuit (lanes c)) m).toList
        (known (Array.ofFn (Fin.append p.input o))) (binEquiv 25 y) =
      algebraMap Base E ((privOf X c).M m y (fun _ => false)) +
        algebraMap Base E (∑ j ∈ cs.pubSet, cs.toSpec.M m y j * values j)

private theorem public_terms (r : Registered h8 B spans lanes) (f : File st) :
    PublicTerms h8 B spans f lanes := by
  intro i m
  obtain ⟨c,b,h⟩ : ∃ c b, claimAt ns i = (c,b) :=
    ⟨(claimAt ns i).1,(claimAt ns i).2,rfl⟩
  simp only [projections, withTab, h]
  rw [publicEq _ m _ _ _ (r.rows c m)]
  unfold publicWeight
  cases b with
  | true =>
    simp only [ite_true, words, r.running, Compress.Lane.colWeight]
  | false =>
    simp only [Bool.false_eq_true, ite_false, Compress.Lane.colWeight,
      Protocols.FieldCCS.pubEval, Protocols.eval_mle_eq_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro y _
    rw [← mul_add]
    refine congrArg (Protocols.eqVal (RoK.cube y) (f.draws.fresh c).rho * ·) ?_
    simp only [words, Bool.false_eq_true, ite_false, Function.comp_apply, CompressedVerifiedFile.File.runs]
    exact r.fresh c (f.parts c) m y

private theorem private_terms (r : Registered h8 B spans lanes) (f : File st) :
    PrivateTerms h8 B spans source f lanes := by
  intro i m
  let c := (claimAt ns i).1
  let b := (claimAt ns i).2
  let rho := List.ofFn f.draws.rho
  let u := Compression.Algebra.lanes 64 f.draws.delta (eqAt (rho.take 6))
  let p := if b then (f.parts c).running.r else (f.draws.fresh c).rho
  have projection := privateEq (LaneData.circuit (lanes c)) m p (words f lanes c b)
    ((rho.take 25).drop 6) u (r.rows c m)
  rw [r.matrices] at projection
  simp only [projections, withTab, weights_eq, ← statement_eq h8 B spans source f]
  refine Eq.trans projection ?_
  unfold CompressSetup.argParams Compress.Lane.params
  simp only [Compress.Lane.laneForm, Compress.Lane.laneRows_val]
  rfl

open Classical in
theorem verify_iff (key : Key) (pinned : key.bytes = key30Bytes) (bytes : Bytes)
    (r : Registered h8 B spans lanes) :
    verify lanes bytes = .ok () ↔
      (AkitaRegisteredJoin.verifyRegisteredBits st h8 seed B spans S rfl rfl key false
        (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1))
        0 AkitaSetupPage.pageSize (seedBits bytes)).isSome := by
  have keyRead := (Key.read_iff key30Bytes key).mpr pinned.symm
  unfold AkitaRegisteredJoin.verifyRegisteredBits
  rw [ite_eq_left pinned, readOctets_seedBits, Option.bind]
  unfold CompressedVerifiedFile.checked
  rw [← r.digest]
  unfold verify
  simp only [keyRead]
  cases ok : CompressedVerifiedFile.read st key pp bytes with
  | none =>
    simp only [Option.filter_none, Option.map_none, Option.isSome_none, Bool.false_eq_true, iff_false]
    intro h
    cases h
  | some f =>
    have zero := read_zeros h8 B spans source f key pp bytes ok
    have check := passing_iff h8 B spans source f lanes
      (named_agrees h8 B spans source f lanes (public_terms h8 B spans lanes r f))
      (matrix_agrees h8 B spans source f lanes (private_terms h8 B spans source lanes r f))
    simp only [finish, Option.isSome_map, Option.filter_some, CompressedVerifiedFile.accepted,
      zero, beq_self_eq_true, decide_true, Bool.true_and, CompressedVerifiedFile.File.requests]
    have row : ((S).rowVars == 5) = true := rfl
    rw [some_iff, row, Bool.true_and, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq]
    exact and_congr check Iff.rfl

open Classical in
theorem verify_runs_iff (key : Key) (pinned : key.bytes = key30Bytes) (bytes : Bytes)
    (r : Registered h8 B spans lanes) :
    verify lanes bytes = .ok () ↔
      ∃ f, CompressedVerifiedFile.read st key pp bytes = some f ∧
        AkitaRegisteredJoin.verifyRegisteredBits st h8 seed B spans S rfl rfl key false
          (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1))
          0 AkitaSetupPage.pageSize (seedBits bytes) =
            some (CompressedVerifiedFile.File.runs st h8 seed B spans f) := by
  rw [verify_iff h8 B spans source lanes key pinned bytes r]
  constructor
  · intro success
    unfold AkitaRegisteredJoin.verifyRegisteredBits at success ⊢
    rw [ite_eq_left pinned, readOctets_seedBits, Option.bind] at success ⊢
    unfold CompressedVerifiedFile.checked at success ⊢
    rw [← r.digest] at success ⊢
    cases read : CompressedVerifiedFile.read st key pp bytes with
    | none => simp [read] at success
    | some f =>
      refine ⟨f,rfl,?_⟩
      rw [read,Option.filter_some] at success
      rw [Option.filter_some]
      split
      · rfl
      · rename_i rejected
        rw [ite_eq_right rejected] at success
        contradiction
  · rintro ⟨f,_,accepted⟩
    exact Option.isSome_of_eq_some accepted


section
variable (jobs : Fin k → JointHistory.Instance)
local notation "blocks" => (fun i => JointHistory.Instance.circuit (jobs i))
local notation "claims" => (fun i => JointHistory.Instance.publicInputs (jobs i))

private noncomputable def orderedBatch
    (setup : CompressSetup (v1Runs h8 seed blocks spans)) (key : Key) : JointHistory.Batch e k :=
  ⟨h8, seed, jobs, spans, standard setup, rfl, rfl, rfl, key,
    AkitaRegisteredCubic.verify false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1)) 0 AkitaSetupPage.pageSize⟩

theorem ordered_iff (setup : CompressSetup (v1Runs h8 seed blocks spans))
    (key : Key) (pinned : key.bytes = key30Bytes) (bytes : Bytes)
    (r : Registered h8 blocks spans lanes) (aligned : st = claims) :
    verify lanes bytes = .ok () ↔
      (JointHistory.verify (orderedBatch h8 spans jobs setup key).registry bytes).isSome := by
  rw [verify_iff h8 blocks spans setup lanes key pinned bytes r]
  unfold AkitaRegisteredJoin.verifyRegisteredBits
  rw [ite_eq_left pinned, readOctets_seedBits, Option.bind, Option.isSome_map, aligned]
  rfl

end

end CreateHistory.Folded

#audit_axioms CreateHistory.Folded.verify_iff
#audit_axioms CreateHistory.Folded.verify_runs_iff
#audit_axioms CreateHistory.Folded.ordered_iff
