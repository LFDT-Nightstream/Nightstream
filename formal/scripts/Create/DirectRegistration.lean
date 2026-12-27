import scripts.Create.DirectProof
import scripts.Create.PinnedKey
import scripts.Create.JointCells
import Batteries.Tactic.OpenPrivate

namespace CreateHistory.DirectCheck
open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument (Bytes)
open CompressedTranscript CompressedPrefix DirectFile HeterogeneousFresh
open Circuit (v1LaneFirstRow v1LaneFirstColumn)
open Export.LanePackage (lane_h8 xc lfOps)
open ProtogaLattice.Math
attribute [local instance] Circuit.fact_nonSquare_v1
open private RegisteredLane RegisteredLane.mk RegisteredLane.uncovered RegisteredLane.pp
  RegisteredLane.statement RegisteredLane.circuit uncoveredLanes width rounds offset initialHash
  laneEntries checkWithOpening verifyOpening from scripts.Create.DirectCheck
open private Core Headers Physical Physical.mk Wired Wired.mk Geometry Sizes Inputs
  CreateHistory.DirectCheck.Algebra Opens entries untype column column_val grouping outputHash
  terminal_iff physical_bound opening_iff check_iff accepted_iff Submission from scripts.Create.DirectProof
open private CreateHistory.pinnedKey CreateHistory.pinnedKey_bytes from scripts.Create.PinnedKey

namespace PhysicalRegistration

local notation "Q" => Params.v1Modulus

private structure Source where
  cells : Circuit.CellBlock Q
  spans : List Span
  valid : cells.WellFormed 4
  rows : v1LaneFirstRow + cells.used ≤ 2 ^ (6 + 19)
  count : spans.length = cells.k
  digits : spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19
  finish : State

namespace Source

variable (s : Source)

private def n : ℕ := max 22 (Nat.clog 2 (v1LaneFirstColumn + s.cells.k))

private theorem fits : v1LaneFirstColumn + s.cells.k ≤ 2 ^ s.n :=
  (Nat.le_pow_clog (by decide : 1 < 2) _).trans
    (Nat.pow_le_pow_right (by decide) (le_max_right _ _))

private theorem eight : 4 + 4 < 2 ^ s.n :=
  lane_h8.trans_le (Circuit.v1_lane17_le s.fits)

private def assembled : FqCCS Q (2 ^ (6 + 19)) (2 ^ s.n) 4 :=
  let ccs := (xc lane_h8 ⟨0, []⟩ [] [] (Circuit.rows (lfOps lane_h8 ⟨0, []⟩ []))).dk.cs
  Circuit.assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
    (ccs.padCols (Circuit.v1_lane17_le s.fits)) s.cells

private theorem assembled_eq :
    s.assembled = (v1LaneIVC s.eight ScheduledFile.pinnedSeed
      (Circuit.Block.ofCells s.cells) s.spans).dk.cs := by
  unfold assembled
  dsimp only
  rw [Export.LanePackage.xc_alone_v1]
  exact (Circuit.v1_laneAssembleCells s.eight ScheduledFile.pinnedSeed
    s.cells s.spans s.valid s.rows s.fits s.count s.digits).2

private def digest : List UInt8 :=
  Export.Package.ppDigestS Duplex.v1 Params.v1.words ScheduledFile.pinnedSeed 17 (2 ^ 19)
    s.assembled (spanWords v1LaneFirstColumn s.spans)

attribute [local irreducible] LaneIVC.pp ppDigest in
private theorem digest_eq :
    s.digest = (v1LaneIVC s.eight ScheduledFile.pinnedSeed
      (Circuit.Block.ofCells s.cells) s.spans).pp := by
  rw [digest, Export.Package.ppDigestS_eq]
  unfold assembled
  dsimp only
  rw [Export.LanePackage.xc_alone_v1]
  exact (Circuit.v1_lanePp s.eight ScheduledFile.pinnedSeed
    s.cells s.spans s.valid s.rows s.fits s.count s.digits).symm

private def parameters : State :=
  let words := Duplex.elemsOfBytes (q := Q) s.digest
  fun j => words.getD j.val 0

private theorem parameters_eq :
    s.parameters = (v1LaneIVC s.eight ScheduledFile.pinnedSeed
      (Circuit.Block.ofCells s.cells) s.spans).ppElems := by
  rw [parameters, digest_eq]
  rfl

private def circuit : Assembly :=
  let assembled := s.assembled
  ⟨Array.ofFn fun j => ((assembled.mats j).map untype).toArray,
    (#[0] ++ Array.replicate (v1LaneFirstColumn - 1) 41) ++
      s.spans.toArray.map (fun span => if span = .lane then 1 else 41)⟩

private theorem size :
    s.circuit.spans.size = v1LaneFirstColumn + s.cells.k := by
  simp [circuit, s.count, v1LaneFirstColumn, ← Nat.add_assoc]

private def statement : Statement := ⟨1, 0, s.finish⟩

private def registered : RegisteredLane :=
  let words := Duplex.elemsOfBytes (q := Q) s.digest
  withTab (fun j : Fin 4 => words.getD j.val 0) fun key =>
    let circuit := s.circuit
    RegisteredLane.mk key s.statement circuit (uncoveredLanes circuit)

private def selected (j : ℕ) : Bool := s.circuit.spans[j]? == some 1

private theorem selected_of_one (c : Fin s.n → Bool)
    (h : (spanLayoutC s.n (2 ^ 19) 64 41 v1LaneFirstColumn s.spans).span.width c = 1) :
    s.selected (binEquiv _ c).val = true := by
  rcases spanLayoutC_width h.ge with hw | ⟨lo,lane,_⟩
  · omega
  rw [selected, beq_iff_eq, circuit]
  simp only [Array.getElem?_append, Array.size_append, Array.size_replicate]
  have he : (#[0] : Array ℕ).size + (v1LaneFirstColumn - 1) = v1LaneFirstColumn := by decide
  rw [he, ite_eq_right (Nat.not_lt.mpr lo)]
  simp [lane]

private theorem direct :
    DirectFresh.DirectLayout (ℓ₀ := 6) (v1LaneIVC s.eight ScheduledFile.pinnedSeed
      (Circuit.Block.ofCells s.cells) s.spans) := by
  refine ⟨rfl, ?_, ?_⟩
  · intro c
    let w := (spanLayoutC s.n (2 ^ 19) 64 41 v1LaneFirstColumn s.spans).span.width c
    change w = 0 ∨ w = 1 ∨ w = 41
    by_cases h : w = 0
    · exact .inl h
    rcases spanLayoutC_width (Nat.one_le_iff_ne_zero.mpr h) with hw | ⟨_,_,hw⟩
    · exact .inr (.inr hw)
    · exact .inr (.inl hw)
  · intro c pub
    let w := (spanLayoutC s.n (2 ^ 19) 64 41 v1LaneFirstColumn s.spans).span.width c
    change w = 0 ∨ w = 41
    by_cases h : w = 0
    · exact .inl h
    rcases spanLayoutC_width (Nat.one_le_iff_ne_zero.mpr h) with hw | ⟨lo,_,_⟩
    · exact .inr hw
    simp only [FqCCS.pubSet, Finset.mem_filter, FqCCS.isPub, decide_eq_true_eq] at pub
    have hi : (binEquiv _ c).val ≤ 4 + 4 := pub.2.2
    exact False.elim ((by decide : ¬v1LaneFirstColumn ≤ 4 + 4) (lo.trans hi))

end Source

private def dimensions : Fin 3 → ℕ × ℕ :=
  ![(2486475,3029231), (2486475,3029231), (1221907,1251266)]

private def scan (a : Assembly) : Array ℕ :=
  (Array.range a.spans.size).filter fun j => a.spans[j]? == some 1

private def checkLane (a : Assembly) (size : ℕ × ℕ) : Bool :=
  (a.spans.size,Prover.endRow a.cells) == size &&
  a.cells.all (fun m => m.all fun x => x.col < size.1 && x.row < size.2) &&
  uncoveredLanes a == scan a

private def validate (a : Fin 3 → Assembly) : Bool :=
  (List.finRange 3).all fun i => checkLane (a i) (dimensions i)

private theorem scan_count (a : Assembly) (j : ℕ) :
    (scan a).toList.count j = if a.spans[j]? == some 1 then 1 else 0 := by
  simp only [scan, Array.toList_filter, Array.toList_range]
  rw [(List.nodup_range.filter _).count]
  simp only [List.mem_filter, List.mem_range]
  have inside (h : a.spans[j]? == some 1) : j < a.spans.size := by
    obtain ⟨lt,_⟩ := Array.getElem?_eq_some_iff.mp (beq_iff_eq.mp h)
    exact lt
  simp only [and_iff_right_of_imp inside]

private def frame (s : Fin 3 → Source) : LaneFrame 3 where
  seed := ScheduledFile.pinnedSeed
  cols i := (s i).n
  colFits i := (s i).eight
  block i := Circuit.Block.ofCells (s i).cells
  spans i := (s i).spans
  laneFits i := (Circuit.v1_laneAssembleCells (s i).eight ScheduledFile.pinnedSeed
    (s i).cells (s i).spans (s i).valid (s i).rows (s i).fits (s i).count (s i).digits).1

variable (s : Fin 3 → Source)

private abbrev lanes : Fin 3 → RegisteredLane := fun i => (s i).registered
private abbrev core : Core := (frame s).toRegistered

private def chunks (a : Assembly) := (a.spans.size + 2^15 - 1) / 2^15

private def profile : DirectFresh.DirectProfile (core s).lane where
  direct i := (s i).direct
  wVars := 23
  chunkVars := 15
  chunkOffset := ![0,chunks (s 0).circuit,chunks (s 0).circuit + chunks (s 1).circuit]
  directCols i := (s i).circuit.spans.size
  isLane i := (s i).selected
  boolCovered_sound i _ _ col _ one absent :=
    False.elim (Bool.noConfusion (absent.symm.trans ((s i).selected_of_one col one)))

private theorem packed_eq (i : Fin 3) :
    (profile s).chunkOffset i * 2 ^ (profile s).chunkVars = offset (lanes s) i := by
  have offsets (a b k : ℕ) (j : Fin 3) :
      ![0,a,a+b] j * k = ![0,a*k,a*k+b*k] j := by
    fin_cases j
    · exact Nat.zero_mul _
    · rfl
    · exact Nat.add_mul _ _ _
  unfold offset width
  exact offsets (chunks (s 0).circuit) (chunks (s 1).circuit) (2^15) i

private theorem entry_order (i : Fin 3) (j : Fin 4) :
    entries (lanes s) i j.succ = ((s i).circuit.cells[j.val]?.getD #[]).toList := by
  simp only [entries, laneEntries, Fin.val_succ, Nat.succ_ne_zero, ↓reduceIte,
    Nat.add_one_sub_one]
  rfl

private theorem matrix_entries (i : Fin 3) (j : Fin 4) :
    (((core s).lane i).dk.cs.mats j).map untype = entries (lanes s) i j.succ := by
  change ((v1LaneIVC (s i).eight ScheduledFile.pinnedSeed
    (Circuit.Block.ofCells (s i).cells) (s i).spans).dk.cs.mats j).map untype = _
  rw [← (s i).assembled_eq]
  rw [entry_order]
  rw [Array.getElem?_eq_getElem (by simp [Source.circuit]), Option.getD_some]
  simp only [Source.circuit, Array.getElem_ofFn, List.toList_toArray]

variable (valid : validate (fun i => (s i).circuit) = true)

include valid

private theorem checked (i : Fin 3) :
    let a := (s i).circuit
    let shape := dimensions i
    a.spans.size = shape.1 ∧ Prover.endRow a.cells = shape.2 ∧
    (∀ m ∈ a.cells, ∀ x ∈ m, x.col < shape.1 ∧ x.row < shape.2) ∧
    uncoveredLanes a = scan a := by
  have ok := List.all_eq_true.mp valid i (List.mem_finRange i)
  simp only [checkLane, Bool.and_eq_true, beq_iff_eq, Array.all_eq_true_iff_forall_mem,
    decide_eq_true_eq] at ok
  exact ⟨congrArg Prod.fst ok.1.1, congrArg Prod.snd ok.1.1, ok.1.2, ok.2⟩

private def batchWidth : ℕ :=
  max (s 0).circuit.spans.size (max (s 1).circuit.spans.size (s 2).circuit.spans.size)

private theorem batch_width (i : Fin 3) :
    (core s).cols i = max 17 (Nat.clog 2 (batchWidth s)) := by
  change max 22 (Nat.clog 2 (v1LaneFirstColumn + (s i).cells.k)) = _
  rw [← (s i).size, batchWidth]
  simp only [fun j => (checked s valid j).1]
  fin_cases i <;> decide

private theorem below (i : Fin 3) (j : Fin 5) (x : Cell)
    (mem : x ∈ entries (lanes s) i j) :
    x.col < (s i).circuit.spans.size ∧ x.row < 2 ^ grouping.n (grouping.group i) := by
  obtain ⟨size,_,bounds,census⟩ := checked s valid i
  have within : (dimensions i).1 ≤ 2 ^ grouping.n (grouping.group i) ∧
      (dimensions i).2 ≤ 2 ^ grouping.n (grouping.group i) := by
    fin_cases i <;> decide
  induction j using Fin.cases with
  | zero =>
    change x ∈ ((uncoveredLanes (s i).circuit).map (fun u => (⟨u,u,1⟩ : Cell))).toList at mem
    rw [census, Array.toList_map] at mem
    obtain ⟨k,h,rfl⟩ := List.mem_map.mp mem
    simp only [scan, Array.toList_filter, Array.toList_range, List.mem_filter, List.mem_range] at h
    exact ⟨h.1, h.1.trans_le (size.trans_le within.1)⟩
  | succ j =>
    rw [entry_order] at mem
    have get : j.val < (s i).circuit.cells.size := by simp [Source.circuit]
    rw [Array.getElem?_eq_getElem get, Option.getD_some] at mem
    have b := bounds _ (Array.getElem_mem get) x (Array.mem_toList_iff.mp mem)
    exact ⟨b.1.trans_eq size.symm, b.2.trans_le within.2⟩

private theorem geometry : Geometry (lanes s) := by
  have sz (i : Fin 3) : (RegisteredLane.circuit (lanes s i)).spans.size =
      (dimensions i).1 := (checked s valid i).1
  have er (i : Fin 3) : Prover.endRow (RegisteredLane.circuit (lanes s i)).cells =
      (dimensions i).2 := (checked s valid i).2.1
  simp only [Geometry, rounds, offset, width, sz, er]
  decide

private theorem packed (i : Fin 3) :
    (profile s).chunkOffset i * 2 ^ (profile s).chunkVars + (profile s).directCols i ≤
      2 ^ (profile s).wVars := by
  have sz (i : Fin 3) : (RegisteredLane.circuit (lanes s i)).spans.size =
      (dimensions i).1 := (checked s valid i).1
  rw [packed_eq]
  change offset _ i + (RegisteredLane.circuit (lanes s i)).spans.size ≤ 2 ^ 23
  simp only [offset, width, sz]
  fin_cases i <;> decide

private theorem physical : Physical (lanes s) (core s) (profile s) := by
  have limit (i : Fin 3) (j : Fin 5) (x : Cell) (mem : x ∈ entries (lanes s) i j) :
      x.col < 2 ^ (core s).cols i := by
    have h := (below s valid i j x mem).1
    rw [(s i).size] at h
    exact h.trans_le (s i).fits
  refine Physical.mk ?_ (fun i j => (matrix_entries s i j) ▸ List.Perm.refl _)
    (packed_eq s) limit ?_
  · intro i row
    change (uncoveredLanes (s i).circuit).toList.count row = _
    rw [(checked s valid i).2.2.2]
    exact scan_count _ _
  · intro i j x mem priv
    have h := (below s valid i j x mem).1
    refine ⟨?_, h⟩
    let c := column (s i).n x.col
    have index : (binEquiv (s i).n c).val = x.col := column_val _ _ (limit i j x mem)
    have nonzero : c ≠ fun _ => false := by
      rw [Ne, ← binEquiv_eq_zero_iff, index]
      omega
    have inside : (binEquiv (s i).n c).val < v1LaneFirstColumn + (s i).spans.length := by
      rw [index, (s i).count, ← (s i).size]
      exact h
    exact Nat.ne_of_gt (spanLayoutC_width_pos nonzero (by decide : 1 ≤ 41) inside (s i).digits)

private theorem support : (core s).Supports (profile s) grouping where
  matrix i j cell mem := by
    have h := List.mem_map_of_mem (f := untype) mem
    rw [matrix_entries] at h
    exact (below s valid i j.succ _ h).2
  terms i t mem := by
    change t ∈ [(1,[0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])] at mem
    simp only [List.mem_cons,List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl | rfl <;> simp
  lane i j lt _ := by
    refine ⟨rfl, lt.trans_le ?_⟩
    change (s i).circuit.spans.size ≤ _
    rw [(checked s valid i).1]
    fin_cases i <;> decide

omit valid

attribute [local irreducible] Duplex.hash LaneIVC.pp LaneIVC.stateHash
  LaneCost.UpdateInput.Fresh.hash Key.read key30Bytes DirectFile.read DirectFile.replay

private noncomputable def hash (i : Fin 3) (n : ℕ) (z : State) : State :=
  let L := (core s).lane i
  L.scheme.hash ⟨L.scheme.key,n,0,z,L.scheme.default⟩

private noncomputable def headers : Headers (core s) :=
  fun i =>
    let input := hash s i 0 0
    let output := hash s i 1 (s i).finish
    { z0 := 0
      zn := (s i).finish
      state := Fin.append input output
      binds := by funext j; exact Fin.append_right input output j }

private theorem hash_eq (i : Fin 3) (n : ℕ) (z : State) :
    hash s i n z = LaneCost.UpdateInput.Fresh.hash
      (s i).parameters n 0 z laneInitAcc := by
  rw [(s i).parameters_eq]
  let L := (core s).lane i
  change L.stateHash ⟨L.ppElems,n,0,z,laneInitAcc⟩ =
    LaneCost.UpdateInput.Fresh.hash L.ppElems n 0 z laneInitAcc
  unfold LaneIVC.stateHash LaneIVC.stateTag LaneIVC.stateElems LaneCost.UpdateInput.Fresh.hash
  rfl

private theorem wired : Wired (lanes s) (core s) (headers s) := by
  refine Wired.mk (fun _ => rfl) ?_
  intro i j
  change Fin.append (hash s i 0 0) (hash s i 1 (s i).finish) j =
    Fin.append (initialHash (lanes s i)) (outputHash (lanes s i)) j
  rw [hash_eq, hash_eq]
  rfl

private def statements : Fin 3 → Statement := fun i => (s i).statement

private def params : Fin 3 → State := fun i => ((core s).lane i).ppElems

private def Passing (f : Submission) (d : Replay) : Prop :=
  (∀ i (j : Fin 4), (headers s i).state (Fin.castAdd 4 j) = f.input i j) ∧
  CreateHistory.DirectCheck.Algebra (core s) (profile s) (headers s) f d ∧
  ∃ response, W23.verify d.session f.witnessCommitment.val.2.val d.rho f.witnessValue
    f.opening.2.val = some response

open Classical in
private def Accepts (bs : Bytes) : Prop :=
  bs[3]? = some (Tests.ExecJointLive.kind fun i => (statements s i).steps) ∧
    (DirectFile.verify live valid23 (statements s) CreateHistory.pinnedKey (params s)
      (fun f d => decide (Passing s f d)) bs).isSome

private theorem accepts_iff (bs : Bytes) :
    Accepts s bs ↔ ∃ (f : Submission) (d : Replay),
      DirectFile.read live valid23 (statements s) bs = some f ∧
      DirectFile.replay CreateHistory.pinnedKey (params s) (statements s) f = some d ∧
      Passing s f d := by
  rw [Accepts,accepted_iff,and_iff_right_of_imp]
  rintro ⟨f,_,read,_⟩
  have info := (DirectFile.canonical _ _ _ _ _).mp read
  have tag : Tests.ExecJointLive.kind (fun i => (statements s i).steps) = 17 :=
    (Tests.ExecJointLive.kind_iff _ _).mpr (.inl ⟨rfl, info.2.1.2⟩)
  rw [info.1,tag, List.getElem?_append_left (by decide)]
  rfl

private theorem inputs_iff (f : Submission) :
    (∀ i (j : Fin 4), (headers s i).state (Fin.castAdd 4 j) = f.input i j) ↔
      Inputs (lanes s) f := by
  have eq (i : Fin 3) (j : Fin 4) :
      (headers s i).state (Fin.castAdd 4 j) = initialHash (lanes s i) j := by
    exact (Fin.append_left (hash s i 0 0) (hash s i 1 (s i).finish) j).trans
      (congrFun (hash_eq s i 0 0) j)
  exact ⟨fun h i => funext fun j => (h i j).symm.trans (eq i j),
    fun h i j => (eq i j).trans (congrFun (h i).symm j)⟩

include valid

private structure Linked : Prop where
  seed : (frame s).seed = ScheduledFile.pinnedSeed
  key : Key.read key30Bytes = some CreateHistory.pinnedKey
  st : (fun i => RegisteredLane.statement (lanes s i)) = statements s
  cols : ∀ i, (core s).cols i = max 17 (Nat.clog 2 (batchWidth s))
  pp : (fun i => RegisteredLane.pp (lanes s i)) = params s
  geometry : Geometry (lanes s)
  physical : Physical (lanes s) (core s) (profile s)
  wired : Wired (lanes s) (core s) (headers s)

private theorem linked : Linked s where
  seed := rfl
  key := (Key.read_iff key30Bytes CreateHistory.pinnedKey).mpr CreateHistory.pinnedKey_bytes.symm
  st := rfl
  cols := batch_width s valid
  pp := funext fun i => (s i).parameters_eq
  geometry := geometry s valid
  physical := physical s valid
  wired := wired s

private theorem rowBinding : (core s).RowBinding (profile s) (headers s)
    ((core s).batch (profile s) (headers s) grouping)
    grouping.group ((core s).weights (profile s) grouping) :=
  (core s).rowBinding (profile s) (headers s) grouping
    ((core s).packed_of_bounds (profile s) (packed s valid)) (support s valid)

private theorem direct_iff (bs : Bytes) :
    checkWithOpening (lanes s) bs verifyOpening = .ok () ↔ Accepts s bs := by
  have link := linked s valid
  have bound := physical_bound _ _ _ _ link.physical link.wired (fun _ => rfl)
  rw [opening_iff, accepts_iff]
  refine exists_congr fun f => exists_congr fun d => ?_
  rw [check_iff _ _ link.key, link.pp, link.st, Passing, inputs_iff, Opens, verifyOpening,
    Option.isSome_iff_exists]
  have sizes (read : DirectFile.read live valid23 (statements s) bs = some f)
      (replay : DirectFile.replay CreateHistory.pinnedKey (params s) (statements s) f = some d) :
      Sizes d := by
    have len := replay_lengths replay
    exact ⟨len.1,len.2.trans ((DirectFile.canonical _ _ _ _ _).mp read).2.2.1⟩
  constructor
  · rintro ⟨⟨read,replay,input,ok⟩,op⟩
    exact ⟨read,replay,input,(terminal_iff _ _ _ _ bound link.geometry f input d
      (sizes read replay)).mp ok,op⟩
  · rintro ⟨read,replay,input,ok,op⟩
    exact ⟨⟨read,replay,input,(terminal_iff _ _ _ _ bound link.geometry f input d
      (sizes read replay)).mpr ok⟩,op⟩

open AkitaTerminalCheck AkitaTerminalReplay

private theorem verified (bs : Bytes)
    (ok : checkWithOpening (lanes s) bs verifyOpening = .ok ()) :
    ∃ (f : Submission) (d : Replay) (r : Response),
      bs = DirectFile.header ++ (DirectFile.codec 3 live valid23).encode f ∧
      DirectFile.replay CreateHistory.pinnedKey (params s) (statements s) f = some d ∧
      CreateHistory.DirectCheck.Algebra (core s) (profile s) (headers s) f d ∧
      W23.verify d.session f.witnessCommitment.val.2.val d.rho f.witnessValue f.opening.2.val = some r ∧
      d.session.length = 64 ∧ d.rho.length = 23 ∧
      (CompressedProfile.read DirectFile.w23 f.witnessCommitment.val.2.val).isSome = true ∧
      r.remaining = [] ∧
      ∃ entry p A zs,
        W23.replay d.session f.witnessCommitment.val.2.val d.rho f.witnessValue f.opening.2.val = some entry ∧
        eor entry = some p ∧ readResponse entry.predecessor.row p = some r ∧
        loadMatrix AkitaSetupPage.pageSize = some A ∧ payload r.zPayload = some zs ∧
        normSq zs ≤ normLimit ∧ equations entry.predecessor p A r zs := by
  obtain ⟨f,d,read,replay,_,algebra,r,opening⟩ :=
    (accepts_iff s bs).mp ((PhysicalRegistration.direct_iff s valid bs).mp ok)
  exact ⟨f,d,r,((DirectFile.canonical _ _ _ _ _).mp read).1,replay,algebra,opening,W23.verified opening⟩

omit valid

open private cells spans accept accepted from scripts.Create.JointCells

private def fromRegistration (r : JointCircuit.Registration) (h : accept r = true)
    (finish : State) : Source where
  cells := cells r
  spans := spans r
  valid := (accepted h).1
  rows := (accepted h).2.2.1
  count := (accepted h).2.1
  digits := (accepted h).2.2.2.1
  finish := finish

private def checkRegistration (i : Fin 3) (r : JointCircuit.Registration) : Bool :=
  if h : accept r then
    let shape := dimensions i
    v1LaneFirstRow + r.defines.size == shape.2 &&
      checkLane (fromRegistration r h 0).circuit shape
  else false

private theorem accepted_cells {i : Fin 3} {r : JointCircuit.Registration}
    (ok : checkRegistration i r = true) : accept r = true := by
  unfold checkRegistration at ok
  split at ok
  · assumption
  · contradiction

section

variable (r : Fin 3 → JointCircuit.Registration) (finish : Fin 3 → State)
  (ok : ∀ i, checkRegistration i (r i) = true)

private def sources (i : Fin 3) :=
  fromRegistration (r i) (accepted_cells (ok i)) (finish i)

private theorem validated : validate (fun i => (sources r finish ok i).circuit) = true := by
  apply List.all_eq_true.mpr
  intro i _
  have hi := ok i
  rw [checkRegistration, dite_eq_left (accepted_cells hi)] at hi
  exact (Bool.and_eq_true_iff.mp hi).2

local notation "jobs" => sources r finish ok

private theorem last_row (i : Fin 3) :
    Prover.endRow ((jobs i).circuit.cells) = v1LaneFirstRow + (r i).defines.size := by
  have hi := ok i
  rw [checkRegistration, dite_eq_left (accepted_cells hi)] at hi
  exact (checked jobs (validated r finish ok) i).2.1.trans
    (beq_iff_eq.mp (Bool.and_eq_true_iff.mp hi).1).symm

private theorem registered_iff (bs : Bytes) :
    checkWithOpening (lanes jobs) bs verifyOpening = .ok () ↔ Accepts jobs bs :=
  PhysicalRegistration.direct_iff jobs (validated r finish ok) bs

omit ok in
private def verifyRegistered (bytes : Bytes) : Except String Unit :=
  if h : (List.finRange 3).all (fun i => checkRegistration i (r i)) then
    let pass := fun i => List.all_eq_true.mp h i (List.mem_finRange i)
    withTab (lanes (sources r finish pass)) fun loaded =>
      checkWithOpening loaded bytes verifyOpening
  else .error "invalid direct lane registration"

omit ok in
private theorem verify_registered_iff (bytes : Bytes) :
    verifyRegistered r finish bytes = .ok () ↔
      ∃ h : ∀ i, checkRegistration i (r i) = true,
        Accepts (sources r finish h) bytes := by
  rw [verifyRegistered]
  split
  · rename_i checked
    let pass := fun i => List.all_eq_true.mp checked i (List.mem_finRange i)
    rw [withTab]
    exact ⟨fun x => ⟨pass,(registered_iff r finish pass bytes).mp x⟩,
      fun ⟨h,a⟩ => (registered_iff r finish h bytes).mpr a⟩
  · rename_i bad
    exact ⟨by simp,fun ⟨h,_⟩ => (bad (List.all_eq_true.mpr fun i _ => h i)).elim⟩

private theorem registered_blocks (i : Fin 3) :
    ((frame jobs).block i).FitsSpans ((frame jobs).spans i) ∧
    ∀ z w, ((frame jobs).block i).valid z w ↔
      JointCircuit.Lowering.Satisfies (((frame jobs).block i).env z w) (r i) := by
  have data := accepted (accepted_cells (ok i))
  refine ⟨data.2.2.2.2.1,fun z w => ?_⟩
  exact (Circuit.Block.valid_ofCells (zw := 4) (cells (r i)) z w).trans
    (data.2.2.2.2.2 _).symm

end

end PhysicalRegistration
end CreateHistory.DirectCheck

#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.linked private_in scripts.Create.DirectRegistration
#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.rowBinding private_in scripts.Create.DirectRegistration
#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.direct_iff private_in scripts.Create.DirectRegistration
#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.verified private_in scripts.Create.DirectRegistration
#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.registered_iff private_in scripts.Create.DirectRegistration
#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.last_row private_in scripts.Create.DirectRegistration
#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.registered_blocks private_in scripts.Create.DirectRegistration

#audit_axioms CreateHistory.DirectCheck.PhysicalRegistration.verify_registered_iff private_in scripts.Create.DirectRegistration
