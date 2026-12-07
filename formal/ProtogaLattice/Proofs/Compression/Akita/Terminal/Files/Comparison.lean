import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Loss
import ProtogaLattice.Proofs.Compression.Akita.Registered.Radius

/-!
# Comparing terminal columns recovered at different scalar paths
Akita Proposition 10.29 (ePrint 2026/1983).
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileComparison

open AkitaTerminalCheckpointSearch AkitaTerminalObservedGroup AkitaTerminalFileCapture AkitaTerminalFileEvidence AkitaTerminalFileLoss AkitaTerminalFileFork
  AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalPoolReplay AkitaTerminalSuffixOracle
  AkitaTerminalBinding AkitaTerminalCheck AkitaTerminalComparison AkitaTerminalFork CompressedArgument RoK

set_option maxRecDepth 8192 in
theorem issued_choice (b : Boundary) (a : OracleRun Bytes) (p : World) (f : File) (ok : Submitted b a p f) (k : Fin 5) :
    ∃ c : Choice, f.receipt.challenges k=ring c := by
  have issuedFile := ok.2
  rw [submit,OracleComp.run_bind] at issuedFile
  have coins := (issued _ _ _ _ _ _ _ issuedFile).2
  rw [ideal] at coins
  split at coins
  · obtain ⟨out,read,same⟩ := Option.map_eq_some_iff.mp coins
    let good : Good := ⟨_,Option.isSome_of_eq_some read⟩
    have orig := AkitaSharedPool.original group AkitaTerminalPool.count good
    have eqOut := Option.some.inj (orig.symm.trans read)
    have atK := congrArg (fun v : Vector Ring 5 => v[k.val]) same
    simp only [Vector.getElem_map,Vector.getElem_ofFn] at atK
    rw [←atK,←eqOut,Vector.getElem_map]
    exact ⟨_,rfl⟩
  · exact (Option.some_ne_none _ coins.symm).elim

theorem issued_width (b : Boundary) (a : OracleRun Bytes) (p : World) (f : File) (ok : Submitted b a p f) (k : Fin 5) :
    model.opNorm (f.receipt.challenges k) ≤ 53 := by
  obtain ⟨c,eqn⟩ := issued_choice b a p f ok k
  rw [eqn]
  exact AkitaSupportMass.op_bound _ _ _ (AkitaTerminalPool.parsed c)

open AkitaTerminalEnergy Finset in
theorem issued_energy (b : Boundary) (a : OracleRun Bytes) (p : World) (f : File) (ok : Submitted b a p f) (k : Fin 5) (x : Z) :
    vectorEnergy (fun j => f.receipt.challenges k*x j) ≤ 20^2*vectorEnergy x := by
  obtain ⟨c,eqn⟩ := issued_choice b a p f ok k
  rw [eqn,vectorEnergy,vectorEnergy,mul_sum]
  have pass := (AkitaSharedPool.decode_iff ..).mp (Option.eq_some_of_isSome c.property)
  exact sum_le_sum fun j _ => AkitaFilteredEnergy.filtered_mul AkitaFrequencyCertificate.gram_cert
    AkitaFrequencyCertificate.residual_cert _ _ pass.1 pass.2 (x j)

attribute [local irreducible] source findCapacity eLast bytes ringZ loadMatrix parse

theorem diagnose_vector (pre : Predecessor) (A : Matrix) (r s : Response) (u v : Data) (k : Fin 5) (z : Z)
    (ok : diagnose pre A r s u v k = .opening z) :
    source (r.challenges k-s.challenges k) (ringZ u.zs) (ringZ v.zs)=z := by
  cases cap : findCapacity u.record.trace v.record.trace with
  | some pair =>
    obtain ⟨l,h⟩ := pair
    simp only [diagnose,cap,reduceCtorEq] at ok
  | none =>
    by_cases tx : tBytes pre A r (ringZ u.zs) = tBytes pre A s (ringZ v.zs)
    · by_cases ex : bytes (eLast u.record.prepared r (ringZ u.zs)) = bytes (eLast v.record.prepared s (ringZ v.zs))
      · simpa only [diagnose,cap,tx,ex,ne_self_iff_false,ite_false,Finding.opening.injEq] using ok
      · simp only [diagnose,cap,tx,ne_self_iff_false,ite_false,ite_eq_left ex,reduceCtorEq] at ok
    · simp only [diagnose,cap,ite_eq_left tx,reduceCtorEq] at ok

structure Column where
  pre : Predecessor
  response : Response
  delta : Ring
  left : Z
  right : Z

abbrev Column.block (c : Column) := source c.delta c.left c.right
abbrev Column.tagged (c : Column) (A : Matrix) := tBytes c.pre A c.response c.left

structure Column.Checked (c : Column) (A : Matrix) (k : Fin 5) : Prop where
  inverse : c.delta * AkitaTerminalPower.challengeInverse c.delta = 1
  width : model.opNorm c.delta ≤ 2*53
  leftWidth : model.vecNorm c.left ≤ 32768
  rightWidth : model.vecNorm c.right ≤ 32768
  contraction : ∀ x : Z, AkitaTerminalEnergy.vectorEnergy (fun j => c.delta*x j) ≤ 40^2*AkitaTerminalEnergy.vectorEnergy x
  leftEnergy : AkitaTerminalEnergy.vectorEnergy c.left ≤ normLimit
  rightEnergy : AkitaTerminalEnergy.vectorEnergy c.right ≤ normLimit
  tag : digest (c.tagged A) = c.pre.tDigest
  rows : ∀ i, matVec A c.block i = fullT c.pre A c.response c.left i k

def column (pre : Predecessor) (r s : Response) (u v : Data) (k : Fin 5) : Column :=
  ⟨pre,r,r.challenges k-s.challenges k,ringZ u.zs,ringZ v.zs⟩

attribute [local irreducible] AkitaTerminalPower.challengeInverse digest matVec fullT

theorem checked_column (b : Boundary) (a : OracleRun Bytes) (p q : World) (f g : File)
    (u v : Data) (A : Matrix) (k : Fin 5) (z : Z)
    (first : Submitted b a p f) (second : Submitted b a q g) (input : g.input=f.input)
    (ur : parse b f=some u) (vr : parse b g=some v) (key : loadMatrix b.budget=some A)
    (siblings : ∀ j, j≠k → f.receipt.challenges j=g.receipt.challenges j)
    (unit : IsUnit (RqC.toRq (f.receipt.challenges k-g.receipt.challenges k)))
    (found : diagnose b.entry.predecessor A f.receipt g.receipt u v k = .opening z) :
    let c := column b.entry.predecessor f.receipt g.receipt u v k
    c.block=z ∧ c.Checked A k := by
  obtain ⟨_,_,lu,left,lk,lpay,leq⟩ := AkitaTerminalFileEvidence.parsed _ _ _ _ first
  obtain ⟨_,_,rv,right,rk,rpay,req⟩ := AkitaTerminalFileEvidence.parsed _ _ _ _ second
  cases Option.some.inj (lu.symm.trans ur)
  cases Option.some.inj (rv.symm.trans vr)
  cases Option.some.inj (lk.symm.trans key)
  cases Option.some.inj (rk.symm.trans key)
  rw [input] at right
  have sound := diagnose_sound _ _ _ _ _ _ _ _ _ _ left right leq req k siblings unit
  rw [found] at sound
  have value := diagnose_vector _ _ _ _ _ _ _ _ found
  have contraction (x : Z) := AkitaTerminalEnergy.vector_sub (fun j => f.receipt.challenges k*x j) (fun j => g.receipt.challenges k*x j)
  exact ⟨value,AkitaTerminalPower.challengeInverse_correct _ unit,
    (model.opNorm_sub_le ..).trans (show _ ≤ 53+53 from Nat.add_le_add (issued_width _ _ _ _ first k) (issued_width _ _ _ _ second k)),
    payload_width _ _ lpay,payload_width _ _ rpay,(fun x => by
      simp only [column,sub_mul]
      have l := issued_energy _ _ _ _ first k x
      have r := issued_energy _ _ _ _ second k x
      exact (contraction x).trans (by omega)),AkitaTerminalEnergy.payload_energy _ _ lpay,AkitaTerminalEnergy.payload_energy _ _ rpay,leq.2.2.2.2.1,fun i => (congrArg (fun v => matVec A v i) value).trans (sound.1 i)⟩

def readColumn (b : Boundary) (files : Files) (k : Fin 5) : Option Column := do
  let child ← files.branches k
  let u ← parse b files.original
  let v ← parse b child
  return column b.entry.predecessor files.original.receipt child.receipt u v k

theorem recovered_column (b : Boundary) (a : OracleRun Bytes) (p : World) (files : Files) (result : Recovery)
    (ok : Valid b a p (some files)) (inspected : inspect b files=some result) (k : Fin 5) (z : Z)
    (opening : result.findings k=some (.opening z)) :
    ∃ c A, readColumn b files k=some c ∧ loadMatrix b.budget=some A ∧ c.pre=b.entry.predecessor ∧ c.block=z ∧ c.Checked A k := by
  obtain ⟨fs,same,orig,children⟩ := ok
  cases Option.some.inj same
  obtain ⟨q,_,child,_,branch,submitted,input,_,siblings,unit⟩ := children k
  obtain ⟨u,A,ur,_,key,_,_⟩ := AkitaTerminalFileEvidence.parsed _ _ _ _ orig
  obtain ⟨v,B,vr,_,_,_,_⟩ := AkitaTerminalFileEvidence.parsed _ _ _ _ submitted
  simp only [inspect,key,ur,Option.bind_eq_bind,Option.bind_some,Option.some.injEq,pure] at inspected
  cases inspected
  simp only [branch,vr,Option.bind_some,Option.some.injEq] at opening
  refine ⟨_,A,?_,key,rfl,checked_column b a p q _ _ u v A k z orig submitted input ur vr key siblings unit opening⟩
  simp only [readColumn,branch,ur,vr,Option.bind_eq_bind,Option.bind_some,pure]

def cleared (f g : Column) := cross f.delta g.delta (f.left-f.right) (g.left-g.right)

inductive Comparison
  | digest (left right : Bytes)
  | kernel (w : Z)

def compare (A : Matrix) (f g : Column) : Comparison :=
  if f.tagged A ≠ g.tagged A then .digest (f.tagged A) (g.tagged A)
  else .kernel (cleared f g)

def Consistent (A : Matrix) (z w : Z) : Comparison → Prop
  | .digest l r => collision l r
  | .kernel v => z=w ∨ v≠0 ∧ (∀ i, matVec A v i=0) ∧ model.vecNorm v≤13893632 ∧ AkitaTerminalEnergy.vectorEnergy v≤61877599001600 ∧ 61877599001600≤AkitaRegisteredRadius.collisionLimit

theorem compare_columns (f g : Column) (A : Matrix) (k : Fin 5) (first : f.Checked A k) (second : g.Checked A k)
    (samePrefix : f.pre.tPrefix=g.pre.tPrefix) (tag : f.pre.tDigest=g.pre.tDigest) :
    Consistent A f.block g.block (compare A f g) := by
  by_cases same : f.tagged A=g.tagged A
  · rw [show compare A f g=.kernel (cleared f g) from ite_eq_right (not_not_intro same)]
    by_cases eqn : f.block=g.block
    · exact Or.inl eqn
    right
    have rows (i : Fin 8) : fullT f.pre A f.response f.left i k = fullT g.pre A g.response g.left i k := by
      unfold fullT
      rw [samePrefix,congrFun (row_bytes_injective same) i]
    obtain ⟨nz,ker⟩ := cross_kernel A _ _ _ _ _ _ _ first.inverse second.inverse first.rows
      (fun i => (second.rows i).trans (rows i).symm) eqn
    exact ⟨nz,ker,cross_width _ _ _ _ _ _ first.width second.width first.leftWidth first.rightWidth second.leftWidth second.rightWidth,
      AkitaFilteredEnergy.cleared_energy _ _ _ _ _ _ first.contraction second.contraction first.leftEnergy first.rightEnergy second.leftEnergy second.rightEnergy,by decide⟩
  · rw [show compare A f g=.digest (f.tagged A) (g.tagged A) from ite_eq_left same]
    exact ⟨same,first.tag.trans (tag.trans second.tag.symm)⟩

def compareFiles (b d : Boundary) (fs gs : Files) (k : Fin 5) : Option Comparison := do
  let A ← loadMatrix b.budget
  let f ← readColumn b fs k
  let g ← readColumn d gs k
  return compare A f g

structure Recovered (b : Boundary) (a : OracleRun Bytes) (p : World) (fs : Files) (k : Fin 5) (z : Z) : Prop where
  valid : Valid b a p (some fs)
  found : ∃ result, inspect b fs=some result ∧ result.findings k=some (.opening z)

theorem inspect_files (b : Boundary) (fs : Files) (res : Recovery) (ok : inspect b fs=some res) : res.files=fs := by
  obtain ⟨_,_,next⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,same⟩ := Option.bind_eq_some_iff.mp next
  cases Option.some.inj same
  rfl

theorem actual_opening (b : Boundary) (a : OracleRun Bytes) (p : World) (base : Tuple)
    (n : ℕ) (t : Tape n) (res : Recovery)
    (out : (recover b a base n t).run (PermQuery.answer p)=some res) (ok : Verified b a p (some res))
    (k : Fin 5) (z : Z) (opening : res.findings k=some (.opening z)) : Recovered b a p res.files k z := by
  rw [recover,OracleComp.run_bind] at out
  obtain ⟨fs,_,inspected⟩ := Option.bind_eq_some_iff.mp out
  obtain ⟨result,_,_,same,valid,_⟩ := ok
  cases Option.some.inj same
  exact ⟨valid,res,(inspect_files _ _ _ inspected).symm ▸ inspected,opening⟩

theorem recovered_compare (b d : Boundary) (a h : OracleRun Bytes) (p q : World) (fs gs : Files) (k : Fin 5) (z w : Z)
    (first : Recovered b a p fs k z) (second : Recovered d h q gs k w)
    (budget : b.budget=d.budget) (carried : b.entry.predecessor.tPrefix=d.entry.predecessor.tPrefix)
    (tag : b.entry.predecessor.tDigest=d.entry.predecessor.tDigest) :
    ∃ A out, loadMatrix b.budget=some A ∧ compareFiles b d fs gs k=some out ∧ Consistent A z w out := by
  obtain ⟨res,inspectF,opening⟩ := first.found
  obtain ⟨s,inspectG,other⟩ := second.found
  obtain ⟨f,A,read,key,pre,value,fc⟩ := recovered_column _ _ _ _ _ first.valid inspectF k z opening
  obtain ⟨g,B,get,key',pre',value',gc⟩ := recovered_column _ _ _ _ _ second.valid inspectG k w other
  cases Option.some.inj (key'.symm.trans (budget ▸ key))
  refine ⟨A,compare A f g,key,?_,?_⟩
  · simp only [compareFiles,key,read,get,Option.bind_eq_bind,Option.bind_some,pure]
  · rw [←value,←value']
    exact compare_columns f g A k fc gc (by simpa only [pre,pre'] using carried) (by simpa only [pre,pre'] using tag)

theorem compare_recoveries (b d : Boundary) (a h : OracleRun Bytes) (p q : World)
    (base other : Tuple) (n m : ℕ) (t : Tape n) (s : Tape m) (r v : Recovery) (k : Fin 5) (z w : Z)
    (left : (recover b a base n t).run (PermQuery.answer p)=some r) (right : (recover d h other m s).run (PermQuery.answer q)=some v)
    (first : Verified b a p (some r)) (second : Verified d h q (some v))
    (f : r.findings k=some (.opening z)) (g : v.findings k=some (.opening w))
    (budget : b.budget=d.budget) (carried : b.entry.predecessor.tPrefix=d.entry.predecessor.tPrefix)
    (tag : b.entry.predecessor.tDigest=d.entry.predecessor.tDigest) :
    ∃ A out, loadMatrix b.budget=some A ∧ compareFiles b d r.files v.files k=some out ∧ Consistent A z w out :=
  recovered_compare b d a h p q r.files v.files k z w (actual_opening b a p base n t r left first k z f)
    (actual_opening d h q other m s v right second k w g) budget carried tag

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileComparison
