import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Capture

/-!
# Computing matrix and evaluation openings or concrete collision witnesses from the replayed suffixes
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileEvidence

open AkitaTerminalFileCapture AkitaTerminalFileFork AkitaTerminalFileSearch AkitaTerminalCheckpointSearch
  AkitaTerminalAbsorption AkitaAbsorbedWords AkitaTerminalCheck AkitaTerminalFileOpenings AkitaTerminalFileColumns
  AkitaTerminalBinding AkitaTerminalFork AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit AkitaTerminalObservedGroup
  AkitaTerminalPoolOracle AkitaTerminalPool AkitaTerminalReplay AkitaTerminalSuffixOracle CompressedArgument RoK

abbrev StateWords := Array UInt64
abbrev Stamp := StateWords × Vector UInt64 8

def stamp (s : StateWords) : Stamp :=
  let output := Keccak.keccakF s
  (s,Vector.ofFn fun i => output[17+i.val]!)

def badPair (pair : Stamp × Stamp) : Bool :=
  pair.1.1.size=25 && pair.2.1.size=25 && pair.1.1!=pair.2.1 && pair.1.2==pair.2.2

def findCapacity (u v : AkitaAbsorbedWords.Trace) : Option (StateWords × StateWords) :=
  (((u.inputs.map stamp).product (v.inputs.map stamp)).find? badPair).map fun (l,r) => (l.1,r.1)

def Witness (u v : AkitaAbsorbedWords.Trace) (l r : StateWords) : Prop :=
  l ∈ u.inputs ∧ r ∈ v.inputs ∧ l.size=25 ∧ r.size=25 ∧ l≠r ∧ CapacityEq (Keccak.keccakF l) (Keccak.keccakF r)

theorem stamp_eq (l r : StateWords) : (stamp l).2=(stamp r).2 ↔ CapacityEq (Keccak.keccakF l) (Keccak.keccakF r) := by
  constructor
  · intro eqn i low high
    let j : Fin 8 := ⟨i-17,by omega⟩
    have same := congrArg (fun v : Vector UInt64 8 => v[j.val]) eqn
    simpa only [stamp,Vector.getElem_ofFn,show 17+j.val=i by dsimp [j]; omega] using same
  · intro ok
    apply Vector.ext
    intro i hi
    simp only [stamp,Vector.getElem_ofFn]
    exact ok _ (by omega) (by omega)

theorem stamped (l r : StateWords) : badPair (stamp l,stamp r)=true ↔
    l.size=25 ∧ r.size=25 ∧ l≠r ∧ CapacityEq (Keccak.keccakF l) (Keccak.keccakF r) := by
  simp only [badPair,Bool.and_eq_true,decide_eq_true_eq,bne_iff_ne,beq_iff_eq,stamp_eq]
  simp only [and_assoc]
  rfl

theorem capacity_sound (u v : AkitaAbsorbedWords.Trace) (l r : StateWords) (found : findCapacity u v=some (l,r)) : Witness u v l r := by
  obtain ⟨⟨sl,sr⟩,read,eqn⟩ := Option.map_eq_some_iff.mp found
  obtain ⟨left,right⟩ := List.mem_product.mp (List.mem_of_find?_eq_some read)
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp left
  obtain ⟨y,hy,rfl⟩ := List.mem_map.mp right
  cases eqn
  exact ⟨hx,hy,(stamped x y).mp (List.find?_some read)⟩

theorem capacity_none (u v : AkitaAbsorbedWords.Trace) (no : findCapacity u v=none) : ¬Collides u v := by
  rintro ⟨l,hl,r,hr,ok⟩
  have pass := (stamped l r).mpr ok
  have member : (stamp l,stamp r) ∈ (u.inputs.map stamp).product (v.inputs.map stamp) :=
    List.mem_product.mpr ⟨List.mem_map.mpr ⟨l,hl,rfl⟩,List.mem_map.mpr ⟨r,hr,rfl⟩⟩
  have existsHit := List.find?_isSome.mpr ⟨_,member,pass⟩
  change (Option.map _ _) = none at no
  simp only [Option.map_eq_none_iff] at no
  simp [no] at existsHit

structure Data where
  record : Record
  zs : List ℤ

def parse (b : Boundary) (f : File) : Option Data := do
  let entry := {b.entry with remaining := f.raw}
  let ext ← readExtension entry
  let p ← ext.prepared
  let h ← head entry.predecessor.row p
  let zs ← payload f.receipt.zPayload
  return ⟨⟨⟨ext.recv,ext.rho⟩,h,p⟩,zs⟩

theorem parsed (b : Boundary) (a : OracleRun Bytes) (p : World) (f : File) (ok : Submitted b a p f) :
    ∃ d A, parse b f=some d ∧ Checked d.record b a p f.input f.receipt ∧ loadMatrix b.budget=some A ∧
      payload f.receipt.zPayload=some d.zs ∧ equations b.entry.predecessor d.record.prepared A f.receipt d.zs := by
  obtain ⟨u,valid⟩ := submitted_record _ _ _ _ _ ok.2
  obtain ⟨A,zs,key,read,eqn⟩ := valid.checked
  obtain ⟨ext,source,recv,rho,prep⟩ := valid.extensionRead
  obtain ⟨pp,_,next⟩ := Option.bind_eq_some_iff.mp valid.parsed
  obtain ⟨h,header,pair⟩ := Option.bind_eq_some_iff.mp next
  cases Option.some.inj pair
  refine ⟨⟨u,zs⟩,A,?_,valid,key,read,eqn⟩
  simp only [parse,ok.1,source,prep,header,read,Option.bind_eq_bind,Option.bind_some,pure,recv,rho]

inductive Finding where
  | capacity (left right : StateWords)
  | digest (left right : Bytes)
  | opening (z : Z)

def diagnose (pre : Predecessor) (A : Matrix) (r s : Response) (u v : Data) (k : Fin 5) : Finding :=
  match findCapacity u.record.trace v.record.trace with
  | some (l,h) => .capacity l h
  | none =>
    let tx := tBytes pre A r (ringZ u.zs)
    let ty := tBytes pre A s (ringZ v.zs)
    if tx≠ty then .digest tx ty else
      let ex := bytes (eLast u.record.prepared r (ringZ u.zs))
      let ey := bytes (eLast v.record.prepared s (ringZ v.zs))
      if ex≠ey then .digest ex ey else .opening (source (r.challenges k-s.challenges k) (ringZ u.zs) (ringZ v.zs))

def Sound (pre : Predecessor) (A : Matrix) (r s : Response) (u v : Data) (k : Fin 5) : Finding → Prop
  | .capacity l h => Witness u.record.trace v.record.trace l h
  | .digest l h => collision l h ∧
      ((l=tBytes pre A r (ringZ u.zs) ∧ h=tBytes pre A s (ringZ v.zs)) ∨
        (l=bytes (eLast u.record.prepared r (ringZ u.zs)) ∧ h=bytes (eLast v.record.prepared s (ringZ v.zs))))
  | .opening z => (∀ i, matVec A z i = fullT pre A r (ringZ u.zs) i k) ∧ eTarget u.record.prepared z = fullE u.record.prepared r (ringZ u.zs) k

theorem diagnose_sound (b : Boundary) (a : OracleRun Bytes) (p q : World) (x : State) (r s : Response) (u v : Data)
    (A : Matrix) (left : Checked u.record b a p x r) (right : Checked v.record b a q x s)
    (leq : equations b.entry.predecessor u.record.prepared A r u.zs) (req : equations b.entry.predecessor v.record.prepared A s v.zs)
    (k : Fin 5) (sibs : ∀ j, j≠k → r.challenges j=s.challenges j) (unit : IsUnit (RqC.toRq (r.challenges k-s.challenges k))) :
    Sound b.entry.predecessor A r s u v k (diagnose b.entry.predecessor A r s u v k) := by
  cases cap : findCapacity u.record.trace v.record.trace with
  | some pair =>
    obtain ⟨l,h⟩ := pair
    simp only [diagnose,cap,Sound]
    exact capacity_sound _ _ _ _ cap
  | none =>
    obtain ⟨pos,ep,tag⟩ := (same_input_data b a p q x r s _ _ left right).resolve_left (capacity_none _ _ cap)
    have fork := equations_extract _ _ _ _ _ _ _ _ _ k leq req rfl rfl ep tag pos sibs unit
    simp only [diagnose,cap]
    split
    · rename_i neq
      exact ⟨⟨neq,leq.2.2.2.2.1.trans req.2.2.2.2.1.symm⟩,Or.inl ⟨rfl,rfl⟩⟩
    · rename_i eqT
      split
      · rename_i neq
        exact ⟨⟨neq,leq.2.2.2.1.trans (tag.trans req.2.2.2.1.symm)⟩,Or.inr ⟨rfl,rfl⟩⟩
      · rename_i eqE
        exact (fork.resolve_left (fun h => eqT h.1)).resolve_left (fun h => eqE h.1)

structure Recovery where
  files : Files
  findings : Fin 5 → Option Finding

def inspect (b : Boundary) (files : Files) : Option Recovery := do
  let A ← loadMatrix b.budget
  let u ← parse b files.original
  return ⟨files,fun k => do
    let child ← files.branches k
    let v ← parse b child
    return diagnose b.entry.predecessor A files.original.receipt child.receipt u v k⟩

def recover (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n : ℕ) (t : Tape n) :=
  (capture b a base n t).bind fun out => .pure (out.bind (inspect b))

def Verified (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Recovery) : Prop :=
  ∃ res A u, out=some res ∧ Valid b a p (some res.files) ∧ loadMatrix b.budget=some A ∧
    parse b res.files.original=some u ∧ ∀ k, ∃ (q : World) (child : File) (v : Data) (finding : Finding),
      res.files.branches k=some child ∧ Submitted b a q child ∧ child.input=res.files.original.input ∧
      parse b child=some v ∧ res.findings k=some finding ∧ Sound b.entry.predecessor A res.files.original.receipt child.receipt u v k finding

theorem inspect_valid (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Files) (valid : Valid b a p out) :
    Verified b a p (out.bind (inspect b)) := by
  obtain ⟨files,rfl,original,children⟩ := valid
  obtain ⟨u,A,ur,left,key,_,leq⟩ := parsed _ _ _ _ original
  simp only [Option.bind_some,inspect,key,ur,Option.bind_eq_bind,pure]
  refine ⟨_,A,u,rfl,⟨files,rfl,original,children⟩,key,ur,fun k => ?_⟩
  obtain ⟨q,word,child,_,branch,submitted,same,_,sibs,unit⟩ := children k
  obtain ⟨v,B,vr,right,otherKey,_,req⟩ := parsed _ _ _ _ submitted
  cases Option.some.inj (otherKey.symm.trans key)
  rw [same] at right
  refine ⟨q,child,v,_,branch,submitted,same,vr,?_,diagnose_sound b a p q _ _ _ _ _ _ left right leq req k sibs unit⟩
  simp only [branch,vr,Option.bind_some]

theorem recovery_budget (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n Q : ℕ) (t : Tape n) (bounded : a.QueryBound Q) :
    let A := Q+38
    let B := A+38
    (recover b a base n t).QueryBound (((B+B)+(38+5*(n*(38+B))))+(A+(38+5*(38+A)))) := by
  let limit := ((Q+38+38+(Q+38+38))+(38+5*(n*(38+(Q+38+38)))))+((Q+38)+(38+5*(38+(Q+38))))
  change ((capture b a base n t).bind _).QueryBound (limit+0)
  exact (capture_budget b a base n Q t bounded).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)

theorem recovery_loss (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0<k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let A := Q+38
    PermutationVisits.mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧
      ¬Verified b a p ((recover b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (A+38)*AkitaTerminalCheckpointCoverage.capLoss (A+38) +
        (A+38)*loss n k) * PermutationVisits.mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  apply le_trans _ (AkitaTerminalNoncePair.checkpoint_loss b a base n k positive Q bounded room)
  apply PermutationVisits.mono
  rintro p _ t ⟨valid,failed⟩
  refine ⟨?_,fun ok => failed ?_⟩
  · rw [report_eq]
    simpa only [key,report,Option.isSome_map] using valid
  · rw [recover,OracleComp.run_bind]
    exact inspect_valid b a p _ (captured b a base n Q bounded t p ok)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileEvidence
