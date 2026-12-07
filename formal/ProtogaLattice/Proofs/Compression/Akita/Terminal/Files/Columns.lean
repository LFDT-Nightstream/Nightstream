import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Search
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.Experiment

/-!
# Matrix openings from the five coordinate forks of an accepted terminal suffix
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileColumns

open AkitaTerminalFileSearch AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalCheck
  AkitaTerminalReplay AkitaTerminalSuffixOracle AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalPool
  AkitaTerminalForkFamily AkitaTerminalPoolFields AkitaTerminalFork AkitaTerminalBinding AkitaTerminalObservedGroup
  AkitaTerminalPoolOracle RoK ProtogaLattice.Math

theorem direct_ok (pre : Predecessor) (p : Prepared) (budget : ℕ) (r s : Response) (ok : direct pre p budget r = some s) :
    ∃ A zs, loadMatrix budget = some A ∧ payload s.zPayload = some zs ∧ equations pre p A s zs := by
  unfold direct at ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨A,key,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨zs,read,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,checks,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  exact ⟨A,zs,key,read,guarded checks⟩

theorem submitted_equations (b : Boundary) (a : OracleRun (List UInt8)) (p : World) (x : State) (r : Response)
    (ok : (submit b a).run (PermQuery.answer p) = some (x,r)) :
    ∃ prep A zs, loadMatrix b.budget = some A ∧ payload r.zPayload = some zs ∧ equations b.entry.predecessor prep A r zs := by
  let entry := {b.entry with remaining := a.run (PermQuery.answer p)}
  change (a.bind _).run _ = _ at ok
  rw [OracleComp.run_bind] at ok
  change (oracleVerify entry b.runs b.offset b.budget).run _ = _ at ok
  cases parsed : preflight entry b.runs b.offset with
  | none => simp only [oracleVerify,parsed,OracleComp.run,reduceCtorEq] at ok
  | some pair =>
    obtain ⟨prep,h⟩ := pair
    rw [receipt_law _ _ _ _ _ _ _ parsed] at ok
    obtain ⟨resp,done,eqn⟩ := Option.map_eq_some_iff.mp ok
    cases eqn
    obtain ⟨_,_,next⟩ := Option.bind_eq_some_iff.mp done
    obtain ⟨s,_,valid⟩ := Option.bind_eq_some_iff.mp next
    exact ⟨prep,direct_ok _ _ _ _ _ valid⟩

theorem vector_entry {A B : Type*} {n : ℕ} (f : Fin n → B) (g : A → B) (v : Vector A n)
    (eqn : Vector.ofFn f = v.map g) (i : Fin n) : f i = g (v.get i) := by
  obtain ⟨j,bound⟩ := i
  have same := congrArg (fun vec : Vector B n => vec[j]) eqn
  simpa [Vector.get] using same

theorem response_challenges {h : History} {x : State} (w : GoodWorld h x) (b : Boundary) (a : OracleRun (List UInt8)) (r : Response)
    (ok : (submit b a).run (PermQuery.answer w.val) = some (x,r)) (i : Fin 5) : r.challenges i = ring ((tuple w).get i) := by
  have reported : report ((submit b a).run (PermQuery.answer w.val)) = some (x,Vector.ofFn r.challenges) := by rw [ok]; rfl
  have read := (authenticated_file _ _ _ _ reported).2
  have draw : AkitaTerminalPoolReplay.reader w.val (fun s => List.ofFn s.1) x = some ((tuple w).map ring) := by
    have pass : (work (tape w.val x))[0].toNat%8 = 0 := w.property.2.2.1
    rw [AkitaTerminalPoolReplay.ideal,ite_eq_left pass]
    exact (tuple_iff w _).mp rfl
  exact vector_entry r.challenges ring (tuple w) (Option.some.inj (read.symm.trans draw)) i

attribute [local irreducible] negaChallenges AkitaRecursiveGroups.candidate

theorem symbol_member (c : Choice) : RqC.toRq (ring c) ∈ negaChallenges Params.v1Modulus 64 2 :=
  AkitaTerminalChallengeBounds.dense_member .selective64 c.val.val (AkitaSharedPool.value c) (parsed c)

attribute [local irreducible] ring

theorem unit_difference (c d : Choice) (diff : c ≠ d) : IsUnit (RqC.toRq (ring c-ring d)) := by
  rw [RqC.toRq_sub]
  apply Params.nega64_isUnit (sub_ne_zero.mpr (fun eqn => diff (ring_injective (RqC.toRq_injective eqn))))
  exact negaInfNorm_sub_le_of_mem (a := 2) (symbol_member c) (symbol_member d)

def Opens (pre : Predecessor) (A : Matrix) (r s : Response) (xs ys : List ℤ) (k : Fin 5) : Prop :=
  collision (tBytes pre A r (ringZ xs)) (tBytes pre A s (ringZ ys)) ∨
  ∀ i, matVec A (source (r.challenges k - s.challenges k) (ringZ xs) (ringZ ys)) i = fullT pre A r (ringZ xs) i k

theorem fork_column (pre : Predecessor) (p q : Prepared) (A : Matrix) (r s : Response) (xs ys : List ℤ) (k : Fin 5)
    (left : equations pre p A r xs) (right : equations pre q A s ys)
    (siblings : ∀ j, j ≠ k → r.challenges j = s.challenges j) (unit : IsUnit (RqC.toRq (r.challenges k-s.challenges k))) :
    Opens pre A r s xs ys k := by
  obtain ⟨_,_,lx,_,ld,_⟩ := left
  obtain ⟨_,_,ry,_,rd,_⟩ := right
  by_cases equal : tBytes pre A r (ringZ xs) = tBytes pre A s (ringZ ys)
  · right
    intro i
    have link : fullT pre A r (ringZ xs) i = fullT pre A s (ringZ ys) i := by
      unfold fullT
      rw [congrFun (row_bytes_injective equal) i]
    apply fork_linear _ _ _ _ _ _ k siblings unit ((fold_last ..).trans (lx i))
    change (∑ j, s.challenges j * fullT pre A r (ringZ xs) i j) = _
    rw [link]
    exact (fold_last ..).trans (ry i)
  · exact Or.inl ⟨equal,ld.trans rd.symm⟩

def Columns (b : Boundary) (a : OracleRun (List UInt8)) (p : World) (out : Option Answers) : Prop :=
  ∃ x r A xs fields, (submit b a).run (PermQuery.answer p) = some (x,r) ∧ loadMatrix b.budget = some A ∧
    payload r.zPayload = some xs ∧ out = some fields ∧ ∀ k, ∃ (word : Choice) (q : World) (s : Response) (ys : List ℤ),
      fields k = some word.val ∧ (submit b a).run (PermQuery.answer q) = some (x,s) ∧
      s.challenges k = ring word ∧ payload s.zPayload = some ys ∧ Opens b.entry.predecessor A r s xs ys k

def Pairs (b : Boundary) (a : OracleRun (List UInt8)) (p : World) (out : Option Answers) : Prop :=
  ∃ x r fields, (submit b a).run (PermQuery.answer p) = some (x,r) ∧ out=some fields ∧
    ∀ k, ∃ (word : Choice) (q : World) (s : Response), fields k=some word.val ∧
      (submit b a).run (PermQuery.answer q)=some (x,s) ∧ s.challenges k=ring word ∧
      (∀ j, j ≠ k → r.challenges j=s.challenges j) ∧ IsUnit (RqC.toRq (r.challenges k-s.challenges k))

theorem certified_pairs (b : Boundary) (a : OracleRun (List UInt8)) (p : World) (out : Option Answers)
    (cert : Certified b a p out) : Pairs b a p out := by
  obtain ⟨x,site,w,fields,selected,rfl,output,all⟩ := cert
  have valid := (at_site key (runFile b a) [] w.val (by simp [Agrees]) x site selected).1
  rw [report_eq] at valid
  cases original : (submit b a).run (PermQuery.answer w.val) with
  | none => simp [original,key,report] at valid
  | some pair =>
    obtain ⟨y,r⟩ := pair
    have same : y=x := by simpa [original,key,report] using valid
    subst y
    refine ⟨x,r,fields,original,output,fun k => ?_⟩
    obtain ⟨alt,s,word,diff,sibs,accepted⟩ := all k
    have lc := response_challenges w b a r original
    have rc := response_challenges alt b a s accepted
    refine ⟨(tuple alt).get k,alt.val,s,word,accepted,rc k,?_,?_⟩
    · intro j different
      obtain ⟨i,rfl⟩ := Fin.exists_succAbove_eq different
      rw [lc,rc,sibs i]
    · rw [lc,rc]
      exact unit_difference _ _ (Ne.symm diff)

theorem certified_columns (b : Boundary) (a : OracleRun (List UInt8)) (p : World) (out : Option Answers)
    (cert : Certified b a p out) : Columns b a p out := by
  obtain ⟨x,r,fields,original,output,pairs⟩ := certified_pairs b a p out cert
  obtain ⟨prep,A,xs,ka,read,leq⟩ := submitted_equations _ _ _ _ _ original
  refine ⟨x,r,A,xs,fields,original,ka,read,output,fun k => ?_⟩
  obtain ⟨word,q,s,result,accepted,chosen,sibs,unit⟩ := pairs k
  obtain ⟨other,B,ys,kb,yr,req⟩ := submitted_equations _ _ _ _ _ accepted
  cases Option.some.inj (kb.symm.trans ka)
  exact ⟨word,q,s,ys,result,accepted,chosen,yr,fork_column _ _ _ _ _ _ _ _ k leq req sibs unit⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileColumns
