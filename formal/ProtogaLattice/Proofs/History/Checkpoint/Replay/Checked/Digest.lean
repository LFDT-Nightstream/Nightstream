import ProtogaLattice.Proofs.History.Checkpoint.Replay.ComputeTrace
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Projection

/-! # Equal-commitment discrepancies reported by the capped byte verifier -/

namespace ProtogaLattice.Exec.IVC.CheckpointCheckedDigest
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation CheckpointChainOrigin CheckpointPresetReturn
  CheckpointRoundOrder CheckpointSetupProjection CheckpointTargetCheck Kind14History RoK PermQuery Finset
open scoped Classical BigOperators
attribute [local irreducible] Params.v1Modulus
local notation "Q" => Params.v1Modulus

abbrev Producer := RoK.OracleComp (PermQuery Block) Block (List Bool)

noncomputable def program (z : Seed) (A : Producer) (allowance : ℕ) :=
  A.bind fun bs => (CheckpointSetupFold.bytesCheck z allowance bs).mapQuery (Sum.inl : Block → PermQuery Block)

def Compared (relation : Equiv.Perm Block → FramedStateHash.Running → FramedStateHash.Running → Prop)
    (z : Seed) (bs : List Bool) (p : Equiv.Perm Block) (allowance : ℕ) : Prop :=
  (CheckpointSetupFold.bytesCheck z allowance bs).run p = true ∧
    ∃ (a : Application) (f : FoldClaim (KeyInput.mk z a).lane.types) (v : FramedStateHash.Running),
      read z bs = some ⟨⟨z,a⟩,f⟩ ∧
      evalWithAnswerFn (answers p) (CheckpointSetupFold.compute ⟨z,a⟩ f) = some v ∧ relation p f.folded v

abbrev EqualCommitmentHit := Compared (fun _ u v => u.cm = v.cm)
abbrev UnequalCommitmentHit := Compared (fun _ u v => u.cm ≠ v.cm)

private theorem covered (relation : Equiv.Perm Block → FramedStateHash.Running → FramedStateHash.Running → Prop)
    (h : History) (z : Seed) (A : Producer) (p : Equiv.Perm Block) (allowance : ℕ)
    (hit : Compared relation z (A.run (answer p)) p allowance) :
    CheckpointDigestProjection.AccumulatorDifference relation h z (program z A allowance) p := by
  let bs := A.run (answer p)
  obtain ⟨passed,a,f,v,parsed,out,cm⟩ := hit
  obtain ⟨k,g,w,decoded,returned,ne,eq,cover⟩ := CheckpointComputeTrace.bytes_coverage z bs p allowance passed
  rw [parsed] at decoded
  cases decoded
  rw [out] at returned
  cases returned
  have recorded (e : Block × Block) (seen : e ∈ (CheckpointSetupFold.bytesCheck z allowance bs).trace p) :
      e ∈ known h ((program z A allowance).trace (answer p)) := by
    apply mem_known.mpr
    refine .inr ⟨(.inl e.1,e.2),?_,rfl⟩
    rw [program,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_mapQuery]
    exact List.mem_append_right _ (List.mem_map.mpr ⟨e,seen,rfl⟩)
  simp only [List.mem_append] at cover
  exact ⟨a,fun e he => recorded e (cover e (.inl (.inl (.inl he)))),f,
    fun e he => recorded e (cover e (.inl (.inl (.inr he)))),v,out,
    fun e he => recorded e (cover e (.inl (.inr he))),fun e he => recorded e (cover e (.inr he)),eq,cm,ne⟩

theorem rate (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → Producer) (queries allowance : ℕ) (budget : ∀ z, (A z).QueryBound queries)
    (room : (dom h).card + (queries + (allowance + 330)) < Q^16) :
    let n := queries + (allowance + 330)
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ EqualCommitmentHit z ((A z).run (answer p)) p allowance} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 2 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^2)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n := by
  have calls z : (program z (A z) allowance).QueryBound (queries + (allowance + 330)) :=
    (budget z).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun bs _ => (CheckpointSetupFold.bytes_calls z allowance bs).mapQuery Sum.inl
  refine le_trans ?_ (CheckpointDigestProjection.equal_cm_rate h ref consistent _ _ calls room)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,hit⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,agree,covered _ h z (A z) p allowance hit⟩

private theorem parsed_seed (z : Seed) (bs : List Bool) (k : KeyInput) (f : FoldClaim k.lane.types)
    (got : read z bs = some ⟨k,f⟩) : k.seed = z := by
  unfold CheckpointTargetCheck.read at got
  simp only [bind,Option.bind_eq_some_iff] at got
  obtain ⟨header,_,v,_,s,_,r,_,eq⟩ := got
  cases eq
  rfl

private theorem comparison_partition (relation : Equiv.Perm Block → FramedStateHash.Running → FramedStateHash.Running → Prop) (z : Seed) (bs : List Bool) (p : Equiv.Perm Block) (allowance : ℕ) :
    (CheckpointSetupFold.bytesCheck z allowance bs).run p = true ↔
      Compared relation z bs p allowance ∨ Compared (fun p u v => ¬relation p u v) z bs p allowance := by
  constructor
  · intro hit
    obtain ⟨⟨s,a⟩,f,v,parse,out,_⟩ := CheckpointComputeTrace.bytes_coverage z bs p allowance hit
    have same : s = z := parsed_seed z bs _ f parse
    subst s
    by_cases h : relation p f.folded v
    · exact .inl ⟨hit,a,f,v,parse,out,h⟩
    · exact .inr ⟨hit,a,f,v,parse,out,h⟩
  · exact fun either => either.elim And.left And.left

theorem partition (z : Seed) (bs : List Bool) (p : Equiv.Perm Block) (allowance : ℕ) :
    (CheckpointSetupFold.bytesCheck z allowance bs).run p = true ↔
      EqualCommitmentHit z bs p allowance ∨ UnequalCommitmentHit z bs p allowance :=
  comparison_partition _ z bs p allowance

noncomputable def reportMass (h : History) (event : Seed → Equiv.Perm Block → Prop) : ℚ :=
  𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ event z p} : ℚ) / #{p : Equiv.Perm Block | Agrees p h}

theorem no_join_rate (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → Producer) (queries allowance : ℕ) (budget : ∀ z, (A z).QueryBound queries)
    (room : (dom h).card + (queries + (allowance + 330)) < Q^16) :
    let n := queries + (allowance + 330)
    let P := (dom h).card
    let M := Fintype.card Block
    reportMass h (fun z p => Compared (fun p u v => ¬CheckpointDigestProjection.JoinedDigests h p u v) z ((A z).run (answer p)) p allowance) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n := by
  have calls z : (program z (A z) allowance).QueryBound (queries + (allowance + 330)) :=
    (budget z).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun bs _ => (CheckpointSetupFold.bytes_calls z allowance bs).mapQuery Sum.inl
  refine le_trans ?_ (CheckpointDigestProjection.no_join_rate h ref consistent _ _ calls room)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,hit⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,agree,covered _ h z (A z) p allowance hit⟩

attribute [local irreducible] CheckpointSetupFold.bytesCheck CheckpointSetupFold.compute CheckpointTargetCheck.read
private theorem comparison_mass (relation : Equiv.Perm Block → FramedStateHash.Running → FramedStateHash.Running → Prop) (h : History) (A : Seed → Producer) (allowance : ℕ) :
    let bs := fun z (p : Equiv.Perm Block) => (A z).run (answer p)
    let mass := fun (event : Seed → Equiv.Perm Block → Prop) =>
      𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ event z p} : ℚ) / #{p : Equiv.Perm Block | Agrees p h}
    mass (fun z p => (CheckpointSetupFold.bytesCheck z allowance (bs z p)).run p = true) =
      mass (fun z p => Compared relation z (bs z p) p allowance) +
      mass (fun z p => Compared (fun p u v => ¬relation p u v) z (bs z p) p allowance) := by
  intro bs mass
  unfold mass
  rw [← expect_add_distrib]
  apply expect_congr rfl
  intro z _
  rw [← add_div,← Nat.cast_add]
  apply congrArg (fun n : ℕ => (n : ℚ) / #{p : Equiv.Perm Block | Agrees p h})
  let left := fun p => Compared relation z (bs z p) p allowance
  let right := fun p => Compared (fun p u v => ¬relation p u v) z (bs z p) p allowance
  have dis : Disjoint (univ.filter fun p => Agrees p h ∧ left p) (univ.filter fun p => Agrees p h ∧ right p) := by
    apply disjoint_left.mpr
    intro p l r
    obtain ⟨_,_,a,f,v,parse,out,eq⟩ := (mem_filter.mp l).2
    obtain ⟨_,_,b,g,w,parse',out',ne⟩ := (mem_filter.mp r).2
    rw [parse] at parse'
    cases parse'
    rw [out] at out'
    cases out'
    exact ne eq
  rw [← card_union_of_disjoint dis]
  apply congrArg Finset.card
  ext p
  simp only [mem_filter,mem_univ,true_and,mem_union,left,right,comparison_partition relation,and_or_left]

theorem mass_split (h : History) (A : Seed → Producer) (allowance : ℕ) :
    let bs := fun z (p : Equiv.Perm Block) => (A z).run (answer p)
    let mass := fun (event : Seed → Equiv.Perm Block → Prop) =>
      𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ event z p} : ℚ) / #{p : Equiv.Perm Block | Agrees p h}
    mass (fun z p => (CheckpointSetupFold.bytesCheck z allowance (bs z p)).run p = true) =
      mass (fun z p => EqualCommitmentHit z (bs z p) p allowance) +
      mass (fun z p => UnequalCommitmentHit z (bs z p) p allowance) :=
  comparison_mass _ h A allowance

def UsedMerge (h : History) (p : Equiv.Perm Block) (u v : FramedStateHash.Running) : Prop :=
  ∃ y ∈ (digest v).trace p, y ∈ h ∧ ∃ x ∈ (digest u).trace p,
    x ∈ h ∧ x.2.2 = y.2.2 ∧ x ≠ y

attribute [local irreducible] Compared CheckpointDigestProjection.JoinedDigests in
theorem join_rate (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → Producer) (queries allowance : ℕ) (budget : ∀ z, (A z).QueryBound queries)
    (room : (dom h).card + (queries + (allowance + 330)) < Q^16) :
    let n := queries + (allowance + 330)
    let P := (dom h).card
    let M := Fintype.card Block
    reportMass h (fun z p => (CheckpointSetupFold.bytesCheck z allowance ((A z).run (answer p))).run p = true) ≤
      reportMass h (fun z p => Compared (CheckpointDigestProjection.JoinedDigests h) z ((A z).run (answer p)) p allowance) +
      (((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n) := by
  intro n P M
  have split := comparison_mass (CheckpointDigestProjection.JoinedDigests h) h A allowance
  change reportMass h _ = reportMass h _ + reportMass h _ at split
  rw [split]
  dsimp only [n,P,M]
  exact add_le_add_right (no_join_rate h ref consistent A queries allowance budget room) _

theorem accepted_rate (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → Producer) (queries allowance : ℕ) (budget : ∀ z, (A z).QueryBound queries)
    (room : (dom h).card + (queries + (allowance + 330)) < Q^16) :
    let n := queries + (allowance + 330)
    let P := (dom h).card
    let M := Fintype.card Block
    reportMass h (fun z p => (CheckpointSetupFold.bytesCheck z allowance ((A z).run (answer p))).run p = true) ≤
      reportMass h (fun z p => Compared (UsedMerge h) z ((A z).run (answer p)) p allowance) +
      (((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n) := by
  intro n P M
  dsimp only [n,P,M]
  refine (join_rate h ref consistent A queries allowance budget room).trans (add_le_add_left ?_ _)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,hit,a,f,v,parse,out,join⟩ := (mem_filter.mp hp).2
  obtain ⟨l,r,x,y,c,L,R,_,ne,cap,lm,rm,_⟩ := join
  refine mem_filter.mpr ⟨mem_univ _,agree,hit,a,f,v,parse,out,y,?_,rm _ (by simp),x,?_,lm _ (by simp),cap,ne⟩
  · rw [R]; exact List.mem_append_right _ List.mem_cons_self
  · rw [L]; exact List.mem_append_right _ List.mem_cons_self

end ProtogaLattice.Exec.IVC.CheckpointCheckedDigest
