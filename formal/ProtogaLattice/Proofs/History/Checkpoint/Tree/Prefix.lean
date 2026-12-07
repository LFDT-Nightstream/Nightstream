import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Causal

/-! # Common sum-check round polynomials on an ordered tree of byte-oracle forks -/

namespace ProtogaLattice.Exec.IVC.CheckpointTreePrefix

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointSupport HistoryByteSubmission HistoryJointOracle HistoryAddressResume
open CheckpointRoundTree (Tree Schedule root)
open CheckpointFoldTree (Certified first)
open CheckpointTreeRows (rootFile)
open CheckpointRoundCausal (ch polynomial)
open CheckpointDistinct (Three)
open CheckpointFinalEntry (Words)
open OracleComp

variable (a : Application) (seed : List UInt8)

def Branch : Schedule → Type
  | [] => Unit
  | _::ss => Bool × Branch ss

noncomputable def leaf (H : Oracle) : (ss : Schedule) → Tree (Three (Submission a seed)) ss → Branch ss → Oracle × File a seed
  | [],p,_ => (H,(first p).1)
  | s::ss,(l,y,r),(right,b) =>
    if right then leaf (CheckpointReportFork.replace H (CheckpointRound.addr a seed (rootFile a seed ss l) s.1) y) ss r b
    else leaf H ss l b

def Occurs : (ss : Schedule) → Tree (Three (Submission a seed)) ss → File a seed → Prop
  | [],p,g => (first p).1 = g
  | _::ss,(l,_,r),g => Occurs ss l g ∨ Occurs ss r g

theorem root_occurs (ss : Schedule) (tr : Tree (Three (Submission a seed)) ss) :
    Occurs a seed ss tr (rootFile a seed ss tr) := by
  induction ss with
  | nil => rfl
  | cons s ss ih => exact Or.inl (ih tr.1)

def Collision (ss : Schedule) (tr : Tree (Three (Submission a seed)) ss) : Prop :=
  let f := rootFile a seed ss tr
  ∃ g, Occurs a seed ss tr g ∧ f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running

theorem left_collision (s : Fin 25 × ℕ) (ss : Schedule) (l r : Tree (Three (Submission a seed)) ss) (y : CheckpointGamma.E)
    (h : Collision a seed ss l) : Collision a seed (s::ss) (l,y,r) := by
  obtain ⟨g,m,ne,d⟩ := h
  exact ⟨g,Or.inl m,ne,d⟩

theorem right_collision (s : Fin 25 × ℕ) (ss : Schedule) (l r : Tree (Three (Submission a seed)) ss) (y : CheckpointGamma.E)
    (dg : (a.lane seed).xof.digest (rootFile a seed ss l).running = (a.lane seed).xof.digest (rootFile a seed ss r).running)
    (h : Collision a seed ss r) : Collision a seed (s::ss) (l,y,r) := by
  obtain ⟨g,m,ne,d⟩ := h
  by_cases same : (rootFile a seed ss l).running = (rootFile a seed ss r).running
  · exact ⟨g,Or.inr m,same ▸ ne,dg.trans d⟩
  · exact ⟨_,Or.inr (root_occurs a seed ss r),same,dg⟩

def Agrees (k : Fin 25) (H G : Oracle) (f g : File a seed) : Prop :=
  f.running = g.running ∧ (ch a seed H f).α = (ch a seed G g).α ∧
    (ch a seed H f).βlo = (ch a seed G g).βlo ∧ (ch a seed H f).γ = (ch a seed G g).γ ∧
    (∀ i ≤ k, polynomial a seed H f i = polynomial a seed G g i) ∧ (∀ i ≤ k, (ch a seed H f).ρ i = (ch a seed G g).ρ i)

theorem inherited (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (k : Fin 25) (H : Oracle)
    (ss : Schedule) (tr : Tree (Three (Submission a seed)) ss) (b : Branch ss)
    (later : ∀ s ∈ ss, k < s.1) (cert : Certified a seed id A H n xs ys ss tr) :
    let f := rootFile a seed ss tr
    let z := leaf a seed H ss tr b
    Collision a seed ss tr ∨
      Agrees a seed k H z.1 f z.2 := by
  induction ss generalizing H with
  | nil => exact Or.inr ⟨rfl,rfl,rfl,rfl,fun _ _ => rfl,fun _ _ => rfl⟩
  | cons s ss ih =>
    rcases tr with ⟨l,y,r⟩
    rcases b with ⟨right,b⟩
    obtain ⟨lc,rc,compat⟩ := cert
    have next := fun t ht => later t (List.mem_cons_of_mem s ht)
    cases right with
    | false => exact (ih H l b next lc).imp_left (left_collision a seed s ss l r y)
    | true =>
      let f := rootFile a seed ss l
      let g := rootFile a seed ss r
      let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed f s.1) y
      have cap := (CheckpointTreeRows.readback a seed H A n xs ys ss l lc).2.1
      have cap' := (CheckpointTreeRows.readback a seed G A n xs ys ss r rc).2.1
      have eq := (CheckpointRound.compatible a seed g f s.1 compat.1).1
      have digest := (CheckpointGammaFork.same_inputs a seed f g eq.symm cap cap').2.2
      by_cases same : f.running = g.running
      · rcases ih G r b next rc with col | agree
        · exact Or.inl (right_collision a seed s ss l r y digest col)
        · obtain ⟨alpha,beta,gamma,polys⟩ := CheckpointRoundCausal.fork_prefix a seed H f g s.1 y compat cap cap' same
          obtain ⟨run,al,be,ga,ps,cs⟩ := agree
          have lt := later s (by simp)
          exact Or.inr ⟨same.trans run,alpha.trans al,beta.trans be,gamma.trans ga,
            fun i hi => (polys i (hi.trans lt.le)).trans (ps i hi),
            fun i hi => (compat.2.2.1 i (lt_of_le_of_lt hi lt)).trans (cs i hi)⟩
      · exact Or.inl ⟨g,Or.inr (root_occurs a seed ss r),same,digest⟩

theorem across (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle)
    (s : Fin 25 × ℕ) (ss : Schedule)
    (l r : Tree (Three (Submission a seed)) ss) (y : CheckpointGamma.E) (b c : Branch ss)
    (later : ∀ t ∈ ss, s.1 < t.1)
    (cert : Certified a seed id A H n xs ys (s::ss) (l,y,r)) :
    let f := rootFile a seed ss l
    let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed f s.1) y
    let p := leaf a seed H ss l b
    let q := leaf a seed G ss r c
    Collision a seed (s::ss) (l,y,r) ∨
      (p.2.running = q.2.running ∧ (ch a seed p.1 p.2).α = (ch a seed q.1 q.2).α ∧
       (ch a seed p.1 p.2).βlo = (ch a seed q.1 q.2).βlo ∧ (ch a seed p.1 p.2).γ = (ch a seed q.1 q.2).γ ∧
       (∀ i ≤ s.1, polynomial a seed p.1 p.2 i = polynomial a seed q.1 q.2 i) ∧
       (∀ i < s.1, (ch a seed p.1 p.2).ρ i = (ch a seed q.1 q.2).ρ i) ∧
       (ch a seed p.1 p.2).ρ s.1 ≠ (ch a seed q.1 q.2).ρ s.1) := by
  intro f G p q
  obtain ⟨lc,rc,compat⟩ := cert
  let g := rootFile a seed ss r
  have cap := (CheckpointTreeRows.readback a seed H A n xs ys ss l lc).2.1
  have cap' := (CheckpointTreeRows.readback a seed G A n xs ys ss r rc).2.1
  have eq := (CheckpointRound.compatible a seed g f s.1 compat.1).1
  have digest := (CheckpointGammaFork.same_inputs a seed f g eq.symm cap cap').2.2
  by_cases same : f.running = g.running
  · rcases inherited a seed A n xs ys s.1 H ss l b later lc with col | left
    · exact Or.inl (left_collision a seed s ss l r y col)
    rcases inherited a seed A n xs ys s.1 G ss r c later rc with col | right
    · exact Or.inl (right_collision a seed s ss l r y digest col)
    obtain ⟨ar,br,gr,pr⟩ := CheckpointRoundCausal.fork_prefix a seed H f g s.1 y compat cap cap' same
    obtain ⟨ls,la,lb,lg,lp,lr⟩ := left
    obtain ⟨rs,ra,rb,rg,rp,rr⟩ := right
    exact Or.inr ⟨ls.symm.trans (same.trans rs),la.symm.trans (ar.trans ra),lb.symm.trans (br.trans rb),
      lg.symm.trans (gr.trans rg),fun i hi => (lp i hi).symm.trans ((pr i hi).trans (rp i hi)),
      fun i hi => (lr i hi.le).symm.trans ((compat.2.2.1 i hi).trans (rr i hi.le)),
      fun h => compat.2.2.2.1 ((lr _ le_rfl).trans (h.trans (rr _ le_rfl).symm))⟩
  · exact Or.inl ⟨g,Or.inr (root_occurs a seed ss r),same,digest⟩

def SamePrefix (i : Fin 25) (p q : Oracle × File a seed) : Prop :=
  ∀ j < i, (ch a seed p.1 p.2).ρ j = (ch a seed q.1 q.2).ρ j

def Consistent (b c : Oracle × File a seed) : Prop :=
  ∀ i, SamePrefix a seed i b c → polynomial a seed b.1 b.2 i = polynomial a seed c.1 c.2 i

theorem pair (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle) (ss : Schedule)
    (tr : Tree (Three (Submission a seed)) ss) (b c : Branch ss)
    (ordered : ss.Pairwise (fun x y => x.1 < y.1)) (cert : Certified a seed id A H n xs ys ss tr) :
    Collision a seed ss tr ∨
      Consistent a seed (leaf a seed H ss tr b) (leaf a seed H ss tr c) := by
  induction ss generalizing H with
  | nil => exact Or.inr fun _ _ => rfl
  | cons s ss ih =>
    rcases tr with ⟨l,y,r⟩
    rcases b with ⟨b,bs⟩
    rcases c with ⟨c,cs⟩
    obtain ⟨later,order⟩ := List.pairwise_cons.mp ordered
    obtain ⟨lc,rc,compat⟩ := cert
    let f := rootFile a seed ss l
    let g := rootFile a seed ss r
    let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed f s.1) y
    have cross (bs cs : Branch ss) := across a seed A n xs ys H s ss l r y bs cs later ⟨lc,rc,compat⟩
    have both (bs cs : Branch ss) :
        Collision a seed (s::ss) (l,y,r) ∨
          Consistent a seed (leaf a seed H ss l bs) (leaf a seed G ss r cs) := by
      rcases cross bs cs with col | ⟨_,_,_,_,polys,_,ne⟩
      · exact Or.inl col
      right
      intro i pre
      rcases le_or_gt i s.1 with hi | hi
      · exact polys i hi
      · exact (ne (pre s.1 hi)).elim
    cases b <;> cases c
    · exact (ih H l bs cs order lc).imp_left (left_collision a seed s ss l r y)
    · exact both bs cs
    · exact (both cs bs).imp_right fun eq i pre => (eq i fun j hj => (pre j hj).symm).symm
    · rcases ih G r bs cs order rc with col | ok
      · have cap := (CheckpointTreeRows.readback a seed H A n xs ys ss l lc).2.1
        have cap' := (CheckpointTreeRows.readback a seed G A n xs ys ss r rc).2.1
        have eq := (CheckpointRound.compatible a seed g f s.1 compat.1).1
        have dg := (CheckpointGammaFork.same_inputs a seed f g eq.symm cap cap').2.2
        exact Or.inl (right_collision a seed s ss l r y dg col)
      · exact Or.inr ok

theorem causal (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle) (ss : Schedule)
    (cs : CheckpointRoundTree.Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (ordered : ss.Pairwise (fun x y => x.1 < y.1))
    (hit : evalWithAnswerFn (answer H) (CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr) :
    Collision a seed ss tr ∨
      ∀ b c : Branch ss, Consistent a seed (leaf a seed H ss tr b) (leaf a seed H ss tr c) := by
  by_cases col : Collision a seed ss tr
  · exact Or.inl col
  · exact Or.inr fun b c => (pair a seed A n xs ys H ss tr b c ordered (CheckpointFoldTree.certified a seed id A H n xs ys ss cs tr hit)).resolve_left col

theorem messages (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle) (ss : Schedule)
    (cs : CheckpointRoundTree.Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (ordered : ss.Pairwise (fun x y => x.1 < y.1))
    (hit : evalWithAnswerFn (answer H) (CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr) :
    Collision a seed ss tr ∨
      ∃ msg : (i : Fin 25) → (Fin i.val → CheckpointGamma.E) → Polynomial CheckpointGamma.E,
        ∀ (b : Branch ss) (i : Fin 25), let z := leaf a seed H ss tr b
          msg i (Fin.take i i.isLt.le (ch a seed z.1 z.2).ρ) = polynomial a seed z.1 z.2 i := by
  rcases causal a seed A n xs ys H ss cs tr ordered hit with col | consistent
  · exact Or.inl col
  right
  let pre (i : Fin 25) (b : Branch ss) := let z := leaf a seed H ss tr b
    Fin.take i i.isLt.le (ch a seed z.1 z.2).ρ
  let poly (i : Fin 25) (b : Branch ss) := let z := leaf a seed H ss tr b
    polynomial a seed z.1 z.2 i
  have factor (i : Fin 25) : Function.FactorsThrough (poly i) (pre i) := by
    intro b c eq
    apply consistent b c i
    intro j hj
    exact congrFun eq ⟨j.val,hj⟩
  exact ⟨fun i => Function.extend (pre i) (poly i) (fun _ => 0),
    fun b i => (factor i).extend_apply (fun _ => 0) b⟩

end ProtogaLattice.Exec.IVC.CheckpointTreePrefix
