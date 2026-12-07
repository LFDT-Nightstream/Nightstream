import ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Preset

/-! # Shared suffix of two recorded accumulator digest traces -/

namespace ProtogaLattice.Exec.IVC.CheckpointSharedDigest
open CheckpointPermutation CheckpointChainOrigin CheckpointPresetReturn RoK PermQuery Finset
open scoped Classical
attribute [local irreducible] Params.v1Modulus

private def Shared (preset left right : History) : Prop :=
  ∃ common l r : History, left = common ++ l ∧ right = common ++ r ∧
    (∀ e ∈ l, e ∈ preset) ∧ (∀ e ∈ r, e ∈ preset)

private theorem recorded {roots : Finset Capacity} {h : History} {s : Block} {ch : History}
    (chain : BTChain roots h s ch) : ∀ e ∈ ch, e ∈ h := by
  induction ch generalizing s with
  | nil => simp
  | cons x ch ih =>
    intro e he
    exact (List.mem_cons.mp he).elim (fun eq => eq ▸ chain.1) (ih chain.2.2 e)

private def UniqueOutside (roots : Finset Capacity) (preset h : History) :=
  ∀ s l r, BTChain roots h s l → BTChain roots h s r → Shared preset l r

private theorem preserve (p : Equiv.Perm Block) (roots : Finset Capacity) (preset h : History)
    (tr : Trace) (agree : Agrees p h) (valid : ∀ e ∈ tr, e.2 = answer p e.1)
    (old : UniqueOutside roots preset h) (safe : ¬ TraceEscapes (capEsc roots) h tr) :
    UniqueOutside roots preset (known h tr) := by
  induction tr generalizing h with
  | nil => exact old
  | cons head tr ih =>
    obtain ⟨t,u⟩ := head
    have eq := valid (t,u) (by simp)
    change u = answer p t at eq
    subst u
    apply ih _ (agrees_reveal_cons.mpr ⟨agree,rfl⟩) (fun e he => valid e (by simp [he]))
    · intro s l r left right
      by_cases hk : Known h t
      · have prior := reveal_mem_of_known agree hk
        have sub : ∀ e ∈ reveal t (answer p t) :: h, e ∈ h :=
          fun e he => (List.mem_cons.mp he).elim (fun eq => eq ▸ prior) id
        exact old s l r (btChain_mono sub left) (btChain_mono sub right)
      · have apart : (answer p t).2 ∉ knownCaps roots h t := fun hm =>
          safe (Or.inl ⟨hk,by simpa [capEsc] using hm⟩)
        obtain ⟨hr,hs,hp⟩ := not_mem_knownCaps agree apart
        cases t with
        | inr y => exact old s l r (btChain_cons_newIn hr hs hp left) (btChain_cons_newIn hr hs hp right)
        | inl x =>
          have L := btChain_cons_newOut hr hs.symm hp left
          have R := btChain_cons_newOut hr hs.symm hp right
          by_cases ends : s.2 = (p x).2
          · obtain ⟨l',rfl,hl⟩ := L.2 ends
            obtain ⟨r',rfl,hr⟩ := R.2 ends
            obtain ⟨common,l,r,el,er,ol,orr⟩ := old x l' r' hl hr
            exact ⟨(x,p x)::common,l,r,by rw [el]; rfl,by rw [er]; rfl,ol,orr⟩
          · exact old s l r (L.1 ends) (R.1 ends)
    · exact fun bad => safe (Or.inr bad)

theorem same_terminal {α : Type} (h : History) (p : Equiv.Perm Block) (agree : Agrees p h)
    (roots : Finset Capacity) (A : RoK.OracleComp (PermQuery Block) Block α)
    (safe : ¬ PermEscapes (capEsc roots) A h p) (root : Capacity) (included : root ∈ roots)
    (ops ops' : List (SpongeOp (Fin Params.v1Modulus))) :
    let prog := RoK.Duplex.run (r := 12) root ops
    let prog' := RoK.Duplex.run (r := 12) root ops'
    let table := known h (A.trace (answer p))
    (∀ e ∈ prog.trace p, e ∈ table) → (∀ e ∈ prog'.trace p, e ∈ table) →
    (prog.run p).1.block = (prog'.run p).1.block →
    ∃ l r common : History, prog.trace p = l ++ common ∧ prog'.trace p = r ++ common ∧
      (∀ e ∈ l, e ∈ h) ∧ (∀ e ∈ r, e ∈ h) := by
  intro prog prog' table logged logged' terminal
  have orig : UniqueOutside roots h h := fun s l r hl hr => ⟨[],l,r,rfl,rfl,recorded hl,recorded hr⟩
  have uni := preserve p roots h h _ agree (fun _ he => RoK.OracleComp.eq_of_mem_trace he) orig
    ((permEscapes_iff_traceEscapes ..).not.mp safe)
  have l := RoK.Duplex.btChain_follows (ch₀ := []) (RoK.Duplex.follows_run (r := 12) p root ops) logged included
  have r := RoK.Duplex.btChain_follows (ch₀ := []) (RoK.Duplex.follows_run (r := 12) p root ops') logged' included
  change BTChain roots table (prog.run p).1.block _ at l
  rw [terminal] at l
  obtain ⟨common,L,R,el,er,hl,hr⟩ := uni _ _ _ l r
  exact ⟨L.reverse,R.reverse,common.reverse,by simpa using congrArg List.reverse el,
    by simpa using congrArg List.reverse er,fun e he => hl e (List.mem_reverse.mp he),
    fun e he => hr e (List.mem_reverse.mp he)⟩
open AdaptiveFoldGame CheckpointTargetCheck CheckpointTargetTrace CheckpointDigestPreset
local notation "root" => Exec.Duplex.rootOf HashDomain.accumulator.tag
local notation "Q" => Params.v1Modulus
def terminal (p : Equiv.Perm Block) (u : FramedStateHash.Running) :=
  ((RoK.Duplex.run root (operations u)).run p).1.block

def NoPresetMerge (preset left right : History) : Prop :=
  ∀ y ∈ right, y ∈ preset → ∀ x ∈ left, x ∈ preset → x.2.2 = y.2.2 → x = y

private def Joined (h l r : History) : Prop :=
  ∃ (common : History) (x y : Block × Block) (xs ys : History),
    l = common ++ x::xs ∧ r = common ++ y::ys ∧ x ≠ y ∧ x.2.2 = y.2.2 ∧
    (∀ e ∈ x::xs, e ∈ h) ∧ (∀ e ∈ y::ys, e ∈ h)

private theorem prepend {h l r : History} (e : Block × Block) (j : Joined h l r) : Joined h (e::l) (e::r) := by
  obtain ⟨c,x,y,xs,ys,rfl,rfl,ne,cap,L,R⟩ := j
  exact ⟨e::c,x,y,xs,ys,rfl,rfl,ne,cap,L,R⟩

private theorem from_old {roots : Finset Capacity} {table preset : History} {s : Block} {l r : History}
    (left : BTChain roots table s l) (right : BTChain roots table s r) (size : l.length = r.length)
    (old : ∀ e ∈ l, e ∈ preset) (old' : ∀ e ∈ r, e ∈ preset) : l = r ∨ Joined preset l r := by
  induction l generalizing r s with
  | nil => exact .inl (by simpa using size.symm)
  | cons x l ih =>
    cases r with
    | nil => simp at size
    | cons y r =>
      by_cases eq : x = y
      · subst y
        rcases ih left.2.2 right.2.2 (Nat.succ.inj size) (fun e he => old _ (List.mem_cons_of_mem _ he))
            (fun e he => old' _ (List.mem_cons_of_mem _ he)) with h | h
        · exact .inl (congrArg (x::·) h)
        · exact .inr (prepend _ h)
      · exact .inr ⟨[],x,y,l,r,rfl,rfl,eq,left.2.1.trans right.2.1.symm,old,old'⟩

private theorem shared_join {roots : Finset Capacity} {table preset : History} {s : Block} {l r : History}
    (left : BTChain roots table s l) (right : BTChain roots table s r)
    (common a b : History) (el : l = common ++ a) (er : r = common ++ b)
    (old : ∀ e ∈ a, e ∈ preset) (old' : ∀ e ∈ b, e ∈ preset)
    (size : l.length = r.length) : l = r ∨ Joined preset l r := by
  subst l r
  induction common generalizing s with
  | nil => exact from_old left right size old old'
  | cons e common ih =>
    rcases ih left.2.2 right.2.2 (Nat.succ.inj size) with eq | j
    · exact .inl (congrArg (e::·) eq)
    · exact .inr (prepend _ j)
def PresetJoin (h left right : History) (index : ℕ → Prop := fun _ => True) : Prop :=
  ∃ (l r : History) (x y : Block × Block) (common : History),
    left = l ++ x::common ∧ right = r ++ y::common ∧ l.length = r.length ∧ x ≠ y ∧ x.2.2 = y.2.2 ∧
    (∀ e ∈ l ++ [x], e ∈ h) ∧ (∀ e ∈ r ++ [y], e ∈ h) ∧ index l.length

private theorem joined_forward {h l r : History} (size : l.length = r.length)
    (rev : Joined h l.reverse r.reverse) : PresetJoin h l r := by
  obtain ⟨c,x,y,xs,ys,left,right,ne,cap,hl,hr⟩ := rev
  have L : l = xs.reverse ++ x :: c.reverse := by simpa [List.append_assoc] using congrArg List.reverse left
  have R : r = ys.reverse ++ y :: c.reverse := by simpa [List.append_assoc] using congrArg List.reverse right
  rw [L,R] at size
  simp only [List.length_append,List.length_cons,List.length_reverse] at size
  refine ⟨_,_,x,y,_,L,R,by simpa using Nat.add_right_cancel size,ne,cap,?_,?_,trivial⟩
  · intro e he
    apply hl
    simpa [List.mem_append,or_comm] using he
  · intro e he
    apply hr
    simpa [List.mem_append,or_comm] using he

attribute [local irreducible] digest operations RoK.Duplex.run in
theorem equal_or_preset_join {α : Type} (h : History) (p : Equiv.Perm Block) (agree : Agrees p h)
    (A : RoK.OracleComp (PermQuery Block) Block α) (u v : FramedStateHash.Running)
    (safe : ¬ PermEscapes (capEsc {root}) A h p)
    (logged : ∀ e ∈ (digest u).trace p, e ∈ known h (A.trace (answer p)))
    (logged' : ∀ e ∈ (digest v).trace p, e ∈ known h (A.trace (answer p)))
    (eq : terminal p u = terminal p v) :
    u = v ∨ PresetJoin h ((digest u).trace p) ((digest v).trace p) := by
  let table := known h (A.trace (answer p))
  have chain (w : FramedStateHash.Running) (hw : ∀ e ∈ (digest w).trace p, e ∈ table) :
      BTChain {root} table (terminal p w) ((digest w).trace p).reverse := by
    have tr : (RoK.Duplex.run root (operations w)).trace p = (digest w).trace p := by
      unfold operations digest; exact CheckpointTargetIdeal.trace_hash root p _
    simpa only [terminal,tr,List.append_nil] using
      RoK.Duplex.btChain_follows (ch₀ := []) (RoK.Duplex.follows_run (r := 12) p root (operations w))
        (fun e he => hw e (tr ▸ he)) (mem_singleton_self root)
  have l := chain u logged
  rw [eq] at l
  have r := chain v logged'
  have init : UniqueOutside {root} h h := fun _ a b ha hb => ⟨[],a,b,rfl,rfl,recorded ha,recorded hb⟩
  have kept := preserve p {root} h h _ agree (fun _ he => RoK.OracleComp.eq_of_mem_trace he) init
    ((permEscapes_iff_traceEscapes ..).not.mp safe)
  obtain ⟨c,a,b,el,er,old,old'⟩ := kept _ _ _ l r
  have size : ((digest u).trace p).length = ((digest v).trace p).length := by rw [digest_size,digest_size]
  rcases shared_join l r c a b el er old old' (by simpa only [List.length_reverse] using size) with same | join
  · exact .inl (equal_of_trace p u v (List.reverse_inj.mp same))
  · exact .inr (joined_forward size join)

theorem equal_of_no_preset_merge {α : Type} (h : History) (p : Equiv.Perm Block) (agree : Agrees p h)
    (A : RoK.OracleComp (PermQuery Block) Block α) (u v : FramedStateHash.Running)
    (safe : ¬ PermEscapes (capEsc {root}) A h p)
    (logged : ∀ e ∈ (digest u).trace p, e ∈ known h (A.trace (answer p)))
    (logged' : ∀ e ∈ (digest v).trace p, e ∈ known h (A.trace (answer p)))
    (eq : terminal p u = terminal p v) (un : NoPresetMerge h ((digest u).trace p) ((digest v).trace p)) : u = v := by
  rcases equal_or_preset_join h p agree A u v safe logged logged' eq with same | join
  · exact same
  obtain ⟨l,r,x,y,c,L,R,_,ne,cap,left,right,_⟩ := join
  rw [L,R] at un
  exact False.elim (ne (un y (List.mem_append_right _ List.mem_cons_self) (right _ (by simp))
    x (List.mem_append_right _ List.mem_cons_self) (left _ (by simp)) cap))

attribute [local irreducible] digest operations RoK.Duplex.run in
theorem suffix_or_preset {α : Type} (h : History) (p : Equiv.Perm Block) (agree : Agrees p h)
    (A : RoK.OracleComp (PermQuery Block) Block α) (u v : FramedStateHash.Running)
    (safe : ¬ PermEscapes (capEsc {root}) A h p)
    (logged : ∀ e ∈ (digest u).trace p, e ∈ known h (A.trace (answer p)))
    (logged' : ∀ e ∈ (digest v).trace p, e ∈ known h (A.trace (answer p)))
    (eq : terminal p u = terminal p v) :
    ((digest u).trace p).drop 91 = ((digest v).trace p).drop 91 ∨ PresetPair h v p := by
  have trace (w : FramedStateHash.Running) :
      (RoK.Duplex.run root (operations w)).trace p = (digest w).trace p :=
    by unfold operations digest; exact CheckpointTargetIdeal.trace_hash root p (Circuit.laneAccElems 2 w)
  obtain ⟨l,r,common,el,er,_,hr⟩ := same_terminal h p agree {root} A safe root (by simp)
    (operations u) (operations v) (trace u ▸ logged) (trace v ▸ logged') eq
  rw [trace] at el er
  have lengths : l.length = r.length := by
    have a := congrArg List.length el
    have b := congrArg List.length er
    simp only [digest_size,List.length_append] at a b
    omega
  by_cases early : r.length ≤ 91
  · left
    rw [el,er,List.drop_append,List.drop_append,List.drop_eq_nil_of_le (lengths ▸ early),
      List.drop_eq_nil_of_le early,lengths]
  · right
    have mem (i : ℕ) (hi : i < r.length) :
        ((digest v).trace p)[i]? = some r[i] := by
      rw [er,List.getElem?_append_left hi,List.getElem?_eq_getElem hi]
    exact ⟨_,hr _ (List.getElem_mem (l := r) (n := 90) (by omega)),_,hr _ (List.getElem_mem (l := r) (n := 91) (by omega)),
      mem 90 (by omega),mem 91 (by omega)⟩

attribute [local irreducible] digest operations RoK.Duplex.run in
theorem early_pair {α : Type} (h : History) (p : Equiv.Perm Block) (agree : Agrees p h)
    (A : RoK.OracleComp (PermQuery Block) Block α) (u v : FramedStateHash.Running)
    (safe : ¬ PermEscapes (capEsc {root}) A h p)
    (logged : ∀ e ∈ (digest u).trace p, e ∈ known h (A.trace (answer p)))
    (logged' : ∀ e ∈ (digest v).trace p, e ∈ known h (A.trace (answer p)))
    (eq : terminal p u = terminal p v) (cm : u.cm = v.cm) (different : u ≠ v) : EarlyPair h v p := by
  have trace (w : FramedStateHash.Running) :
      (RoK.Duplex.run root (operations w)).trace p = (digest w).trace p := by
    unfold operations digest; exact CheckpointTargetIdeal.trace_hash root p _
  obtain ⟨l,r,common,el,er,_,hr⟩ := same_terminal h p agree {root} A safe root (by simp)
    (operations u) (operations v) (trace u ▸ logged) (trace v ▸ logged') eq
  rw [trace] at el er
  have lengths : l.length = r.length := by
    have a := congrArg List.length el
    have b := congrArg List.length er
    simp only [digest_size,List.length_append] at a b
    omega
  have long : 90 < r.length := by
    by_contra! early
    have pre := same_cm_prefix p u v cm
    have eqn := congrArg (List.take r.length) pre
    simp only [List.take_take,Nat.min_eq_left early] at eqn
    rw [el,er,← lengths,List.take_append_length,lengths,List.take_append_length] at eqn
    exact different (equal_of_trace p u v (el.trans (eqn ▸ er.symm)))
  have mem (i : ℕ) (hi : i < r.length) : ((digest v).trace p)[i]? = some r[i] := by
    rw [er,List.getElem?_append_left hi,List.getElem?_eq_getElem hi]
  exact ⟨_,hr _ (List.getElem_mem (l := r) (n := 89) (by omega)),
    _,hr _ (List.getElem_mem (l := r) (n := 90) long),mem 89 (by omega),mem 90 long⟩

open Kind14History Protocols.IVC LaneCost CheckpointRoundOrder CheckpointSetupProjection
open scoped BigOperators

def RecordedDifference (matching : Equiv.Perm Block → FramedStateHash.Running → FramedStateHash.Running → Prop)
    {α : Type} (h : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) : Prop :=
  let table := known h (A.trace (answer p))
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ table) ∧
    ∃ f : FoldClaim k.lane.types, (∀ e ∈ foldTrace k f (roundSuffix k f) p, e ∈ table) ∧
    ∃ v, evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v ∧
      (∀ e ∈ (digest f.folded).trace p, e ∈ table) ∧ (∀ e ∈ (digest v).trace p, e ∈ table) ∧
      matching p f.folded v ∧ (Circuit.laneAccElems 2 f.folded).drop 1104 ≠ (Circuit.laneAccElems 2 v).drop 1104

abbrev LateDifference {α : Type} (h : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) :=
  RecordedDifference (fun p u v => terminal p u = terminal p v) h z A p

theorem rate_of_escape {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (event : Seed → Equiv.Perm Block → Prop) (escapesAt : History → PermQuery Block → Finset Block)
    (g : ℕ → ℕ) (width : ∀ h t, ¬ Known h t → #(escapesAt h t) ≤ g #(dom h))
    (charged : Seed → Equiv.Perm Block → Prop)
    (reduce : ∀ z p, Agrees p h → event z p → ¬ PermEscapes escapesAt (A z) h p → charged z p) :
    let D := (#{p : Equiv.Perm Block | Agrees p h} : ℚ)
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ event z p} : ℚ)/D) ≤
      (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ charged z p} : ℚ)/D) +
      permEscapeSum g (Fintype.card Block) #(dom h) n := by
  let D := (#{p : Equiv.Perm Block | Agrees p h} : ℚ)
  have step (z : Seed) :
      (#{p : Equiv.Perm Block | Agrees p h ∧ event z p} : ℚ)/D ≤
        (#{p : Equiv.Perm Block | Agrees p h ∧ charged z p} : ℚ)/D +
        permEscapeSum g (Fintype.card Block) #(dom h) n := by
    let escapes := fun p => PermEscapes escapesAt (A z) h p
    have cover : (univ.filter fun p => Agrees p h ∧ event z p) ⊆
        (univ.filter fun p => Agrees p h ∧ charged z p) ∪
        (univ.filter fun p => Agrees p h ∧ escapes p) := by
      intro p hp
      obtain ⟨agree,win⟩ := (mem_filter.mp hp).2
      by_cases bad : escapes p
      · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,agree,bad⟩)
      · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,agree,reduce z p agree win bad⟩)
    have pos : 0 < D := by
      dsimp only [D]; exact Nat.cast_pos.mpr (card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,consistent⟩⟩)
    have esc := card_permEscapes_le_of_agrees escapesAt g width (budget z) h
    have e : (#{p : Equiv.Perm Block | Agrees p h ∧ escapes p} : ℚ)/D ≤ _ :=
      (div_le_iff₀ pos).mpr esc
    apply le_trans _ (add_le_add_right e _)
    rw [← add_div,← Nat.cast_add]
    exact div_le_div_of_nonneg_right (by exact_mod_cast (card_le_card cover).trans (card_union_le _ _)) pos.le
  dsimp only
  simpa only [expect_add_distrib,Fintype.expect_const] using expect_le_expect (s := univ) (fun z _ => step z)

theorem rate_of_preset {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (event : Seed → Equiv.Perm Block → Prop) (escapesAt : History → PermQuery Block → Finset Block)
    (g : ℕ → ℕ) (width : ∀ h t, ¬ Known h t → #(escapesAt h t) ≤ g #(dom h))
    (reduce : ∀ z p, Agrees p h → event z p → ¬ PermEscapes escapesAt (A z) h p → RecordedPair h z (A z) p)
    (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ event z p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum g M P n := by
  exact (rate_of_escape h ref consistent A n budget event escapesAt g width _ reduce).trans
    (add_le_add_left (CheckpointDigestPreset.rate h ref consistent A n budget room) _)

theorem rate {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ LateDifference h z (A z) p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum (fun k => (2*k+1+1)*Q^12) M P n := by
  apply rate_of_preset h ref consistent A n budget _ (capEsc {root}) _
    (fun h t _ => by simpa using card_capEsc_le {root} h t) _ room
  rintro z p agree ⟨a,setup,f,fold,v,returned,ul,vl,eq,diff⟩ clean
  have pair := (suffix_or_preset h p agree (A z) f.folded v clean ul vl eq).resolve_left
    (fun same => diff (suffix_words p _ _ same))
  exact ⟨a,setup,f,fold,v,returned,pair⟩
end ProtogaLattice.Exec.IVC.CheckpointSharedDigest
