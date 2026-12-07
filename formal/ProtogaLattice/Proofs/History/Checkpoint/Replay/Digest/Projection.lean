import ProtogaLattice.Proofs.History.Checkpoint.Replay.SharedDigest

/-! # Four-word digest agreement on recorded accumulator traces -/

namespace ProtogaLattice.Exec.IVC.CheckpointDigestProjection
open CheckpointPermutation CheckpointChainOrigin CheckpointPresetReturn CheckpointTargetTrace RoK PermQuery Finset
open scoped Classical BigOperators
local notation "Q" => Params.v1Modulus
attribute [local irreducible] Params.v1Modulus fourWords

private noncomputable def outputs (h : History) : Finset Block :=
  let targets := (dom h).image (lookup h)
  univ.filter fun b => ∃ a ∈ targets, fourWords b = fourWords a

private theorem card_outputs (h : History) : #(outputs h) ≤ #(dom h)*Q^12 :=
  (CheckpointTargetBirthday.target_words_card _).trans (Nat.mul_le_mul_right _ card_image_le)

private theorem projected (p : Equiv.Perm Block) (h : History) (agree : Agrees p h)
    (e : Block × Block) (he : e ∈ h) (b : Block) (eq : fourWords b = fourWords e.2) : b ∈ outputs h := by
  have inDom : e.1 ∈ dom h := List.mem_toFinset.mpr (List.mem_map.mpr ⟨e,he,rfl⟩)
  have value : p e.1 = lookup h e.1 := (agrees_iff_eqOn agree p).mp agree _ inDom
  apply mem_filter.mpr
  exact ⟨mem_univ _,_,mem_image.mpr ⟨_,inDom,rfl⟩,by rw [← value,agree e he]; exact eq⟩

private noncomputable def esc (roots : Finset Capacity) (h : History) (t : PermQuery Block) :=
  capEsc roots h t ∪ (match t with | .inl _ => outputs h | .inr _ => ∅)

private theorem width (roots : Finset Capacity) (h : History) (t : PermQuery Block) :
    #(esc roots h t) ≤ (3*#(dom h)+1+#roots)*Q^12 := by
  have other : #((match t with | .inl _ => outputs h | .inr _ => ∅) : Finset Block) ≤ #(dom h)*Q^12 := by
    cases t with
    | inl _ => exact card_outputs h
    | inr _ => exact Nat.zero_le _
  have cap := card_capEsc_le roots h t
  refine card_union_le _ _ |>.trans ((Nat.add_le_add cap other).trans ?_)
  simp only [Fintype.card_fun,Fintype.card_fin]
  change _ * Q^12 + _ * Q^12 ≤ _
  rw [← Nat.add_mul]; exact Nat.mul_le_mul_right _ (by omega)

private def OnlyPreset (preset h : History) (roots : Finset Capacity) :=
  ∀ (s t : Block) (x y : Block × Block) (xs ys : History),
    BTChain roots h s (x::xs) → BTChain roots h t (y::ys) →
    fourWords x.2 = fourWords y.2 → x = y ∨
      ((∀ e ∈ x::xs, e ∈ preset) ∧ (∀ e ∈ y::ys, e ∈ preset))

private theorem chain_mem {roots : Finset Capacity} {h : History} {s : Block} {xs : History}
    (ch : BTChain roots h s xs) : ∀ e ∈ xs, e ∈ h := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih =>
    intro e he
    exact (List.mem_cons.mp he).elim (fun eq => eq ▸ ch.1) (ih ch.2.2 e)

private theorem extend (p : Equiv.Perm Block) (roots : Finset Capacity) (preset h : History) (tr : Trace)
    (agree : Agrees p h) (valid : ∀ e ∈ tr, e.2 = answer p e.1) (old : OnlyPreset preset h roots)
    (safe : ¬ TraceEscapes (esc roots) h tr) : OnlyPreset preset (known h tr) roots := by
  induction tr generalizing h with
  | nil => exact old
  | cons e tr ih =>
    obtain ⟨q,u⟩ := e
    have val : u = answer p q := valid _ (List.mem_cons_self)
    subst u
    apply ih _ (agrees_reveal_cons.mpr ⟨agree,rfl⟩) (fun e he => valid e (List.mem_cons_of_mem _ he)) _ (fun bad => safe (.inr bad))
    intro s t x y xs ys L R eq
    by_cases known : Known h q
    · have incl : ∀ e ∈ reveal q (answer p q)::h, e ∈ h := fun e he =>
        (List.mem_cons.mp he).elim (fun E => E ▸ reveal_mem_of_known agree known) id
      exact old s t x y xs ys (btChain_mono incl L) (btChain_mono incl R) eq
    · have clean : answer p q ∉ esc roots h q := fun mem => safe (.inl ⟨known,mem⟩)
      have apart : (answer p q).2 ∉ knownCaps roots h q :=
        fun mem => clean (mem_union_left _ (by simpa [capEsc] using mem))
      obtain ⟨hr,hs,hp⟩ := not_mem_knownCaps agree apart
      cases q with
      | inr _ => exact old s t x y xs ys (btChain_cons_newIn hr hs hp L) (btChain_cons_newIn hr hs hp R) eq
      | inl a =>
        have fresh : p a ∉ outputs h := fun mem => clean (mem_union_right _ mem)
        have lh := btChain_cons_newOut hr hs.symm hp L
        have rh := btChain_cons_newOut hr hs.symm hp R
        by_cases sl : s.2 = (p a).2
        · obtain ⟨_,ex,_⟩ := lh.2 sl
          obtain rfl := (List.cons.inj ex).1
          by_cases sr : t.2 = (p a).2
          · obtain ⟨_,ey,_⟩ := rh.2 sr
            exact Or.inl (List.cons.inj ey).1.symm
          · exact False.elim (fresh (projected p h agree y (rh.1 sr).1 _ eq))
        · by_cases sr : t.2 = (p a).2
          · obtain ⟨_,ey,_⟩ := rh.2 sr
            obtain rfl := (List.cons.inj ey).1
            exact False.elim (fresh (projected p h agree x (lh.1 sl).1 _ eq.symm))
          · exact old s t x y xs ys (lh.1 sl) (rh.1 sr) eq

open AdaptiveFoldGame CheckpointTargetCheck CheckpointSharedDigest CheckpointDigestPreset CheckpointSetupProjection
local notation "root" => Exec.Duplex.rootOf HashDomain.accumulator.tag
attribute [local irreducible] Circuit.laneAccElems RoK.Duplex.absorb in
private theorem last_pair (p : Equiv.Perm Block) (u : FramedStateHash.Running) :
    ∃ x xs, ((digest u).trace p).reverse = (x,p x)::xs ∧ terminal p u = p x := by
  let absorb := RoK.Duplex.absorb (RoK.Duplex.init (r := 12) root) (Circuit.laneAccElems 2 u)
  let st := absorb.run p
  have full : st.squeezePos = Fin.last 12 := by simp only [st,absorb,RoK.Duplex.absorb,RoK.OracleComp.run_map]
  have squeeze (s : RoK.DState (Fin Q) 12 4) (h : s.squeezePos = Fin.last 12) :
      (RoK.Duplex.squeeze s 4).trace p = [(s.block,p s.block)] ∧
      ((RoK.Duplex.squeeze s 4).run p).2.block = p s.block := by
    obtain ⟨b,pos,last⟩ := s
    change last = _ at h
    subst last
    exact ⟨rfl,rfl⟩
  have one := squeeze st full
  refine ⟨st.block,(absorb.trace p).reverse,?_,?_⟩
  · unfold digest RoK.Duplex.hash
    simp only [RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map]
    change ((absorb.trace p) ++ (RoK.Duplex.squeeze st 4).trace p).reverse = _
    simp [one.1]
  · unfold terminal operations RoK.Duplex.run
    simpa only [RoK.OracleComp.run_foldlM,List.foldl_cons,List.foldl_nil,RoK.Duplex.step,RoK.OracleComp.run_map]
      using one.2

private theorem complete_pair (h : History) (p : Equiv.Perm Block) (v : FramedStateHash.Running)
    (all : ∀ e ∈ (digest v).trace p, e ∈ h) : PresetPair h v p := by
  let tr := (digest v).trace p
  have len : tr.length = 165 := digest_size p v
  exact ⟨tr[90],all _ (List.getElem_mem ..),tr[91],all _ (List.getElem_mem ..),
    List.getElem?_eq_getElem (by omega : 90 < tr.length),List.getElem?_eq_getElem (by omega : 91 < tr.length)⟩

attribute [local irreducible] digest operations RoK.Duplex.run in
private theorem distinct_or_preset {α : Type} (preset : History) (p : Equiv.Perm Block) (agree : Agrees p preset)
    (A : RoK.OracleComp (PermQuery Block) Block α) (u v : FramedStateHash.Running)
    (safe : ¬ PermEscapes (esc {root}) A preset p)
    (logged : ∀ e ∈ (digest u).trace p, e ∈ known preset (A.trace (answer p)))
    (logged' : ∀ e ∈ (digest v).trace p, e ∈ known preset (A.trace (answer p)))
    (eq : (digest u).run p = (digest v).run p) : terminal p u = terminal p v ∨ ∀ e ∈ (digest v).trace p, e ∈ preset := by
  let table := known preset (A.trace (answer p))
  have chain (w : FramedStateHash.Running) (hw : ∀ e ∈ (digest w).trace p, e ∈ table) :
      BTChain {root} table (terminal p w) ((digest w).trace p).reverse := by
    have logEq : (RoK.Duplex.run root (operations w)).trace p = (digest w).trace p := by
      unfold operations digest; exact CheckpointTargetIdeal.trace_hash root p _
    have all := RoK.Duplex.btChain_follows (ch₀ := []) (RoK.Duplex.follows_run (r := 12) p root (operations w))
      (fun e he => hw e (logEq ▸ he)) (mem_singleton_self root)
    unfold terminal
    simpa only [logEq,List.append_nil] using all
  obtain ⟨x,xs,hx,tx⟩ := last_pair p u
  obtain ⟨y,ys,hy,ty⟩ := last_pair p v
  have proj : fourWords (p x) = fourWords (p y) := by
    have w := (terminal_words p u).symm.trans (eq.trans (terminal_words p v))
    change fourWords (terminal p u) = fourWords (terminal p v) at w
    rwa [tx,ty] at w
  have old : OnlyPreset preset preset {root} := fun _ _ _ _ _ _ L R _ => Or.inr ⟨chain_mem L,chain_mem R⟩
  have clean := extend p {root} preset preset _ agree (fun _ he => RoK.OracleComp.eq_of_mem_trace he) old
    ((permEscapes_iff_traceEscapes ..).not.mp safe)
  have l := chain u logged
  have r := chain v logged'
  rw [hx] at l
  rw [hy] at r
  rcases clean _ _ _ _ _ _ l r proj with same | both
  · exact Or.inl (tx.trans ((congrArg Prod.snd same).trans ty.symm))
  · right
    intro e he
    exact both.2 e (hy ▸ (List.mem_reverse.mpr he))

open Kind14History Protocols.IVC LaneCost
abbrev DigestDifference {α : Type} (h : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) :=
  RecordedDifference (fun p u v => (digest u).run p = (digest v).run p) h z A p

private theorem cap_subset {α : Type} (roots : Finset Capacity) (A : RoK.OracleComp (PermQuery Block) Block α)
    (h : History) (p : Equiv.Perm Block) (bad : PermEscapes (capEsc roots) A h p) : PermEscapes (esc roots) A h p := by
  induction A generalizing h with
  | pure => exact False.elim bad
  | query t k ih =>
    exact bad.elim (fun ⟨fresh,mem⟩ => Or.inl ⟨fresh,mem_union_left _ mem⟩) (fun b => Or.inr (ih _ _ b))

def RecordedCollision {α : Type} (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) : Prop :=
  ∃ u v, u ≠ v ∧ (digest u).run p = (digest v).run p ∧
    ∀ e ∈ (digest u).trace p ++ (digest v).trace p, e ∈ known [] (A.trace (answer p))

theorem recorded_collision_rate {α : Type} (A : RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : A.QueryBound n) :
    (#{p : Equiv.Perm Block | RecordedCollision A p} : ℚ) / Fintype.card (Equiv.Perm Block) ≤
      permEscapeSum (fun i => (3*i+2)*Q^12) (Fintype.card Block) 0 n := by
  have sub : univ.filter (RecordedCollision A) ⊆ univ.filter (PermEscapes (esc {root}) A []) := by
    intro p hit
    obtain ⟨u,v,ne,eq,logged⟩ := (mem_filter.mp hit).2
    apply mem_filter.mpr ∘ And.intro (mem_univ _)
    by_contra clean
    have left := fun e he => logged e (List.mem_append_left _ he)
    have right := fun e he => logged e (List.mem_append_right _ he)
    have agree : Agrees p [] := by simp [Agrees]
    have safe := fun bad => clean (cap_subset _ _ _ _ bad)
    have unique := chainsUnique_known (σ := p) (fun _ he => RoK.OracleComp.eq_of_mem_trace (A := A) he)
      agree chainsUnique_nil ((permEscapes_iff_traceEscapes ..).not.mp safe)
    rcases distinct_or_preset [] p agree A u v clean left right eq with same | empty
    · have trace (w : FramedStateHash.Running) : (RoK.Duplex.run root (operations w)).trace p = (digest w).trace p :=
        CheckpointTargetIdeal.trace_hash root p _
      exact distinct_terminal p u v ne _ unique (fun e he => left e ((trace u) ▸ he)) (fun e he => right e ((trace v) ▸ he)) same
    · obtain ⟨x,xs,rev,_⟩ := last_pair p v
      exact List.not_mem_nil (empty _ (List.mem_reverse.mp (rev ▸ List.mem_cons_self)))
  rw [Fintype.card_perm]
  apply (div_le_iff₀ (by positivity)).mpr
  exact le_trans (by exact_mod_cast Finset.card_le_card sub) (card_permEscapes_le (esc {root}) _
    (fun h t _ => by simpa [Nat.add_assoc] using width {root} h t) budget)

theorem rate {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ DigestDifference h z (A z) p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n := by
  apply rate_of_preset h ref consistent A n budget _ (esc {root}) _
    (fun h t _ => by simpa using width {root} h t) _ room
  rintro z p agree ⟨a,setup,f,fold,v,returned,ul,vl,eq,diff⟩ clean
  have pair : PresetPair h v p := by
    rcases distinct_or_preset h p agree (A z) f.folded v clean ul vl eq with term | pair
    · exact (suffix_or_preset h p agree (A z) f.folded v (fun bad => clean (cap_subset _ _ _ _ bad)) ul vl term).resolve_left
        (fun same => diff (suffix_words p _ _ same))
    · exact complete_pair h p v pair
  exact ⟨a,setup,f,fold,v,returned,pair⟩
open CheckpointRoundOrder CheckpointChainOrigin
def AccumulatorDifference (relation : Equiv.Perm Block → FramedStateHash.Running → FramedStateHash.Running → Prop)
    {α : Type} (h : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) : Prop :=
  let table := known h (A.trace (answer p))
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ table) ∧
    ∃ f : FoldClaim k.lane.types, (∀ e ∈ foldTrace k f (roundSuffix k f) p, e ∈ table) ∧
    ∃ v, evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v ∧
      (∀ e ∈ (digest f.folded).trace p, e ∈ table) ∧ (∀ e ∈ (digest v).trace p, e ∈ table) ∧
      (digest f.folded).run p = (digest v).run p ∧ relation p f.folded v ∧ f.folded ≠ v

abbrev EqualCmDifference {α : Type} (h : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) :=
  AccumulatorDifference (fun _ u v => u.cm = v.cm) h z A p

theorem equal_cm_rate {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ EqualCmDifference h z (A z) p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 2 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^2)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n := by
  let targets := earlyCatalogue h ref
  have window := window_rate 0 2 h ref consistent A n budget targets (fun _ hx => (mem_filter.mp hx).2) room
  have card : #targets ≤ #(dom h)^2 := (card_filter_le ..).trans (card_image_le.trans (by rw [card_product,pow_two]))
  have bound := window.trans (add_le_add_right (mul_le_mul_of_nonneg_right (by exact_mod_cast card : (#targets : ℚ) ≤ (#(dom h)^2 : ℕ)) (by positivity)) _)
  refine (rate_of_escape h ref consistent A n budget _ (esc {root}) (fun k => (3*k+1+1)*Q^12)
    (fun h t _ => by simpa using width {root} h t) (fun z p => WindowHit 0 2 h z (A z) targets p) ?_).trans
    (add_le_add_left bound _)
  rintro z p agree ⟨a,setup,f,fold,v,returned,ul,vl,eq,cm,diff⟩ clean
  have pair : EarlyPair h v p := by
    rcases distinct_or_preset h p agree (A z) f.folded v clean ul vl eq with term | all
    · exact early_pair h p agree (A z) f.folded v (fun bad => clean (cap_subset _ _ _ _ bad)) ul vl term cm diff
    · let tr := (digest v).trace p
      have len : tr.length = 165 := digest_size p v
      exact ⟨tr[89],all _ (List.getElem_mem ..),tr[90],all _ (List.getElem_mem ..),
        List.getElem?_eq_getElem (by omega : 89 < tr.length),List.getElem?_eq_getElem (by omega : 90 < tr.length)⟩
  exact ⟨a,setup,f,fold,early_catalogue_hit h ref p consistent _ f v returned pair⟩

def NoMerge (h : History) (p : Equiv.Perm Block) (u v : FramedStateHash.Running) : Prop :=
  NoPresetMerge h ((digest u).trace p) ((digest v).trace p)

def JoinedDigests (h : History) (p : Equiv.Perm Block) (u v : FramedStateHash.Running) : Prop :=
  PresetJoin h ((digest u).trace p) ((digest v).trace p) (· ≤ 90)

theorem joined_commitment_prefixes (h : History) (p : Equiv.Perm Block) (u v : FramedStateHash.Running)
    (join : JoinedDigests h p u v) :
    (commitmentInput u,p (commitmentInput u)) ∈ h ∧ (commitmentInput v,p (commitmentInput v)) ∈ h ∧
    ∃ j ≤ 90, ((digest u).trace p).drop (j+1) = ((digest v).trace p).drop (j+1) ∧
      (Circuit.laneAccElems 2 u).drop (12*(j+2)) = (Circuit.laneAccElems 2 v).drop (12*(j+2)) := by
  obtain ⟨l,r,x,y,c,L,R,size,ne,cap,lm,rm,early⟩ := join
  have first (w : FramedStateHash.Running) (prior : History) (e : Block × Block)
      (split : (digest w).trace p = prior ++ e::c) (seen : ∀ t ∈ prior ++ [e], t ∈ h) :
      (commitmentInput w,p (commitmentInput w)) ∈ h := by
    have head := digest_head p w
    rw [split] at head
    cases prior with
    | nil => cases head; exact seen _ (by simp)
    | cons a rest => cases head; exact seen _ (by simp)
  refine ⟨first u l x L lm,first v r y R rm,l.length,early,?_⟩
  have suffix : ((digest u).trace p).drop (l.length+1) = ((digest v).trace p).drop (l.length+1) := by
    rw [L,R,List.drop_append,List.drop_append]
    simp [size,List.drop_eq_nil_of_le (by omega : l.length ≤ r.length + 1)]
  exact ⟨suffix,words_after_join p u v l.length early suffix⟩

attribute [local irreducible] digest operations RoK.Duplex.run CheckpointSetupFold.compute known in
theorem no_join_rate {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ AccumulatorDifference (fun p u v => ¬JoinedDigests h p u v) h z (A z) p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n := by
  apply rate_of_preset h ref consistent A n budget _ (esc {root}) _
    (fun h t _ => by simpa using width {root} h t) _ room
  rintro z p agree ⟨a,setup,f,fold,v,returned,ul,vl,eq,un,diff⟩ clean
  refine ⟨a,setup,f,fold,v,returned,?_⟩
  rcases distinct_or_preset h p agree (A z) f.folded v clean ul vl eq with term | all
  · have join := (equal_or_preset_join h p agree (A z) f.folded v
      (fun bad => clean (cap_subset _ _ _ _ bad)) ul vl term).resolve_left diff
    obtain ⟨l,r,x,y,c,L,R,size,ne,cap,lm,rm,_⟩ := join
    by_cases early : l.length ≤ 90
    · exact False.elim (un ⟨l,r,x,y,c,L,R,size,ne,cap,lm,rm,early⟩)
    · let pre := r ++ [y]
      have form : (digest v).trace p = pre ++ c := by simpa [pre,List.append_assoc] using R
      have len : 91 < pre.length := by simp only [pre,List.length_append,List.length_singleton]; omega
      have item (i : ℕ) (hi : i < pre.length) : ((digest v).trace p)[i]? = some pre[i] := by
        rw [form,List.getElem?_append_left hi,List.getElem?_eq_getElem hi]
      exact ⟨_,rm _ (List.getElem_mem (l := pre) (n := 90) (by omega)),_,rm _ (List.getElem_mem (l := pre) (n := 91) len),
        item 90 (by omega),item 91 len⟩
  · exact complete_pair h p v all

end ProtogaLattice.Exec.IVC.CheckpointDigestProjection
