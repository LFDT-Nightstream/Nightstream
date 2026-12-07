import ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Projection

/-! # A fresh digest terminal when the first fold input is already exposed or queried -/

namespace ProtogaLattice.Exec.IVC.CheckpointDigestTiming
open CheckpointPermutation CheckpointPresetReturn CheckpointTargetTrace CheckpointChainOrigin RoK PermQuery Finset
open scoped Classical
local notation "q" => Params.v1Modulus
attribute [local irreducible] Params.v1Modulus
set_option maxRecDepth 8192

inductive DigestSource where
  | setup
  | running

def project (source : DigestSource) (x : Block) : Block :=
  match source with
  | .setup => x
  | .running => (fun j => x.1 ⟨(j.val+5)%12,Nat.mod_lt _ (by decide)⟩,x.2)

noncomputable def escape (source : DigestSource) (h : History) : PermQuery Block → Finset Block
  | .inr _ => ∅
  | .inl x => univ.filter fun b => ∃ a ∈ (insert x (dom h)).image (project source), fourWords b = fourWords a

theorem rate (source : DigestSource) (h : History) (ref : Equiv.Perm Block) (agree : Agrees ref h)
    {α : Type} (A : OracleComp (PermQuery Block) Block α) (n : ℕ) (calls : A.QueryBound n) :
    (#{p : Equiv.Perm Block | Agrees p h ∧ PermEscapes (escape source) A h p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h} ≤ permEscapeSum (fun k => (k+1)*q^12) (Fintype.card Block) (dom h).card n := by
  have pos : 0 < #{p : Equiv.Perm Block | Agrees p h} := card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,agree⟩⟩
  apply (div_le_iff₀ (by exact_mod_cast pos)).mpr
  apply card_permEscapes_le_of_agrees _ _ _ calls
  intro m t _
  cases t with
  | inr => simp [escape]
  | inl x =>
    exact (CheckpointTargetBirthday.target_words_card _).trans
      (Nat.mul_le_mul_right _ (card_image_le.trans (card_insert_le ..)))

def Late (source : DigestSource) (h : History) (tr : Trace) : Prop :=
  ∃ pre x b rest, tr = pre ++ (.inl x,b) :: rest ∧ x ∉ (known h pre).map Prod.fst ∧
    ∃ first ∈ insert x (dom (known h pre)), fourWords b = fourWords (project source first)

theorem detected {α : Type} (source : DigestSource) (h : History) (A : OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) (late : Late source h (A.trace (answer p))) : PermEscapes (escape source) A h p := by
  induction A generalizing h with
  | pure => obtain ⟨pre,x,b,rest,eq,_⟩ := late; simp [OracleComp.trace] at eq
  | query t next ih =>
    obtain ⟨pre,x,b,rest,eq,fresh,first,prior,matching⟩ := late
    cases pre with
    | nil =>
      obtain ⟨eq,_⟩ := List.cons.inj eq
      cases eq
      exact .inl ⟨fresh,mem_filter.mpr ⟨mem_univ _,_,mem_image_of_mem _ prior,matching⟩⟩
    | cons head pre =>
      obtain ⟨eq,tail⟩ := List.cons.inj eq
      subst head
      exact .inr (ih _ _ ⟨pre,x,b,rest,tail,fresh,first,prior,matching⟩)

open LaneCost Protocols.IVC CheckpointSetupProjection AdaptiveFoldGame HistoryFoldCollision CheckpointTargetCheck

def terminal (source : DigestSource) (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Block :=
  match source with
  | .running => ((RoK.Duplex.run (Exec.Duplex.rootOf HashDomain.accumulator.tag) (operations f.running)).run p).1.block
  | .setup => ((RoK.Duplex.run (r := 12) (Exec.Duplex.rootOf (KeyDigestInput.tag k))
    [.absorb ((KeyDigestInput.words k).map (Fin.ofNat q)),.squeeze 4]).run p).1.block

private theorem projected_running (b : Block) : fourWords (project .running b) = CheckpointSetupAddress.runningWords b := by rfl

attribute [local irreducible] operations digest RoK.Duplex.run KeyDigestInput.tag KeyDigestInput.words in
theorem first_words (source : DigestSource) (k : KeyInput) (f : FoldClaim k.lane.types) (rest : Transcript)
    (p : Equiv.Perm Block) (first : Block) (head : (foldTrace k f rest p).head? = some (first,p first)) :
    fourWords (terminal source k f p) = fourWords (project source first) := by
  obtain ⟨a,atHead,setup,acc⟩ := CheckpointSetupAddress.physical_first_fields (fileStatement k.app (List.ofFn k.seed) f)
    ((Kind14RetryProgram.keyWords k).run p) ((digest f.running).run p) (by rw [terminal_words]; rfl)
    (Exec.Duplex.rootOf (tag k.app (List.ofFn k.seed))) p rest
  change (foldTrace k f rest p).head? = some (a,p a) at atHead
  have eq := congrArg Prod.fst (Option.some.inj (atHead.symm.trans head))
  change a = first at eq
  subst a
  cases source with
  | running => rw [projected_running,acc]; exact (terminal_words p f.running).symm
  | setup =>
    rw [Kind14RetryProgram.keyWords,RoK.OracleComp.run_map] at setup
    let root := Exec.Duplex.rootOf (KeyDigestInput.tag k)
    let xs := (KeyDigestInput.words k).map (Fin.ofNat q)
    change fourWords first = List.ofFn (fun j : Fin 4 => ((RoK.Duplex.hash (r := 12) root xs 4).run p).getD j.val 0) at setup
    rw [hash_words root p xs] at setup
    have four (b : Block) : List.ofFn (fun j : Fin 4 => (fourWords b).getD j.val 0) = fourWords b := rfl
    rw [four] at setup
    simpa only [terminal,project,root,xs] using setup.symm

def LateTerminal (source : DigestSource) (h : History) {α : Type} (A : OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) : Prop :=
  ∃ (k : KeyInput) (f : FoldClaim k.lane.types) (suffix : Transcript) (first : Block) (pre : Trace) (x : Block) (rest : Trace),
    (foldTrace k f suffix p).head? = some (first,p first) ∧ A.trace (answer p) = pre ++ (.inl x,p x) :: rest ∧
    x ∉ (known h pre).map Prod.fst ∧ first ∈ insert x (dom (known h pre)) ∧ p x = terminal source k f p

theorem terminal_rate (source : DigestSource) (h : History) (ref : Equiv.Perm Block) (agree : Agrees ref h)
    {α : Type} (A : OracleComp (PermQuery Block) Block α) (n : ℕ) (calls : A.QueryBound n) :
    (#{p : Equiv.Perm Block | Agrees p h ∧ LateTerminal source h A p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h} ≤ permEscapeSum (fun k => (k+1)*q^12) (Fintype.card Block) (dom h).card n := by
  apply le_trans _ (rate source h ref agree A n calls)
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨valid,k,f,suffix,first,pre,x,rest,head,split,fresh,old,out⟩ := (mem_filter.mp hp).2
  refine mem_filter.mpr ⟨mem_univ _,valid,detected source h A p ⟨pre,x,p x,rest,split,fresh,first,old,?_⟩⟩
  exact (congrArg fourWords out).trans (first_words source k f suffix p first head)

end ProtogaLattice.Exec.IVC.CheckpointDigestTiming
