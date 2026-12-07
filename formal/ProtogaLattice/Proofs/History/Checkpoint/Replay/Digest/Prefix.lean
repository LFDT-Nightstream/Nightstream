import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Owner
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Timing

/-! # Which digest queries are fixed by a prefix of the producer log -/

namespace ProtogaLattice.Exec.IVC.CheckpointDigestPrefix
open CheckpointPermutation CheckpointPresetReturn CheckpointChainOrigin RoK PermQuery Finset
open scoped Classical

theorem forward_known (h : History) (tr : Trace) (e : Block × Block) (seen : e ∈ newForward h tr) : e ∈ known h tr := by
  induction tr generalizing h with
  | nil => contradiction
  | cons a tr ih =>
    obtain ⟨t,u⟩ := a
    cases t with
    | inr => exact ih _ seen
    | inl x =>
      simp only [newForward] at seen
      split at seen
      · exact ih _ seen
      · rcases List.mem_cons.mp seen with rfl | later
        · exact mem_known.mpr (.inr ⟨_,.head _,rfl⟩)
        · exact ih _ later

theorem known_hash_prefix (h : History) (p : Equiv.Perm Block) (agree : Agrees p h) (roots : Finset Capacity)
    {α : Type} (A : OracleComp (PermQuery Block) Block α) (pre rest : Trace) (split : A.trace (answer p) = pre ++ rest)
    (safe : ¬ PermEscapes (capEsc roots) A h p)
    (calls : History) (e : Block × Block) (chain : BTChain roots (known h (A.trace (answer p))) e.2 (e :: calls.reverse))
    (terminalKnown : e.1 ∈ (known h pre).map Prod.fst) :
    ∀ a ∈ calls ++ [e], a ∈ known h pre := by
  obtain ⟨front,back,eq,ordered,old⟩ := chain_order p roots h agree A safe _ _ chain
  have prefixOld (v : Block × Block) (seen : v ∈ h) : v ∈ known h pre := mem_known.mpr (.inl seen)
  rw [split] at ordered
  have elems : calls ++ [e] = back.reverse ++ front.reverse := by simpa using congrArg List.reverse eq
  cases front with
  | nil =>
    simpa only [List.reverse_nil,List.append_nil,elems,List.mem_reverse] using fun a ha => prefixOld a (old a ha)
  | cons hd tl =>
    obtain ⟨equal,_⟩ := List.cons.inj eq
    have sub := ordered.reverse
    simp only [List.reverse_reverse,List.reverse_cons] at sub
    rw [←equal] at sub
    have before := CheckpointOriginalOwner.owned_prefix h pre rest tl.reverse e sub terminalKnown
    intro a seen
    rw [elems,List.reverse_cons,←equal] at seen
    rcases List.mem_append.mp seen with prior | fresh
    · exact prefixOld a (old a (List.mem_reverse.mp prior))
    · exact forward_known _ _ _ (before.subset fresh)

open CheckpointTargetTrace LaneCost AdaptiveFoldGame CheckpointDigestTiming Protocols.IVC
local notation "q" => Params.v1Modulus
local notation "F" => Fin q

theorem last_hash (root : Fin 4 → F) (xs : List F) (p : Equiv.Perm Block) :
    let out := ((RoK.Duplex.run (r := 12) root [.absorb xs,.squeeze 4]).run p).1.block
    ∃ pre x, (RoK.Duplex.hash (r := 12) root xs 4).trace p = pre ++ [(x,p x)] ∧ out = p x := by
  intro out
  let absorb := RoK.Duplex.absorb (RoK.Duplex.init (r := 12) root) xs
  let st := absorb.run p
  have full : st.squeezePos = Fin.last 12 := by simp only [st,absorb,RoK.Duplex.absorb,RoK.OracleComp.run_map]
  have one (t : RoK.DState F 12 4) (endPos : t.squeezePos = Fin.last 12) :
      (RoK.Duplex.squeeze t 4).trace p = [(t.block,p t.block)] ∧ ((RoK.Duplex.squeeze t 4).run p).2.block = p t.block := by
    obtain ⟨b,i,n⟩ := t
    change n = _ at endPos
    subst n
    exact ⟨rfl,rfl⟩
  refine ⟨absorb.trace p,st.block,?_,?_⟩
  · rw [RoK.Duplex.hash,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map]
    exact congrArg (absorb.trace p ++ ·) (one st full).1
  · simpa only [out,RoK.Duplex.run,RoK.OracleComp.run_foldlM,List.foldl_cons,List.foldl_nil,RoK.Duplex.step,
      RoK.OracleComp.run_map,st,absorb] using (one st full).2

theorem new_split (h : History) (tr : Trace) (e : Block × Block) (hit : e ∈ newForward h tr) :
    ∃ pre rest, tr = pre ++ (.inl e.1,e.2) :: rest ∧ e.1 ∉ (known h pre).map Prod.fst := by
  induction tr generalizing h with
  | nil => contradiction
  | cons hd tr ih =>
    obtain ⟨t,u⟩ := hd
    have next (mem : e ∈ newForward (reveal t u :: h) tr) :
        ∃ pre rest, (t,u)::tr = pre ++ (.inl e.1,e.2)::rest ∧ e.1 ∉ (known h pre).map Prod.fst := by
      obtain ⟨pre,rest,eq,fresh⟩ := ih _ mem
      exact ⟨(t,u)::pre,rest,congrArg ((t,u)::·) eq,fresh⟩
    cases t with
    | inr => exact next hit
    | inl x =>
      simp only [newForward] at hit
      split at hit
      · exact next hit
      · rename_i fresh
        rcases List.mem_cons.mp hit with eq | later
        · subst e; exact ⟨[],tr,rfl,fresh⟩
        · exact next later

open CheckpointSetupProjection CheckpointTargetCheck Math Circuit

def root (source : DigestSource) (k : KeyInput) : Capacity :=
  match source with
  | .setup => Exec.Duplex.rootOf (KeyDigestInput.tag k)
  | .running => Exec.Duplex.rootOf HashDomain.accumulator.tag

def words (source : DigestSource) (k : KeyInput) (f : FoldClaim k.lane.types) : List F :=
  match source with
  | .setup => (KeyDigestInput.words k).map (Fin.ofNat q)
  | .running => laneAccElems 2 f.running

noncomputable def computation (source : DigestSource) (k : KeyInput) (f : FoldClaim k.lane.types) :=
  RoK.Duplex.hash (r := 12) (root source k) (words source k f) 4

attribute [local irreducible] Params.v1Modulus RoK.Duplex.run RoK.Duplex.hash KeyDigestInput.words KeyDigestInput.tag Circuit.laneAccElems
set_option maxRecDepth 8192 in
theorem before_or_late (source : DigestSource) (h : History) (p : Equiv.Perm Block) (agree : Agrees p h)
    (roots : Finset Capacity) {α : Type} (A : OracleComp (PermQuery Block) Block α) (pre rest : Trace)
    (split : A.trace (answer p) = pre ++ rest) (safe : ¬ PermEscapes (capEsc roots) A h p)
    (k : KeyInput) (f : FoldClaim k.lane.types) (suffix : Transcript) (first : Block)
    (head : (foldTrace k f suffix p).head? = some (first,p first)) (prior : first ∈ dom (known h pre))
    (allowed : root source k ∈ roots)
    (logged : ∀ e ∈ (computation source k f).trace p, e ∈ known h (A.trace (answer p))) :
    (∀ e ∈ (computation source k f).trace p, e ∈ known h pre) ∨ LateTerminal source h A p := by
  let r := root source k
  let xs := words source k f
  let ops : List (SpongeOp F) := [.absorb xs,.squeeze 4]
  let out := ((RoK.Duplex.run (r := 12) r ops).run p).1.block
  obtain ⟨before,x,endTrace,output⟩ := last_hash r xs p
  have endEq : out = terminal source k f p := by cases source <;> rfl
  have trEq : (RoK.Duplex.run (r := 12) r ops).trace p = (computation source k f).trace p := CheckpointTargetIdeal.trace_hash r p xs
  change (computation source k f).trace p = _ at endTrace
  have chain : BTChain roots (known h (A.trace (answer p))) out ((computation source k f).trace p).reverse := by
    simpa only [out,trEq,List.append_nil] using
      RoK.Duplex.btChain_follows (ch₀ := []) (RoK.Duplex.follows_run (r := 12) p r ops)
        (fun e he => logged e (trEq ▸ he)) allowed
  change out = p x at output
  rw [endTrace,List.reverse_append,List.reverse_singleton,List.singleton_append,output] at chain
  by_cases old : x ∈ (known h pre).map Prod.fst
  · left; rw [endTrace]
    exact known_hash_prefix h p agree roots A pre rest split safe before (x,p x) chain old
  right
  have inLog : (x,p x) ∈ newForward h (A.trace (answer p)) := by
    obtain ⟨online,_,eq,sub,preset⟩ := chain_order p roots h agree A safe _ _ chain
    have present := (eq ▸ List.mem_cons_self : (x,p x) ∈ online ++ _)
    rcases List.mem_append.mp present with hit | hit
    · exact List.mem_reverse.mp (sub.subset hit)
    · exact False.elim (old (List.mem_map.mpr ⟨_,mem_known.mpr (.inl (preset _ hit)),rfl⟩))
  rw [split,CheckpointOriginalOwner.fresh_append] at inLog
  have later := (List.mem_append.mp inLog).resolve_left (fun hit => old (List.mem_map.mpr ⟨_,forward_known h pre _ hit,rfl⟩))
  obtain ⟨more,tail,eq,fresh⟩ := new_split _ _ _ later
  refine ⟨k,f,suffix,first,pre++more,x,tail,head,?_,?_,?_,output.symm.trans endEq⟩
  · rw [split,eq,List.append_assoc]
  · rwa [known_append]
  · apply mem_insert_of_mem
    rw [known_append]
    obtain ⟨e,seen,atFirst⟩ := List.mem_map.mp (List.mem_toFinset.mp prior)
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨e,mem_known.mpr (.inl seen),atFirst⟩)

end ProtogaLattice.Exec.IVC.CheckpointDigestPrefix
