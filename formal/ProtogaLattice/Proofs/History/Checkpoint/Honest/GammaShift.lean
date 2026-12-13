import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaEntry
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Unique

/-! # Reversing the shift even when the edited execution escapes -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open CheckpointBlockChosen (World)
open Math
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "A" => producer a seed ps
open CheckpointBlockChosen (escape capacityLoss)
open CheckpointInitialBlock (rawInput)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointInitialResample (Completion)
open CheckpointRestoredInitial (withGamma splitCompletion gamma_read)
open CheckpointPermutation (Block)
open Restoration (Ready gammaAt edit)
open Finset Fintype

theorem edit_back {h x cs} (good : FreshProfile h x cs) (p : Completion h x cs) :
    let q := edit x p.val (gammaAt x p.val + 1)
    edit x q (gammaAt x q - 1) = p.val := by
  let g := gammaAt x p.val
  let q := withGamma good p (g+1)
  have read := (gamma_read good p (g+1)).2.2
  have eq : gammaAt x q.val = g+1 := congrArg (fun z => z.2.2.2.1) read
  dsimp only
  rw [Restoration.edit_eq good p]
  change edit x q.val (gammaAt x q.val - 1) = p.val
  rw [eq,add_sub_cancel_right,Restoration.edit_eq good q]
  apply congrArg Subtype.val
  apply (splitCompletion good).injective
  rw [(gamma_read good q g).2.2]
  change splitCompletion good q = _ at read
  rw [read]
  rfl

noncomputable def initialAddress (p : World) : Block :=
  rawInput a seed (response a seed ps (environment a seed p).bytes).1 p

local notation "addr" => initialAddress a seed ps
noncomputable def advance (p : World) : World := edit (addr p) p (gammaAt (addr p) p + 1)
noncomputable def retreat (p : World) : World := edit (addr p) p (gammaAt (addr p) p - 1)

attribute [local irreducible] producer result Restoration.step Restoration.selected

theorem reversible (p : World) (ready : Ready a seed A p) :
    let q := advance a seed ps p
    retreat a seed ps q = p ∧
      ((result A (environment a seed q)).isSome → ¬ escape a seed A q →
        (Restoration.step a seed A).run p = (some (gammaAt (addr p) p + 1),1)) := by
  obtain ⟨k,hit,good⟩ := ready
  obtain ⟨r,ok,clean,rfl⟩ := (Restoration.select_iff a seed A p k).mp hit
  have same (w : World) : rawInput a seed r.1 w = addr w := fixed_input a seed ps p w r ok
  obtain ⟨ag,_,stable⟩ := Restoration.retain a seed A p r ok clean
  rw [same] at hit good ag stable
  let x := addr p
  let k := visitKey a seed A p x
  let base : Completion k.2 x (profile p x) := ⟨p,ag,rfl⟩
  change FreshProfile k.2 x (profile p x) at good
  let q := advance a seed ps p
  have agree : RoK.Agrees q k.2 := by
    change RoK.Agrees (edit x base.val (gammaAt x p + 1)) k.2
    rw [Restoration.edit_eq good base]
    exact (withGamma good base _).property.1
  obtain ⟨input,key⟩ := stable q agree
  rw [same] at input
  constructor
  · change retreat a seed ps q = p
    rw [retreat,input]
    exact edit_back good base
  · intro acc safe
    obtain ⟨s,out⟩ := Option.isSome_iff_exists.mp acc
    refine Restoration.step_hit a seed A p k hit good ?_
    refine (Restoration.select_iff a seed A q k).mpr ⟨s,out,safe,?_⟩
    have eq : rawInput a seed s.1 q = addr q := fixed_input a seed ps q q s out
    rw [eq,input]
    exact key.symm

end ProtogaLattice.Exec.IVC.HistoryHonest
