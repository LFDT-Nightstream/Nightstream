import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Check

/-! # Distinct terminal permutation states for colliding accumulator digests -/

namespace ProtogaLattice.Exec.IVC.CheckpointTargetTrace
open CheckpointTargetCheck Math AdaptiveFoldGame Circuit CheckpointPermutation RoK
attribute [local instance] fact_nonSquare_v1
local notation "root" => Exec.Duplex.rootOf HashDomain.accumulator.tag

def operations (u : FramedStateHash.Running) : List (SpongeOp (Fin Params.v1Modulus)) :=
  [.absorb (laneAccElems 2 u),.squeeze 4]

theorem distinct_terminal (p : Equiv.Perm Block) (u v : FramedStateHash.Running)
    (different : u ≠ v) (pairs : List (Block × Block)) (clean : ChainsUnique {root} pairs)
    (left : ∀ e ∈ (RoK.Duplex.run root (operations u)).trace p, e ∈ pairs)
    (right : ∀ e ∈ (RoK.Duplex.run root (operations v)).trace p, e ∈ pairs) :
    ((RoK.Duplex.run root (operations u)).run p).1.block ≠ ((RoK.Duplex.run root (operations v)).run p).1.block := by
  intro same
  have a := RoK.Duplex.backTrack_run_end (O := (p : Block → Block)) (by simp : root ∈ ({root} : Finset _)) (operations u) clean left
  have b := RoK.Duplex.backTrack_run_end (O := (p : Block → Block)) (by simp : root ∈ ({root} : Finset _)) (operations v) clean right
  rw [same,b] at a
  have shape : (operations u).map SpongeOp.erase = (operations v).map SpongeOp.erase := by
    simp only [operations,List.map_cons,List.map_nil,SpongeOp.erase,List.map_const',acc_words]
  have equal := RoK.Duplex.Layout.blocks_inj_same_schedule (r := 12) (by decide) root shape
  have pair := RoK.Search.found.inj a
  have blocks := Prod.mk.inj pair |>.2
  apply different
  apply laneAccElems_injective
  exact SpongeOp.absorb.inj (List.cons.inj (equal (List.reverse_inj.mp blocks).symm)).1

def fourWords (b : Block) := [b.1 0,b.1 1,b.1 2,b.1 3]

private theorem squeeze_words (p : Equiv.Perm Block) (st : RoK.DState (Fin Params.v1Modulus) 12 4)
    (full : st.squeezePos = Fin.last 12) :
    ((RoK.Duplex.squeeze st 4).run p).1 = fourWords ((RoK.Duplex.squeeze st 4).run p).2.block := by
  cases st with
  | mk b a n =>
    change n = Fin.last 12 at full
    subst n
    rfl

theorem hash_words (capacity : Fin 4 → Fin Params.v1Modulus) (p : Equiv.Perm Block) (xs : List (Fin Params.v1Modulus)) :
    (RoK.Duplex.hash (r := 12) capacity xs 4).run p = fourWords ((RoK.Duplex.run capacity [.absorb xs,.squeeze 4]).run p).1.block := by
  let st := (RoK.Duplex.absorb (RoK.Duplex.init (r := 12) capacity) xs).run p
  have full : st.squeezePos = Fin.last 12 := by simp only [st,RoK.Duplex.absorb,RoK.OracleComp.run_map]
  simpa only [RoK.Duplex.hash,RoK.Duplex.run,RoK.OracleComp.run_foldlM,List.foldl_cons,List.foldl_nil,RoK.Duplex.step,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,st] using squeeze_words p st full

theorem terminal_words (p : Equiv.Perm Block) (u : FramedStateHash.Running) :
    (digest u).run p = fourWords ((RoK.Duplex.run root (operations u)).run p).1.block :=
by
  unfold digest operations
  simpa only [Exec.Duplex.capacity, Exec.Duplex.rate] using hash_words root p (laneAccElems 2 u)
theorem projected_collision (p : Equiv.Perm Block) (u v : FramedStateHash.Running)
    (different : u ≠ v) (collision : (digest u).run p = (digest v).run p)
    (pairs : List (Block × Block)) (clean : ChainsUnique {root} pairs)
    (left : ∀ e ∈ (RoK.Duplex.run root (operations u)).trace p, e ∈ pairs)
    (right : ∀ e ∈ (RoK.Duplex.run root (operations v)).trace p, e ∈ pairs) :
    let x := ((RoK.Duplex.run root (operations u)).run p).1.block
    let y := ((RoK.Duplex.run root (operations v)).run p).1.block
    x ≠ y ∧ fourWords x = fourWords y :=
  ⟨distinct_terminal p u v different pairs clean left right,
    (terminal_words p u).symm.trans (collision.trans (terminal_words p v))⟩

end ProtogaLattice.Exec.IVC.CheckpointTargetTrace
