import K30RomSealRepackLayers

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 200000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open Fresh24.W24Link (Row)
open K30V29W29 hiding mass
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable
noncomputable section

open Layers

variable (s : Supply) (A : Fresh.Key) (V : Targets) (z : Branch)

def stage : Fin 5 → ℕ := ![200,272,357,438,532]

def update (j : Fin 5) (r : Reply) : Branch :=
  {z with answers := Function.update z.answers j r}


theorem fixed₂ (j : Fin 5) (le : 1 ≤ j.val) (r : Reply) :
    output₂ s A (update z j r) = output₂ s A z := by
  have ne : (0 : Fin 5) ≠ j := by omega
  unfold output₂ update
  simp only [Function.update_of_ne ne]

theorem fixed₃ (j : Fin 5) (le : 2 ≤ j.val) (r : Reply) :
    output₃ s A (update z j r) = output₃ s A z := by
  have ne : (1 : Fin 5) ≠ j := by omega
  have eq : challenge₃ s A (update z j r) = challenge₃ s A z := by
    funext b
    simp only [challenge₃,slots₃,update,Function.update_of_ne ne]
    rfl
  unfold output₃
  rw [eq,fixed₂ s A z j (by omega)]
  rfl

theorem fixed₄ (j : Fin 5) (le : 3 ≤ j.val) (r : Reply) :
    output₄ s A (update z j r) = output₄ s A z := by
  have ne : (2 : Fin 5) ≠ j := by omega
  have eq : challenge₄ s A (update z j r) = challenge₄ s A z := by
    funext b
    simp only [challenge₄,slots₄,update,Function.update_of_ne ne]
    rfl
  unfold output₄
  rw [eq,fixed₃ s A z j (by omega)]
  rfl

theorem fixed₅ (j : Fin 5) (le : 4 ≤ j.val) (r : Reply) :
    output₅ s A (update z j r) = output₅ s A z := by
  have ne : (3 : Fin 5) ≠ j := by omega
  have eq : challenge₅ s A (update z j r) = challenge₅ s A z := by
    funext b
    simp only [challenge₅,slots₅,update,Function.update_of_ne ne]
    rfl
  unfold output₅
  rw [eq,fixed₄ s A z j (by omega)]
  rfl

theorem fixed (i j : Fin 5) (le : i ≤ j) (r : Reply) :
    write s A (update z j r) i = write s A z i := by
  fin_cases i
  · rfl
  · change 1 ≤ j.val at le
    simp only [write,fixed₂ s A z j le]
    rfl
  · change 2 ≤ j.val at le
    simp only [write,fixed₃ s A z j le]
    rfl
  · change 3 ≤ j.val at le
    simp only [write,fixed₄ s A z j le]
    rfl
  · change 4 ≤ j.val at le
    simp only [write,fixed₅ s A z j le]
    rfl
private theorem future (i j : Fin 5) (later : j < i) :
    108 + stage j < Wire.commitAt i ∧ 108 + stage j < Wire.openAt i := by
  revert i j
  decide

theorem stable (j : Fin 5) (r : Reply) (k : ℕ) (early : k ≤ stage j) :
    Wire.visible (certificate s A (update z j r)).opening (108+k) =
    Wire.visible (certificate s A z).opening (108+k) := by
  refine congrArg (fun f => {Wire.visible z.cert.opening (108+k) with fold := f})
    (show (Wire.visible (certificate s A (update z j r)).opening (108+k)).fold =
      (Wire.visible (certificate s A z).opening (108+k)).fold from ?_)
  unfold Wire.visible
  funext i
  by_cases le : i ≤ j
  · simp only [certificate,fixed s A z i j le]
  · obtain ⟨a,b⟩ := future i j (by omega)
    simp only [show ¬Wire.commitAt i ≤ 108+k by omega,
      show ¬Wire.openAt i ≤ 108+k by omega,ite_false]

private theorem stage_le (i : Fin 5) : stage i ≤ 532 := by revert i; decide

private theorem ordered (i j : Fin 5) (le : i ≤ j) : stage i ≤ stage j := by
  revert i j
  decide

def address (i : Fin 5) : Key Body :=
  let w := stream (present V (certificate s A z))
  ⟨w 0,(List.range (stage i)).map (fun j => w (j+1)),by
    rw [List.length_map,List.length_range]
    exact (stage_le i).trans (by decide)⟩

theorem unchanged (i j : Fin 5) (le : i ≤ j) (r : Reply) :
    address s A V (update z j r) i = address s A V z i := by
  have eq (k : ℕ) (hk : k ≤ stage i) :
      stream (present V (certificate s A (update z j r))) k =
      stream (present V (certificate s A z)) k := by
    have ok := hk.trans ((stage_le i).trans (show 532 ≤ 627 by decide))
    rw [staged _ _ _ ok, staged _ _ _ ok,stable s A z j r k (hk.trans (ordered i j le))]
    simp only [Certificate.body,certificate,update]
  apply Address.ext
  · exact eq 0 (Nat.zero_le _)
  · apply List.map_congr_left
    intro k hk
    exact eq _ (List.mem_range.mp hk)

variable (h : Oracle Body)

def draw : ℕ → Branch
  | 0 => z
  | k+1 =>
    let old := draw k
    if room : k < 5 then
      let j : Fin 5 := ⟨k,room⟩
      update old j (h (address s A V old j))
    else old

theorem consistent (k : ℕ) (i : Fin 5) (hi : i.val < k) :
    (draw s A V z h k).answers i = h (address s A V (draw s A V z h k) i) := by
  induction k with
  | zero => omega
  | succ k ih =>
    rw [draw]
    dsimp only
    split
    · rename_i room
      let j : Fin 5 := ⟨k,room⟩
      have le : i ≤ j := Nat.le_of_lt_succ hi
      rw [unchanged _ _ _ _ i j le]
      by_cases same : i = j
      · subst i
        exact Function.update_self _ _ _
      · exact (Function.update_of_ne same _ _).trans (ih (show i.val < j.val from (show i < j from lt_of_le_of_ne le same)))
    · exact ih (by omega)

theorem prior (g : Oracle Body)
    (agree : ∀ k : Key Body, k.rest.length < 626 → h k = g k) (n : ℕ) :
    draw s A V z h n = draw s A V z g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [draw,draw,ih]
    dsimp only
    split
    · rename_i room
      let j : Fin 5 := ⟨n,room⟩
      rw [agree (address s A V (draw s A V z g n) j) (by
        simp only [address,List.length_map,List.length_range]
        exact lt_of_le_of_lt (stage_le j) (by decide))]
    · rfl

theorem prefix_stable (x : Last.Input) (n : Fin 4096) (k : ℕ) (early : k ≤ 532) :
    stream (present x.targets (Last.result s x.targets x.cert x.table x.slot n h)) k =
    stream (present x.targets x.cert) k := by
  unfold Last.result
  rw [Last.before _ _ _ _ _ _ _ _ (by omega),Pages.prior _ _ _ _ _ _ (by change k < 626; omega)]
  have same : (Last.pending s x.cert x.table).body k = x.cert.body k := rfl
  rw [staged _ _ _ (by omega), staged _ _ _ (by omega),same]
  have unseen : ¬641 ≤ 108+k := by omega
  have later : ¬734 ≤ 108+k := by omega
  have final : ¬735 ≤ 108+k := by omega
  simp only [Wire.visible,Last.pending,Last.prepare,Last.issue,unseen,later,final,ite_false]

theorem recorded (i : Fin 5) (n : Fin 4096) :
    let x := Last.handoff s A (send s A z V)
    (Last.recordedPath s A x n h).reply (stage i) = some (h (address s A V z i)) := by
  let x := Last.handoff s A (send s A z V)
  dsimp only [Last.recordedPath,Last.path]
  have room : stage i < maxStages := lt_of_le_of_lt (stage_le i) (by decide)
  rw [Registered.recorded _ _ _ _ room, path_key _ _ _ _ room.le]
  apply congrArg some
  apply congrArg h
  apply Address.ext
  · exact prefix_stable s h x n 0 (by decide)
  · apply List.map_congr_left
    intro k hk
    exact prefix_stable s h x n _ (le_trans (List.mem_range.mp hk) (stage_le i))

theorem replay (i : Fin 5) (n : Fin 4096) :
    let y := draw s A V z h 5
    let x := Last.handoff s A (send s A y V)
    (Last.recordedPath s A x n h).reply (stage i) = some (y.answers i) := by
  dsimp only
  rw [consistent s A V z h 5 i i.isLt]
  exact recorded s A V _ h i n

def assemble (seed : Oracle Body → Branch) :=
  send s A (draw s A V (seed h) h 5) V

theorem causal (seed : Oracle Body → Branch)
    (early : ∀ u v : Oracle Body, (∀ k : Key Body, k.rest.length < 626 → u k = v k) →
      seed u = seed v) (g : Oracle Body) (agree : ∀ k : Key Body, k.rest.length < 626 → h k = g k) :
    assemble s A V h seed = assemble s A V g seed := by
  unfold assemble
  rw [early h g agree,prior s A V (seed g) h g agree]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.stage
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.update
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.stable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.address
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.unchanged
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.draw
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.consistent
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.prefix_stable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.recorded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.replay
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.assemble
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.causal
namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

variable (b : Setup) (i : Seed)
variable (s : Supply) (h : Oracle) (test : Serialized.Test) (fs : Serialized.Oracle b i)
  (hash : Compact.Hash)

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (mass)
variable (w : Inputs b i) (seed : Oracle → Ajtai.Repack.Layers.Branch)

abbrev assemble :=
  Ajtai.Repack.Draws.assemble s (Origin.key (matrix b i)) (targets b i (headers b i w)) h seed

private theorem fixed_targets (A : Fresh.Key) (V : Ajtai.Targets) (y : Ajtai.Repack.Layers.Branch) :
    {Ajtai.Repack.Layers.send s A y V with targets := V} = Ajtai.Repack.Layers.send s A y V := rfl

attribute [local irreducible] registered

theorem assembled_replies (j : Fin 5) (n : Fin 4096) :
    let A := Origin.key (matrix b i)
    let V := targets b i (headers b i w)
    let x := finalInput b i s w (assemble b i s h w seed)
    (Ajtai.Repack.Last.recordedPath s A x n h).reply (Ajtai.Repack.Draws.stage j) =
      some ((Ajtai.Repack.Draws.draw s A V (seed h) h 5).answers j) := by
  dsimp only [finalInput,assemble,Ajtai.Repack.Draws.assemble]
  rw [fixed_targets]
  exact Ajtai.Repack.Draws.replay s (Origin.key (matrix b i)) (targets b i (headers b i w)) (seed h) h j n

theorem assembled_failure (raw : Serialized.Submission) (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) raw).eval fs hash = some v)
    (run : matchesRun b i w v.packet)
    (base : ∀ u, registered b i s u test fs hash .kind15 (.inl raw))
    (early : ∀ u v : Oracle, (∀ k : Ajtai.Key Ajtai.Body, k.rest.length < 626 → u k = v k) →
      seed u = seed v) (kept : Key20.Kept) :
    let select := fun u => assemble b i s u w seed
    let input := fun u => finalInput b i s w (select u)
    mass {u | ¬issued b i s u test fs hash w select raw} ≤
      mass {u | ∃ n, Ajtai.Repack.Last.search s (input u) u = some n ∧
        ¬played b i s u w (select u) n} +
      (mass {u | Ajtai.Repack.Last.rate (input u) < 1/16} + 1/2^46) := by
  exact registered_failure b i s test fs hash w (fun u => assemble b i s u w seed)
    raw v read run base (fun u => Ajtai.Repack.Draws.causal s (Origin.key (matrix b i))
      (targets b i (headers b i w)) u seed early) kept

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.assemble
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.assembled_replies
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.assembled_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.fixed₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.fixed₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.fixed₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Draws.fixed₅
