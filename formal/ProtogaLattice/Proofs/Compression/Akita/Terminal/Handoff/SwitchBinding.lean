import ProtogaLattice.Implementation.Compression.Akita.Terminal.Handoff.Witness

/-!
# Binding the level-six terminal witness at the end of the ring switch
Akita d50f700, `stages/ring_switch.rs::ring_switch_verifier_with_challenges`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSwitchBinding

open AkitaTerminalWitness AkitaAbsorbedWords AkitaOrdinaryChild AkitaTerminalFileEvidence AkitaRingSwitch
  AkitaRecursiveSwitch

def input (t : Trace) (n : Option UInt64) := n.elim t.cursor.state (fun w => t.cursor.state.set! 0 w)

def squeeze (t : Trace) (n : Option UInt64) : Trace :=
  let x := input t n
  ⟨⟨Keccak.keccakF x,0⟩,x::t.inputs⟩

attribute [local irreducible] Keccak.keccakF

theorem input_size (t : Trace) (n : Option UInt64) (ok : t.cursor.state.size=25) : (input t n).size=25 := by
  cases n <;> simp [input,ok,Array.set!]

theorem squeeze_size (t : Trace) (n : Option UInt64) (ok : t.cursor.state.size=25) : (squeeze t n).cursor.state.size=25 :=
  LaneCost.KeyTagKeccak.keccak_size (input t n) (input_size t n ok)

theorem retained (t : Trace) (n : Option UInt64) (ok : t.cursor.state.size=25) :
    CapacityEq (input t n) t.cursor.state := by
  intro i low high
  cases n with
  | none => rfl
  | some w =>
    change (t.cursor.state.set! 0 w)[i]! = _
    rw [lookup_set _ _ _ _ (by omega),ite_eq_right (by omega : 0≠i)]

theorem persists (l r : Trace) (u v : Option UInt64) (bad : Collides l r) :
    Collides (squeeze l u) (squeeze r v) := by
  obtain ⟨a,ha,b,hb,hit⟩ := bad
  exact ⟨a,List.mem_cons_of_mem _ ha,b,List.mem_cons_of_mem _ hb,hit⟩

theorem peel (l r : Trace) (u v : Option UInt64) (hl : l.cursor.state.size=25) (hr : r.cursor.state.size=25)
    (cap : CapacityEq (squeeze l u).cursor.state (squeeze r v).cursor.state) :
    Collides (squeeze l u) (squeeze r v) ∨ input l u=input r v := by
  by_cases same : input l u=input r v
  · exact Or.inr same
  · exact Or.inl ⟨_,List.mem_cons_self ..,_,List.mem_cons_self ..,input_size _ _ hl,input_size _ _ hr,same,cap⟩

theorem extends_collision (l r : Trace) (xs ys : List (Option UInt64)) (len : xs.length=ys.length)
    (bad : Collides l r) : Collides (xs.foldl squeeze l) (ys.foldl squeeze r) := by
  induction xs generalizing l r ys with
  | nil => cases ys <;> simp_all
  | cons x xs ih =>
    cases ys with
    | nil => contradiction
    | cons y ys => exact ih _ _ ys (Nat.succ.inj len) (persists _ _ _ _ bad)

theorem previous_capacity (l r : Trace) (xs ys : List (Option UInt64)) (hl : l.cursor.state.size=25) (hr : r.cursor.state.size=25)
    (len : xs.length=ys.length) (cap : CapacityEq (xs.foldl squeeze l).cursor.state (ys.foldl squeeze r).cursor.state) :
    Collides (xs.foldl squeeze l) (ys.foldl squeeze r) ∨ CapacityEq l.cursor.state r.cursor.state := by
  induction xs generalizing l r ys with
  | nil => cases ys <;> simp_all
  | cons x xs ih =>
    cases ys with
    | nil => contradiction
    | cons y ys =>
      have width := Nat.succ.inj len
      have lx := squeeze_size _ x hl
      have ry := squeeze_size _ y hr
      rcases ih _ _ ys lx ry width cap with bad | immediate
      · exact Or.inl bad
      rcases peel _ _ _ _ hl hr immediate with bad | same
      · exact Or.inl (extends_collision _ _ xs ys width bad)
      · right
        intro i low high
        exact (retained l x hl i low high).symm.trans ((congrArg (fun s : Array UInt64 => s[i]!) same).trans
          (retained r y hr i low high))

def draws (c : AkitaTerminalWitness.Checkpoint) : List (Option UInt64) :=
  [some c.tau0.nonce.val.toUInt64,none,none,some c.tau1.nonce.val.toUInt64]

def replay (s : Array UInt64) (c : AkitaTerminalWitness.Checkpoint) :=
  (draws c).foldl squeeze (squeeze (AkitaTerminalWitness.trace s c) none)

theorem tau0_end (start : Array UInt64) (raw : CompressedArgument.Bytes) (site : Site 4096)
    (ok : draw 4096 5 17 start raw=some site) :
    site.continuation.state=Keccak.keccakF (Keccak.keccakF (workState start site.nonce.val)) := by
  obtain ⟨_,_,_,n,chosen,_,out⟩ := (draw_iff _ _ _ (by decide) _ _ _).mp ok
  have size : poolWords 17=some 37 := by decide
  cases Option.some.inj (chosen.symm.trans size)
  rw [←out]
  unfold challengePool AkitaFoldResponse.Stream.take
  simp [AkitaFoldResponse.blocks]

theorem tau1_end (start : Array UInt64) (raw : CompressedArgument.Bytes) (site : Site 1024)
    (ok : draw 1024 3 4 start raw=some site) : site.continuation.state=workState start site.nonce.val := by
  obtain ⟨_,_,_,n,chosen,_,out⟩ := (draw_iff _ _ _ (by decide) _ _ _).mp ok
  have size : poolWords 4=some 10 := by decide
  cases Option.some.inj (chosen.symm.trans size)
  rw [←out]
  rfl

set_option maxRecDepth 8192 in
theorem replay_end (row : ℕ × ℕ) (r : AkitaRecursiveFold.Checkpoint) (u : AkitaTerminalWitness.Checkpoint)
    (ok : readAt row 6 r=some ⟨lastSwitch,u⟩) : (replay r.continuation.state u).cursor.state=u.tau1.continuation.state := by
  obtain ⟨_,tail,_,_,_,left,right⟩ := (AkitaRecursiveSwitch.read_iff lastSwitch r u (by decide)).mp ((readAt_iff ..).mp ok).2
  rw [tau1_end _ _ _ right,tau0_end _ _ _ left]
  unfold replay draws
  simp only [List.foldl_cons,List.foldl_nil,squeeze,input,Option.elim_some,Option.elim_none,trace_input]
  rfl

attribute [local irreducible] AkitaTerminalWitness.words AkitaAbsorbedWords.absorb squeeze

set_option maxRecDepth 8192 in
theorem exit_binding (row other : ℕ × ℕ) (r s : AkitaRecursiveFold.Checkpoint) (u v : AkitaTerminalWitness.Checkpoint)
    (left : readAt row 6 r=some ⟨lastSwitch,u⟩) (right : readAt other 6 s=some ⟨lastSwitch,v⟩)
    (cap : CapacityEq u.tau1.continuation.state v.tau1.continuation.state) :
    Collides (replay r.continuation.state u) (replay s.continuation.state v) ∨ u.payload=v.payload := by
  let l := AkitaTerminalWitness.trace r.continuation.state u
  let h := AkitaTerminalWitness.trace s.continuation.state v
  have size (row : ℕ × ℕ) (r : AkitaRecursiveFold.Checkpoint) (c : AkitaTerminalWitness.Checkpoint)
      (ok : readAt row 6 r=some ⟨lastSwitch,c⟩) : (AkitaTerminalWitness.trace r.continuation.state c).cursor.state.size=25 := by
    have valid := ((AkitaRecursiveSwitch.read_iff lastSwitch r c (by decide)).mp ((readAt_iff ..).mp ok).2).1
    unfold AkitaTerminalWitness.trace
    exact (aligned_trace ⟨r.continuation.state,0⟩ ⟨r.continuation.state,0⟩ (words c) (words c)
      ⟨valid,show 0≤17 by decide⟩ ⟨valid,show 0≤17 by decide⟩ rfl rfl).1.1
  have ls : l.cursor.state.size=25 := size row r u left
  have hs : h.cursor.state.size=25 := size other s v right
  rw [←replay_end row r u left,←replay_end other s v right] at cap
  rcases previous_capacity (squeeze l none) (squeeze h none) (draws u) (draws v)
    (squeeze_size _ _ ls) (squeeze_size _ _ hs) rfl cap with bad | previous
  · exact Or.inl bad
  rcases peel l h none none ls hs previous with bad | same
  · exact Or.inl (extends_collision _ _ (draws u) (draws v) rfl bad)
  change l.cursor.state=h.cursor.state at same
  change (AkitaTerminalWitness.trace _ _).cursor.state=(AkitaTerminalWitness.trace _ _).cursor.state at same
  rw [trace_input,trace_input] at same
  rcases alpha_binding row other r s u v left right (congrArg _ same) with bad | equal
  · exact Or.inl (extends_collision _ _ (draws u) (draws v) rfl (persists _ _ none none bad))
  · exact Or.inr equal

attribute [local irreducible] AkitaTerminalFileComparison.compareFiles AkitaTerminalFileComparison.Consistent
  AkitaTerminalFileEvidence.findCapacity AkitaTerminalCheck.loadMatrix rows replay

open AkitaTerminalCheck AkitaTerminalFileFork AkitaTerminalFileCapture AkitaTerminalFileComparison AkitaTerminalFileEvidence
  AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding CompressedArgument in
theorem compared (row other : ℕ × ℕ) (r s : AkitaRecursiveFold.Checkpoint) (u v : AkitaTerminalWitness.Checkpoint)
    (left : readAt row 6 r=some ⟨lastSwitch,u⟩) (right : readAt other 6 s=some ⟨lastSwitch,v⟩)
    (cap : CapacityEq u.tau1.continuation.state v.tau1.continuation.state)
    (b d : Boundary) (budget : b.budget=d.budget) (a h : OracleRun Bytes) (p q : World)
    (fs gs : Files) (k : Fin 5) (z w : Z)
    (first : Recovered (carry b u) a p fs k z) (second : Recovered (carry d v) h q gs k w) :
    (∃ l t, findCapacity (replay r.continuation.state u) (replay s.continuation.state v)=some (l,t) ∧
      Witness (replay r.continuation.state u) (replay s.continuation.state v) l t) ∨
    ∃ A out, loadMatrix b.budget=some A ∧ compareFiles (carry b u) (carry d v) fs gs k=some out ∧ Consistent A z w out := by
  cases found : findCapacity (replay r.continuation.state u) (replay s.continuation.state v) with
  | some pair =>
    obtain ⟨l,t⟩ := pair
    exact Or.inl ⟨l,t,rfl,capacity_sound _ _ _ _ found⟩
  | none =>
    have same := (exit_binding row other r s u v left right cap).resolve_left (capacity_none _ _ found)
    exact Or.inr (recovered_compare (carry b u) (carry d v) a h p q fs gs k z w first second budget
      (congrArg rows same) (congrArg (fun p : Payload => p.2.val) same))

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSwitchBinding
