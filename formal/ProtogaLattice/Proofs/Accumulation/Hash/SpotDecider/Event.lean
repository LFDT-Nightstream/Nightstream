import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Count
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Event

/-!
# The spot-check decider: an accepted far message is a squeeze event

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R), whose
final decider this one relaxes. The deterministic part of the
decider's soundness, on one permutation `σ` and one trace. It follows the compiled step's
(`Proofs.Accumulation.Hash.Compiled.Fixed`, `Proofs.Accumulation.Hash.Compiled.Event`) for a
transcript of one absorb and one squeeze.

* `capEsc_subset_spotEsc`, `chainsUnique_of_spotEsc`, `SpotNamed.append`, `spotNamed_target`:
  on a trace with no escape of `spotEsc` the sponge's chains are unique, and an input named at a
  forward query stays named at that state.
* `readWord_spot_fixed`: **the word under a named root is fixed at the query.** On such a
  trace, the word read under the root of an accumulator named at a forward query is the same
  read before the query and read at the end.
* `readAcc_eq_of_spotAcceptsOn`: where the decider accepts on a trace with no escape of
  `treeEsc` that holds its calls, the word read under the root has the symbol of the message's
  codeword at every squeezed position.
* `spot_visits`: for a computation whose trace has no escape of `spotEsc` and holds the calls of
  the decider's sponge, a far message whose codeword agrees with the read word at every
  squeezed position is a visit of `squeezeEvent queries (spotBad roots)`.
* `near_of_spotDecideM`: **off the escapes and the squeeze event, the decider's message is
  near its accumulator.** Where the decider accepts inside a computation with neither, the
  accumulator's claim holds of the message's codeword, which is within the radius of the word
  read under the root from the computation's trace.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {D : SpotDecider F c} {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}
  {tr₀ tr₁ : List (PermQuery (Block F r c) × Block F r c)} {q y : Block F r c}
  {a : AccInstance Z.acc.Digest K m κ ν} {w : Fin k → K}

theorem capEsc_subset_spotEsc (h : List (Block F r c × Block F r c))
    (e : PermQuery (Block F r c)) : capEsc roots h e ⊆ Z.spotEsc D roots h e := by
  intro u hu
  simp only [spotEsc, treeEsc, mem_union]
  tauto

/-- Chains are unique among the pairs known after a prefix of a trace with no escape of
`spotEsc`. -/
theorem chainsUnique_of_spotEsc {b b' : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ b ++ b', e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.spotEsc D roots) [] (b ++ b')) :
    ChainsUnique roots (known [] b) :=
  chainsUnique_known (fun e he => htr e (List.mem_append_left _ he)) (by simp [Agrees])
    chainsUnique_nil fun h => hE (by
      rw [traceEscapes_append]
      exact Or.inl (traceEscapes_mono (capEsc_subset_spotEsc (Z := Z) (D := D)) h))

/-- An input named at a state stays named there after more of an escape-free trace. -/
theorem SpotNamed.append (hnamed : Z.SpotNamed D roots (known [] tr₀) q a w)
    {b b' : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ (tr₀ ++ b) ++ b', e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.spotEsc D roots) [] ((tr₀ ++ b) ++ b')) :
    Z.SpotNamed D roots (known [] (tr₀ ++ b)) q a w := by
  unfold SpotNamed at hnamed ⊢
  exact backTrack_mono (fun _ hp => mem_known_append hp) (chainsUnique_of_spotEsc htr hE) hnamed

/-- After the forward query at a state where an input is named, the state or a known input is
named with that input. -/
theorem spotNamed_target (hnamed : Z.SpotNamed D roots (known [] tr₀) q a w)
    (htr : ∀ e ∈ tr₀ ++ (.inl q, y) :: tr₁, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.spotEsc D roots) [] (tr₀ ++ (.inl q, y) :: tr₁))
    {b tr₃ : List (PermQuery (Block F r c) × Block F r c)} {x' y' : Block F r c}
    (h₂ : (.inl q, y) :: tr₁ = b ++ (.inl x', y') :: tr₃) :
    ∃ z ∈ insert (PermQuery.point (.inl x' : PermQuery (Block F r c)))
        (dom (known [] (tr₀ ++ b))), Z.SpotNamed D roots (known [] (tr₀ ++ b)) z a w := by
  have hsplit : tr₀ ++ (.inl q, y) :: tr₁ = (tr₀ ++ b) ++ (.inl x', y') :: tr₃ := by
    rw [h₂, List.append_assoc]
  rw [hsplit] at htr hE
  refine ⟨q, ?_, hnamed.append htr hE⟩
  cases b with
  | nil =>
    obtain rfl : q = x' := by simpa using congrArg (fun e => e.1) (List.cons.inj h₂).1
    exact mem_insert_self _ _
  | cons e b' =>
    obtain rfl : (.inl q, y) = e := (List.cons.inj h₂).1
    refine mem_insert_of_mem ?_
    simp only [dom, List.mem_toFinset, List.mem_map]
    exact ⟨(q, y), mem_known.mpr (Or.inr ⟨(.inl q, y), by simp, rfl⟩), rfl⟩

/-- **The word under a named root is fixed at the query.** On a trace of `σ` with no escape of
`spotEsc`, the word read under the root of an accumulator named at a forward query is the same
read before the query and read at the end. -/
theorem readWord_spot_fixed (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (hnamed : Z.SpotNamed D roots (known [] tr₀) q a w)
    (htr : ∀ e ∈ tr₀ ++ (.inl q, y) :: tr₁, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.spotEsc D roots) [] (tr₀ ++ (.inl q, y) :: tr₁)) (n h : ℕ) :
    Z.acc.readWord n h (tr₀ ++ (.inl q, y) :: tr₁) a.root = Z.acc.readWord n h tr₀ a.root := by
  refine Z.acc.readWord_append_eq_of_targets hal han haa htr
    (capEsc_subset_spotEsc (Z := Z) (D := D)) (fun h e u hu => ?_) (fun h e u hu => ?_)
    (fun b x' y' tr₃ h₂ u hu => ?_) hE n h
  · simp only [spotEsc, treeEsc, mem_union]
    tauto
  · simp only [spotEsc, mem_union]
    tauto
  · obtain ⟨z, hz, hzn⟩ := spotNamed_target hnamed htr hE h₂
    have hmem : u ∈ univ.filter fun v : Block F r c =>
        digestOf Z.acc.digest v.1 ∈ Z.spotTargets D roots (known [] (tr₀ ++ b)) (.inl x') :=
      Finset.mem_filter.mpr ⟨mem_univ _, by
        classical
        rw [spotTargets, Finset.mem_filter]
        exact ⟨mem_univ _, z, hz, a, w, hzn, (Finset.mem_filter.mp hu).2⟩⟩
    simp only [spotEsc, mem_union]
    tauto

/-- **The read word has the opened symbols.** On a trace of `σ` with no escape of `treeEsc`
that holds the decider's calls, if the decider accepts on `σ`, the word read under the root has
the symbol of the message's codeword at every squeezed position. -/
theorem readAcc_eq_of_spotAcceptsOn (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    {tr : List (PermQuery (Block F r c) × Block F r c)} (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr) {W : Z.SpotOpening D}
    (hin : ∀ p ∈ (Z.spotDecideM D a W).trace σ, p ∈ known [] tr)
    (hacc : Z.SpotAcceptsOn D σ a W) (j : Fin D.queries) :
    Z.readAcc tr a.root (Z.spotPositions D (Z.spotSqueezeOn D σ a W.msg) j) =
      Z.step.code.encode W.msg (Z.spotPositions D (Z.spotSqueezeOn D σ a W.msg) j) := by
  obtain ⟨hs, hv, hdir, -⟩ := hacc
  have hread := Z.acc.readWord_eq_of_opensOn (n := 2 ^ ν) hal han had har htr hEa
    (j := binEquiv ν (Z.spotPositions D (Z.spotSqueezeOn D σ a W.msg) j))
    ⟨W.paths j, hdir j, fun p hp => hin p (Z.mem_trace_spotDecideM_path D σ a W hs j hp), hv j⟩
  simp [readAcc, hread]

variable [DecidableEq K]

/-- **A far message that the read word agrees with at every squeezed position is a squeeze
event.** Let the trace of `B` on `σ` have no escape of `spotEsc roots`, for roots that hold the
decider's tag and the tree's capacities, and let it hold the calls of the decider's sponge on
an accumulator and a message. If the message is far from the accumulator on the whole trace and
its codeword has the read word's symbol at every position that `σ` gives, then `B` makes a
forward query, which the pairs before it do not answer, at a state from which the sponge
squeezes `queries` elements in `spotBad roots` of those pairs and the state. -/
theorem spot_visits {β : Type} {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β}
    (htag : D.tag ∈ roots) (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (haa : Z.acc.arity * Z.acc.digest ≤ r) (hr : 0 < r) (hn : 0 < D.queries)
    (hin : ∀ p ∈ (Duplex.run D.tag (Z.spotOps D a w)).trace σ, p ∈ known [] (B.trace (answer σ)))
    (hE : ¬ PermEscapes (Z.spotEsc D roots) B [] σ)
    (hfar : Z.SpotFar (B.trace (answer σ)) a w)
    (hagree : ∀ j, Z.readAcc (B.trace (answer σ)) a.root
        (Z.spotPositions D (Z.spotSqueezeOn D σ a w) j) =
      Z.step.code.encode w (Z.spotPositions D (Z.spotSqueezeOn D σ a w) j)) :
    PermutationVisits.visits (Duplex.squeezeEvent D.queries (Z.spotBad D roots)) B [] σ () := by
  have htr : ∀ e ∈ B.trace (answer σ), e.2 = answer σ e.1 :=
    fun e he => OracleComp.eq_of_mem_trace he
  rw [permEscapes_iff_traceEscapes] at hE
  have hops : Z.spotOps D a w =
      [SpongeOp.absorb (Z.spotInput a w)] ++ [SpongeOp.squeeze D.queries] := rfl
  generalize hpre : [SpongeOp.absorb (Z.spotInput a w)] = pre at hops
  have hfull : ((Duplex.run D.tag pre).run σ).1.squeezePos = Fin.last r := by
    rw [← hpre]
    exact Duplex.squeezePos_run_append_absorb D.tag [] _ σ
  have hq := Duplex.mem_trace_run_append_squeeze D.tag pre hn σ hfull
  rw [← hops] at hq
  have hpreT : ∀ p ∈ (Duplex.run D.tag pre).trace σ, p ∈ known [] (B.trace (answer σ)) :=
    fun p hp => hin p (Duplex.mem_trace_run_of_prefix _ ⟨_, hops.symm⟩ _ hp)
  have hch : BTChain roots (known [] (B.trace (answer σ)))
      ((Duplex.run D.tag pre).run σ).1.block
      (((Duplex.run D.tag pre).trace σ).reverse ++ []) :=
    Duplex.btChain_follows (Duplex.follows_run σ D.tag pre) hpreT htag
  obtain ⟨tr₀, tr₁, hsplit, hfresh, -, hch₀⟩ :=
    forward_fresh_of_btChain (capEsc_subset_spotEsc (Z := Z) (D := D) (roots := roots)) _ htr hE
      (((Duplex.run D.tag pre).run σ).1.block, σ ((Duplex.run D.tag pre).run σ).1.block)
      (hin _ hq) _ hch
  dsimp only at hsplit hfresh hch₀
  rw [hsplit] at htr hE hfar hagree
  have hpre₀ : ∀ p ∈ (Duplex.run D.tag pre).trace σ, p ∈ known [] tr₀ :=
    fun p hp => mem_of_btChain hch₀ p (by simp [hp])
  have hnamed : Z.SpotNamed D roots (known [] tr₀) ((Duplex.run D.tag pre).run σ).1.block a w := by
    have h := Duplex.backTrack_run_end htag pre (chainsUnique_of_spotEsc htr hE) hpre₀
    rw [← hpre] at h ⊢
    exact h
  have hval : Z.spotSqueezeOn D σ a w =
      Duplex.squeezed σ ((Duplex.run D.tag pre).run σ).1.block D.queries := by
    rw [spotSqueezeOn, hops, run_append_squeeze, stateOn_eq_run,
      Duplex.squeeze_run_eq_squeezed σ (m := D.queries) (Nat.le_mul_of_pos_right _ hr) _ hfull]
  have hword : Z.readAcc (tr₀ ++ (.inl ((Duplex.run D.tag pre).run σ).1.block,
      σ ((Duplex.run D.tag pre).run σ).1.block) :: tr₁) a.root = Z.readAcc tr₀ a.root := by
    funext p
    simp only [readAcc, readWord_spot_fixed hal han haa hnamed htr hE]
  refine Duplex.visits_squeezeEvent_of_trace _ _ σ B [] tr₀ tr₁ _ _ hsplit hfresh ?_
  rw [spotBad, mem_listSet]
  refine ⟨Duplex.length_squeeze_run _ _ _, a, w, hnamed, ?_, fun j => ?_⟩
  · rw [SpotFar, readAcc_pairsTrace, ← hword]
    exact hfar
  · rw [readAcc_pairsTrace, ← hword, ← hval]
    exact hagree j

/-- **Off the escapes and the squeeze event, the decider's message is near its accumulator.**
Let the decider accept on `σ`, and let the trace of `B` on `σ` hold the decider's calls, have
no escape of `spotEsc roots` and not visit `squeezeEvent queries (spotBad roots)`. Then the
accumulator's claim holds of the message's codeword, and that codeword is within the radius of
the word read under the accumulator's root from the trace of `B`. -/
theorem near_of_spotDecideM {β : Type}
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} (htag : D.tag ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r) (hr : 0 < r)
    (hn : 0 < D.queries) {W : Z.SpotOpening D} (hrun : (Z.spotDecideM D a W).run σ = true)
    (hin : ∀ p ∈ (Z.spotDecideM D a W).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ B.trace (answer σ))
    (hE : ¬ PermEscapes (Z.spotEsc D roots) B [] σ)
    (hV : ¬ PermutationVisits.visits (Duplex.squeezeEvent D.queries (Z.spotBad D roots)) B []
      σ ()) :
    a.claim.Holds Z.step.code Z.step.system (Z.step.code.encode W.msg) ∧
      hammingDist (Z.readAcc (B.trace (answer σ)) a.root) (Z.step.code.encode W.msg) ≤
        Z.step.radius := by
  have hacc := (Z.run_spotDecideM D σ a W).mp hrun
  refine ⟨hacc.2.2.2, ?_⟩
  by_contra hfar
  have htr : ∀ e ∈ B.trace (answer σ), e.2 = answer σ e.1 :=
    fun e he => OracleComp.eq_of_mem_trace he
  have hin' : ∀ p ∈ (Z.spotDecideM D a W).trace σ, p ∈ known [] (B.trace (answer σ)) :=
    fun p hp => mem_known.mpr (Or.inr ⟨_, hin p hp, rfl⟩)
  have hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] (B.trace (answer σ)) :=
    fun h => hE ((permEscapes_iff_traceEscapes _ _ _ _).mpr (traceEscapes_mono (fun h e u hu => by
      simp only [spotEsc, mem_union]
      tauto) h))
  exact hV (spot_visits htag hal han haa hr hn
    (fun p hp => hin' p (Z.mem_trace_spotDecideM_sponge D σ a W hp)) hE (not_le.mp hfar)
    fun j => readAcc_eq_of_spotAcceptsOn hal han had har htr hEa hin' hacc j)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
