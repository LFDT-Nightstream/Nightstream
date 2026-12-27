import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Sound

/-!
# The spot check at positions that a verifier draws

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

The spot-check decider of `Spec.Accumulation.Hash.SpotDecider` reads its positions off a sponge
that absorbs the accumulated message. A verifier that does not hold the message cannot compute
them. Here the positions are named by any list of field elements, which a verifier draws as
coins after the root is fixed. Nothing in this module is a sponge.

* `SpotAcceptsAt`, `spotAcceptsOn_iff_at`: **the decider's checks at the positions of a list**,
  and the decider as those checks at the list that its sponge squeezes.
* `coinOpen`, `spotAcceptsAt_coinOpen`: **completeness at every list.** The honest opening of a
  witness at the positions of a list has the checks there.
* `coinDecideM`, `run_coinDecideM`, `mem_trace_coinDecideM_path`, `coinCalls`,
  `queryBound_coinDecideM`: the checks as a computation, its result and its calls.
* `coinBad`, `card_coinBad_le`, `spotShare`, `coinBad_density_le`: **the bad draws for one
  word.** For a word and a codeword farther apart than the radius, the draws at whose every
  position the two agree number at most `spotBound`, a share of at most
  `((2^ν − e − 1)/2^ν)^queries (1 + 2^ν/|F|)^queries`. It is a count for one fixed word: no
  query and no permutation enters.
* `RootFixed`: a root is the digest of a known output, or a child of a known input.
* `coinEsc`, `coinEscBound`, `card_coinEsc_le`, `card_coinEscapes_le`, `coinEscBound_le_spot`,
  `coinEscSum_le`: the escapes of the accumulators' tree, with no target of a sponge, their
  count and its closed form.
* `readAcc_append_of_rootFixed`: **the word under a fixed root does not change** on a trace
  with no escape.
* `readAcc_eq_of_spotAcceptsAt`: the read word has the opened symbols.
* `SpotAnchored`, `near_of_coinDecideM`: **an accepted opening that is spot-checked against the
  word under a fixed root is near its accumulator**: `near_of_spotDecideM` with drawn positions.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  (D : SpotDecider F c)

/-- **The spot-check decider's checks at the positions of the list `l`**, on `O`: every path
has the tree's height, every opening verifies against the accumulator's root, each path runs to
its position, and the accumulator's claim holds of the message's codeword. -/
def SpotAcceptsAt (O : Block F r c → Block F r c) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : Z.SpotOpening D) (l : List F) : Prop :=
  (∀ j, (W.paths j).length = Z.accHeight) ∧
    (∀ j, Z.acc.VerifiesOn O a.root
      (Z.coords (Z.step.code.encode W.msg (Z.spotPositions D l j))) (W.paths j)) ∧
    W.Decides a l

/-- The spot-check decider accepts exactly when its checks hold at the list that its sponge
squeezes. -/
theorem spotAcceptsOn_iff_at (O : Block F r c → Block F r c)
    (a : AccInstance Z.acc.Digest K m κ ν) (W : Z.SpotOpening D) :
    Z.SpotAcceptsOn D O a W ↔ Z.SpotAcceptsAt D O a W (Z.spotSqueezeOn D O a W.msg) :=
  Iff.rfl

/-- **The honest opening at the positions of `l`** of an accumulator's witness on `O`: the
witness's message, and the honest path to each position in the tree of the witness's word. -/
def coinOpen (O : Block F r c → Block F r c) (W : AccWitness K k ν) (l : List F) :
    Z.SpotOpening D :=
  ⟨W.msg, fun j => Z.acc.openAt O Z.accHeight (fun i => Z.coords ((cubeWord ν).symm W.word i))
    (binEquiv ν (Z.spotPositions D l j))⟩

variable {Z D} in
/-- **Completeness at every list.** Let the tree have a leaf for each of the word's `2^ν`
symbols and let the accumulator and a witness be in the accumulation relation with the tree's
commitment on `O`. Then the honest opening at the positions of any list has the decider's
checks there. -/
theorem spotAcceptsAt_coinOpen {O : Block F r c → Block F r c}
    {a : AccInstance Z.acc.Digest K m κ ν} {W : AccWitness K k ν}
    (hn : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hR : AccRelation (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code Z.step.system a W)
    (l : List F) : Z.SpotAcceptsAt D O a (Z.coinOpen D O W l) l := by
  obtain ⟨hroot, henc, hholds⟩ := hR
  have hsym : ∀ p : Fin ν → Bool, Z.coords (Z.step.code.encode W.msg p) =
      (fun i => Z.coords ((cubeWord ν).symm W.word i)) (binEquiv ν p) := fun p => by
    simp [henc, cubeWord]
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, ?_⟩
  · have h := congrArg List.length (Z.acc.map_fst_openAt O hn
      (fun i => Z.coords ((cubeWord ν).symm W.word i))
      (binEquiv ν (Z.spotPositions D l j)))
    rw [List.length_map, length_digits _ _ (lt_of_lt_of_le (Fin.isLt _) hn)] at h
    exact h
  · show Z.acc.VerifiesOn O a.root (Z.coords (Z.step.code.encode W.msg _)) _
    rw [hsym, hroot]
    exact Z.acc.verifiesOn_openAt O hn _ _
  · exact Z.acc.map_fst_openAt O hn _ _
  · show a.claim.Holds Z.step.code Z.step.system (Z.step.code.encode W.msg)
    rw [henc]
    exact hholds

section Computation

variable [DecidableEq F]

open Classical in
/-- **The checks at the positions of `l` as a computation**: reject an opening with a path of
another length than the tree's height, check the openings and decide. It runs no sponge. -/
noncomputable def coinDecideM (a : AccInstance Z.acc.Digest K m κ ν) (W : Z.SpotOpening D)
    (l : List F) : BlockComp F r c Bool :=
  if ∀ j, (W.paths j).length = Z.accHeight then
    (opensM Z.acc (W.openings a l)).bind fun ob => .pure (ob && decide (W.Decides a l))
  else .pure false

variable (O : Block F r c → Block F r c) (a : AccInstance Z.acc.Digest K m κ ν)
  (W : Z.SpotOpening D) (l : List F)

/-- The computation accepts on `O` exactly when `SpotAcceptsAt` holds. -/
theorem run_coinDecideM : (Z.coinDecideM D a W l).run O = true ↔ Z.SpotAcceptsAt D O a W l := by
  by_cases hW : ∀ j, (W.paths j).length = Z.accHeight
  · simp only [coinDecideM, hW, implies_true, ↓reduceIte, OracleComp.run_bind,
      OracleComp.run_pure', Bool.and_eq_true, decide_eq_true_eq, opensM_run, SpotAcceptsAt,
      true_and]
    refine and_congr ?_ Iff.rfl
    simp [SpotOpening.openings, List.mem_ofFn]
  · simp [coinDecideM, hW, SpotAcceptsAt]

/-- The computation's trace holds every call of each opened path, on an opening whose paths
have the tree's height. -/
theorem mem_trace_coinDecideM_path (hW : ∀ j, (W.paths j).length = Z.accHeight)
    (j : Fin D.queries) {p : Block F r c × Block F r c}
    (hp : p ∈ (Z.acc.pathDigestM (Z.coords (Z.step.code.encode W.msg
      (Z.spotPositions D l j))) (W.paths j)).trace O) :
    p ∈ (Z.coinDecideM D a W l).trace O := by
  simp only [coinDecideM, hW, implies_true, ↓reduceIte, OracleComp.trace_bind, trace_opensM]
  refine List.mem_append_left _ (List.mem_flatMap.mpr
    ⟨(a.root, Z.coords (Z.step.code.encode W.msg (Z.spotPositions D l j)), W.paths j), ?_, hp⟩)
  simp only [SpotOpening.openings, List.mem_ofFn]
  exact ⟨j, rfl⟩

/-- **The calls of the checks at drawn positions** at rate `r`: `queries` paths of the
accumulators' tree. -/
def coinCalls (r : ℕ) : ℕ :=
  D.queries * Z.acc.pathCalls r Z.accHeight

/-- The checks at drawn positions call the permutation at most `coinCalls r` times. -/
theorem queryBound_coinDecideM :
    (Z.coinDecideM (r := r) D a W l).QueryBound (Z.coinCalls D r) := by
  by_cases hW : ∀ j, (W.paths j).length = Z.accHeight
  · simp only [coinDecideM, hW, implies_true, ↓reduceIte]
    have hopen := queryBound_opensM (r := r) Z.acc Z.accHeight (W.openings a l) fun o ho => by
      obtain ⟨j, rfl⟩ := (List.mem_ofFn' _ _).mp ho
      exact hW j
    have hlen : (W.openings a l).length = D.queries := by simp [SpotOpening.openings]
    rw [hlen] at hopen
    exact (hopen.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun ob (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)
  · simp only [coinDecideM, hW, ↓reduceIte]
    exact .pure _ _

end Computation

/-! ## The bad draws for one word -/

section Count

variable [DecidableEq F] [Fintype F] [DecidableEq K]

open Classical in
/-- **The bad draws for the words `u` and `v`**: when the two are farther apart than the
radius, the draws of `queries` elements at whose every position they agree. -/
noncomputable def coinBad (u v : (Fin ν → Bool) → K) : Finset (Fin D.queries → F) :=
  univ.filter fun x => Z.step.radius < hammingDist u v ∧
    ∀ j, u (Z.spotPositions D (List.ofFn x) j) = v (Z.spotPositions D (List.ofFn x) j)

variable {Z D}

omit [DecidableEq F] in
/-- **The bad draws for one word number at most `spotBound`**, for values that are distinct and
below `|F|`. -/
theorem card_coinBad_le (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F) (u v : (Fin ν → Bool) → K) :
    #(Z.coinBad D u v) ≤ Z.spotBound D := by
  by_cases hfar : Z.step.radius < hammingDist u v
  · refine (card_le_card_of_injOn (fun x => List.ofFn x) (fun x hx => ?_)
      List.ofFn_injective.injOn).trans (card_agreeLists_le (D := D) hval hlt hfar)
    rw [mem_coe, coinBad, mem_filter] at hx
    exact mem_listSet.mpr ⟨List.length_ofFn, hx.2.2⟩
  · rw [coinBad, filter_false_of_mem fun x _ h => hfar h.1]
    exact Nat.zero_le _

variable (Z D) in
/-- **The share of the draws that `spotBound` counts**:
`((2^ν − e − 1)/2^ν)^queries (1 + 2^ν/|F|)^queries` for the radius `e`. -/
noncomputable def spotShare : ℝ :=
  (((2 ^ ν - Z.step.radius - 1 : ℕ) : ℝ) / (2 ^ ν : ℕ)) ^ D.queries *
    (1 + (2 ^ ν : ℝ) / Fintype.card F) ^ D.queries

omit [DecidableEq F] in
/-- **The bad draws for one word have density at most `spotShare`.** -/
theorem coinBad_density_le (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F) (u v : (Fin ν → Bool) → K) :
    (#(Z.coinBad D u v) : ℝ) / Fintype.card (Fin D.queries → F) ≤ Z.spotShare D := by
  have hq : (0 : ℝ) < Fintype.card F := by exact_mod_cast Fintype.card_pos
  have hcard : (Fintype.card (Fin D.queries → F) : ℝ) = (Fintype.card F : ℝ) ^ D.queries := by
    rw [Fintype.card_fun, Fintype.card_fin]
    push_cast
    rfl
  have hshare : 0 ≤ Z.spotShare D * (Fintype.card F : ℝ) ^ D.queries := by
    unfold spotShare
    positivity
  rw [hcard, div_le_iff₀ (pow_pos hq _)]
  refine (Nat.cast_le.mpr (card_coinBad_le hval hlt u v)).trans ?_
  exact Nat.floor_le hshare

end Count

/-! ## A fixed root -/

section Fixed

variable [DecidableEq F] [Fintype F]

/-- **The root is fixed on the trace**: it is the digest of a known output, or one of the
children in the rate of a known input. A prover that built the tree under the root has the
first. One query that reads the root as a child gives the second. -/
def RootFixed (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : Z.acc.Digest) : Prop :=
  ∃ p ∈ known [] tr, digestOf Z.acc.digest p.2.1 = rt ∨
    ∃ i < Z.acc.arity, chunkOf Z.acc.digest p.1.1 i = rt

/-- **The escape sets of the accumulators' tree**: a known capacity or a known output's digest
(`treeEsc`), and a child of a known input (`chunkEsc`). No root that a sponge absorbed is among
them. -/
noncomputable def coinEsc (roots : Finset (Fin c → F)) (h : List (Block F r c × Block F r c))
    (q : PermQuery (Block F r c)) : Finset (Block F r c) :=
  treeEsc roots (digestOf Z.acc.digest) h q ∪ chunkEsc Z.acc.arity Z.acc.digest h q

/-- **The number of escapes of the accumulators' tree** at `k` known inputs and `n` roots. -/
def coinEscBound (r n k : ℕ) : ℕ :=
  (2 * k + 1 + n) * Fintype.card (Fin r → F) +
    (k + (k + 1) * Z.acc.arity) * (Fintype.card F ^ (r - Z.acc.digest) * Fintype.card F ^ c)

variable {Z D}

/-- The escape sets of the accumulators' tree are small, for a digest within the rate. -/
theorem card_coinEsc_le (hda : Z.acc.digest ≤ r) (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    #(Z.coinEsc roots h q) ≤ Z.coinEscBound r #roots #(dom h) := by
  have hφ := fun g : Fin Z.acc.digest → F => card_digestOf_eq_le (r := r) (c := c) hda g
  have h₁ := card_treeEsc_le roots (digestOf Z.acc.digest) hφ h q
  have h₂ := card_chunkEsc_le Z.acc.arity hφ h q
  refine ((card_union_le _ _).trans (Nat.add_le_add h₁ h₂)).trans (le_of_eq ?_)
  unfold coinEscBound
  ring

/-- **Escapes of the accumulators' tree over a uniform permutation.** A computation of at most
`Q` forward and backward queries draws an escape of `coinEsc` on at most a
`∑_{k < Q} coinEscBound r #roots k / (|R||C| − k)` share of the permutations. -/
theorem card_coinEscapes_le (hda : Z.acc.digest ≤ r) (roots : Finset (Fin c → F)) {α : Type*}
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Equiv.Perm (Block F r c) | PermEscapes (Z.coinEsc roots) A [] σ} : ℚ) ≤
      permEscapeSum (Z.coinEscBound r #roots) (Fintype.card (Block F r c)) 0 Q *
        (Fintype.card (Block F r c)).factorial :=
  card_permEscapes_le _ _ (fun h q _ => card_coinEsc_le hda roots h q) hA

omit [DecidableEq F] in
/-- The escapes of the tree are at most those of the spot-check decider, which adds the roots
that its sponge absorbed. -/
theorem coinEscBound_le_spot (r n k : ℕ) : Z.coinEscBound r n k ≤ Z.spotEscBound r n k := by
  unfold coinEscBound spotEscBound
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _

omit [DecidableEq F] in
/-- **The escapes of the accumulators' tree in closed form.** With `N` at most the rates, at
least two capacities and a digest within the rate, the escape sum of `coinEscBound` at `n`
roots is at most the capacity collisions `(N² + n N)/(|F|^c − 1)` plus the digest events
`(α N (N − 1) + 2 β N)/|F|^digest` of `spotEscSum_le`. -/
theorem coinEscSum_le (n : ℕ) {N : ℕ} (hN : N ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (har : Z.acc.digest ≤ r) :
    permEscapeSum (Z.coinEscBound r n) (Fintype.card (Block F r c)) 0 N ≤
      ((N ^ 2 + n * N : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) +
        (((Z.acc.arity + 2) * (N * (N - 1)) + 2 * (Z.acc.arity + 1) * N : ℕ) : ℚ) /
          (Fintype.card F ^ Z.acc.digest : ℕ) := by
  have hcard : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by simp
  rw [hcard]
  exact (permEscapeSum_mono (fun k => coinEscBound_le_spot r n k) _ _ _).trans
    (spotEscSum_le n hN hC har)

variable {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}
  {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}

/-- **The word under a fixed root does not change.** On a trace of `σ` with no escape of
`coinEsc`, the word read under a root that is fixed on a prefix is the same read from the
prefix and from the whole trace. -/
theorem readAcc_append_of_rootFixed (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.coinEsc roots) [] (tr₁ ++ tr₂)) {rt : Z.acc.Digest}
    (fixed : Z.RootFixed tr₁ rt) : Z.readAcc (tr₁ ++ tr₂) rt = Z.readAcc tr₁ rt := by
  have stable := Z.acc.readWord_append_eq_of_targets hal han haa htr (esc := Z.coinEsc roots)
    (rt := rt)
    (fun h e u hu => by
      simp only [coinEsc, treeEsc, mem_union]
      tauto)
    (fun h e u hu => by
      simp only [coinEsc, treeEsc, mem_union]
      tauto)
    (fun h e u hu => by
      simp only [coinEsc, mem_union]
      tauto)
    (fun b x y tr₃ h₂ u hu => by
      have hd : digestOf Z.acc.digest u.1 = rt := (mem_filter.mp hu).2
      have hag : Agrees σ (known [] (tr₁ ++ b)) :=
        agrees_known (fun e he => htr e (by
          rw [h₂, ← List.append_assoc]
          exact List.mem_append_left _ he)) (by simp [Agrees])
      obtain ⟨p, hp, hfix⟩ := fixed
      have hp' : p ∈ known [] (tr₁ ++ b) := mem_known_append hp
      rcases hfix with hout | ⟨i, hi, hchild⟩
      · refine mem_union_left _ (mem_union_right _ ?_)
        simp only [digEsc, mem_filter, mem_univ, true_and, mem_image]
        exact ⟨p.2, ⟨p.1, (lookup_of_mem hag hp').1, (lookup_of_mem hag hp').2⟩, by rw [hout, hd]⟩
      · refine mem_union_right _ ?_
        simp only [chunkEsc, mem_filter, mem_univ, true_and, mem_biUnion, mem_insert, mem_image,
          mem_range]
        exact ⟨p.1, Or.inr (lookup_of_mem hag hp').1, i, hi, by rw [hchild, hd]⟩)
    hE (2 ^ ν) Z.accHeight
  funext p
  simp only [readAcc, stable]

/-- **The read word has the opened symbols.** On a trace of `σ` with no escape of `treeEsc`
that holds the calls of the checks at the positions of `l`, if the checks hold on `σ`, the word
read under the root has the symbol of the message's codeword at every position of `l`. -/
theorem readAcc_eq_of_spotAcceptsAt (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    {tr : List (PermQuery (Block F r c) × Block F r c)} (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    {a : AccInstance Z.acc.Digest K m κ ν} {W : Z.SpotOpening D} {l : List F}
    (hin : ∀ p ∈ (Z.coinDecideM D a W l).trace σ, p ∈ known [] tr)
    (hacc : Z.SpotAcceptsAt D σ a W l) (j : Fin D.queries) :
    Z.readAcc tr a.root (Z.spotPositions D l j) =
      Z.step.code.encode W.msg (Z.spotPositions D l j) := by
  obtain ⟨hs, hv, hdir, -⟩ := hacc
  have hread := Z.acc.readWord_eq_of_opensOn (n := 2 ^ ν) hal han had har htr hEa
    (j := binEquiv ν (Z.spotPositions D l j))
    ⟨W.paths j, hdir j, fun p hp => hin p (Z.mem_trace_coinDecideM_path D σ a W l hs j hp), hv j⟩
  simp [readAcc, hread]

variable [DecidableEq K]

variable (Z D) in
/-- **An opening is spot-checked against the word under a fixed root** on the trace `tr`: on
some prefix of `tr` the root is fixed, and if the message's codeword is farther than the radius
from the word read from that prefix, the two differ at a position of `l`. -/
def SpotAnchored (tr : List (PermQuery (Block F r c) × Block F r c))
    (a : AccInstance Z.acc.Digest K m κ ν) (w : Fin k → K) (l : List F) : Prop :=
  ∃ tr₁ tr₂, tr = tr₁ ++ tr₂ ∧ Z.RootFixed tr₁ a.root ∧
    (Z.step.radius < hammingDist (Z.readAcc tr₁ a.root) (Z.step.code.encode w) →
      ∃ j : Fin D.queries, Z.readAcc tr₁ a.root (Z.spotPositions D l j) ≠
        Z.step.code.encode w (Z.spotPositions D l j))

/-- **An accepted opening that is spot-checked against the word under a fixed root is near its
accumulator.** Let the checks at the positions of `l` hold on `σ`, let the trace `tr` followed
by `tr'` be of `σ`, hold the checks' calls and have no escape of `coinEsc`, and let the opening
be spot-checked against the word under a root fixed on a prefix of `tr`. Then the accumulator's
claim holds of the message's codeword, which is within the radius of the word read under the
root from the whole trace. The positions are any list: no sponge draws them. -/
theorem near_of_coinDecideM (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    {tr tr' : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr ++ tr', e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.coinEsc roots) [] (tr ++ tr'))
    {a : AccInstance Z.acc.Digest K m κ ν} {W : Z.SpotOpening D} {l : List F}
    (hrun : (Z.coinDecideM D a W l).run σ = true)
    (hin : ∀ p ∈ (Z.coinDecideM D a W l).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ tr ++ tr')
    (anchored : Z.SpotAnchored D tr a W.msg l) :
    a.claim.Holds Z.step.code Z.step.system (Z.step.code.encode W.msg) ∧
      hammingDist (Z.readAcc (tr ++ tr') a.root) (Z.step.code.encode W.msg) ≤
        Z.step.radius := by
  have hacc := (Z.run_coinDecideM D σ a W l).mp hrun
  refine ⟨hacc.2.2.2, ?_⟩
  obtain ⟨tr₁, tr₂, rfl, fixed, spot⟩ := anchored
  rw [List.append_assoc] at htr hE hin ⊢
  have hin' : ∀ p ∈ (Z.coinDecideM D a W l).trace σ, p ∈ known [] (tr₁ ++ (tr₂ ++ tr')) :=
    fun p hp => mem_known.mpr (Or.inr ⟨_, hin p hp, rfl⟩)
  have hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] (tr₁ ++ (tr₂ ++ tr')) :=
    fun h => hE (traceEscapes_mono (fun h e u hu => mem_union_left _ hu) h)
  have same := readAcc_append_of_rootFixed hal han haa htr hE fixed
  rw [same]
  by_contra hfar
  obtain ⟨j, differ⟩ := spot (not_le.mp hfar)
  refine differ ?_
  rw [← same]
  exact readAcc_eq_of_spotAcceptsAt hal han had har htr hEa hin' hacc j

end Fixed

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
