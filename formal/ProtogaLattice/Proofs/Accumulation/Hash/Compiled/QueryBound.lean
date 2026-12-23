import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Verifier
import ProtogaLattice.Proofs.Transcript.HashTree.Extract

/-!
# The compiled verifier's permutation calls

Paper: ePrint 2025/753, Construction 10.4. Decision record:
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1. The compiled verifier
(`Spec.Accumulation.Hash.Compiled`, `CompiledStep.verify`) calls the permutation in its transcript
and in the paths it checks. This module counts those calls in closed form.

* `absorbCalls_snd`, `squeezeCalls_snd`, `squeezeCalls_full_fst`: from a position `p` of a sponge
  of rate `r > 0`, `n` more elements cost `(p + n − 1) / r` calls, and a squeeze that starts at
  the full position leaves the absorb position `0`. `hashCalls_eq`: a hash of `n` elements to `d`
  costs `(n − 1) / r + (d + r − 1) / r`.
* `pairCalls r n k`: the calls of an absorb of `n` elements and a squeeze of `k`.
  `Costs r ops N`: from the absorb position `0` the operations `ops` make `N` calls and leave the
  absorb position `0`, whatever follows. `costs_pair`, `Costs.append`, `costs_roundOps`.
* `headAbsorb`, `transcriptCalls`, `calls_transcriptOps`: the transcript's calls,
  `Duplex.calls r (transcriptOps x new π) = transcriptCalls r`, the same for every statement,
  accumulator and proof.
* `queryBound_squeezesM`, `queryBound_hashVec`, `SpongeTree.pathCalls`,
  `queryBound_pathDigestM`, `queryBound_opensM`: the transcript, a hash, a path of `h` steps, and
  a list of openings.
* `Proof.Shaped`, `verifyCalls`, `verify_queryBound`: on a proof whose paths have the trees'
  heights the verifier makes at most `verifyCalls r` calls: the transcript's, `t` paths of the
  fresh tree and `t ℓ₂` paths of the accumulators' tree.
* `length_trace_pathDigestM`, `not_verify_queryBound`: the verifier hashes every path of the
  proof before it compares a path with a position, so no number bounds its calls on every proof.

The commitment `treeCommit` and the decider `treeDecider` are functions of the oracle's answers
(`Spec.Accumulation.Hash.Instance`), not computations, so they have no `QueryBound`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.RoK.Duplex

section Calls

variable {r : ℕ}

theorem val_succPos (p : Fin (r + 1)) :
    (succPos p : ℕ) = if (p : ℕ) < r then (p : ℕ) + 1 else p := by
  unfold succPos
  split <;> rfl

/-- From the absorb position `a` of a sponge of rate `r > 0`, absorbing `n` elements costs
`(a + n − 1) / r` calls. -/
theorem absorbCalls_snd (hr : 0 < r) :
    ∀ (n : ℕ) (a : Fin (r + 1)), (absorbCalls a n).2 = ((a : ℕ) + n - 1) / r
  | 0, a => by
    have := a.isLt
    exact (Nat.div_eq_of_lt (by omega)).symm
  | n + 1, a => by
    rw [absorbCalls]
    split_ifs with h
    · have ha : (a : ℕ) = r := by rw [h, Fin.val_last]
      have h0 : ((succPos (0 : Fin (r + 1)) : Fin (r + 1)) : ℕ) = 1 := by
        rw [val_succPos, Fin.val_zero, ite_eq_left hr]
      rw [Prod.map_snd, absorbCalls_snd hr n, h0, ha, show 1 + n - 1 = n by omega,
        show r + (n + 1) - 1 = n + r by omega, Nat.add_div_right n hr]
    · have ha : (a : ℕ) < r := by
        have := a.isLt
        have hne : (a : ℕ) ≠ r := fun e => h (Fin.ext (by rw [e, Fin.val_last]))
        omega
      rw [absorbCalls_snd hr n, val_succPos, ite_eq_left ha]
      congr 1
      omega

/-- From the squeeze position `z` of a sponge of rate `r > 0`, squeezing `n` elements costs
`(z + n − 1) / r` calls. -/
theorem squeezeCalls_snd (hr : 0 < r) :
    ∀ (n : ℕ) (p : Fin (r + 1) × Fin (r + 1)), (squeezeCalls p n).2 = ((p.2 : ℕ) + n - 1) / r
  | 0, p => by
    have := p.2.isLt
    exact (Nat.div_eq_of_lt (by omega)).symm
  | n + 1, p => by
    rw [squeezeCalls]
    split_ifs with h
    · have hp : (p.2 : ℕ) = r := by rw [h, Fin.val_last]
      have h0 : ((succPos (0 : Fin (r + 1)) : Fin (r + 1)) : ℕ) = 1 := by
        rw [val_succPos, Fin.val_zero, ite_eq_left hr]
      rw [Prod.map_snd, squeezeCalls_snd hr n, h0, hp, show 1 + n - 1 = n by omega,
        show r + (n + 1) - 1 = n + r by omega, Nat.add_div_right n hr]
    · have hp : (p.2 : ℕ) < r := by
        have := p.2.isLt
        have hne : (p.2 : ℕ) ≠ r := fun e => h (Fin.ext (by rw [e, Fin.val_last]))
        omega
      rw [squeezeCalls_snd hr n, val_succPos, ite_eq_left hp]
      congr 1
      omega

theorem squeezeCalls_zero_fst :
    ∀ (n : ℕ) (z : Fin (r + 1)), (squeezeCalls ((0 : Fin (r + 1)), z) n).1.1 = 0
  | 0, _ => rfl
  | n + 1, z => by
    rw [squeezeCalls]
    split_ifs
    · rw [Prod.map_fst]
      exact squeezeCalls_zero_fst n _
    · exact squeezeCalls_zero_fst n _

/-- A squeeze of at least one element from the full position leaves the absorb position `0`. -/
theorem squeezeCalls_full_fst {n : ℕ} (hn : 0 < n) (a : Fin (r + 1)) :
    (squeezeCalls (a, Fin.last r) n).1.1 = 0 := by
  obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
  rw [squeezeCalls, ite_eq_left rfl, Prod.map_fst]
  exact squeezeCalls_zero_fst n _

/-- The calls of an absorb of `n` elements from the absorb position `0`, then a squeeze of `k`
elements: `(n − 1) / r + (k + r − 1) / r`. -/
def pairCalls (r n k : ℕ) : ℕ :=
  (n - 1) / r + (k + r - 1) / r

/-- **A hash's calls, in closed form.** At rate `r > 0`, a hash of `n` elements to `d` calls the
permutation `(n − 1) / r + (d + r − 1) / r` times. -/
theorem hashCalls_eq (hr : 0 < r) (n d : ℕ) : hashCalls r n d = pairCalls r n d := by
  rw [hashCalls, pairCalls, absorbCalls_snd hr, squeezeCalls_snd hr, Fin.val_zero, Fin.val_last,
    Nat.zero_add, Nat.add_comm r d]

variable {F : Type*}

/-- From the absorb position `0`, the operations `ops` make `N` calls and leave the absorb
position `0`, whatever the squeeze position before them and the operations after them. -/
def Costs (r : ℕ) (ops : List (SpongeOp F)) (N : ℕ) : Prop :=
  ∀ (z : Fin (r + 1)) (rest : List (SpongeOp F)), ∃ z' : Fin (r + 1),
    callsFrom ((0 : Fin (r + 1)), z) (ops ++ rest) = N + callsFrom ((0 : Fin (r + 1)), z') rest

theorem Costs.nil : Costs r ([] : List (SpongeOp F)) 0 :=
  fun z rest => ⟨z, by rw [List.nil_append, Nat.zero_add]⟩

theorem Costs.append {ops₁ ops₂ : List (SpongeOp F)} {N₁ N₂ : ℕ} (h₁ : Costs r ops₁ N₁)
    (h₂ : Costs r ops₂ N₂) : Costs r (ops₁ ++ ops₂) (N₁ + N₂) := fun z rest => by
  obtain ⟨z₁, e₁⟩ := h₁ z (ops₂ ++ rest)
  obtain ⟨z₂, e₂⟩ := h₂ z₁ rest
  exact ⟨z₂, by rw [List.append_assoc, e₁, e₂, Nat.add_assoc]⟩

/-- The calls of operations that cost `N`, from the initial positions. -/
theorem Costs.calls {ops : List (SpongeOp F)} {N : ℕ} (h : Costs r ops N) :
    Duplex.calls r ops = N := by
  obtain ⟨z', e⟩ := h (Fin.last r) []
  rw [List.append_nil] at e
  rw [Duplex.calls, e, callsFrom, Nat.add_zero]

/-- An absorb and a squeeze of at least one element cost `pairCalls`. -/
theorem costs_pair (hr : 0 < r) (xs : List F) {k : ℕ} (hk : 0 < k) :
    Costs r [SpongeOp.absorb xs, SpongeOp.squeeze k] (pairCalls r xs.length k) := fun z rest => by
  refine ⟨(squeezeCalls ((absorbCalls (0 : Fin (r + 1)) xs.length).1, Fin.last r) k).1.2, ?_⟩
  have hpos : (squeezeCalls ((absorbCalls (0 : Fin (r + 1)) xs.length).1, Fin.last r) k).1 =
      ((0 : Fin (r + 1)),
        (squeezeCalls ((absorbCalls (0 : Fin (r + 1)) xs.length).1, Fin.last r) k).1.2) :=
    Prod.ext (squeezeCalls_full_fst hk _) rfl
  simp only [List.cons_append, List.nil_append, callsFrom, stepCalls]
  rw [hpos, absorbCalls_snd hr, squeezeCalls_snd hr, Fin.val_zero, Fin.val_last, Nat.zero_add,
    pairCalls, Nat.add_comm r k, Nat.add_assoc]

end Calls

namespace CompiledStep

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-! ## The transcript's calls -/

theorem length_encK (x : K) : (Z.encK x).length = Z.acc.width :=
  List.length_ofFn

theorem length_encVec {n : ℕ} (v : Fin n → K) : (Z.encVec v).length = n * Z.acc.width := by
  simp [encVec, List.length_flatMap, length_encK, Function.comp_def, List.ofFn_const]

theorem length_encClaim (cl : Claim K m κ ν) :
    (Z.encClaim cl).length = (ν + 1 + m + κ + 1) * Z.acc.width := by
  simp only [encClaim, List.length_append, length_encVec, length_encK]
  ring

theorem length_encStatement (x : Z.Statement) :
    (Z.encStatement x).length =
      Z.fresh.width * κ + Z.fresh.digest +
        l₂ * (Z.acc.digest + (ν + 1 + m + κ + 1) * Z.acc.width) := by
  simp only [encStatement, List.length_append, List.length_flatMap, List.length_ofFn,
    length_encClaim, List.map_ofFn, Function.comp_def, List.ofFn_const, List.sum_replicate,
    smul_eq_mul]

/-- The number of elements absorbed before the head squeeze: the statement and the fresh
targets. -/
def headAbsorb : ℕ :=
  Z.fresh.width * κ + Z.fresh.digest + l₂ * (Z.acc.digest + (ν + 1 + m + κ + 1) * Z.acc.width) +
    Z.fresh.width * Z.acc.width

/-- **The transcript's calls at rate `r`**: the head, `λ` rounds of the first sum-check, the
mid, and `ν` rounds of the second sum-check, each an absorb and a squeeze. -/
def transcriptCalls (r : ℕ) : ℕ :=
  pairCalls r Z.headAbsorb Z.headSize +
    lam * pairCalls r ((Z.step.roundDegree + 1) * Z.acc.width) Z.acc.width +
    pairCalls r (Z.acc.digest + 2 * Z.acc.width) Z.midSize +
    ν * pairCalls r (3 * Z.acc.width) Z.acc.width

/-- Rounds whose messages have `L` elements cost `pairCalls r L δ` each. -/
theorem costs_roundOps (hr : 0 < r) (hw : 0 < Z.acc.width) {L : ℕ} :
    ∀ msgs : List (List F), (∀ msg ∈ msgs, msg.length = L) →
      Costs r (Z.roundOps msgs) (msgs.length * pairCalls r L Z.acc.width)
  | [], _ => by
    rw [List.length_nil, Nat.zero_mul]
    exact Costs.nil
  | msg :: msgs, h => by
    have hpair := costs_pair hr msg hw
    rw [h msg (List.mem_cons_self ..)] at hpair
    have := hpair.append (costs_roundOps hr hw msgs fun x hx => h x (List.mem_cons_of_mem _ hx))
    rw [List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact this

/-- **The transcript costs `transcriptCalls`**, for a positive rate, extension degree and mid
squeeze. -/
theorem costs_transcriptOps (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) :
    Costs r (Z.transcriptOps x new π) (Z.transcriptCalls r) := by
  have hhead : 0 < Z.headSize := Nat.mul_pos (Nat.succ_pos _) hw
  have h₁ := costs_pair hr (Z.encStatement x ++ Z.encVec π.μs) hhead
  rw [List.length_append, length_encStatement, length_encVec] at h₁
  have h₂ := Z.costs_roundOps hr hw (L := (Z.step.roundDegree + 1) * Z.acc.width)
    ((List.ofFn π.first).map Z.encVec) fun msg hmsg => by
      obtain ⟨v, -, rfl⟩ := List.mem_map.mp hmsg
      exact Z.length_encVec v
  have h₃ := costs_pair hr (List.ofFn new.root ++ Z.encK π.ν₀ ++ Z.encK new.claim.η) hmid
  have h₄ := Z.costs_roundOps hr hw (L := 3 * Z.acc.width)
    ((List.ofFn π.second).map Z.encVec) fun msg hmsg => by
      obtain ⟨v, -, rfl⟩ := List.mem_map.mp hmsg
      exact Z.length_encVec v
  have hlen : (List.ofFn new.root ++ Z.encK π.ν₀ ++ Z.encK new.claim.η).length =
      Z.acc.digest + 2 * Z.acc.width := by
    simp only [List.length_append, List.length_ofFn, length_encK]
    ring
  rw [hlen] at h₃
  rw [List.length_map, List.length_ofFn] at h₂ h₄
  exact ((h₁.append h₂).append h₃).append h₄

/-- **The transcript's calls are `transcriptCalls`**, the same for every statement, accumulator
and proof. -/
theorem calls_transcriptOps (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) :
    Duplex.calls r (Z.transcriptOps x new π) = Z.transcriptCalls r :=
  (Z.costs_transcriptOps hr hw hmid x new π).calls

end CompiledStep

/-! ## Query bounds -/

section Bounds

variable {F : Type} [Field F] {r c : ℕ}

theorem collectStep_ensures (acc : DState F r c × List (List F)) (o : SpongeOp F) :
    (CompiledStep.collectStep acc o).Ensures fun acc' =>
      acc'.1.pos = (stepCalls acc.1.pos o).1 := by
  cases o with
  | absorb xs => exact .map (absorb_ensures acc.1 xs)
  | squeeze n => exact .map (squeeze_ensures n acc.1)

theorem collectStep_queryBound (acc : DState F r c × List (List F)) (o : SpongeOp F) :
    (CompiledStep.collectStep acc o).QueryBound (stepCalls acc.1.pos o).2 := by
  cases o with
  | absorb xs => exact (absorb_queryBound acc.1 xs).map
  | squeeze n => exact (squeeze_queryBound n acc.1).map

theorem foldlM_collectStep_queryBound (ops : List (SpongeOp F))
    (acc : DState F r c × List (List F)) :
    (ops.foldlM CompiledStep.collectStep acc).QueryBound (callsFrom acc.1.pos ops) := by
  induction ops generalizing acc with
  | nil => exact .pure _ 0
  | cons o os ih =>
    rw [List.foldlM_cons, OracleComp.bind_eq, callsFrom]
    refine (collectStep_queryBound acc o).bind (collectStep_ensures acc o) fun acc' h => ?_
    rw [← h]
    exact ih acc'

/-- The transcript's run that keeps every squeeze calls the permutation at most `calls r ops`
times, as `Duplex.run` does. -/
theorem queryBound_squeezesM (root : Fin c → F) (ops : List (SpongeOp F)) :
    (CompiledStep.squeezesM root ops : BlockComp F r c _).QueryBound (Duplex.calls r ops) :=
  (foldlM_collectStep_queryBound ops (Duplex.init root, [])).map

/-- A hash of a vector of `n` elements to `d` calls the permutation at most `hashCalls r n d`
times. -/
theorem queryBound_hashVec (d : ℕ) (root : Fin c → F) {n : ℕ} (v : Fin n → F) :
    (Duplex.hashVec d root v : BlockComp F r c _).QueryBound (hashCalls r n d) := by
  have h := (Duplex.queryBound_hash (r := r) root (List.ofFn v) d).map
    (f := fun out (i : Fin d) => out.getD i 0)
  rwa [List.length_ofFn] at h

/-- The calls of a path of `h` steps of the tree `T` at rate `r`: the leaf's hash and `h` node
hashes. -/
def _root_.ProtogaLattice.RoK.HashTree.SpongeTree.pathCalls (T : SpongeTree F c) (r h : ℕ) : ℕ :=
  hashCalls r T.width T.digest + h * hashCalls r (T.arity * T.digest) T.digest

/-- The digest of a path calls the permutation at most `pathCalls` times at the path's
length. -/
theorem queryBound_pathDigestM (T : SpongeTree F c) (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity),
      (T.pathDigestM leaf path : BlockComp F r c _).QueryBound (T.pathCalls r path.length)
  | [] => by
    rw [SpongeTree.pathCalls, List.length_nil, Nat.zero_mul, Nat.add_zero]
    exact queryBound_hashVec T.digest T.leafRoot leaf
  | (i, kids) :: path => by
    have h := (queryBound_pathDigestM T leaf path).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun g (_ : True) =>
        queryBound_hashVec (r := r) T.digest T.nodeRoot (Duplex.flat (Function.update kids i g))
    rw [SpongeTree.pathCalls, List.length_cons, Nat.succ_mul, ← Nat.add_assoc]
    exact h

variable [DecidableEq F]

/-- The check of openings whose paths have `h` steps calls the permutation at most `pathCalls`
times for each. -/
theorem queryBound_opensM (T : SpongeTree F c) (h : ℕ) :
    ∀ os : List (T.Digest × T.Leaf × List (Step T.Digest T.arity)),
      (∀ o ∈ os, o.2.2.length = h) →
        (CompiledStep.opensM (r := r) T os).QueryBound (os.length * T.pathCalls r h)
  | [], _ => .pure _ _
  | o :: os, hlen => by
    have hpath := queryBound_pathDigestM (r := r) T o.2.1 o.2.2
    rw [hlen o (List.mem_cons_self ..)] at hpath
    have hb := hpath.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun g (_ : True) => (queryBound_opensM T h os fun o' ho' =>
        hlen o' (List.mem_cons_of_mem _ ho')).map (f := fun b => decide (g = o.1) && b)
    rw [List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact hb

end Bounds

namespace CompiledStep

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- The proof's paths have the trees' heights, as every path the decision accepts does. -/
def Proof.Shaped (π : Z.Proof) : Prop :=
  (∀ j, (π.freshOpen j).2.length = Z.freshHeight) ∧
    ∀ j i, (π.oldOpen j i).2.length = Z.accHeight

/-- **The compiled verifier's calls at rate `r`**: the transcript's, `t` paths of the fresh tree
and `t ℓ₂` paths of the accumulators' tree. -/
def verifyCalls (r : ℕ) : ℕ :=
  Z.transcriptCalls r + t * Z.fresh.pathCalls r Z.freshHeight +
    t * l₂ * Z.acc.pathCalls r Z.accHeight

/-- **The compiled verifier calls the permutation at most `verifyCalls r` times** on a proof
whose paths have the trees' heights, at a positive rate, extension degree and mid squeeze. -/
theorem verify_queryBound (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof)
    (hπ : Proof.Shaped Z π) : (Z.verify (r := r) x new π).QueryBound (Z.verifyCalls r) := by
  have htr := queryBound_squeezesM (r := r) Z.tag (Z.transcriptOps x new π)
  rw [Z.calls_transcriptOps hr hw hmid] at htr
  have hfresh := queryBound_opensM (r := r) Z.fresh Z.freshHeight (Z.freshOpenings x π)
    fun o ho => by
      obtain ⟨j, rfl⟩ := (List.mem_ofFn' _ _).mp ho
      exact hπ.1 j
  have hold := queryBound_opensM (r := r) Z.acc Z.accHeight (Z.oldOpenings x π) fun o ho => by
    simp only [oldOpenings, List.mem_flatMap, List.mem_finRange, true_and] at ho
    obtain ⟨j, ho⟩ := ho
    obtain ⟨i, rfl⟩ := (List.mem_ofFn' _ _).mp ho
    exact hπ.2 j i
  have hfl : (Z.freshOpenings x π).length = t := by simp [freshOpenings]
  have hol : (Z.oldOpenings x π).length = t * l₂ := by
    simp [oldOpenings, List.length_flatMap]
  rw [hfl] at hfresh
  rw [hol] at hold
  unfold verify verifyCalls
  refine (htr.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun outs (_ : True) =>
    hfresh.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun fb (_ : True) =>
      (hold.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun ob (_ : True) =>
        OracleComp.QueryBound.pure _ 0)).mono ?_
  omega

/-! ## No bound on every proof -/

omit [DecidableEq F] in
/-- A path's digest calls the permutation more often than the path has steps, for a digest of at
least one element that fits the rate. -/
theorem length_trace_pathDigestM (T : SpongeTree F c) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (O : Block F r c → Block F r c) (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity),
      path.length < ((T.pathDigestM leaf path : BlockComp F r c _).trace O).length
  | [] => by
    obtain ⟨tr₁, q, B, htr, -⟩ := hashVec_anatomy O T.leafRoot leaf hd hdr
    rw [SpongeTree.pathDigestM, SpongeTree.leafHash, htr]
    simp
  | (i, kids) :: path => by
    have ih := length_trace_pathDigestM T hd hdr O leaf path
    obtain ⟨tr₁, q, B, htr, -⟩ := hashVec_anatomy O T.nodeRoot
      (Duplex.flat (Function.update kids i ((T.pathDigestM leaf path).run O))) hd hdr
    rw [SpongeTree.pathDigestM, OracleComp.bind_eq, OracleComp.trace_bind, SpongeTree.nodeHash,
      htr]
    simp only [List.length_append, List.length_cons, List.length_nil]
    omega

/-- **No number bounds the verifier's calls on every proof.** The verifier hashes each opened
path before it compares the path with a position, and a proof may carry paths of any length. So
the hypothesis `∀ x new π, (verify x new π).QueryBound QV` of `CompiledTarget` holds for no
`QV` when there is a shift query, and a bound has to assume `Proof.Shaped`. -/
theorem not_verify_queryBound (ht : 0 < t) (ha : 0 < Z.fresh.arity) (hd : 0 < Z.fresh.digest)
    (hdr : Z.fresh.digest ≤ r) (QV : ℕ) :
    ¬ ∀ (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof),
      (Z.verify (r := r) x new π).QueryBound QV := by
  intro h
  let cl : Claim K m κ ν := ⟨fun _ => 0, 0, fun _ => 0, fun _ => 0, 0⟩
  let x : Z.Statement := ⟨fun _ _ => 0, fun _ => 0, fun _ => ⟨fun _ => 0, cl⟩⟩
  let new : AccInstance Z.acc.Digest K m κ ν := ⟨fun _ => 0, cl⟩
  let π : Z.Proof := ⟨fun _ => 0, fun _ _ => 0, 0, fun _ _ => 0,
    fun _ => (fun _ => 0, List.replicate QV (⟨0, ha⟩, fun _ _ => 0)), fun _ _ => (fun _ => 0, [])⟩
  have hlen := OracleComp.length_trace_le (h x new π) id
  have hpath := length_trace_pathDigestM (r := r) Z.fresh hd hdr id (π.freshOpen ⟨0, ht⟩).1
    (π.freshOpen ⟨0, ht⟩).2
  have hQV : (π.freshOpen ⟨0, ht⟩).2.length = QV := List.length_replicate
  have hmem : (x.freshRoot, π.freshOpen ⟨0, ht⟩) ∈ Z.freshOpenings x π :=
    (List.mem_ofFn' _ _).mpr ⟨⟨0, ht⟩, rfl⟩
  obtain ⟨l₁, l₂', hsplit⟩ := List.append_of_mem hmem
  rw [trace_verify, hsplit] at hlen
  simp only [List.flatMap_append, List.flatMap_cons, List.length_append] at hlen
  omega

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
