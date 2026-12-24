import ProtogaLattice.Proofs.Security.Oracle.Computes
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Prover
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.QueryBound

/-!
# The honest prover of the compiled step within a number of calls

Paper: ePrint 2025/753, Construction 10.4 with the Fiat-Shamir transcript of
`Spec.Accumulation.Hash.Compiled`. `CompiledStep.prove` is a function of the function `O` that
answers the permutation's calls. This module shows that a computation of at most
`CompiledStep.proveCalls` calls returns its output on every `O`.

The bound is that of a computation that recomputes a commitment for each challenge and each
authentication path that reads it. It is an upper bound for one way to compute the prover's
output, and not the number of calls of an efficient prover.

* `computes_honestRounds`, `computes_honestFirst`: the round messages of a sum-check against
  challenges that are each computed within `b` calls.
* `SpongeTree.computes_rootOn`, `SpongeTree.computes_openOn`, `SpongeTree.computes_openAt`,
  `computes_treeCommit`: a root within `rootCalls` and an authentication path within twice
  that, at arity at least two.
* `CompiledStep.calls_firstOps_le`, `CompiledStep.calls_secondOps_le`: every prefix of the
  transcript that the prover squeezes costs at most `transcriptCalls`.
* `CompiledStep.messageCalls`, `CompiledStep.challengeCalls`, `CompiledStep.proveCalls`,
  `CompiledStep.computes_messages`, `CompiledStep.computes_challenges`,
  `CompiledStep.computes_prove`: **the honest statement and the output of `prove` are computed
  within `proveCalls` calls.**
-/

namespace ProtogaLattice.RoK.HashTree.SpongeTree

open ProtogaLattice.RoK ProtogaLattice.RoK.OracleComp ProtogaLattice.Exec

variable {F : Type} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c)

theorem computes_rootOn (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf) :
    Computes (T.rootCalls r h) fun O : Block F r c → Block F r c => T.rootOn O h leaves :=
  (Computes.of _ (T.queryBound_rootM h leaves)).congr fun O => T.run_rootM O h leaves

/-- An honest authentication path in a tree of height `h` is computed within twice the calls of
the root, at arity at least two: the roots of the siblings at each level. -/
theorem computes_openOn (ha : 2 ≤ T.arity) :
    ∀ (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf) (pos : List (Fin T.arity)),
      Computes (2 * T.rootCalls r h) fun O : Block F r c → Block F r c =>
        T.openOn O h leaves pos
  | 0, _, _ => ((Computes.const []).mono (Nat.zero_le _)).congr fun _ => rfl
  | _ + 1, _, [] => ((Computes.const []).mono (Nat.zero_le _)).congr fun _ => rfl
  | h + 1, leaves, i :: pos =>
    (((Computes.pi fun j : Fin T.arity => T.computes_rootOn h fun p => leaves (j :: p)).bind
      fun kids => (computes_openOn ha h (fun p => leaves (i :: p)) pos).map
        fun path => (i, kids) :: path).mono (by
          rw [T.rootCalls_succ]
          have := Nat.mul_le_mul_right (T.rootCalls r h) ha
          omega)).congr fun _ => rfl

theorem computes_openAt (ha : 2 ≤ T.arity) {n : ℕ} (h : ℕ) (W : Fin n → T.Leaf) (j : Fin n) :
    Computes (2 * T.rootCalls r h) fun O : Block F r c → Block F r c => T.openAt O h W j :=
  T.computes_openOn ha h _ _

end ProtogaLattice.RoK.HashTree.SpongeTree

namespace ProtogaLattice.Protocols.HashAccumulation

open Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.Code
  ProtogaLattice.RoK.HashTree ProtogaLattice.Exec ProtogaLattice.Compression.Lib

section Rounds

variable {S U F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ n : ℕ}

/-- The honest round messages of a sum-check are computed within `r b` calls when each
challenge of at most `r` messages is computed within `b`. -/
theorem computes_honestRounds {b : ℕ} (D : ℕ) (g : (Fin n → K) → K) :
    ∀ (r : ℕ) (c : (S → U) → List (Fin (D + 1) → K) → K) (pre : List K),
      (∀ l, l.length ≤ r → Computes b fun O => c O l) →
      Computes (r * b) fun O => honestRounds D g r (c O) pre
  | 0, _, _, _ => ((Computes.const Fin.elim0).mono (Nat.zero_le _)).congr fun _ => rfl
  | r + 1, c, pre, h =>
    (((h [roundCoeffs D fun x => partialSum g (pre ++ [x])] (by simp)).bind fun x =>
      (computes_honestRounds D g r
        (fun O l => c O ((roundCoeffs D fun x => partialSum g (pre ++ [x])) :: l)) (pre ++ [x])
        fun l hl => h _ (by simpa using hl)).map fun rest =>
          (Fin.cons (roundCoeffs D fun x => partialSum g (pre ++ [x])) rest :
            Fin (r + 1) → Fin (D + 1) → K)).mono (by rw [Nat.succ_mul]; omega)).congr
      fun _ => rfl

variable [Algebra F K]

/-- The honest round messages of the first sum-check are computed within `r b` calls when each
challenge of at most `r` messages is computed within `b`. -/
theorem computes_honestFirst {b : ℕ} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    ∀ (r : ℕ) (c : (S → U) → List (Fin (P.roundDegree + 1) → K) → K) (L : Level K m κ ν r)
      (w : (Fin r → Bool) → Fin k → K),
      (∀ l, l.length ≤ r → Computes b fun O => c O l) →
      Computes (r * b) fun O => honestFirst P r (c O) L w
  | 0, _, _, _, _ => ((Computes.const Fin.elim0).mono (Nat.zero_le _)).congr fun _ => rfl
  | r + 1, c, L, w, h =>
    (((h [roundCoeffs P.roundDegree (L.round P.system P.code w)] (by simp)).bind fun x =>
      (computes_honestFirst P r
        (fun O l => c O (roundCoeffs P.roundDegree (L.round P.system P.code w) :: l))
        (L.fold x) (foldHead x w) fun l hl => h _ (by simpa using hl)).map fun rest =>
          (Fin.cons (roundCoeffs P.roundDegree (L.round P.system P.code w)) rest :
            Fin (r + 1) → Fin (P.roundDegree + 1) → K)).mono
        (by rw [Nat.succ_mul]; omega)).congr fun _ => rfl

end Rounds

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}

omit [Field K] [Algebra F K] in
theorem computes_treeCommit (T : SpongeTree F c) (h : ℕ) (sym : K → T.Leaf)
    (f : (Fin ν → Bool) → K) :
    Computes (T.rootCalls r h) fun O : Block F r c → Block F r c => treeCommit T O h sym f :=
  (Computes.of _ (T.queryBound_commitM h _)).congr fun O => T.run_commitM O h _

namespace CompiledStep

variable (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

theorem computes_squeezeOn (ops : List (SpongeOp F)) :
    Computes (Duplex.calls r ops) fun O : Block F r c → Block F r c => Z.squeezeOn O ops :=
  (Computes.of _ (Duplex.queryBound_run Z.tag ops)).map Prod.snd

/-- The transcript up to a squeeze of the first sum-check costs at most `transcriptCalls`. -/
theorem calls_firstOps_le (hr : 0 < r) (hw : 0 < Z.acc.width) (x : Z.Statement)
    (μs : Fin Z.fresh.width → K) {msgs : List (Fin (Z.step.roundDegree + 1) → K)}
    (hl : msgs.length ≤ lam) :
    Duplex.calls r (Z.firstOps x μs msgs) ≤ Z.transcriptCalls r := by
  have hhead : 0 < Z.headSize := Nat.mul_pos (Nat.succ_pos _) hw
  have h₁ := costs_pair hr (Z.encStatement x ++ Z.encVec μs) hhead
  rw [List.length_append, length_encStatement, length_encVec] at h₁
  have h₂ := Z.costs_roundOps hr hw (L := (Z.step.roundDegree + 1) * Z.acc.width)
    (msgs.map Z.encVec) fun msg hmsg => by
      obtain ⟨v, -, rfl⟩ := List.mem_map.mp hmsg
      exact Z.length_encVec v
  rw [List.length_map] at h₂
  have e := (h₁.append h₂).calls
  have hmul := Nat.mul_le_mul_right
    (pairCalls r ((Z.step.roundDegree + 1) * Z.acc.width) Z.acc.width) hl
  rw [show Z.firstOps x μs msgs = [SpongeOp.absorb (Z.encStatement x ++ Z.encVec μs),
    SpongeOp.squeeze Z.headSize] ++ Z.roundOps (msgs.map Z.encVec) from rfl, e, transcriptCalls,
    headAbsorb]
  omega

/-- The transcript up to a squeeze of the second sum-check costs at most `transcriptCalls`. -/
theorem calls_secondOps_le (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    (x : Z.Statement) (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (rt : Z.acc.Digest) (ν₀ η : K)
    {msgs : List (Fin 3 → K)} (hl : msgs.length ≤ ν) :
    Duplex.calls r (Z.secondOps x μs first rt ν₀ η msgs) ≤ Z.transcriptCalls r := by
  have hhead : 0 < Z.headSize := Nat.mul_pos (Nat.succ_pos _) hw
  have h₁ := costs_pair hr (Z.encStatement x ++ Z.encVec μs) hhead
  rw [List.length_append, length_encStatement, length_encVec] at h₁
  have h₂ := Z.costs_roundOps hr hw (L := (Z.step.roundDegree + 1) * Z.acc.width)
    ((List.ofFn first).map Z.encVec) fun msg hmsg => by
      obtain ⟨v, -, rfl⟩ := List.mem_map.mp hmsg
      exact Z.length_encVec v
  have h₃ := costs_pair hr (List.ofFn rt ++ Z.encK ν₀ ++ Z.encK η) hmid
  have h₄ := Z.costs_roundOps hr hw (L := 3 * Z.acc.width) (msgs.map Z.encVec) fun msg hmsg => by
    obtain ⟨v, -, rfl⟩ := List.mem_map.mp hmsg
    exact Z.length_encVec v
  have hlen : (List.ofFn rt ++ Z.encK ν₀ ++ Z.encK η).length =
      Z.acc.digest + 2 * Z.acc.width := by
    simp only [List.length_append, List.length_ofFn, length_encK]
    ring
  rw [hlen] at h₃
  rw [List.length_map, List.length_ofFn] at h₂
  rw [List.length_map] at h₄
  have e := (((h₁.append h₂).append h₃).append h₄).calls
  have hmul := Nat.mul_le_mul_right (pairCalls r (3 * Z.acc.width) Z.acc.width) hl
  rw [show Z.secondOps x μs first rt ν₀ η msgs =
    [SpongeOp.absorb (Z.encStatement x ++ Z.encVec μs), SpongeOp.squeeze Z.headSize] ++
      Z.roundOps ((List.ofFn first).map Z.encVec) ++
      [SpongeOp.absorb (List.ofFn rt ++ Z.encK ν₀ ++ Z.encK η), SpongeOp.squeeze Z.midSize] ++
      Z.roundOps (msgs.map Z.encVec) from rfl, e, transcriptCalls, headAbsorb]
  omega

section Coins

variable (x : Z.Statement) (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)

include hr hw in
theorem computes_head (I : StepInput F K m κ ν Z.fresh.width l₂) (μs : Fin Z.fresh.width → K) :
    Computes (Z.transcriptCalls r) fun O : Block F r c → Block F r c =>
      (Z.spongeCoins O x).head I μs :=
  ((Z.computes_squeezeOn (Z.firstOps x μs [])).map Z.decodeHead).mono
    (Z.calls_firstOps_le hr hw x μs (Nat.zero_le _))

include hr hw in
theorem computes_first (I : StepInput F K m κ ν Z.fresh.width l₂) (μs : Fin Z.fresh.width → K)
    (l : List (Fin (Z.step.roundDegree + 1) → K)) (hl : l.length ≤ lam) :
    Computes (Z.transcriptCalls r) fun O : Block F r c → Block F r c =>
      (Z.spongeCoins O x).first I μs l :=
  ((Z.computes_squeezeOn (Z.firstOps x μs l)).map Z.decK).mono
    (Z.calls_firstOps_le hr hw x μs hl)

include hr hw hmid in
theorem computes_mid (I : StepInput F K m κ ν Z.fresh.width l₂) (μs : Fin Z.fresh.width → K)
    (first : Fin lam → Fin (Z.step.roundDegree + 1) → K) (sent : ((Fin ν → Bool) → K) × K × K) :
    Computes (Z.acc.rootCalls r Z.accHeight + Z.transcriptCalls r)
      fun O : Block F r c → Block F r c => (Z.spongeCoins O x).mid I μs first sent :=
  (computes_treeCommit Z.acc Z.accHeight Z.coords sent.1).bind fun rt =>
    ((Z.computes_squeezeOn (Z.secondOps x μs first rt sent.2.1 sent.2.2 [])).map
      Z.decodeMid).mono (Z.calls_secondOps_le hr hw hmid x μs first rt _ _ (Nat.zero_le _))

include hr hw hmid in
theorem computes_second (I : StepInput F K m κ ν Z.fresh.width l₂)
    (μs : Fin Z.fresh.width → K) (first : Fin lam → Fin (Z.step.roundDegree + 1) → K)
    (sent : ((Fin ν → Bool) → K) × K × K) (l : List (Fin 3 → K)) (hl : l.length ≤ ν) :
    Computes (Z.acc.rootCalls r Z.accHeight + Z.transcriptCalls r)
      fun O : Block F r c → Block F r c => (Z.spongeCoins O x).second I μs first sent l :=
  (computes_treeCommit Z.acc Z.accHeight Z.coords sent.1).bind fun rt =>
    ((Z.computes_squeezeOn (Z.secondOps x μs first rt sent.2.1 sent.2.2 l)).map Z.decK).mono
      (Z.calls_secondOps_le hr hw hmid x μs first rt _ _ hl)

end Coins

/-- The calls within which the honest prover's messages are computed: the head, `λ` rounds and
their challenges, the mid, and `ν` rounds and their challenges, each squeeze of the second half
with the commitment to the new word. -/
def messageCalls (r : ℕ) : ℕ :=
  Z.transcriptCalls r + (lam * Z.transcriptCalls r + (lam * Z.transcriptCalls r +
    (Z.acc.rootCalls r Z.accHeight + Z.transcriptCalls r +
      (ν * (Z.acc.rootCalls r Z.accHeight + Z.transcriptCalls r) +
        ν * (Z.acc.rootCalls r Z.accHeight + Z.transcriptCalls r)))))

/-- The calls within which the challenges of given messages are computed. -/
def challengeCalls (r : ℕ) : ℕ :=
  Z.transcriptCalls r + (lam * Z.transcriptCalls r +
    (Z.acc.rootCalls r Z.accHeight + Z.transcriptCalls r +
      ν * (Z.acc.rootCalls r Z.accHeight + Z.transcriptCalls r)))

/-- **The calls within which the output of the honest prover is computed**: the fresh
commitment, the messages, the challenges, the commitment to the new word, and at each of the
`t` shift queries one path in the fresh tree and one in each old accumulator's tree. -/
def proveCalls (r : ℕ) : ℕ :=
  Z.fresh.rootCalls r Z.freshHeight + (Z.messageCalls r + (Z.challengeCalls r +
    (Z.acc.rootCalls r Z.accHeight +
      t * (2 * Z.fresh.rootCalls r Z.freshHeight + l₂ * (2 * Z.acc.rootCalls r Z.accHeight)))))

section Prove

variable (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)

include hr hw hmid in
/-- The honest prover's messages against the transcript's challenges on the statement `x` are
computed within `messageCalls`. -/
theorem computes_messages (x : Z.Statement) (xs : Fin Z.fresh.width → Fin κ → F)
    (ws : Fin Z.fresh.width → Fin k → F) (fs : Fin Z.fresh.width → (Fin ν → Bool) → F)
    (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν) :
    Computes (Z.messageCalls r) fun O : Block F r c → Block F r c =>
      honestMessages Z.step (Z.spongeCoins O x) xs ws fs olds oldWs := by
  let I := honestInput xs fs olds oldWs
  let μs := honestTargets Z.step.code ws
  refine Computes.congr ((Z.computes_head x hr hw I μs).bind fun head =>
    (computes_honestFirst Z.step lam (fun O => (Z.spongeCoins O x).first I μs)
      (Level.start (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds oldWs)
        (fun i => (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
          oldWs i).word) head.2.1 head.2.2)
      (fun i => (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
        oldWs i).msg)
      fun l hl => Z.computes_first x hr hw I μs l hl).bind fun first =>
    (Computes.pi fun j : Fin lam => Z.computes_first x hr hw I μs
      ((List.ofFn first).take (j + 1)) (by
        rw [List.length_take, List.length_ofFn]
        exact Nat.min_le_right _ _)).bind fun γ =>
    (Z.computes_mid x hr hw hmid I μs first
      ((foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
          oldWs)).word,
        mleVal (foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs
          ws olds oldWs)).word
          (foldPoint γ (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
            oldWs)),
        (foldClaim Z.step.system γ 0
          (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds oldWs)
          (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
            oldWs)).η)).bind fun mid =>
    (computes_honestRounds 2
      (secondSummand mid.2
        (stepPoints Z.step.points
          (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds oldWs) γ mid.1)
        (foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
          oldWs)).word) ν
      (fun O => (Z.spongeCoins O x).second I μs first
        ((foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
            oldWs)).word,
          mleVal (foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs
            ws olds oldWs)).word
            (foldPoint γ (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
              oldWs)),
          (foldClaim Z.step.system γ 0
            (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds oldWs)
            (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
              oldWs)).η)) []
      fun l hl => Z.computes_second x hr hw hmid I μs first _ l hl).bind fun second =>
    (Computes.pi fun j : Fin ν => Z.computes_second x hr hw hmid I μs first
      ((foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
          oldWs)).word,
        mleVal (foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs
          ws olds oldWs)).word
          (foldPoint γ (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
            oldWs)),
        (foldClaim Z.step.system γ 0
          (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds oldWs)
          (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
            oldWs)).η)
      ((List.ofFn second).take (j + 1)) (by
        rw [List.length_take, List.length_ofFn]
        exact Nat.min_le_right _ _)).map fun α =>
    (⟨first,
      (foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
        oldWs)).word,
      mleVal (foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs
        ws olds oldWs)).word
        (foldPoint γ (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds
          oldWs)),
      (foldClaim Z.step.system γ 0
        (stepClaims (lam := lam) Z.step.code Z.step.system head.1 xs ws olds oldWs)
        (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws olds oldWs)).η,
      second,
      mleVal (foldWitness γ (stepWitnesses (lam := lam) Z.step.code Z.step.system head.1 xs ws
        olds oldWs)).word α⟩ : StepMessages K Z.step.roundDegree lam ν)) fun _ => rfl

include hr hw hmid in
/-- The transcript's challenges on the statement `x` at given messages are computed within
`challengeCalls`. -/
theorem computes_challenges (x : Z.Statement) (I : StepInput F K m κ ν Z.fresh.width l₂)
    (μs : Fin Z.fresh.width → K) (M : StepMessages K Z.step.roundDegree lam ν) :
    Computes (Z.challengeCalls r) fun O : Block F r c → Block F r c =>
      (Z.spongeCoins O x).challenges I μs M :=
  Computes.congr (((Z.computes_head x hr hw I μs).pair
    ((Computes.pi fun j : Fin lam => Z.computes_first x hr hw I μs
      ((List.ofFn M.first).take (j + 1)) (by
        rw [List.length_take, List.length_ofFn]
        exact Nat.min_le_right _ _)).pair
      ((Z.computes_mid x hr hw hmid I μs M.first (M.newWord, M.ν₀, M.η)).pair
        (Computes.pi fun j : Fin ν => Z.computes_second x hr hw hmid I μs M.first
          (M.newWord, M.ν₀, M.η) ((List.ofFn M.second).take (j + 1)) (by
            rw [List.length_take, List.length_ofFn]
            exact Nat.min_le_right _ _))))).map fun p =>
    (p.1.1, (⟨p.1.2.1, p.1.2.2, p.2.1, p.2.2.1.1, p.2.2.1.2, p.2.2.2⟩ :
      StepChallenges K lam ν t ρ))) fun _ => rfl

include hr hw hmid in
/-- **The honest statement and the output of the honest prover are computed within
`proveCalls` calls**, at trees of arity at least two: a computation of at most that many calls
of the permutation returns them on every function `O`. -/
theorem computes_prove (haF : 2 ≤ Z.fresh.arity) (haA : 2 ≤ Z.acc.arity)
    (C₀ : Code.LinearCode F k (2 ^ ν)) (xs : Fin Z.fresh.width → Fin κ → F)
    (ws : Fin Z.fresh.width → Fin k → F) (olds : Fin l₂ → AccInstance Z.acc.Digest K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν) :
    Computes (Z.proveCalls r) fun O : Block F r c → Block F r c =>
      (Z.honestStatement O C₀ xs ws olds, Z.prove O C₀ xs ws olds oldWs) := by
  refine Computes.congr (((Computes.of _ (Z.fresh.queryBound_commitM Z.freshHeight
      (C₀.encodeRows ws))).congr fun O => Z.fresh.run_commitM O Z.freshHeight _).bind fun rt =>
    (Z.computes_messages hr hw hmid ⟨xs, rt, olds⟩ xs ws (Z.honestWords C₀ ws) olds
      oldWs).bind fun M =>
    (Z.computes_challenges hr hw hmid ⟨xs, rt, olds⟩
      (honestInput xs (Z.honestWords C₀ ws) olds oldWs) (honestTargets Z.step.code ws)
      M).bind fun ch =>
    (computes_treeCommit Z.acc Z.accHeight Z.coords M.newWord).bind fun rtN =>
    (Computes.pi fun j : Fin t =>
      (Z.fresh.computes_openAt haF Z.freshHeight (C₀.encodeRows ws)
        (binEquiv ν (ch.2.shift j))).pair
        (Computes.pi fun i : Fin l₂ => Z.acc.computes_openAt haA Z.accHeight
          (fun q => Z.coords ((cubeWord ν).symm (oldWs i).word q))
          (binEquiv ν (ch.2.shift j)))).map fun paths =>
    ((⟨xs, rt, olds⟩ : Z.Statement),
      ((⟨rtN, outClaim (Z.claims ⟨xs, rt, olds⟩ (honestTargets Z.step.code ws) ch.1) ch.2.γ
          ch.2.α M.μ M.η⟩ : AccInstance Z.acc.Digest K m κ ν),
        ({ μs := honestTargets Z.step.code ws
           first := M.first
           ν₀ := M.ν₀
           second := M.second
           freshOpen := fun j => (C₀.encodeRows ws (binEquiv ν (ch.2.shift j)), (paths j).1)
           oldOpen := fun j i =>
            (Z.coords ((cubeWord ν).symm (oldWs i).word (binEquiv ν (ch.2.shift j))),
              (paths j).2 i) } : Z.Proof),
        (accumulate (fun _ => rtN) Z.step.code Z.step.system lam ch.1 ch.2.γ ch.2.α xs ws olds
          oldWs).2))) fun _ => rfl

end Prove

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
