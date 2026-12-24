import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Chain
import ProtogaLattice.Proofs.Transcript.HashTree.Game

/-!
# A chain of certificates is sound within the step's bound a certificate

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the
statement for variant L and "The union over certificates costs bits". Paper: ePrint 2025/753,
Definition 10.2.

The soundness of one compiled step, `CompiledStep.SoundWithin`, is a hypothesis of every theorem
here, for any error `err`. Nothing else is assumed.

A log adversary `A` outputs a value of any type `α`, and a final check `G` is run on it. The
trace everything is read from is the trace of `A` followed by `G` (`logGame`).

* `stepAdversary A G pick`: the adversary against one step that runs `A`, runs the final check,
  and outputs the statement, new accumulator and proof that `pick` names. Its trace is the
  trace of `logGame`, so the trace of the step's game against it is that trace followed by one
  certificate's verification again. `stepAdversary_queryBound`: it asks at most the queries of
  `A` plus those of the final check.
* `extracts_of_not_fails`: where the step does not fail against it, on a trace with no escape of
  `treeEsc` for either tree, the outcome that the picked certificate names on the trace of
  `logGame` has `Extracts`.
* `card_exists_fails_le`: **the union over certificates.** Over a uniform permutation, some one
  of `L` step adversaries fails on at most an `L · err (Q + g)` share.
* `treeEscapeShare`, `card_treeEscapes_digestOf_le`: the share of the permutations on which a
  computation draws a fresh answer of a known capacity or of a known output's digest
  (`card_treeEscapes_le` at the digest's fibers).
* `CertChain.extract_sat_of_not_fails`: on a permutation where a chain's check accepts inside
  the final check, no step adversary of its first `bound` certificates fails and the trace has no
  tree escape, the chain's extractor returns satisfying witnesses for every certificate.
* `chainError`, `ChainBad`, `card_chainBad_le`, `CertChain.extract_sat_of_not_chainBad`: the bad event of a
  chain inside any final check, a failure of one of its first `bound` restricted adversaries or
  a tree escape, its share, and extraction off it.
* `certChain_sound`: **a chain is sound.** Against an adversary of at most `Q` queries, the
  share of the permutations on which the check of a chain of at most `bound` certificates
  accepts and the extractor's witnesses for some certificate do not satisfy the system is at
  most `bound · err (Q + chainCalls)` plus the two tree escapes.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

section Adversaries

variable {F : Type} {r c : ℕ} {α β : Type}

/-- The log adversary `A` followed by the final check `G` on its output, the check's calls
forward queries. -/
def logGame (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
    (G : α → BlockComp F r c Bool) : OracleComp (PermQuery (Block F r c)) (Block F r c) Bool :=
  A.bind fun o => (G o).mapQuery Sum.inl

/-- **The log adversary restricted to one certificate**: run `A`, run the final check `G` on its
output, and output what `pick` names in it. -/
def stepAdversary (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
    (G : α → BlockComp F r c Bool) (pick : α → β) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) β :=
  A.bind fun o => ((G o).mapQuery Sum.inl).bind fun _ => .pure (pick o)

variable {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α}
  {G : α → BlockComp F r c Bool} {pick : α → β}

/-- The restricted adversary asks at most the queries of the log adversary plus a bound on the
final check's that holds on every output. -/
theorem stepAdversary_queryBound {Q g : ℕ} (hA : A.QueryBound Q)
    (hG : ∀ o, (G o).QueryBound g) : (stepAdversary A G pick).QueryBound (Q + g) :=
  hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun o (_ : True) =>
    (((hG o).mapQuery Sum.inl).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun _ (_ : True) => OracleComp.QueryBound.pure (pick o) 0).mono (Nat.le_refl _)

/-- The log adversary followed by the final check asks at most the queries of both. -/
theorem logGame_queryBound {Q g : ℕ} (hA : A.QueryBound Q) (hG : ∀ o, (G o).QueryBound g) :
    (logGame A G).QueryBound (Q + g) :=
  hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun o (_ : True) =>
    (hG o).mapQuery Sum.inl

theorem run_stepAdversary (O : PermQuery (Block F r c) → Block F r c) :
    (stepAdversary A G pick).run O = pick (A.run O) := by
  simp [stepAdversary]

theorem trace_stepAdversary (O : PermQuery (Block F r c) → Block F r c) :
    (stepAdversary A G pick).trace O = (logGame A G).trace O := by
  simp [stepAdversary, logGame, OracleComp.trace_bind, OracleComp.trace]

/-- The trace of the log adversary followed by the final check holds the check's calls. -/
theorem mem_trace_logGame (O : PermQuery (Block F r c) → Block F r c)
    {p : Block F r c × Block F r c} (hp : p ∈ (G (A.run O)).trace (O ∘ Sum.inl)) :
    ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ (logGame A G).trace O := by
  rw [logGame, OracleComp.trace_bind, OracleComp.trace_mapQuery]
  exact List.mem_append_right _ (List.mem_map.mpr ⟨p, hp, rfl⟩)

end Adversaries

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ} {α : Type}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {G : α → BlockComp F r c Bool}
  {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}

omit [Fintype K] in
/-- **Off a failure the picked certificate's outcome has `Extracts`** on the trace of the log
adversary followed by the final check, when that trace has no escape of `treeEsc` for either
tree and holds the calls of the compiled verifier on the picked certificate, which accepts. -/
theorem extracts_of_not_fails (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    {pick : α → Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof}
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) []
      ((logGame A G).trace (answer σ)))
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) []
      ((logGame A G).trace (answer σ)))
    (hacc : (Z.verify (pick (A.run (answer σ))).1 (pick (A.run (answer σ))).2.1
      (pick (A.run (answer σ))).2.2).run σ = true)
    (hin : ∀ p ∈ (Z.verify (pick (A.run (answer σ))).1 (pick (A.run (answer σ))).2.1
        (pick (A.run (answer σ))).2.2).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ))
    (hnf : ¬ Z.Fails C₀ ec (stepAdversary A G pick) σ) :
    Extracts Z.step C₀ Z.coords ec (Z.outcome σ ((logGame A G).trace (answer σ))
      (pick (A.run (answer σ))).1 (pick (A.run (answer σ))).2.1
      (pick (A.run (answer σ))).2.2) := by
  have hσ : answer σ ∘ Sum.inl = (σ : Block F r c → Block F r c) := rfl
  have htrace : (Z.game (stepAdversary A G pick)).trace (answer σ) =
      (logGame A G).trace (answer σ) ++
        ((Z.verify (pick (A.run (answer σ))).1 (pick (A.run (answer σ))).2.1
          (pick (A.run (answer σ))).2.2).trace σ).map fun e => (Sum.inl e.1, e.2) := by
    rw [game, OracleComp.trace_bind, OracleComp.trace_mapQuery, trace_stepAdversary,
      run_stepAdversary, hσ]
  by_contra hext
  refine hnf ⟨?_, ?_⟩
  · rw [game, OracleComp.run_bind, OracleComp.run_mapQuery, run_stepAdversary, hσ]
    exact hacc
  · rw [htrace, run_stepAdversary, Z.outcome_append_of_mem hfl hfn hal han
      (fun e he => OracleComp.eq_of_mem_trace he)
      (fun e he => by
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp he
        exact hin p hp) hEf hEa]
    exact hext

omit [Fintype K] in
open Classical in
/-- **The union over certificates.** If the compiled step is sound within `err`, then against a
log adversary of at most `Q` queries whose final check asks at most `g`, some one of the `L`
restricted adversaries fails on at most an `L · err (Q + g)` share of the permutations. -/
theorem card_exists_fails_le {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {err : ℕ → ℝ}
    (hsound : Z.SoundWithin C₀ ec r err) {Q g : ℕ} (hA : A.QueryBound Q)
    (hG : ∀ o, (G o).QueryBound g)
    (pick : ℕ → α → Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof) (L : ℕ) :
    (#{σ : Perm (Block F r c) | ∃ i < L, Z.Fails C₀ ec (stepAdversary A G (pick i)) σ} : ℝ) ≤
      L * err (Q + g) * (Fintype.card (Block F r c)).factorial := by
  have hpos : (0 : ℝ) < (Fintype.card (Block F r c)).factorial :=
    Nat.cast_pos.mpr (Nat.factorial_pos _)
  have hone : ∀ i, (#{σ : Perm (Block F r c) | Z.Fails C₀ ec (stepAdversary A G (pick i)) σ} : ℝ) ≤
      err (Q + g) * (Fintype.card (Block F r c)).factorial := fun i =>
    (div_le_iff₀ hpos).mp (hsound (Q + g) _ (stepAdversary_queryBound hA hG))
  have hsub : (univ.filter fun σ : Perm (Block F r c) =>
      ∃ i < L, Z.Fails C₀ ec (stepAdversary A G (pick i)) σ) ⊆
      (range L).biUnion fun i => univ.filter fun σ : Perm (Block F r c) =>
        Z.Fails C₀ ec (stepAdversary A G (pick i)) σ := by
    intro σ hσ
    obtain ⟨i, hi, hf⟩ := (mem_filter.mp hσ).2
    exact mem_biUnion.mpr ⟨i, mem_range.mpr hi, mem_filter.mpr ⟨mem_univ _, hf⟩⟩
  calc (#{σ : Perm (Block F r c) | ∃ i < L, Z.Fails C₀ ec (stepAdversary A G (pick i)) σ} : ℝ)
      ≤ ∑ i ∈ range L,
          (#{σ : Perm (Block F r c) | Z.Fails C₀ ec (stepAdversary A G (pick i)) σ} : ℝ) := by
        exact_mod_cast (card_le_card hsub).trans card_biUnion_le
    _ ≤ ∑ _i ∈ range L, err (Q + g) * (Fintype.card (Block F r c)).factorial :=
        sum_le_sum fun i _ => hone i
    _ = L * err (Q + g) * (Fintype.card (Block F r c)).factorial := by
        rw [sum_const, card_range, nsmul_eq_mul, mul_assoc]

variable (F r c) in
/-- The share of the permutations on which a computation of at most `Q` queries draws a fresh
answer whose capacity is one of `roots` or known, or whose first `d` rate elements are the digest
of a known output (`card_treeEscapes_le` at the fibers of `digestOf d`). -/
noncomputable def treeEscapeShare (roots : Finset (Fin c → F)) (d Q : ℕ) : ℚ :=
  permEscapeSum (fun j => (2 * j + 1 + #roots) * Fintype.card (Fin r → F) +
    j * (Fintype.card F ^ (r - d) * Fintype.card F ^ c)) (Fintype.card (Block F r c)) 0 Q

omit [Field K] [Algebra F K] [Fintype K] [DecidableEq K] in
open Classical in
/-- A computation of at most `Q` queries has an escape of `treeEsc` at a digest of `d ≤ r`
elements on at most a `treeEscapeShare` share of the permutations. -/
theorem card_treeEscapes_digestOf_le {β : Type} (roots : Finset (Fin c → F)) {d : ℕ}
    (hdr : d ≤ r) {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {Q : ℕ}
    (hB : B.QueryBound Q) :
    (#{σ : Perm (Block F r c) |
        TraceEscapes (treeEsc roots (digestOf (r := r) d)) [] (B.trace (answer σ))} : ℝ) ≤
      (treeEscapeShare F r c roots d Q : ℝ) * (Fintype.card (Block F r c)).factorial := by
  have h := card_treeEscapes_le roots (digestOf (r := r) (F := F) d)
    (fun g => card_digestOf_eq_le (c := c) hdr g) hB
  have hsub : (univ.filter fun σ : Perm (Block F r c) =>
      TraceEscapes (treeEsc roots (digestOf (r := r) d)) [] (B.trace (answer σ))) ⊆
      univ.filter fun σ : Perm (Block F r c) =>
        PermEscapes (treeEsc roots (digestOf (r := r) d)) B [] σ := fun σ hσ => by
    simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact (permEscapes_iff_traceEscapes _ B [] σ).mpr hσ
  calc (#{σ : Perm (Block F r c) |
        TraceEscapes (treeEsc roots (digestOf (r := r) d)) [] (B.trace (answer σ))} : ℝ)
      ≤ (#{σ : Perm (Block F r c) |
          PermEscapes (treeEsc roots (digestOf (r := r) d)) B [] σ} : ℝ) := by
        exact_mod_cast card_le_card hsub
    _ ≤ _ := by
        unfold treeEscapeShare
        exact_mod_cast h

omit [Fintype K] in
/-- **Extraction from a chain inside a final check.** Take a permutation on which the check of
the chain that `log` reads in the log adversary's output accepts, the trace of the adversary
followed by the final check holds the calls of that check and has no escape of `treeEsc` for
either tree, and the step fails against none of the adversaries restricted to the chain's first
`bound` certificates. Then the chain's extractor, on that trace, returns fresh witnesses that
satisfy the system with the public inputs of every certificate. -/
theorem CertChain.extract_sat_of_not_fails (hl : 0 < l₂) (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) []
      ((logGame A G).trace (answer σ)))
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) []
      ((logGame A G).trace (answer σ)))
    (log : α → Z.CertChain) {bound : ℕ}
    (hrun : ((log (A.run (answer σ))).checkM bound).run σ = true)
    (hin : ∀ p ∈ ((log (A.run (answer σ))).checkM bound).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ))
    (hnf : ∀ i < bound, ¬ Z.Fails C₀ ec (stepAdversary A G fun o => (log o).entry i) σ) :
    List.Forall₂ (fun (C : Z.Certificate) ws => Z.step.system.FamilySat C.xs ws)
      (log (A.run (answer σ))).certs
      ((log (A.run (answer σ))).extract C₀ ec σ ((logGame A G).trace (answer σ))) := by
  obtain ⟨hL, hver, -⟩ := (CertChain.run_checkM σ bound _).mp hrun
  refine CertChain.extract_sat hl C₀ ec hal han had har
    (fun e he => OracleComp.eq_of_mem_trace he) hEa hrun
    (fun p hp => mem_known.mpr (Or.inr ⟨_, hin p hp, rfl⟩)) fun o ho => ?_
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
  have hib : i < bound := by
    rw [Z.length_chain] at hi
    omega
  have hpick : (log (A.run (answer σ))).entry i =
      (Z.chain (log (A.run (answer σ))).start (log (A.run (answer σ))).certs)[i] :=
    List.getD_eq_getElem _ _ hi
  have key := extracts_of_not_fails C₀ ec (pick := fun o => (log o).entry i) hfl hfn hal han
    hEf hEa (by simpa only [hpick] using hver _ ho)
    (fun p hp => hin p (CertChain.mem_trace_checkM_verify σ hL ho
      (by simpa only [hpick] using hp))) (hnf i hib)
  simpa only [hpick] using key

variable (Z) in
/-- **The error of a chain of at most `bound` certificates at `N` queries**, at rate `r`: the
step's error `err N` a certificate, and the share of the permutations with a tree escape at the
digest of each tree. -/
noncomputable def chainError (r : ℕ) (roots : Finset (Fin c → F)) (err : ℕ → ℝ)
    (bound N : ℕ) : ℝ :=
  bound * err N + (treeEscapeShare F r c roots Z.fresh.digest N : ℝ) +
    (treeEscapeShare F r c roots Z.acc.digest N : ℝ)

variable (Z) in
/-- **The bad event of a chain inside a final check**: the step fails against the adversary
restricted to one of the chain's first `bound` certificates, or the trace of the adversary
followed by the final check has an escape of `treeEsc` at the digest of either tree. -/
def ChainBad (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (roots : Finset (Fin c → F)) (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
    (G : α → BlockComp F r c Bool) (log : α → Z.CertChain) (bound : ℕ)
    (σ : Perm (Block F r c)) : Prop :=
  (∃ i < bound, Z.Fails C₀ ec (stepAdversary A G fun o => (log o).entry i) σ) ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.fresh.digest)) []
      ((logGame A G).trace (answer σ)) ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.acc.digest)) []
      ((logGame A G).trace (answer σ))

omit [Fintype K] in
open Classical in
/-- **The bad event of a chain is rare.** If the compiled step is sound within `err`, then
against a log adversary of at most `Q` queries whose final check asks at most `g`, the bad event
of a chain has at most a `chainError` share of the permutations at `Q + g` queries. -/
theorem card_chainBad_le {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {err : ℕ → ℝ}
    (hsound : Z.SoundWithin C₀ ec r err) (roots : Finset (Fin c → F))
    (hfr : Z.fresh.digest ≤ r) (har : Z.acc.digest ≤ r) {Q g : ℕ} (hA : A.QueryBound Q)
    (hG : ∀ o, (G o).QueryBound g) (log : α → Z.CertChain) (bound : ℕ) :
    (#{σ : Perm (Block F r c) | Z.ChainBad C₀ ec roots A G log bound σ} : ℝ) ≤
      Z.chainError r roots err bound (Q + g) * (Fintype.card (Block F r c)).factorial := by
  have hgame := logGame_queryBound hA hG
  have hfails := card_exists_fails_le hsound hA hG (fun i o => (log o).entry i) bound
  have hescF := card_treeEscapes_digestOf_le roots hfr hgame
  have hescA := card_treeEscapes_digestOf_le roots har hgame
  have hsub : (univ.filter fun σ : Perm (Block F r c) => Z.ChainBad C₀ ec roots A G log bound σ) ⊆
      ((univ.filter fun σ : Perm (Block F r c) => ∃ i < bound,
          Z.Fails C₀ ec (stepAdversary A G ((fun i o => (log o).entry i) i)) σ) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes (treeEsc roots (digestOf (r := r) Z.fresh.digest)) []
            ((logGame A G).trace (answer σ))) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes (treeEsc roots (digestOf (r := r) Z.acc.digest)) []
            ((logGame A G).trace (answer σ)) := by
    intro σ hσ
    simp only [mem_union, mem_filter, mem_univ, true_and]
    rcases (mem_filter.mp hσ).2 with h | h | h
    · exact Or.inl (Or.inl h)
    · exact Or.inl (Or.inr h)
    · exact Or.inr h
  have hcard := (card_le_card hsub).trans
    ((card_union_le _ _).trans (Nat.add_le_add_right (card_union_le _ _) _))
  have hcast := (Nat.cast_le (α := ℝ)).mpr hcard
  push_cast at hcast
  rw [chainError, add_mul, add_mul]
  linarith

omit [Fintype K] in
/-- **Extraction off the bad event.** On a permutation where a chain's check accepts, the trace
of the adversary followed by the final check holds that check's calls, and the chain's bad event
does not occur, the chain's extractor returns fresh witnesses that satisfy the system with the
public inputs of every certificate. -/
theorem CertChain.extract_sat_of_not_chainBad (hl : 0 < l₂) (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (log : α → Z.CertChain) {bound : ℕ}
    (hrun : ((log (A.run (answer σ))).checkM bound).run σ = true)
    (hin : ∀ p ∈ ((log (A.run (answer σ))).checkM bound).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ))
    (hgood : ¬ Z.ChainBad C₀ ec roots A G log bound σ) :
    List.Forall₂ (fun (C : Z.Certificate) ws => Z.step.system.FamilySat C.xs ws)
      (log (A.run (answer σ))).certs
      ((log (A.run (answer σ))).extract C₀ ec σ ((logGame A G).trace (answer σ))) := by
  simp only [ChainBad, not_or, not_exists, not_and] at hgood
  exact CertChain.extract_sat_of_not_fails hl C₀ ec hfl hfn hal han had har hgood.2.1 hgood.2.2
    log hrun hin hgood.1

omit [Fintype K] in
open Classical in
/-- **A chain of certificates is sound within the step's bound a certificate.** Let the compiled
step be sound within `err`, with at least one old place. Against a log adversary of at most `Q`
queries, the share of the permutations on which the check of its chain accepts, with at most
`bound` certificates, and the extractor's witnesses for some certificate do not satisfy the
system with that certificate's public inputs is at most `chainError` at
`Q + chainCalls r bound` queries: `bound · err` plus the share with a tree escape at each tree's
digest. The extractor reads the trace of the adversary followed by the check. -/
theorem certChain_sound (hl : 0 < l₂) {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {err : ℕ → ℝ}
    (hsound : Z.SoundWithin C₀ ec r err) (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    {Q : ℕ} (hA : A.QueryBound Q) (log : α → Z.CertChain) (bound : ℕ) :
    (#{σ : Perm (Block F r c) | ((log (A.run (answer σ))).checkM bound).run σ = true ∧
        ¬ List.Forall₂ (fun (C : Z.Certificate) ws => Z.step.system.FamilySat C.xs ws)
          (log (A.run (answer σ))).certs
          ((log (A.run (answer σ))).extract C₀ ec σ
            ((logGame A fun o => (log o).checkM bound).trace (answer σ)))} : ℝ) ≤
      Z.chainError r roots err bound (Q + Z.chainCalls r bound) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : ∀ o, ((log o).checkM (r := r) bound).QueryBound (Z.chainCalls r bound) := fun o =>
    CertChain.queryBound_checkM hr hw hmid bound (log o)
  refine le_trans ?_ (card_chainBad_le hsound roots hfr har hA hG log bound)
  refine Nat.cast_le.mpr (card_le_card fun σ hσ => ?_)
  obtain ⟨hrun, hbad⟩ := (mem_filter.mp hσ).2
  refine mem_filter.mpr ⟨mem_univ _, ?_⟩
  by_contra hgood
  exact hbad (CertChain.extract_sat_of_not_chainBad hl C₀ ec hfl hfn hal han had har log hrun
    (fun p hp => mem_trace_logGame (answer σ) hp) hgood)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
