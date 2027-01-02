import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Trace
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target
import ProtogaLattice.Proofs.Transcript.HashTree.Root

/-!
# The chain of certificates: the calls of its check, and extraction along it

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the sketch
for variant L: the decider accepts the last hash accumulator, and walking the accumulations
backwards each gives fresh witnesses that satisfy the system and an old accumulator the relaxed
decider accepts. Paper: ePrint 2025/753, Definition 10.2.

Everything here is about one permutation `σ` and one trace `tr` of it. No probability.

* `run_verifyAll`, `mem_trace_verifyAll`, `exists_of_mem_trace_verifyAll`,
  `queryBound_verifyAll`, `length_chain`: the verifier of a chain accepts when every certificate
  is accepted, its calls are the certificates' calls, and they number at most `verifyCalls r` a
  certificate.
* `run_decideM`, `trace_decideM`, `decideCalls`, `queryBound_decideM`: the decider accepts when
  the tree has a leaf for every symbol and the accumulator is in the accumulation relation with
  the tree's commitment on `O`; its calls are those of recomputing the commitment, at most
  `rootCalls` at the tree's height, one hash a node.
* `CertChain.run_checkM`, `CertChain.mem_trace_checkM_verify`,
  `CertChain.mem_trace_checkM_decide`, `CertChain.queryBound_checkM`: the same for the check of
  a slot's chain, at most `chainCalls r bound` calls on every chain.
* `readAcc_eq_of_decideM`: on a trace with no escape of `treeEsc` that holds the decider's
  calls, an accepted witness's word is the word read under the accumulator's root. The decider
  opens no path: its calls hold the calls of the honest path to every symbol.
* `extractChain_sat`: **the chain lemma.** If every certificate of a chain is accepted on `σ`,
  the outcome each names on `tr` has `Extracts`, and a codeword within the radius of the word
  read under the last accumulator's root has the last claim, then the chain's extractor returns,
  for every certificate, fresh witnesses that satisfy the system with the certificate's public
  inputs, and a codeword for the first accumulator with the same two properties.
* `CertChain.extract_sat`: the same from the chain's check and the decider's witness.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-! ## The chain's verifier -/

omit [DecidableEq F] in
theorem length_chain (start : AccInstance Z.acc.Digest K m κ ν) (certs : List Z.Certificate) :
    (Z.chain start certs).length = certs.length := by
  induction certs generalizing start with
  | nil => rfl
  | cons C Cs ih => simp [chain, ih]

/-- The verifier of a chain accepts exactly when the compiled verifier accepts every entry. -/
theorem run_verifyAll (O : Block F r c → Block F r c) :
    ∀ os : List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof),
      (Z.verifyAll os).run O = true ↔ ∀ o ∈ os, (Z.verify o.1 o.2.1 o.2.2).run O = true
  | [] => by simp [verifyAll]
  | o :: os => by
    simp only [verifyAll, OracleComp.run_bind, OracleComp.run_map, Bool.and_eq_true,
      List.mem_cons, forall_eq_or_imp, run_verifyAll O os]

/-- The calls of the verifier of a chain hold the calls of the compiled verifier on each
entry. -/
theorem mem_trace_verifyAll (O : Block F r c → Block F r c) :
    ∀ {os : List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)}
      {o : Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof}, o ∈ os →
      ∀ {p : Block F r c × Block F r c}, p ∈ (Z.verify o.1 o.2.1 o.2.2).trace O →
        p ∈ (Z.verifyAll os).trace O
  | o' :: os, o, ho, p, hp => by
    simp only [verifyAll, OracleComp.trace_bind, OracleComp.trace_map, List.mem_append]
    rcases List.mem_cons.mp ho with rfl | ho
    · exact Or.inl hp
    · exact Or.inr (mem_trace_verifyAll O ho hp)

/-- Every call of the verifier of a chain is a call of the compiled verifier on one entry. -/
theorem exists_of_mem_trace_verifyAll (O : Block F r c → Block F r c) :
    ∀ {os : List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)}
      {p : Block F r c × Block F r c}, p ∈ (Z.verifyAll os).trace O →
        ∃ o ∈ os, p ∈ (Z.verify o.1 o.2.1 o.2.2).trace O
  | [], p, hp => by simp [verifyAll] at hp
  | o :: os, p, hp => by
    simp only [verifyAll, OracleComp.trace_bind, OracleComp.trace_map, List.mem_append] at hp
    rcases hp with hp | hp
    · exact ⟨o, List.mem_cons_self .., hp⟩
    · obtain ⟨o', ho', h⟩ := exists_of_mem_trace_verifyAll O hp
      exact ⟨o', List.mem_cons_of_mem _ ho', h⟩

/-- The verifier of a chain calls the permutation at most `verifyCalls r` times an entry. -/
theorem queryBound_verifyAll (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize) :
    ∀ os : List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof),
      (Z.verifyAll (r := r) os).QueryBound (os.length * Z.verifyCalls r)
  | [] => .pure _ _
  | o :: os => by
    have hb := (Z.verify_queryBound hr hw hmid o.1 o.2.1 o.2.2).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
        (queryBound_verifyAll hr hw hmid os).map (f := fun bs => b && bs)
    rw [List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact hb

/-! ## The decider -/

variable {Z}

/-- **The decider accepts on `O` exactly when** the tree has a leaf for each of the word's `2^ν`
symbols and the accumulator and the witness are in Construction 10.4's accumulation relation
with the tree's commitment on `O`. -/
theorem run_decideM (O : Block F r c → Block F r c) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : AccWitness K k ν) :
    (Z.decideM a W).run O = true ↔
      2 ^ ν ≤ Z.acc.arity ^ Z.accHeight ∧
        AccRelation (treeCommit Z.acc O Z.accHeight Z.coords) Z.step.code Z.step.system a W := by
  by_cases hn : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight
  · simp only [decideM, hn, ↓reduceIte, OracleComp.run_bind, OracleComp.run_pure',
      decide_eq_true_eq, true_and, commitWordM, Z.acc.run_commitM]
    rfl
  · simp [decideM, hn]

/-- The calls of the decider on a tree with a leaf for every symbol are the calls of recomputing
the commitment to the witness's word. -/
theorem trace_decideM (O : Block F r c → Block F r c) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : AccWitness K k ν) (hn : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) :
    (Z.decideM a W).trace O = (Z.commitWordM W.word).trace O := by
  simp only [decideM, hn, ↓reduceIte, OracleComp.trace_bind]
  simp [OracleComp.trace]

variable (Z) in
/-- The decider's calls at rate `r`: one leaf hash for each leaf of the accumulator's tree and
one node hash for each node above them. -/
def decideCalls (r : ℕ) : ℕ :=
  Z.acc.rootCalls r Z.accHeight

/-- The decider calls the permutation at most `decideCalls r` times on every witness. -/
theorem queryBound_decideM (a : AccInstance Z.acc.Digest K m κ ν) (W : AccWitness K k ν) :
    (Z.decideM (r := r) a W).QueryBound (Z.decideCalls r) := by
  by_cases hn : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight
  · simp only [decideM, hn, ↓reduceIte]
    exact ((Z.acc.queryBound_commitM Z.accHeight _).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun rt (_ : True) =>
        OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)
  · simp only [decideM, hn, ↓reduceIte]
    exact .pure _ _

/-! ## The check of a slot's chain -/

/-- The check of a slot's chain accepts on `O` exactly when the chain has at most `bound`
certificates, the compiled verifier accepts each, and the decider accepts the last
accumulator. -/
theorem CertChain.run_checkM (O : Block F r c → Block F r c) (bound : ℕ) (L : Z.CertChain) :
    (L.checkM bound).run O = true ↔
      L.certs.length ≤ bound ∧
        (∀ o ∈ Z.chain L.start L.certs, (Z.verify o.1 o.2.1 o.2.2).run O = true) ∧
        (Z.decideM L.last L.witness).run O = true := by
  by_cases hL : L.certs.length ≤ bound
  · simp [CertChain.checkM, hL, run_verifyAll]
  · simp [CertChain.checkM, hL]

/-- The calls of the check of a chain of at most `bound` certificates hold the calls of the
compiled verifier on each. -/
theorem CertChain.mem_trace_checkM_verify (O : Block F r c → Block F r c) {bound : ℕ}
    {L : Z.CertChain} (hL : L.certs.length ≤ bound)
    {o : Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof}
    (ho : o ∈ Z.chain L.start L.certs) {p : Block F r c × Block F r c}
    (hp : p ∈ (Z.verify o.1 o.2.1 o.2.2).trace O) : p ∈ (L.checkM bound).trace O := by
  simp only [CertChain.checkM, hL, ↓reduceIte, OracleComp.trace_bind, List.mem_append]
  exact Or.inl (Z.mem_trace_verifyAll O ho hp)

/-- The calls of the check of a chain of at most `bound` certificates hold the decider's. -/
theorem CertChain.mem_trace_checkM_decide (O : Block F r c → Block F r c) {bound : ℕ}
    {L : Z.CertChain} (hL : L.certs.length ≤ bound) {p : Block F r c × Block F r c}
    (hp : p ∈ (Z.decideM L.last L.witness).trace O) : p ∈ (L.checkM bound).trace O := by
  simp only [CertChain.checkM, hL, ↓reduceIte, OracleComp.trace_bind, List.mem_append]
  exact Or.inr (Or.inl hp)

variable (Z) in
/-- The calls of the check of a chain of at most `bound` certificates at rate `r`. -/
def chainCalls (r bound : ℕ) : ℕ :=
  bound * Z.verifyCalls r + Z.decideCalls r

/-- **The check of a slot's chain calls the permutation at most `chainCalls r bound` times**, on
every chain: a chain of more than `bound` certificates costs no call. -/
theorem CertChain.queryBound_checkM (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    (bound : ℕ) (L : Z.CertChain) :
    (L.checkM (r := r) bound).QueryBound (Z.chainCalls r bound) := by
  by_cases hL : L.certs.length ≤ bound
  · simp only [CertChain.checkM, hL, ↓reduceIte]
    have hall := Z.queryBound_verifyAll hr hw hmid (Z.chain L.start L.certs)
    rw [Z.length_chain] at hall
    refine ((hall.mono (Nat.mul_le_mul_right _ hL)).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
        (queryBound_decideM L.last L.witness).bind
          (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun d (_ : True) =>
            OracleComp.QueryBound.pure _ 0).mono ?_
    unfold chainCalls
    omega
  · simp only [CertChain.checkM, hL, ↓reduceIte]
    exact .pure _ _

/-! ## Extraction along the chain -/

variable [Fintype F] {σ : Perm (Block F r c)}
  {tr : List (PermQuery (Block F r c) × Block F r c)} {roots : Finset (Fin c → F)}

/-- **The decider's word is the word read under the root.** On a trace of `σ` with no escape of
`treeEsc` that holds the decider's calls, if the decider accepts a witness, the word read under
the accumulator's root is the witness's word. -/
theorem readAcc_eq_of_decideM (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    {a : AccInstance Z.acc.Digest K m κ ν} {W : AccWitness K k ν}
    (hrun : (Z.decideM a W).run σ = true)
    (hin : ∀ p ∈ (Z.decideM a W).trace σ, p ∈ known [] tr) :
    Z.readAcc tr a.root = W.word := by
  obtain ⟨hn, hroot, -, -⟩ := (run_decideM σ a W).mp hrun
  funext p
  have hread := Z.acc.readWord_eq_of_opensOn (n := 2 ^ ν) (h := Z.accHeight) (rt := a.root)
    hal han had har htr hEa (j := binEquiv ν p)
    ⟨_, Z.acc.map_fst_openAt σ hn _ _, fun q hq => hin q (by
      rw [trace_decideM σ a W hn]
      exact Z.acc.mem_trace_commitM_of_openAt σ hn _ _ hq), by
      rw [hroot]
      exact Z.acc.verifiesOn_openAt σ hn _ _⟩
  simp [readAcc, hread, cubeWord]

variable [DecidableEq K] (Z)

omit [Fintype F] in
/-- **The chain lemma** (ePrint 2025/753, Definition 10.2, along a chain). Let every certificate
of a chain from `start` be accepted on `σ`, let the outcome that each names on `σ` and `tr` have
`Extracts`, and let `u` have the last accumulator's claim and lie within the radius of the word
that `tr` gives its root. With at least one old place in the step, the chain's extractor from
`u` returns, for each certificate, fresh witnesses that satisfy the system with that
certificate's public inputs, and a word with the claim of `start` within the radius of the word
that `tr` gives the root of `start`. -/
theorem extractChain_sat (hl : 0 < l₂) (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)) :
    ∀ (certs : List Z.Certificate) (start : AccInstance Z.acc.Digest K m κ ν)
      (u : (Fin ν → Bool) → K),
      (∀ o ∈ Z.chain start certs, (Z.verify o.1 o.2.1 o.2.2).run σ = true ∧
        Extracts Z.step C₀ Z.coords ec (Z.outcome σ tr o.1 o.2.1 o.2.2)) →
      (Z.lastAcc start certs).claim.Holds Z.step.code Z.step.system u →
      hammingDist (Z.readAcc tr (Z.lastAcc start certs).root) u ≤ Z.step.radius →
      List.Forall₂ (fun (C : Z.Certificate) ws => Z.step.system.FamilySat C.xs ws) certs
          (Z.extractChain C₀ ec σ tr start certs u).1 ∧
        start.claim.Holds Z.step.code Z.step.system (Z.extractChain C₀ ec σ tr start certs u).2 ∧
        hammingDist (Z.readAcc tr start.root) (Z.extractChain C₀ ec σ tr start certs u).2 ≤
          Z.step.radius
  | [], start, u, _, hholds, hdist => ⟨.nil, hholds, hdist⟩
  | C :: Cs, start, u, hall, hholds, hdist => by
    obtain ⟨hrest, hnew, hnear⟩ := extractChain_sat hl C₀ ec Cs C.new u
      (fun o ho => hall o (List.mem_cons_of_mem _ ho)) hholds hdist
    obtain ⟨hacc, hext⟩ := hall _ (List.mem_cons_self ..)
    obtain ⟨-, -, -, -, -, hclaim, -⟩ := (Z.verify_run σ _ _ _).mp hacc
    have hc : (Z.outcome σ tr (C.statement start) C.new C.proof).newClaim Z.step =
        C.new.claim := hclaim.symm
    obtain ⟨ws, oldWs, hfound, hsat, -, hold⟩ :=
      hext (Z.extractChain C₀ ec σ tr C.new Cs u).2 (by rw [hc]; exact hnew) hnear
    obtain ⟨hh, -, hd⟩ := hold ⟨0, hl⟩
    simp only [extractChain, hfound, hl, ↓reduceDIte]
    exact ⟨.cons hsat hrest, hh, hd⟩

variable {Z}

/-- **Extraction from an accepted chain.** On a trace of `σ` with no escape of `treeEsc` for the
accumulator's tree that holds the calls of the chain's check, if the check accepts on `σ` and the
outcome that each certificate names on `σ` and the trace has `Extracts`, the chain's extractor
returns, for each certificate, fresh witnesses that satisfy the system with that certificate's
public inputs. -/
theorem CertChain.extract_sat (hl : 0 < l₂) (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr) {bound : ℕ}
    {L : Z.CertChain} (hrun : (L.checkM bound).run σ = true)
    (hin : ∀ p ∈ (L.checkM bound).trace σ, p ∈ known [] tr)
    (hext : ∀ o ∈ Z.chain L.start L.certs,
      Extracts Z.step C₀ Z.coords ec (Z.outcome σ tr o.1 o.2.1 o.2.2)) :
    List.Forall₂ (fun (C : Z.Certificate) ws => Z.step.system.FamilySat C.xs ws) L.certs
      (L.extract C₀ ec σ tr) := by
  obtain ⟨hL, hver, hdec⟩ := (CertChain.run_checkM σ bound L).mp hrun
  have hword := readAcc_eq_of_decideM hal han had har htr hEa hdec fun p hp =>
    hin p (CertChain.mem_trace_checkM_decide σ hL hp)
  obtain ⟨-, -, -, hholds⟩ := (run_decideM σ _ _).mp hdec
  exact (Z.extractChain_sat hl C₀ ec L.certs L.start L.witness.word
    (fun o ho => ⟨hver o ho, hext o ho⟩) hholds
    (by rw [show Z.lastAcc L.start L.certs = L.last from rfl, hword, hammingDist_self]
        exact Nat.zero_le _)).1

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
