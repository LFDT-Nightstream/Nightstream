import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Chain
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Complete
import ProtogaLattice.Proofs.Accumulation.Hash.Relation

/-!
# Completeness of the chain of certificates

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Variant L". The honest prover
accumulates each pending set into the last accumulator with the compiled step
(`verify_complete`), and opens every symbol of the last accumulator's word for the decider. Paper:
ePrint 2025/753, Construction 10.4 and Theorem 9.2, completeness.

* `length_openAt`: the honest opening of a symbol has the tree's height.
* `decideM_complete`: the decider accepts an accumulator in the tree relation, on the opening of
  every symbol of its word.
* `chain_complete`: from an accumulator in the tree relation, any list of satisfying families
  has certificates, one a family, with those public inputs and the roots of those witnesses'
  codewords, that the compiled verifier accepts in turn, and the last accumulator is in the tree
  relation.
* `CertChain.checkM_complete`: so the check of that chain accepts at every bound that is at least
  the number of families.
* `CertChain.checkM_complete_dummy`: the same from the dummy accumulator, with which the honest
  prover starts.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {O : Block F r c → Block F r c}

omit [DecidableEq F] in
/-- The honest opening of a symbol has the tree's height. -/
theorem length_openAt {T : SpongeTree F c} {n h : ℕ} (hn : n ≤ T.arity ^ h) (W : Fin n → T.Leaf)
    (j : Fin n) : (T.openAt O h W j).length = h := by
  rw [← List.length_map (f := Prod.fst), T.map_fst_openAt O hn W j]
  exact length_digits h j (lt_of_lt_of_le j.isLt hn)

/-- **The decider accepts an accumulator in the tree relation**, on its witness and the honest
opening of every symbol of its word. -/
theorem decideM_complete (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    {a : AccInstance Z.acc.Digest K m κ ν} {W : AccWitness K k ν}
    (hR : treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system a W) :
    ∃ D : Z.Opening, D.witness = W ∧ (Z.decideM a D).run O = true := by
  refine ⟨⟨W, fun j => Z.acc.openAt O Z.accHeight
    (fun j => Z.coords ((cubeWord ν).symm W.word j)) j⟩, rfl, ?_⟩
  rw [run_decideM]
  refine ⟨fun j => length_openAt hnA _ j, fun j =>
    verifiesOn_openAt_of_treeAccRelation Z.acc O Z.accHeight Z.coords Z.step.system a W hR hnA j,
    fun j => Z.acc.map_fst_openAt O hnA _ j, ?_, ?_⟩
  · rw [hcode]
    exact hR.2.1
  · rw [hcode]
    exact hR.2.2

variable [Fintype K] [DecidableEq K]

/-- **Completeness of a chain.** From an accumulator in the tree relation, any list of families
of public inputs and witnesses that satisfy the system has certificates, one a family in order,
with those public inputs and the commitments to those witnesses' base codewords as fresh roots,
each accepted by the compiled verifier on the accumulator before it, and the last accumulator is
in the tree relation. -/
theorem chain_complete (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) :
    ∀ (fams : List ((Fin Z.fresh.width → Fin κ → F) × (Fin Z.fresh.width → Fin k → F)))
      (start : AccInstance Z.acc.Digest K m κ ν) (W₀ : AccWitness K k ν),
      treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system start W₀ →
      (∀ f ∈ fams, Z.step.system.FamilySat f.1 f.2) →
      ∃ (certs : List Z.Certificate) (W : AccWitness K k ν),
        certs.map (·.xs) = fams.map Prod.fst ∧
          certs.map (·.freshRoot) =
            fams.map (fun f => freshCommit Z.fresh O Z.freshHeight C₀ f.2) ∧
          (∀ o ∈ Z.chain start certs, (Z.verify o.1 o.2.1 o.2.2).run O = true) ∧
          treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system
            (Z.lastAcc start certs) W
  | [], start, W₀, hstart, _ => ⟨[], W₀, rfl, rfl, fun _ ho => by simp [chain] at ho, hstart⟩
  | f :: fams, start, W₀, hstart, hsat => by
    obtain ⟨new, π, W, hv, hR⟩ := verify_complete Z O C₀ hcode hdeg hnF hnA f.1 f.2
      (hsat f (List.mem_cons_self ..)) (fun _ => start) (fun _ => W₀) fun _ => hstart
    obtain ⟨certs, W', hxs, hroots, hall, hlast⟩ :=
      chain_complete C₀ hcode hdeg hnF hnA fams new W hR
        fun g hg => hsat g (List.mem_cons_of_mem _ hg)
    refine ⟨⟨f.1, freshCommit Z.fresh O Z.freshHeight C₀ f.2, new, π⟩ :: certs, W', ?_, ?_, ?_,
      hlast⟩
    · simp only [List.map_cons, hxs]
    · simp only [List.map_cons, hroots]
    · intro o ho
      rcases List.mem_cons.mp ho with rfl | ho
      · exact hv
      · exact hall o ho

/-- **Completeness of the check of a chain.** From an accumulator in the tree relation, any list
of satisfying families has a chain from that accumulator, of one certificate a family with the
family's public inputs and the root of its witnesses' codewords, whose check accepts at every
bound that is at least the number of families. -/
theorem CertChain.checkM_complete (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (fams : List ((Fin Z.fresh.width → Fin κ → F) × (Fin Z.fresh.width → Fin k → F)))
    {start : AccInstance Z.acc.Digest K m κ ν} {W₀ : AccWitness K k ν}
    (hstart : treeAccRelation Z.acc O Z.accHeight Z.coords (C₀.extend K) Z.step.system start W₀)
    (hsat : ∀ f ∈ fams, Z.step.system.FamilySat f.1 f.2) :
    ∃ L : Z.CertChain, L.start = start ∧ L.certs.map (·.xs) = fams.map Prod.fst ∧
      L.certs.map (·.freshRoot) =
        fams.map (fun f => freshCommit Z.fresh O Z.freshHeight C₀ f.2) ∧
      ∀ bound, fams.length ≤ bound → (L.checkM bound).run O = true := by
  obtain ⟨certs, W, hxs, hroots, hall, hlast⟩ :=
    chain_complete C₀ hcode hdeg hnF hnA fams start W₀ hstart hsat
  obtain ⟨D, -, hD⟩ := decideM_complete C₀ hcode hnA hlast
  refine ⟨⟨start, certs, D⟩, rfl, hxs, hroots, fun bound hbound =>
    (CertChain.run_checkM O bound _).mpr ⟨?_, hall, hD⟩⟩
  have hlen := congrArg List.length hxs
  simp only [List.length_map] at hlen
  exact hlen ▸ hbound

/-- **Completeness of the check of a chain from the dummy accumulator**, the dummy claim under
the root of the zero word, with which the honest prover starts. -/
theorem CertChain.checkM_complete_dummy (C₀ : Code.LinearCode F k (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdeg : Z.step.system.degree ≤ Z.step.degree)
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (fams : List ((Fin Z.fresh.width → Fin κ → F) × (Fin Z.fresh.width → Fin k → F)))
    (hsat : ∀ f ∈ fams, Z.step.system.FamilySat f.1 f.2) :
    ∃ L : Z.CertChain,
      L.start = ⟨treeCommit (ν := ν) Z.acc O Z.accHeight Z.coords 0, dummyClaim Z.step.system⟩ ∧
        L.certs.map (·.xs) = fams.map Prod.fst ∧
        L.certs.map (·.freshRoot) =
          fams.map (fun f => freshCommit Z.fresh O Z.freshHeight C₀ f.2) ∧
        ∀ bound, fams.length ≤ bound → (L.checkM bound).run O = true :=
  CertChain.checkM_complete C₀ hcode hdeg hnF hnA fams
    (accRelation_dummy _ (C₀.extend K).onCube Z.step.system) hsat

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
