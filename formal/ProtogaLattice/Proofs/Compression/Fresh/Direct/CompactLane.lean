import ProtogaLattice.Proofs.IVC.Scheme.Knowledge
import ProtogaLattice.Proofs.Transcript.Encoding.SpongeOutput
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactDigest

/-!
# Recursive verification and history extraction with the compact accumulator
-/

namespace ProtogaLattice.Exec.IVC.CompactLane
open ProtogaLattice.Exec.CompactLane (Compact project lift)
open ProtogaLattice.Exec.Circuit.CompactLane (nativeDigest nativeWords nativeWords_injective)
open ProtogaLattice.Exec.IVC ProtogaLattice.Protocols.IVC
local notation "Q" => Params.v1Modulus
variable {r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
variable (X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

abbrev compactTypes : Types := { X.types with
  Running := Compact (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N }

def compactStateWords (a : HashInput (compactTypes X)) : List (Fin Q) :=
  List.ofFn a.key ++ [Fin.ofNat Q a.iteration] ++ List.ofFn a.z0 ++ List.ofFn a.current ++
    nativeDigest X.params a.running

def compactStateTag : Fin Q × Fin Q :=
  Duplex.tag "ProtogaLattice/v2/state-c0/poseidon2" X.params
    (StackIVC.statePattern X.zw X.dk.cs.w)

def compactStateHash (a : HashInput (compactTypes X)) : Fin X.dk.cs.w → Fin Q :=
  fun j => (Duplex.hash Duplex.v1 (compactStateTag X) (compactStateWords X a) X.dk.cs.w).getD j.val 0

variable [Fact (NonSquare Q r)] [NeZero N]

def verifyFold (key : Fin 4 → Fin Q) (k : ℕ) (U : (compactTypes X).Running)
    (u : (compactTypes X).Fresh) (π : (compactTypes X).Proof) : Option (compactTypes X).Running :=
  let xof := { X.xof with digest := Duplex.bytesOfElems ∘ nativeDigest X.params ∘ project }
  (laneFsVerify xof X.dk.cs X.b X.L X.idx X.bits
    ⟨Duplex.bytesOfElems (List.ofFn key), k, lift U, u.1, u.2⟩ (encodeStackProof π)).map
      (fun p => project p.1)

def decideRunning (bound : ℕ) (U : (compactTypes X).Running) (w : (compactTypes X).RunningWitness) : Bool :=
  laneDecide X.lay X.idx X.bits X.dk.cs X.key bound (lift U) w

noncomputable def compactScheme : Scheme (compactTypes X) where
  key := X.ppElems
  default := project (laneInitAcc : X.types.Running)
  step := X.F
  valid := X.valid
  out u j := u.2 (Fin.natAdd X.dk.cs.w j)
  hash := compactStateHash X
  verify := verifyFold X
  decEq := Classical.decEq _

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem compactStateHash_binds (a b : HashInput (compactTypes X))
    (ha : a.iteration < Q) (hb : b.iteration < Q) (ab : a ≠ b)
    (same : compactStateHash X a = compactStateHash X b) :
    (compactStateWords X a ≠ compactStateWords X b ∧
      Duplex.hash Duplex.v1 (compactStateTag X) (compactStateWords X a) X.dk.cs.w =
      Duplex.hash Duplex.v1 (compactStateTag X) (compactStateWords X b) X.dk.cs.w) ∨
    (nativeWords a.running ≠ nativeWords b.running ∧
      nativeDigest X.params a.running = nativeDigest X.params b.running) := by
  by_cases eq : compactStateWords X a = compactStateWords X b
  · right
    unfold compactStateWords at eq
    obtain ⟨hpre, dig⟩ := List.append_inj eq (by simp)
    obtain ⟨hpre, cur⟩ := List.append_inj hpre (by simp)
    obtain ⟨hpre, z₀⟩ := List.append_inj hpre (by simp)
    obtain ⟨key, iter⟩ := List.append_inj hpre (by simp)
    have i := congrArg Fin.val (List.singleton_inj.mp iter)
    rw [Fin.val_ofNat, Fin.val_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at i
    refine ⟨fun words => ab ?_, dig⟩
    have U := nativeWords_injective words
    have k := List.ofFn_injective key
    have z := List.ofFn_injective z₀
    have c := List.ofFn_injective cur
    cases a; cases b; simp_all
  · left
    refine ⟨eq, List.ext_getElem (by rw [length_hash, length_hash]) ?_⟩
    intro j hj hj'
    rw [length_hash] at hj
    have h := congrFun same ⟨j,hj⟩
    simp only [compactStateHash, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj',
      List.getElem?_eq_getElem (show j < (Duplex.hash Duplex.v1 (compactStateTag X)
        (compactStateWords X a) X.dk.cs.w).length by rw [length_hash]; exact hj),
      Option.getD_some] at h
    exact h
end ProtogaLattice.Exec.IVC.CompactLane

namespace ProtogaLattice.Exec.IVC.CompactLane

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols.IVC
open scoped Matrix
open ProtogaLattice.Exec.CompactLane (Compact project lift)

local notation "Q" => Params.v1Modulus
variable {r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
variable (X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
variable [Fact (NonSquare Q r)] [NeZero N]

def finalCheck (n : ℕ) (U : (compactTypes X).Running) (w : (compactTypes X).RunningWitness) : Prop :=
  n ≤ X.L ∧ decideRunning X (n * X.T * (X.b - 1)) U w

def verify (n : ℕ) (z0 zn : Fin X.zw → Fin Q) :
    Option (FinalProof (compactTypes X) (compactTypes X).RunningWitness) → Bool
  | none => decide (n = 0 ∧ zn = z0)
  | some p =>
    decide (0 < n ∧ (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
      compactStateHash X ⟨X.ppElems, n, z0, zn, p.running⟩) &&
      match verifyFold X X.ppElems (n - 1) p.running p.fresh p.proof with
      | none => false
      | some U => decide (n ≤ X.L) && decideRunning X (n * X.T * (X.b - 1)) U p.decider

theorem verify_accepts (n : ℕ) (z0 zn : Fin X.zw → Fin Q)
    (p : Option (FinalProof (compactTypes X) (compactTypes X).RunningWitness)) :
    verify X n z0 zn p = true ↔ (compactScheme X).Accepts (finalCheck X) ⟨n, z0, zn, p⟩ := by
  cases p with
  | none => simp [verify, Scheme.Accepts]
  | some p =>
    simp only [verify, Scheme.Accepts, compactScheme, Bool.and_eq_true, decide_eq_true_eq]
    cases h : verifyFold X X.ppElems (n - 1) p.running p.fresh p.proof <;> simp [finalCheck, and_assoc]

structure Layout where
  read : (Fin (2 ^ ℓz) → Fin Q) → Input (compactTypes X) × Output (compactTypes X)
  write : Input (compactTypes X) → Output (compactTypes X) → Fin (2 ^ ℓz) → Fin Q
  read_priv : ∀ z z', (∀ c, X.dk.cs.isPub c = false → z c = z' c) → read z = read z'

def relations (lay : Layout X) (γ : ℕ → ℕ) (βf β : ℕ) : Relations (compactTypes X) where
  running k := fun U W => decideRunning X (γ k) U W = true
  fresh u w := X.key *ᵥ w = u.1 ∧ (∀ j, RqC.infNorm (w j) ≤ βf) ∧
    X.dk.cs.satC (pubZC X.lay X.dk.cs u.2 w) = true
  read w := lay.read (X.lay.decodeLaneC w)
  breaks v := IsMSISSolution (negaNorm Q N) (X.key.map RqC.toRq) β fun j => RqC.toRq (v j)

def FPrimeSound (lay : Layout X) : Prop :=
  ∀ z : Fin (2 ^ ℓz) → Fin Q, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
    X.dk.cs.satC z = true →
      (compactScheme X).Transition (lay.read z).1 (lay.read z).2 ∧
        X.dk.cs.outOf z = (lay.read z).2.x ∧
        X.dk.cs.inOf z = compactStateHash X (lay.read z).1.prior ∧
        (lay.read z).1.iteration + 1 < Q

theorem circuitSound (lay : Layout X) (γ : ℕ → ℕ) (βf β : ℕ) (h : FPrimeSound X lay) :
    (compactScheme X).CircuitSound (relations X lay γ βf β) := by
  rintro u w ⟨-, -, hsat⟩
  obtain ⟨htr, hout, -, -⟩ := h _ (pubZC_zero X.lay X.dk.cs u.2 w) hsat
  have hread : lay.read (pubZC X.lay X.dk.cs u.2 w) = lay.read (X.lay.decodeLaneC w) :=
    lay.read_priv _ _ fun c hc => by simp only [pubZC, hc, Bool.false_eq_true, ↓reduceIte]
  rw [hread] at htr hout
  refine ⟨htr, funext fun j => ?_⟩
  show u.2 (Fin.natAdd X.dk.cs.w j) = (lay.read (X.lay.decodeLaneC w)).2.x j
  rw [← hout]
  show u.2 (Fin.natAdd X.dk.cs.w j) = X.dk.cs.pubOf (pubZC X.lay X.dk.cs u.2 w) _
  rw [pubOf_pubZC X.lay X.dk.cs X.dk.two_w_lt]

theorem knowledgeSound (lay : Layout X) (hF : FPrimeSound X lay) (γ : ℕ → ℕ)
    (hγ : ∀ k ≤ X.L, k * X.T * (X.b - 1) ≤ γ k) (βf β : ℕ)
    {Admitted : NifsAdversary (compactTypes X) → Prop}
    {StageAdmitted : Stage (compactTypes X) (compactTypes X).RunningWitness → Prop}
    {Efficient : (A : NifsAdversary (compactTypes X)) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 (compactScheme X) (relations X lay γ βf β) Admitted Efficient ε)
    (hcl : Closed (compactScheme X) (relations X lay γ βf β) Admitted StageAdmitted Efficient)
    (A : Adversary (compactTypes X) (compactTypes X).RunningWitness) (n : ℕ)
    (hs : StageAdmitted (A.stage (compactScheme X) fun _ _ W => W)) (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain (compactScheme X) (relations X lay γ βf β)
        (A.stage (compactScheme X) fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures (compactScheme X) (relations X lay γ βf β) (finalCheck X)).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape := by
  have relax : ∀ k U W, finalCheck X k U W → (relations X lay γ βf β).running k U W :=
    fun k _ _ h => laneDecide_mono _ _ _ _ _ (hγ k h.1) h.2
  obtain ⟨ch, hch, hf⟩ := Scheme.knowledgeSound _ _ hA (circuitSound X lay γ βf β hF) hcl A n
    (deciderSound_clear _ _ relax A) hs hn
  exact ⟨ch, hch, by simpa using hf⟩

end ProtogaLattice.Exec.IVC.CompactLane
