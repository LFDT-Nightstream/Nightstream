import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.IndexBytes

/-!
# How the run index determines the honest fold output
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput.IndexSemantics

open Protocols Relations CompilerModel
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t w : ℕ}

def replace (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (i : ℕ) := {st with index:=i}

theorem transcript (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (i : ℕ) (equal : wordBytes 8 i = wordBytes 8 st.index) :
    laneStatementTranscript xof.digest (replace st i) = laneStatementTranscript xof.digest st := by
  simp only [laneStatementTranscript,laneStatementAbsorbs,replace,equal]

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

theorem proof (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (points : Fin (s+2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (P : StackClaimsProverC q r N ℓ₀ (ℓ₀+ℓ₁) ℓ₂ ((s+1)*2) t)
    (i : ℕ) (equal : wordBytes 8 i = wordBytes 8 st.index) :
    laneFsProof xof b deg idx points (replace st i) P = laneFsProof xof b deg idx points st P := by
  unfold laneFsProof
  rw [transcript xof st i equal]
  simp only [show (replace st i).acc = st.acc from rfl]

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
theorem challenges {kh J : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) (i : ℕ) (equal : wordBytes 8 i = wordBytes 8 st.index) :
    laneChallenges xof (replace st i) π = laneChallenges xof st π := by
  unfold laneChallenges
  rw [transcript xof st i equal]

variable (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

def setIndex (p : X.ProverState) (i : ℕ) : X.ProverState := {p with run:={p.run with index:=i}}

def body (p : X.ProverState) : List UInt8 :=
  let (π, run) := X.fold p
  encodeStackProof π ++ laneAccBytes run.acc ++ RqC.encodeVec run.w

def statement (p : X.ProverState) : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w :=
  ⟨X.pp,p.run.index,p.run.acc,X.key *ᵥ p.w,p.fresh.2⟩

def claims (p : X.ProverState) :=
  laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs p.fresh.2 p.run.acc p.run.w p.w

def honestProof (p : X.ProverState) :=
  laneFsProof X.xof X.b X.dk.cs.degree X.idx X.bits (statement X p) (claims X p)

def coins (p : X.ProverState) := laneChallenges X.xof (statement X p) (honestProof X p)

def render (p : X.ProverState) (π : X.types.Proof)
    (ch : StackChallenges q r N ℓ₀ (ℓ₀+ℓ₁) ℓ₂) :=
  encodeStackProof π ++ laneAccBytes (laneOut X.idx X.bits (statement X p) ch π) ++
    RqC.encodeVec (p.run.w + ch.c • p.w)

theorem body_eq (hq : q≤2^64) (p : X.ProverState) :
    body X p = render X p (honestProof X p) (coins X p) := by
  unfold body
  rw [X.fold_eq hq p]
  rfl

theorem body_index (hq : q≤2^64) (p : X.ProverState) (i : ℕ) (equal : wordBytes 8 i = wordBytes 8 p.run.index) :
    body X (setIndex X p i) = body X p := by
  have std : statement X (setIndex X p i) = replace (statement X p) i := by simp only [statement,setIndex,replace]
  have cl : claims X (setIndex X p i) = claims X p := by simp only [claims,setIndex]
  have sameProof : honestProof X (setIndex X p i) = honestProof X p := by
    unfold honestProof; rw [std,cl]
    exact proof X.xof X.b X.dk.cs.degree X.idx X.bits (statement X p) (claims X p) i equal
  have sameCoins : coins X (setIndex X p i) = coins X p := by
    unfold coins; rw [sameProof,std]
    exact challenges X.xof (statement X p) (honestProof X p) i equal
  rw [body_eq X hq (setIndex X p i),body_eq X hq p,sameProof,sameCoins]
  simp only [render,statement,setIndex,laneOut]

attribute [local instance] Circuit.fact_nonSquare_v1

def atIndex (p : ProverInput) (i : ℕ) : ProverInput := ⟨p.setup,setIndex p.setup.lane p.state i⟩

/-- The exact encoded proof, next accumulator and next witness depend on the run index through
its eight absorbed bytes. The last word is the full natural-number successor. -/
theorem output (p : ProverInput) (i : ℕ) (equal : wordBytes 8 i = wordBytes 8 p.state.run.index) :
    (atIndex p i).output = body p.setup.lane p.state ++ bits [i+1] :=
  congrArg (· ++ bits [i+1]) (body_index p.setup.lane (by decide) p.state i equal)

theorem canonical_output (p : ProverInput) :
    p.output = body p.setup.lane (setIndex p.setup.lane p.state (wordValue (wordBytes 8 p.state.run.index))) ++ bits [p.state.run.index+1] := by
  have equal : wordBytes 8 (wordValue (wordBytes 8 p.state.run.index)) = wordBytes 8 p.state.run.index := by
    rw [wordValue_wordBytes,wordBytes_mod]
  exact congrArg (· ++ bits [p.state.run.index+1]) (body_index p.setup.lane (by decide) p.state _ equal).symm

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverInput.IndexSemantics
