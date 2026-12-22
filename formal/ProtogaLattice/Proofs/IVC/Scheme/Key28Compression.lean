import ProtogaLattice.Proofs.FPrime.Key28Circuit
import ProtogaLattice.Proofs.Parameters.Adps16Gate
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge
import ProtogaLattice.Proofs.IVC.Scheme.Lemma17
import ProtogaLattice.Proofs.Compression.Key.Binding

/-! # Radix-7 compression and transfer from opening knowledge -/

namespace ProtogaLattice.Exec.IVC.Key28

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane

set_option maxRecDepth 20000

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "K" => Fq2 Q 2
attribute [local instance] Circuit.fact_nonSquare_v1

variable {ℓz n : ℕ}
local notation "Columns" => SpanLayout ℓz (2 ^ 18) (2 ^ 6)
local notation "CCS" => FieldCCS (ZMod Q) (6 + 18) ℓz 4

noncomputable def radixRows (L : Columns) (cs : CCS) : Factored (ZMod Q) :=
  { runRows L cs with entries := fun m y =>
    if h : m < 4 ∧ y < 2 ^ (6 + 18) then
      (univ : Finset (Σ c : Fin ℓz → Bool, Fin (L.width c))).toList.map fun x =>
        (2 ^ 6 * (L.lane x).1 + (L.lane x).2,
          (if x.1 = (fun _ => false) then 0
            else cs.M ⟨m, h.1⟩ ((binEquiv (6 + 18)).symm ⟨y, h.2⟩) x.1) * 7 ^ (x.2 : ℕ))
    else [] }

variable (A : Matrix (Fin 16) (Fin (2 ^ 18)) (NegaQ Q (2 ^ 6)))
  (L : Fin n → SpanLayout ℓz (2 ^ 18) (2 ^ 6))
  (cs : Fin n → FieldCCS (ZMod Q) (6 + 18) ℓz 4) (bound : Fin n → ℕ)
  (table : Fin n → Bool) (layout : Layout n)

noncomputable def withForm (p : ProtogaLattice.Compression.Verifier.Params (ZMod Q) K)
    (form : Fin p.claims → List K → ℕ → ℕ → ℕ → K) :=
  { p with matrixForm := form }

theorem error_withForm (p : ProtogaLattice.Compression.Verifier.Params (ZMod Q) K)
    (form : Fin p.claims → List K → ℕ → ℕ → ℕ → K) (vf : VerifierData (withForm p form)) :
    error vf = error (P := p) ⟨fun _ _ _ => 0, vf.columnVars, vf.zeros⟩ := by
  cases p
  unfold error tauError challengeError maxPublic
  rfl

noncomputable def compression :=
  withForm (params (E := K) A L cs bound table 4 4 layout) fun c (p : List K) =>
    (radixRows (L c) (cs c)).matrices.form (2 ^ 6) p

local notation "P" => compression A L cs bound table layout

def Fits (vf : VerifierData P) : Prop :=
  vf.columnVars = 2 ∧ (∀ c, (layout.witness c).vars ≤ 24) ∧
    (∀ c, bound c ≤ 24576) ∧ n ≤ 128 ∧ layout.spanVars ≤ 31

theorem error_le (vf : VerifierData P) (fit : Fits A L cs bound table layout vf) :
    error vf ≤ 1 / 2 ^ 120 := by
  let ref : VerifierData (params (E := K) A L cs bound table 4 4 layout) :=
    ⟨fun _ _ _ => 0, vf.columnVars, vf.zeros⟩
  obtain ⟨cv, cells, bounds, claims, span⟩ := fit
  have same : error vf = error ref := error_withForm _ _ vf
  rw [same]
  exact v2Key28_compress_error_128 A L cs bound table 4 4 layout ref rfl (Fq2.card _ _)
    rfl rfl rfl rfl cv cells bounds claims span

variable {T : Types} (S : Scheme T) (R : Relations T) {D : Type}
  (accept : ℕ → T.Running → T.Fresh → D → Prop)
  (extract : ℕ → T.Running → T.Fresh → D → T.RunningWitness × T.FreshWitness)

open Classical in
noncomputable def invalidShare (adv : Adversary T D) : ℝ :=
  ((univ.filter fun t => S.AcceptsSplit accept (adv.claim t) ∧
      ¬ S.AcceptsSplit (fun k U u p => R.running (k - 1) U (extract k U u p).1 ∧
        R.fresh u (extract k U u p).2) (adv.claim t)).card : ℝ) / Fintype.card adv.Tape

def Transfer (vf : VerifierData P) (queries : ℕ) (opening : ℝ) : Prop :=
  ∀ {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T D → Prop}
    {Efficient : (a : NifsAdversary T) → NifsExtractor a → Prop} {ε : ℝ},
    Assumption1 S R Admitted Efficient ε → Closed S R Admitted StageAdmitted Efficient →
    OpeningKnowledge (game vf)
      (fun a : {a : Adversary T D // StageAdmitted (a.stageSplit S R extract)} =>
        invalidShare S R accept extract a.val)
      (fun r => ¬ ∀ a, r = some a → ∀ o, a = some o → Relation P o.1 o.2) queries opening →
    ∀ (adv : Adversary T D), StageAdmitted (adv.stageSplit S R extract) →
      (∀ t, (adv.claim t).steps ≤ 64) →
      ∃ ch : Chain S R (adv.stageSplit S R extract) 63, ch.Efficient Efficient ∧
        ((ch.last.failuresOf S R (S.AcceptsSplit accept)).card : ℝ) ≤
          (63 * ε + (queries * (1 / 2 ^ 120) + opening)) * Fintype.card ch.last.Tape

theorem transfer (sound : S.CircuitSound R) (vf : VerifierData P)
    (fit : Fits A L cs bound table layout vf) (wf : WellFormed P) (counts : CountsNonzero P)
    (matrix : MatrixSpec vf)
    (keyFits : ∀ c, ((P).shape c).witness.vars - (P).laneVars ≤ (P).keyBlockVars)
    (queries : ℕ) (opening : ℝ) :
    Transfer A L cs bound table layout S R accept extract vf queries opening := by
  intro Admitted StageAdmitted Efficient ε ha hcl knowledge adv hs hn
  have cols : (P).lookups ≤ 2 ^ vf.columnVars := by rw [fit.1]; exact le_rfl
  have rows : (P).rows ≤ 2 ^ (P).rowVars := le_rfl
  have bad := knowledge.transfer (δ := queries * (1 / 2 ^ 120)) (fun st =>
    (soundness vf wf counts matrix cols rows keyFits st queries).trans
      (mul_le_mul_of_nonneg_left (error_le A L cs bound table layout vf fit) (by positivity)))
    ⟨adv, hs⟩
  have hd : DeciderSoundSplit S R accept extract adv (queries * (1 / 2 ^ 120) + opening) :=
    (div_le_iff₀ (by exact_mod_cast (Fintype.card_pos : 0 < Fintype.card adv.Tape) :
      (0 : ℝ) < Fintype.card adv.Tape)).mp bad
  simpa only [Nat.cast_ofNat] using
    Scheme.knowledgeSoundSplit S R ha sound hcl adv 63 hd hs hn

end ProtogaLattice.Exec.IVC.Key28
