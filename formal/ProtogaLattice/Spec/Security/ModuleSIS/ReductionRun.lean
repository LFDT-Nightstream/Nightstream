import ProtogaLattice.Spec.Security.ModuleSIS.Tapes
import ProtogaLattice.Spec.Security.ModuleSIS.Width
import ProtogaLattice.Spec.Security.ModuleSIS.Read

/-! # Shared raw-tape interface for the Paper 2 reduction and PGL machine -/

namespace ProtogaLattice.Params.ModuleSISWire

def matrixReply {T : Type} (width : ℕ) (encoded : ModuleSISGame.Input → T → List Bool) (s : List Bool) (r : T) :=
  ((readMatrix s).map fun (a,_) => replyString width (encoded a r)).getD []

theorem matrixReply_at {T : Type} (width : ℕ) (encoded : ModuleSISGame.Input → T → List Bool) (a r) :
    matrixReply width encoded (matrix a) r = replyString width (encoded a r) := by
  have reads := matrix_tail a []
  simp only [List.append_nil] at reads
  simp [matrixReply,reads]

def reductionRun {k bits : ℕ} {Q : Type} (rule : TapeRule (k+3) Q) (start resume : Q)
    (encoded : ModuleSISGame.Input → (Fin bits → Bool) → List Bool) (e fuel u : ℕ) (payload raw : List Bool) :=
  playLoaded rule start resume (matrixReply (64*(widthBase u payload)^e) encoded) fuel (reductionInput u payload) raw

def MatrixPaths {k bits : ℕ} {Q : Type} (rule : TapeRule (k+3) Q) (start resume : Q)
    (encoded : ModuleSISGame.Input → (Fin bits → Bool) → List Bool) (e fuel u : ℕ) (payload : List Bool) : Prop :=
  ∀ raw : List Bool, raw.length = fuel*bits+fuel →
    let z := reductionRun rule start resume encoded e fuel u payload raw
    (∃ out, z.1 = some out) ∧ ∀ event ∈ z.2, ∃ a, event.1 = matrix a

noncomputable def tapeSuccess {bits : ℕ} (wins : (Fin bits → Bool) → Prop) : ℝ :=
  (Nat.card {raw // wins raw} : ℝ) / 2^bits

theorem tapeSuccess_mono {bits : ℕ} {a b : (Fin bits → Bool) → Prop} (h : ∀ r, a r → b r) :
    tapeSuccess a ≤ tapeSuccess b := by
  unfold tapeSuccess
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact Nat.cast_le.mpr (Nat.card_le_card_of_injective (fun r : Subtype a => (⟨r.val,h r.val r.property⟩ : Subtype b))
    (fun _ _ eq => Subtype.ext (congrArg (fun r : Subtype b => r.val) eq)))

structure BasisTask (I : Type) where
  payload : I → List Bool
  fuel : I → ℕ
  valid : I → List Bool → Prop

noncomputable def basisSuccess : ℝ := 1 - (2:ℝ)⁻¹^1088

def BasisTransfer {I Q : Type} {k : ℕ} (task : BasisTask I) (δ : ℚ)
    (rule : TapeRule (k+3) Q) (start resume : Q) (e : ℕ) : Prop :=
  ∀ (bits : ℕ) (solver : ModuleSISGame.Input → (Fin bits → Bool) → List Bool)
    (coins : PMF (Fin bits → Bool)), (∀ r, coins r = (2^bits : ENNReal)⁻¹) →
    (∀ ν, ModuleSISGame.Uniform ν → δ ≤ ModuleSISGame.success ν (answerOracle coins solver)) →
    ∀ i, let u := 2^19 + ⌈1 / δ⌉₊
      let fuel := task.fuel i
      let payload := task.payload i
      MatrixPaths rule start resume solver e fuel u payload ∧
        basisSuccess ≤ tapeSuccess (fun raw : Fin (fuel*bits+fuel) → Bool =>
          ∃ out, (reductionRun rule start resume solver e fuel u payload (List.ofFn raw)).1 = some out ∧ task.valid i out)

end ProtogaLattice.Params.ModuleSISWire
