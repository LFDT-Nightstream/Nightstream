import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Proofs.History.Extraction.Stage.Product.Replay
import ProtogaLattice.Proofs.History.Extraction.Stage.Physical.Coins

/-!
# Costed parent and child tapes in the recursive v1 adversary

HyperNova Appendix H.3, Lemma 18. The root fixes its tape encoder. Each
successor inherits that encoder and prepends the physical extractor bits.
The stage, projected fold and successor can have different machine profiles.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveStage

open Protocols.IVC Turing

abbrev State (T : Types) := Stage T T.RunningWitness

/-- A stage machine computes the record on every inherited random tape. At any common
input-size bound the time budget bounds its mean transitions over that tape. -/
structure TapeMachine {τ α : Type} [Fintype τ] (p : MachineProfile) (input : Encoding τ)
    (output : Encoding α) (f : τ → α) where
  machine : TM2ComputableAux (Option Bool) Bool
  finiteAlphabet : ∀ k, Finite (machine.tm.Γ k)
  control : controlSize machine.tm ≤ p.control
  steps : τ → ℕ
  computes : ∀ t, Nonempty (TM2OutputsInTime machine.tm
    ((machineInput (input.encode t) []).map machine.inputAlphabet.symm)
    (some ((output.encode (f t)).map machine.outputAlphabet.symm)) (steps t))
  expected : ∀ n, (∀ t, (input.encode t).length ≤ n) → ∑ t, steps t ≤ p.time.eval n * Fintype.card τ

theorem of_realizes {τ α : Type} [Fintype τ] {p : MachineProfile} {input : Encoding τ}
    {output : Encoding α} {f : τ → α} (ok : realizes p input output f) :
    Nonempty (TapeMachine p input output f) := by
  obtain ⟨run,⟨_,cert,cost⟩,correct⟩ := ok
  refine ⟨⟨cert.machine,cert.finiteAlphabet,cost,fun t => cert.steps (input.encode t) Fin.elim0,?_,?_⟩⟩
  · intro t
    simpa only [List.ofFn_zero,correct] using cert.computes (input.encode t) Fin.elim0
  · intro n size
    calc
      _ ≤ ∑ t : τ, p.time.eval n := Finset.sum_le_sum fun t _ => by
        have h := cert.expected (input.encode t)
        simp only [pow_zero,mul_one] at h
        exact (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ Fin.elim0)).trans (h.trans (BytePipeline.monotone_eval _ (size t)))
      _ = _ := by simp [Nat.mul_comm]

def StageAt {T : Types} (p : MachineProfile) (wire : StageWire T) (st : State T) (tape : Encoding st.Tape) : Prop :=
  Nonempty (TapeMachine p tape wire.stage fun t => (st.claim t,st.pending t))

def FoldAt {T : Types} (p : MachineProfile) (wire : StageWire T) (st : State T) (tape : Encoding st.Tape) : Prop :=
  Nonempty (TapeMachine p tape wire.fold st.nifs.claim)

structure Machine {T : Types} (p : MachineProfile) (wire : StageWire T) (st : State T) (tape : Encoding st.Tape) (k : ℕ) where
  run : Run (fun _ => k)
  admitted : p.Admits (fun _ => k) run
  answer : st.Tape → (Fin k → Bool) → StagePhysicalCoins.Answer T
  computes : ∀ t r, run (tape.encode t) r = wire.opening.encode (answer t r)

def Machine.extractor {T : Types} {wire : StageWire T} {st : State T} {tape : Encoding st.Tape}
    {p : MachineProfile} {k : ℕ} (M : Machine p wire st tape k) : NifsExtractor st.nifs where
  Coins := Fin k → Bool
  run := M.answer

def childTape {τ : Type} (tape : Encoding τ) (k : ℕ) : Encoding (τ × (Fin k → Bool)) :=
  StageProduct.product tape (StageProduct.coinEncoding k (Equiv.refl _))

theorem child_bytes {τ : Type} (tape : Encoding τ) (k : ℕ) (t : τ) (r : Fin k → Bool) :
    (childTape tape k).encode (t,r) = FoldProjectionMachine.frame (List.ofFn r) (tape.encode t) := rfl

theorem inherit_tape {τ α : Type} [Fintype τ] (inhabited : Nonempty τ) {p : MachineProfile}
    {tape : Encoding τ} {outWire : Encoding α} {f : τ → α} (k : ℕ) (m : TapeMachine p tape outWire f) :
    Nonempty (TapeMachine (StageProduct.parentProfile p) (childTape tape k) outWire (fun u => f u.1)) := by
  let scan := StageProduct.machine m.machine
  refine ⟨⟨scan,m.finiteAlphabet,(StageProduct.control _).trans (by have hc := m.control; dsimp [StageProduct.parentProfile]; omega),
    fun u => k+1+m.steps u.1,?_,?_⟩⟩
  · rintro ⟨t,r⟩
    obtain ⟨out⟩ := m.computes t
    have h := StageProduct.outputs m.machine ((childTape tape k).encode (t,r)) (outWire.encode (f t)) (t := m.steps t)
    rw [child_bytes,FoldProjectionMachine.project_frame,StageProduct.frame_steps,List.length_ofFn] at h
    exact h out
  · intro n size
    have lengths (t : τ) := size (t,fun _ => false)
    have parentSize (t : τ) : (tape.encode t).length ≤ n := by
      have h := lengths t
      rw [child_bytes,FramedMSIS.frame_length,List.length_ofFn] at h
      omega
    have coinSize : k ≤ n := by
      have h := lengths (Classical.choice inhabited)
      rw [child_bytes,FramedMSIS.frame_length,List.length_ofFn] at h
      omega
    have bound := m.expected n parentSize
    simp only [Fintype.sum_prod_type,Finset.card_univ,Finset.sum_const,nsmul_eq_mul,Fintype.card_prod,
      Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,← Finset.mul_sum,Finset.sum_add_distrib,
      StageProduct.parentProfile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_one]
    calc
      _ = 2^k * (Fintype.card τ * (k+1) + ∑ t, m.steps t) := by push_cast; ring
      _ ≤ 2^k * (Fintype.card τ * (n+1) + p.time.eval n * Fintype.card τ) :=
        Nat.mul_le_mul_left _ (Nat.add_le_add (Nat.mul_le_mul_left _ (Nat.succ_le_succ coinSize)) bound)
      _ = _ := by ring

theorem parent {T : Types} {p : MachineProfile} (wire : StageWire T) (st : State T) (tape : Encoding st.Tape)
    (k : ℕ) (ok : StageAt p wire st tape) :
    Nonempty (TapeMachine (StageProduct.parentProfile p) (childTape tape k) wire.stage
      (fun u => (st.claim u.1,st.pending u.1))) := by
  exact ok.elim (inherit_tape st.nonempty k)

theorem finished_successor {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (st : State T) (tape : Encoding st.Tape) (p ext : MachineProfile) (k : ℕ)
    (M : Machine ext wire st tape k) (ready : StageAt p wire st tape)
    (finished : ∀ t, ∃ e, st.pending t = .done e) :
    StageAt (StageProduct.parentProfile p) wire (st.next S R M.extractor) (childTape tape k) := by
  have unchanged (u : st.Tape × (Fin k → Bool)) :
      ((st.next S R M.extractor).claim u, (st.next S R M.extractor).pending u) =
      (st.claim u.1, st.pending u.1) := by
    obtain ⟨e, h⟩ := finished u.1
    change (_, (st.pending u.1).advance S R _) = (_, st.pending u.1)
    rw [h]
    rfl
  let nextRecord (u : st.Tape × (Fin k → Bool)) :=
    ((st.next S R M.extractor).claim u, (st.next S R M.extractor).pending u)
  change Nonempty (TapeMachine _ (childTape tape k) wire.stage nextRecord)
  rw [show nextRecord = (fun u => (st.claim u.1, st.pending u.1)) from funext unchanged]
  exact parent wire st tape k ready

open FoldProjectionMachine in
theorem framed_fold {T : Types} (base : StageWire T) (metadata : Encoding (StageProjection.Header T))
    (st : State T) (tape : Encoding st.Tape) (p : MachineProfile)
    (ready : StageAt p (StageProjection.wire base metadata) st tape) :
    FoldAt (profile p) (StageProjection.wire base metadata) st tape := by
  obtain ⟨m⟩ := ready
  let raw (t : st.Tape) := StageProjection.encode metadata base.fold (st.claim t,st.pending t)
  have selected (t : st.Tape) : project (raw t) = base.fold.encode (st.nifs.claim t) := by
    dsimp only [raw,StageProjection.encode]
    rw [project_frame]
    cases h : st.pending t <;> simp [Stage.nifs,h,StageProjection.split]
  refine ⟨⟨machine m.machine,m.finiteAlphabet,(control_le _).trans (by
    have h := m.control; dsimp [profile,profileWithTape]; omega),
    fun t => m.steps t + (raw t).length + 1,?_,?_⟩⟩
  · intro t
    obtain ⟨out⟩ := m.computes t
    change Nonempty (TM2OutputsInTime _ _ (some ((base.fold.encode (st.nifs.claim t)).map _)) _)
    rw [← selected]
    exact outputs m.machine out
  · intro n fits
    have each (t : st.Tape) : m.steps t + (raw t).length + 1 ≤ (1+p.control)*m.steps t + (n+2) := by
      obtain ⟨out⟩ := m.computes t
      have len := outputs_length_le m.machine.tm out
      change ((raw t).map _).length ≤ _ at len
      simp only [List.length_map,machineInput,List.map_nil,List.append_nil,List.length_append,List.length_singleton] at len
      have scale := Nat.mul_le_mul_left (m.steps t) m.control
      rw [Nat.mul_comm _ p.control] at scale
      rw [add_mul,one_mul]
      have input := fits t
      omega
    have cost := m.expected n fits
    apply (Finset.sum_le_sum (fun t _ => each t)).trans
    simp only [Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,
      profile,profileWithTape,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_one,
      Polynomial.eval_C,Polynomial.eval_X,add_zero,Polynomial.eval_ofNat]
    exact (Nat.add_le_add_right (Nat.mul_le_mul_left _ cost) _).trans (le_of_eq (by push_cast; ring))

structure Closure {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (project : MachineProfile → MachineProfile) (advance : MachineProfile → MachineProfile → MachineProfile) : Prop where
  nifs : ∀ st tape p, StageAt p wire st tape → FoldAt (project p) wire st tape
  next : ∀ st tape p ext k (M : Machine ext wire st tape k), StageAt p wire st tape →
    StageAt (advance p ext) wire (st.next S R M.extractor) (childTape tape k)

/-- HyperNova Lemma 18 at fixed v1 setup. The generated fold adversary keeps the parent tape.
The successor inherits those bytes and the selected extractor's private bits. -/
def recursive_closure (seed : List UInt8) (a : Application) (wire : StageWire (a.lane seed).types)
    (project : MachineProfile → MachineProfile) (advance : MachineProfile → MachineProfile → MachineProfile) : Prop :=
  Closure (a.scheme seed) (a.relation seed) wire project advance

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveStage
