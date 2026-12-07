import ProtogaLattice.Proofs.History.Recovery.Terminal.Table.Support
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-!
# Machine realization of the same terminal report on extractor and joint tapes
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalTable

open Protocols.IVC

private abbrev Seed := Fin 32 → UInt8

private def publicBits (z : Seed) := seedBits (List.ofFn z)

theorem public_length (z : Seed) : (publicBits z).length = 256 := by
  rw [publicBits,seedBits_length,List.length_ofFn]

abbrev Renderer (a : ℕ → ℕ) (k : ℕ) :=
  (z : Fin 32 → UInt8) → Coins (a (seedBits (List.ofFn z)).length) → Coins k → List Bool

private abbrev Choice (a : ℕ → ℕ) := (z : Seed) × Coins (a (publicBits z).length)

private def frame {a : ℕ → ℕ} (q : Choice a) := extractorInput (publicBits q.1) (List.ofFn q.2)

theorem frame_injective (a : ℕ → ℕ) : Function.Injective (frame (a:=a)) := by
  rintro ⟨z,r⟩ ⟨w,s⟩ h
  obtain ⟨first,rest⟩ := extractorInput_injective h
  have decoded := congrArg readOctets first
  change readOctets (seedBits (List.ofFn z)) = readOctets (seedBits (List.ofFn w)) at decoded
  rw [readOctets_seedBits,readOctets_seedBits] at decoded
  obtain rfl := List.ofFn_injective (Option.some.inj decoded)
  exact congrArg (Sigma.mk z) (List.ofFn_injective rest)

private noncomputable def dispatch {a : ℕ → ℕ} {k : ℕ} (f : Renderer a k) : Run (fun _ => k) := by
  classical
  exact fun x t => if h : ∃ q : Choice a, frame q = x then f h.choose.1 h.choose.2 t else []

theorem replay {a : ℕ → ℕ} {k : ℕ} (f : Renderer a k) (q : Choice a) (v : Coins k) :
    dispatch f (frame q) v = f q.1 q.2 v := by
  classical
  have hit : ∃ p : Choice a, frame p = frame q := ⟨q,rfl⟩
  rw [dispatch,dite_eq_left hit,frame_injective a hit.choose_spec]

theorem output_bound {a : ℕ → ℕ} {k m : ℕ} (f : Renderer a k)
    (bounded : ∀ z r v, (f z r v).length ≤ m) (x : List Bool) (v : Coins k) :
    (dispatch f x v).length ≤ m := by
  classical
  unfold dispatch; split
  · exact bounded _ _ _
  · exact Nat.zero_le _

noncomputable def extractProfile (attack : MachineProfile) (k m : ℕ) :=
  profile (framedLength 256 (attack.tape.eval 256) + 1 + k) m (Polynomial.C k)

noncomputable def jointProfile (attack : MachineProfile) (k m : ℕ) :=
  profile (256 + 1 + attack.tape.eval 256 + k) m (attack.tape + Polynomial.C k)

theorem extract_admitted {a : ℕ → ℕ} (attack : MachineProfile) (tape : ∀ n, a n ≤ attack.tape.eval n)
    (k m : ℕ) (f : Renderer a k) (bounded : ∀ z r v, (f z r v).length ≤ m) :
    (extractProfile attack k m).Admits (fun _ => k) (dispatch f) := by
  classical
  apply admits _ _ _ _ (fun _ => by simp) (output_bound f bounded)
  intro x v long
  unfold dispatch
  split
  · rename_i hit
    obtain ⟨q,rfl⟩ := hit
    simp only [machineInput,List.length_append,List.length_map,List.length_singleton,List.length_ofFn,
      frame,extractorInput_length,public_length,framedLength] at long
    have := tape 256
    omega
  · rfl

theorem joint_admitted {a : ℕ → ℕ} (attack : MachineProfile) (A : Run a) (tape : ∀ n, a n ≤ attack.tape.eval n)
    (k m : ℕ) (f : Renderer a k) (bounded : ∀ z r v, (f z r v).length ≤ m) :
    (jointProfile attack k m).Admits (jointBits a (fun _ => k)) (jointOutput A (dispatch f) reportEvidence) := by
  classical
  apply admits
  · intro n
    simpa only [jointBits,Polynomial.eval_add,Polynomial.eval_C] using Nat.add_le_add_right (tape n) k
  · intro x t
    dsimp only [jointOutput,reportEvidence]
    exact output_bound f bounded _ _
  · intro x t long
    dsimp only [jointOutput,reportEvidence]
    unfold dispatch
    split
    · rename_i hit
      obtain ⟨q,eqn⟩ := hit
      have length := (congrArg List.length (extractorInput_injective eqn).1).symm.trans (public_length q.1)
      have count : (List.ofFn t).length = a 256+k :=
        (List.length_ofFn (f:=t)).trans (congrArg (fun j => a j+k) length)
      simp only [machineInput,List.length_append,List.length_map,List.length_singleton] at long
      have := tape 256
      omega
    · rfl

theorem machines (attack : MachineProfile) {a : ℕ → ℕ} (A : Run a) (adm : attack.Admits a A) (k m : ℕ)
    (f : Renderer a k) (bounded : ∀ z r v, (f z r v).length ≤ m) :
    ∃ E : Run (fun _ => k), (extractProfile attack k m).Admits (fun _ => k) E ∧
      (jointProfile attack k m).Admits (jointBits a (fun _ => k)) (jointOutput A E reportEvidence) ∧
      ∀ z r v, E (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)) v = f z r v :=
  ⟨dispatch f,extract_admitted attack adm.1 k m f bounded,joint_admitted attack A adm.1 k m f bounded,
    fun z r v => replay f ⟨z,r⟩ v⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalTable
