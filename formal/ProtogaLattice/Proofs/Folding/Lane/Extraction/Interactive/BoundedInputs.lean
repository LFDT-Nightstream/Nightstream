import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.ReplayTime
import ProtogaLattice.Proofs.Folding.Lane.Extraction.ShortTape.ExtractionBound

/-!
# Maximum framed input and agreement on the original public-coin experiment
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.BoundedInputs

open Protocols.IVC AdaptiveFoldGame Finset
attribute [local irreducible] paths accepts recovered

set_option maxRecDepth 3500

/-- Upper bound on the extractor input length in bits on the original 32-byte setup distribution.
The public path is charged at its actual wire encoding's maximum over the challenge set. -/
noncomputable def cap (wire : Wire) (choose : MachineProfile) := 1027 + 2 * choose.tape.eval 256 + Replay.pathWidth wire

theorem input_le {bits : ℕ → ℕ} (wire : Wire) (choose play : MachineProfile) (A : Prover bits)
    (admitted : A.admitted wire choose play) (seed : List UInt8) (seedSize : seed.length=32)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : Path) (inside : y ∈ paths) :
    (Replay.input (bits:=bits) wire seed r y).length ≤ cap wire choose := by
  obtain ⟨chooseRun,ok,_⟩ := admitted.1
  have size : (seedBits seed).length=256 := by rw [seedBits_length,seedSize]
  have tape := ok.1 256
  have path : (wire.path.encode y).length ≤ Replay.pathWidth wire := le_sup (f:=fun z => (wire.path.encode z).length) inside
  rw [Replay.input_length,size,cap]
  omega

theorem machine_input_le {bits : ℕ → ℕ} {w : ℕ} (wire : Wire) (choose play : MachineProfile) (A : Prover bits)
    (admitted : A.admitted wire choose play) (seed : List UInt8) (seedSize : seed.length=32)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : Path) (inside : y ∈ paths) (coins : Fin w → Bool) :
    (machineInput (Replay.input (bits:=bits) wire seed r y) (List.ofFn coins)).length ≤ cap wire choose + 1 + w := by
  have len := input_le wire choose play A admitted seed seedSize r y inside
  simp only [machineInput,List.length_append,List.length_map,List.length_singleton,List.length_ofFn]
  omega

theorem failure_congr {bits : ℕ → ℕ} {w : ℕ} (wire : Wire) (A : Prover bits) (E F : Run (fun _ => w))
    (seed : List UInt8) (r : Fin (bits (seedBits seed).length) → Bool) (y : Path)
    (same : ∀ coins, E (Replay.input (bits:=bits) wire seed r y) coins = F (Replay.input (bits:=bits) wire seed r y) coins) :
    failure wire A E seed r y = failure wire A F seed r y := by
  classical
  let result (run : (Fin w → Bool) → List Bool) : ℚ :=
    ((univ.filter fun coins => accepts seed (A.statement seed r) (A.strategy seed r) y ∧
      ¬ recovered seed (A.statement seed r) (run coins)).card : ℚ) / 2^w
  exact congrArg result (funext same)

theorem advantage_congr {bits : ℕ → ℕ} {w : ℕ} (wire : Wire) (A : Prover bits) (E F : Run (fun _ => w))
    (same : ∀ (z : Fin 32 → UInt8) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) (y : Path), y ∈ paths →
      ∀ coins, E (Replay.input (bits:=bits) wire (List.ofFn z) r y) coins =
        F (Replay.input (bits:=bits) wire (List.ofFn z) r y) coins) :
    advantage wire A E = advantage wire A F := by
  unfold advantage
  apply congrArg (fun t : ℚ => t / Fintype.card (Fin 32 → UInt8))
  apply sum_congr rfl
  intro z _
  apply congrArg (fun t : ℚ => t / 2^bits (seedBits (List.ofFn z)).length)
  apply sum_congr rfl
  intro r _
  apply congrArg (fun t : ℚ => t / paths.card)
  exact sum_congr rfl fun y hy => failure_congr wire A E F _ r y (same z r y hy)

theorem bounded_congr {bits : ℕ → ℕ} {w : ℕ} (wire : Wire) (choose play : MachineProfile) (A : Prover bits)
    (admitted : A.admitted wire choose play) (E F : Run (fun _ => w))
    (same : ∀ (x : List Bool), x.length ≤ cap wire choose → ∀ r, E x r=F x r) :
    advantage wire A E = advantage wire A F :=
  advantage_congr wire A E F fun z r y hy =>
    same _ (input_le wire choose play A admitted (List.ofFn z) List.length_ofFn r y hy)

theorem short_loss {bits : ℕ → ℕ} (wire : Wire) (choose play : MachineProfile) (A : Prover bits)
    (admitted : A.admitted wire choose play) (E : Run (fun _ => ShortExtraction.width))
    (same : ∀ (x : List Bool), x.length ≤ cap wire choose → ∀ r, E x r=ShortExtraction.extract wire A x r) :
    advantage wire A E ≤ ShortExtraction.loss := by
  rw [bounded_congr wire choose play A admitted E (ShortExtraction.extract wire A) same]
  exact ShortExtraction.advantage_bound wire A

theorem short_loss_lt {bits : ℕ → ℕ} (wire : Wire) (choose play : MachineProfile) (A : Prover bits)
    (admitted : A.admitted wire choose play) (E : Run (fun _ => ShortExtraction.width))
    (same : ∀ (x : List Bool), x.length ≤ cap wire choose → ∀ r, E x r=ShortExtraction.extract wire A x r) :
    advantage wire A E < 1/2^119 :=
  (short_loss wire choose play A admitted E same).trans_lt ShortExtraction.loss_lt

end ProtogaLattice.Exec.IVC.InteractiveGame.BoundedInputs
