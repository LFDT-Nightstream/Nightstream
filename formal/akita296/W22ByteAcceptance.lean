import W22ByteExperiment
import W22ByteSuffix
import W22ByteChecked

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 250000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W22 W22.Native
open Fresh24.W24Terminal (Last)
open Fresh24.Factored.Small.Ideal.Short (tag_array)
local notation "digestTag" => Fresh24.Factored.Small.Ideal.Short.tag
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "K" => BodyCodec.E
noncomputable section

open Ledger
open W22.BodyCodec (reader)
attribute [local instance low] Classical.propDecidable

variable (d : Authorized.Setup) {Tape : Type} (p : Producers d Tape)
local notation "reg" => registry d

theorem transfer (a : Seed) (s : W22.Supply) (z : Tape) (hash : Short.Hash)
    (table : W22.Public.Oracle ((reg).direct a) BodyCodec.width)
    (aux : Short.Oracle ((reg).direct a)) {v : Result} :
    let fs := Submitted.simulated d (run d p) (project d) a s z hash table aux
    (run d p a s z).eval fs hash = some v →
    Short.Clean (run d p a s z) fs hash →
    Accepted d a s v →
    W22.Public.verify ((reg).direct a) ((reg).shape a) (reg).tx reader s (typed d a s v) table := by
  intro fs found clean ok
  obtain ⟨ms, full, reply, b, cp, ev⟩ := evidence ok
  obtain ⟨decoded, early, later⟩ :=
    Short.answers (config d a s) (p a s z) hash table aux (pages d a s v) (v := v) found clean
      (header_eq d a s v) (suffix_eq ok cp ev)
      (fun _ hi => (hidden_at ok cp ev hi).1) (fun _ hi => (hidden_at ok cp ev hi).2)
  exact checked (raw := (p a s z).eval fs hash) table ok cp ev decoded early later

variable (pad : Padding (registry d) BodyCodec.width)

theorem hit :
    Submitted.Hit d (run d p) (project d) (present d pad) (observed d (falseOutput d)) := by
  intro a s z hash table aux fs result clean bad
  obtain ⟨v, found, ok, wrong⟩ := bad
  rw [found]
  exact ⟨transfer d p a s z hash table aux (v := v) found clean ok, wrong⟩

variable [Fintype Tape] [Nonempty Tape]

theorem false_ten (lim : Bounded d p)
    (akita : directAdvantage reg reader (family d p pad) pad ≤ 1 / 2 ^ 12)
    (hash : chance reg (directCollision reg reader (family d p pad) pad) ≤ 1 / 2 ^ 13) :
    probability d p (falseOutput d) ≤ 1 / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 ∧
    (1 : ℝ) / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 < 1 / 2 ^ 10 ∧
    Ledger.Work reg reader (family d p pad) pad none :=
  Submitted.ledger_ten d (run d p) (project d) (present d pad) (observed d (falseOutput d))
    (bound d p lim) (fibres d) (hit d p pad) pad akita hash

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.transfer
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.hit
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.false_ten
