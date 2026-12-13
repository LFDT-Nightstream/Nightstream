import W24HistoryReader
import W24CellDecode

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

open Replayer W24Terminal
open W24Link.PrefixLaw (K)

local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

open NightstreamFPrime.Spec.Compression.Akita.Extract (cellsOf)
open Raw.Input (messages)

variable {Id A : Type} [Registration A] {cfg : Config Id A}

namespace Result
variable (v : Result cfg)

theorem header_key (i : Fin 75) (u : PrefixLaw.Y)
    (prior : ∀ j : Fin 75, j.val < i.val → u j = v.reading.fields j) :
    header v.reading.packet i u = v.address i.val := by
  let x := v.reading.packet
  have eq : request (x.job (PrefixLaw.decode u)).initialPages i.val = request v.submission i.val := by
    apply Raw.request_eq
    intro j hj
    have le : j < 75 := by omega
    have cells := PrefixLaw.cells_congr x.body (cfg.rows x.entry) (PrefixLaw.decode u) v.reading.draws j le.le
      (by rw [Reading.draws, PrefixLaw.expected_decode, PrefixLaw.expected_decode]
          exact fun k hk => prior k (hk.trans_le hj))
    refine Eq.trans ?_ (v.reading.job.initial_eq v.replies v.reading.opening j le)
    change (⟨_, cellsOf (x.body.transcript (cfg.rows x.entry) (PrefixLaw.decode u)).path j, _, _⟩ :
      Starstream.Message Id) = _
    rw [cells]
    rfl
  change masked (request (x.job (PrefixLaw.decode u)).initialPages i.val) _ _ = _
  rw [eq, address]
  simp only [masked, rank v.submission (show i.val ≤ 568 by omega),
    ite_eq_right (show ¬567 ≤ i.val by omega), ite_eq_right (show ¬474 ≤ i.val by omega)]

theorem tags (k : ℕ) (hk : k < 568) :
    (567 ≤ k → v.e ∈ positions (.inl (v.address k))) ∧
    (474 ≤ k → v.t ∈ positions (.inl (v.address k))) := by
  simp only [positions, address, masked, rank v.submission hk.le]
  constructor
  · intro visible
    exact List.mem_append_left _ (by simp [visible])
  · intro visible
    exact List.mem_append_right _ (by simp [visible])

variable (table : Starstream.Oracle Id)

theorem same_commitment :
    Starstream.commitment ((frame v.submission table).wire 75) = v.reading.job.payload := by
  rw [wire _ _ (by decide : 75 ≤ 568)]
  rfl

theorem application (ok : v.Accepted)
    (seen : ∀ k : Fin 75, PrefixLaw.read k (table (request v.submission k.val)) = v.reading.fields k) :
    Starstream.application cfg.registry (frame v.submission table) = some true := by
  let p := frame v.submission table
  let r := cfg.rows v.reading.packet.entry
  let a := v.reading.packet.body
  let d := v.reading.draws
  let pub := (v.reading.job.publicFor v.replies v.reading.opening).sealed
  let proof := v.reading.job.proof
  have parts := Canonical.slices (E := K) v.reading.job.early pub proof (messages pub proof)
  have point : Starstream.point (p.wire 75) 0 = List.ofFn d.main := by
    rw [show p.wire 75 = _ from wire v.submission table (by decide : 75 ≤ 568)]
    exact congrArg Prod.fst v.reading.job.row_result
  have value : Starstream.value (p.wire 75) 0 = a.value := by
    rw [show p.wire 75 = _ from wire v.submission table (by decide : 75 ≤ 568)]
    exact congrArg Prod.snd v.reading.job.row_result
  have presented := a.presented_of_reads r d p ok.2.1 (complete _ _)
    (fun k => ⟨_, reply v.submission table (by omega : k.val < 568), by
      rw [seen, show PrefixLaw.expected d = _ from PrefixLaw.expected_decode v.reading.fields]⟩)
    (fun j hj => by
      rw [show p.wire j = _ from wire v.submission table (by omega : j ≤ 568)]
      exact parts.prefixCells j hj)
  change Starstream.application cfg.registry p = _
  unfold Starstream.application
  rw [point, value]
  exact a.drive_of_presented r d ok.2.1 presented

end Result

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Result.header_key
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Result.tags
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Result.same_commitment
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Result.application
end
end ProtogaLattice.Akita.Fresh24.History
