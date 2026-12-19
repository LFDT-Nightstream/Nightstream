import ProtogaLattice.Proofs.Compression.Transfer.Direct.Submission
import ProtogaLattice.Proofs.Compression.Akita.Registered.ReferenceRun
import ProtogaLattice.Proofs.Compression.Transfer.Published

/-! # An admitted submission, from the reference lane to the opening requests -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit AdaptiveFoldGame CompressedVerifiedFile Compression.Game ReplayWork TableRead
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] RegisteredReplay.verify Duplex.hash LaneIVC.pp
set_option maxRecDepth 4096

local notation "h8" => (by decide : 4+4 < 2^17)
local notation "blocks" => (fun _ : Fin 1 => chainApp.block)
local notation "fields" => (fun _ : Fin 1 => chainApp.block.fields)
local notation "seed" => ScheduledFile.pinnedSeed

variable (z : Fin 4 → Fin Params.v1Modulus) (key : CompressedTranscript.Key)
  (bs : CompressedArgument.Bytes)

local notation "st" => (fun _ : Fin 1 => CompressedPrefix.Statement.mk 64 z (chainF^[64] z))
local notation "K" => (registry h8 blocks fields st key AkitaSetupPage.pageSize)
local notation "words" => (fun _ : Fin 1 => Prod.mk (64 : CompressedPrefix.Field) (z,chainF^[64] z))
local notation "outputBits" => seedBits (LaneAccCodec.Fixed.encode (ClaimSource.header 1) words ++ bs)
local notation "A" => (resubmit outputBits)
local notation "source" => (ClaimSource.supplied (k := 1))

theorem reference_submission
    (size : bs.length = 118123) (f : File st)
    (accepted : RegisteredReplay.verify st (inputs h8 blocks fields) key AkitaSetupPage.pageSize bs = some f) :
    V1LaneFits h8 chainApp.block chainApp.block.fields ∧
    (A).Admitted outputBits 128 ∧ (A).mean = 2837068 ∧ (A).mean < 2^22 ∧
    chance (fun r => (A).cut (2^34) (source).read r = some ⟨st,bs⟩ ∧
      RegisteredReplay.verify st (inputs h8 blocks fields) key AkitaSetupPage.pageSize bs = some f) = 1 ∧
    (∀ c, (K).HasHistory c) ∧
    (∀ X : Readback A, ∀ t : X.Tape,
      result h8 blocks fields key AkitaSetupPage.pageSize source A (2^34) X t =
        some (some ((K).outcome f (witness A X t))) ∧
      (wrongEvaluation h8 blocks fields key AkitaSetupPage.pageSize source A (2^34) X t ↔
        ¬ (K).OpeningsAgree f (witness A X t) (inverse A X t))) := by
  have cost (r : (A).Coins) : (A).cost r = 2837068 := by
    rw [resubmit_cost,seedBits_length,List.length_append,ClaimSource.header_size,size]
  have price : (A).mean = 2837068 := by
    simp only [Solver.mean,cost,Fintype.expect_const]
    norm_num
  have cut (r : (A).Coins) : (A).cut (2^34) (source).read r = some ⟨st,bs⟩ := by
    have keep : (A).cost r ≤ 2^34 := by rw [cost]; decide
    rw [Solver.cut,ite_eq_left keep,resubmit_output]
    exact (ClaimSource.supplied_iff _ _).mpr ⟨words,rfl,rfl⟩
  refine ⟨laneFprimeOn_v1_fits h8 le_rfl,⟨rfl,(resubmit_control _).le⟩,price,?_,?_,?_,?_⟩
  · rw [price]; norm_num
  · simp only [chance,cut,accepted,and_self,ite_true,Fintype.expect_const]
  · intro c
    exact reference_run h8 seed z 64
  · intro X t
    have read := accepted_file h8 blocks fields st key AkitaSetupPage.pageSize accepted
    obtain ⟨file,openOk,eq⟩ := submitted h8 blocks fields st key AkitaSetupPage.pageSize read
    rw [readOctets_seedBits,Option.bind_some] at file
    constructor
    · simp only [result,cut,Option.bind_some,accepted]
      rfl
    · simp only [wrongEvaluation,cut,Option.some.injEq,exists_eq_left',file,openOk,true_and,eq]

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
