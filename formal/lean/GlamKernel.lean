import GlamKernel.Usage
import GlamKernel.Sort
import GlamKernel.Syntax
import GlamKernel.Reduction
import GlamKernel.Typing
import GlamKernel.Metatheory
import GlamKernel.IndexedInductive
import GlamKernel.Quotient
import GlamKernel.AutoPar

-- Verify zero `sorryAx` and zero custom axioms on every flagship metatheory theorem.
#print axioms GlamKernel.GlamSort.mode_mono
#print axioms GlamKernel.GlamSort.substructural_val_not_sub_unr_comp
#print axioms GlamKernel.GlamSort.piSort_sub_of_well_formed
#print axioms GlamKernel.steps_confluent
#print axioms GlamKernel.SubTy.trans
#print axioms GlamKernel.HasType.weaken
#print axioms GlamKernel.HasType.subst_zero
#print axioms GlamKernel.HasType.narrow_zero
#print axioms GlamKernel.HasType.subst_at_pure
#print axioms GlamKernel.type_regularity
#print axioms GlamKernel.borrowTy_forbidden_in_pi_return
#print axioms GlamKernel.borrowTy_forbidden_in_sigma_snd
#print axioms GlamKernel.borrowTy_forbidden_in_lazyTy
#print axioms GlamKernel.second_class_function_not_first_order
#print axioms GlamKernel.one_shot_closure_capture_discipline
#print axioms GlamKernel.substructural_pi_cannot_bind_many
#print axioms GlamKernel.speculation_unique_isolation
#print axioms GlamKernel.speculation_failure_payload_discardable
#print axioms GlamKernel.prop_sigma_no_large_elim
#print axioms GlamKernel.subject_reduction_zero
#print axioms GlamKernel.subject_reduction_zero_steps
#print axioms GlamKernel.subject_reduction_quant
#print axioms GlamKernel.IndexedInductive.large_elim_preserves_proof_irrelevance
#print axioms GlamKernel.IndexedInductive.indicesDisjoint_sound
#print axioms GlamKernel.IndexedInductive.prop_ctors_never_disjoint
#print axioms GlamKernel.IndexedInductive.pbox_param_not_recursive
#print axioms GlamKernel.IndexedInductive.glam_acc_rec_beta
#print axioms GlamKernel.IndexedInductive.zero_arm_discharge_joins_live
#print axioms GlamKernel.IndexedInductive.absurd_join_preserves_capture
#print axioms GlamKernel.IndexedInductive.absurd_forbids_zero_runtime_use
#print axioms GlamKernel.IndexedInductive.absurd_forbids_hidden_linear_capture
#print axioms GlamKernel.IndexedInductive.absurd_forbids_linear_duplication
#print axioms GlamKernel.IndexedInductive.non_absurd_forbids_linear_drop
#print axioms GlamKernel.Quotient.substructural_cannot_quotient
#print axioms GlamKernel.Quotient.quotLift_rejects_substructural
#print axioms GlamKernel.Quotient.quot_lift_beta
#print axioms GlamKernel.Quotient.quot_erasure_adequacy
#print axioms GlamKernel.Quotient.quotLift2_beta
#print axioms GlamKernel.AutoPar.indexAtom_isDisjoint_sound
#print axioms GlamKernel.AutoPar.indexSet_isDisjoint_sound
#print axioms GlamKernel.AutoPar.fieldAccess_independent_symm
#print axioms GlamKernel.AutoPar.array_disjoint_merge_sound
#print axioms GlamKernel.AutoPar.array_disjoint_commute
#print axioms GlamKernel.AutoPar.confluent_leaf_noninterference
#print axioms GlamKernel.AutoPar.tree_placeholder_noninterference
#print axioms GlamKernel.AutoPar.example_cross_field_readonly_parallel
#print axioms GlamKernel.AutoPar.wave_swap_invariance
#print axioms GlamKernel.AutoPar.wave_reverse_invariance
