import GlamKernel.Usage
import GlamKernel.Sort
import GlamKernel.Syntax
import GlamKernel.Reduction
import GlamKernel.Typing
import GlamKernel.Metatheory

-- Verify zero `sorryAx` and zero custom axioms on every flagship metatheory theorem.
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
#print axioms GlamKernel.speculation_unique_isolation
#print axioms GlamKernel.speculation_failure_payload_discardable
#print axioms GlamKernel.prop_sigma_no_large_elim
#print axioms GlamKernel.subject_reduction_zero
#print axioms GlamKernel.subject_reduction_zero_steps
#print axioms GlamKernel.subject_reduction_quant
