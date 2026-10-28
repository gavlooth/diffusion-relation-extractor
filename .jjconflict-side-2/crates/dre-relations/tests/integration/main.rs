//! One integration executable; each module preserves its CPU/CUDA test attributes.

#[path = "../constraints.rs"]
mod constraints;
#[path = "../energy_guidance.rs"]
mod energy_guidance;
#[path = "../relations.rs"]
mod relations;
#[path = "../select_assign.rs"]
mod select_assign;
#[path = "../span_pointer.rs"]
mod span_pointer;
#[path = "../sparse_global_budget.rs"]
mod sparse_global_budget;
