//! Bidirectional ordinary-source KronLSTM with document-relative HOLA memory.
//! The recurrent numerical tile is independent of the logical cache span.
mod convolution;
mod normalization;
mod layer;
pub mod kron_ops;
mod kron;
#[cfg(any(test, feature = "cpu-oracle"))]
mod kron_cpu;
pub mod hola;
pub mod hola_ops;
#[cfg(any(test, feature = "cpu-oracle"))]
mod hola_cpu;
#[cfg(test)]
mod hola_reference;
pub use layer::{BidirKronHola, BidirKronHolaConfig};
#[cfg(test)]
mod kron_reference;
#[cfg(test)]
mod kron_tests;
#[cfg(test)]
mod hola_tests;
#[cfg(test)]
mod layer_reference;
#[cfg(test)]
mod layer_tests;
