//! Metal 4 clustering stub.
//!
//! The `tessl`-backed Metal 4 clustering engine lives in `tessl`'s
//! `ojas-cluster-metal` crate so `ojas` stays a strict one-way DAG without
//! depending on `tessl`. Requesting [`crate::ClusterDevice::Metal`] here
//! always fails closed with [`ojas_core::OjasError::Unsupported`].

mod imp {
    use ojas_core::{Budget, OjasError, Tensor};

    use crate::cpu::MatrixView;
    use crate::{EmeansConfig, EmeansFit, MetalPrecision, ResolvedRecipe};

    #[derive(Debug, Clone)]
    pub(crate) enum MetalEngineHandle {}

    impl MetalEngineHandle {
        pub(crate) fn new(_precision: MetalPrecision, _budget: &Budget) -> Result<Self, OjasError> {
            Err(OjasError::Unsupported {
                op: "emeans",
                detail: "ClusterDevice::Metal is provided by the ojas-cluster-metal extension crate in tessl"
                    .to_string(),
            })
        }

        pub(crate) fn trim_pool(&self) -> usize {
            match *self {}
        }

        pub(crate) fn fit(
            &self,
            _x: &Tensor,
            _init_centroids: Option<&Tensor>,
            _cfg: &EmeansConfig,
            _budget: &Budget,
        ) -> Result<EmeansFit, OjasError> {
            match *self {}
        }

        pub(crate) fn assign(
            &self,
            _x: &Tensor,
            _centroids: &Tensor,
            _spherical: bool,
            _chunk_size: usize,
            _budget: &Budget,
        ) -> Result<(Vec<u32>, f64), OjasError> {
            match *self {}
        }
    }

    #[derive(Debug)]
    pub(crate) enum MetalSessionHandle {}

    impl MetalSessionHandle {
        pub(crate) fn begin(
            engine: &MetalEngineHandle,
            _recipe: &ResolvedRecipe,
            _init_centroids_f32: &[f32],
        ) -> Result<Self, OjasError> {
            match *engine {}
        }

        pub(crate) fn accumulate(
            &mut self,
            _chunk: &Tensor,
            _chunk_view: MatrixView<'_>,
            _capture_labels: bool,
            _budget: &Budget,
        ) -> Result<Option<Vec<u32>>, OjasError> {
            match *self {}
        }

        pub(crate) fn update(
            &mut self,
            _alpha: f32,
            _step: u64,
            _check_revive: bool,
        ) -> Result<usize, OjasError> {
            match *self {}
        }

        pub(crate) fn end_epoch(
            &mut self,
            _next_final_epoch: Option<bool>,
        ) -> Result<(f64, Vec<u64>), OjasError> {
            match *self {}
        }

        pub(crate) fn current_centroids(
            &self,
            _k: usize,
            _d: usize,
            _spherical: bool,
        ) -> Result<Vec<f32>, OjasError> {
            match *self {}
        }

        pub(crate) fn finalize(self) -> Result<(Vec<f32>, Vec<f32>), OjasError> {
            match self {}
        }
    }
}

pub(crate) use imp::{MetalEngineHandle, MetalSessionHandle};
