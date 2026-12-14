pub mod gguf;
#[doc(hidden)]
pub mod models;
#[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
pub mod packed_gpu;

#[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
pub use models::deepseek41;
#[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
mod profile;

#[cfg(any(feature = "server", feature = "packed-gguf"))]
pub mod sampling;
