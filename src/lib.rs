pub mod gguf;
#[doc(hidden)]
pub mod models;
#[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
pub mod packed_gpu;

#[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
pub use models::deepseek41;
#[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
mod profile;

#[cfg(any(
    feature = "server",
    feature = "packed-gguf",
    feature = "nc-server",
    feature = "nc-hip-server"
))]
pub mod sampling;

#[cfg(any(
    feature = "nc-hip-server",
    all(feature = "packed-gguf", any(feature = "cuda", feature = "hip")),
    all(
        feature = "cuda",
        any(feature = "model-nemochonk", feature = "model-muse")
    )
))]
mod memory;

#[cfg(feature = "server-bin")]
pub mod responses;
#[cfg(feature = "server-bin")]
#[path = "server/http.rs"]
pub mod server_http;

#[cfg(any(feature = "server", feature = "nc-hip-server"))]
#[path = "server/service.rs"]
pub mod service;
