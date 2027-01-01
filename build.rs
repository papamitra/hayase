use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=cuda/nc_vision.cuh");
    for file in [
        "gpu/build.sh",
        "gpu/backend.cu",
        "gpu/aql-pair.h",
        "gpu/sampling.h",
        "gpu/wmma.h",
        "gpu/score.h",
        "gpu/quant-kernel.h",
        "gpu/attention-kernel.h",
        "gpu/tiled-attention-kernel.h",
        "gpu/index-window.h",
        "gpu/expert-q8-kernel.h",
        "gpu/dense-q8-kernel.h",
        "cuda/q8-tensor.cuh",
        "cuda/q8-window.cuh",
        "cuda/q6-prefill.cuh",
        "cuda/attention-prefill.cuh",
        "cuda/compact-q4.cuh",
        "cuda/output-q6.cuh",
        "cuda/iq1-short.cuh",
        "cuda/iq-prefill.cuh",
        "cuda/index-prefill.cuh",
        "cuda/iq-cold.cuh",
        "cuda/expert-graph.cuh",
        "gpu/gumbel.h",
        "gpu/residual-kernel.h",
        "gpu/ggml-codebooks.h",
    ] {
        println!("cargo:rerun-if-changed={file}");
    }
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    if env::var_os("CARGO_FEATURE_NC_HIP_SERVER").is_some() {
        assert!(
            env::var_os("CARGO_FEATURE_CUDA").is_none(),
            "select one NC backend"
        );
        for file in [
            "cuda/nemochonk.cu",
            "cuda/nc_decode.cuh",
            "gpu/nc-hip.h",
            "gpu/sampling.h",
        ] {
            println!("cargo:rerun-if-changed={file}");
        }
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        assert!(
            Command::new(env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into()))
                .args([
                    "-std=c++17",
                    "-O3",
                    "-x",
                    "hip",
                    "--offload-arch=gfx1201",
                    "-fgpu-default-stream=per-thread",
                    "-shared",
                    "-fPIC",
                    "-DNC_SERVER",
                    "cuda/nemochonk.cu",
                    "-o"
                ])
                .arg(out.join("libnc_hip.so"))
                .status()
                .expect("hipcc")
                .success()
        );
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=dylib=nc_hip");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
    let backend = match (
        env::var_os("CARGO_FEATURE_HIP").is_some(),
        env::var_os("CARGO_FEATURE_CUDA").is_some(),
    ) {
        (true, false) => "hip",
        (false, true) => "cuda",
        (false, false) => return,
        (true, true) => panic!("select one of the hip and cuda features"),
    };
    for (feature, source, archive) in [
        ("CARGO_FEATURE_MODEL_NEMOCHONK", "nemochonk", "nc_gpu"),
        ("CARGO_FEATURE_MODEL_MUSE", "muse", "muse_gpu"),
    ] {
        if backend != "cuda" || env::var_os(feature).is_none() {
            continue;
        }
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        let cuda =
            PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
        println!("cargo:rerun-if-changed=cuda/{source}.cu");
        if source == "muse" {
            println!("cargo:rerun-if-changed=cuda/muse_draft.cuh");
            println!("cargo:rerun-if-changed=cuda/muse_vision.cuh");
        }
        let nc_blas = source == "nemochonk" && env::var_os("CARGO_FEATURE_NC_CUBLASLT").is_some();
        if source == "nemochonk" {
            println!("cargo:rerun-if-changed=cuda/nc_decode.cuh");
            println!("cargo:rerun-if-changed=cuda/nc_blas.cuh");
        }
        assert!(
            Command::new(cuda.join("bin/nvcc"))
                .args([
                    "-std=c++17",
                    "-O3",
                    // Enable native E2M1 unpacking on GB10 for both FP4 models.
                    "-arch=sm_121a",
                    "-Xcompiler=-fPIC",
                    "--default-stream=per-thread",
                    "--lib",
                    &format!("cuda/{source}.cu"),
                ])
                .args(nc_blas.then_some("-DNC_BLAS"))
                .args(env::var_os("CARGO_FEATURE_NC_SERVER").map(|_| "-DNC_SERVER"))
                .arg("-o")
                .arg(out.join(format!("lib{archive}.a")))
                .status()
                .expect("nvcc")
                .success()
        );
        println!("cargo:rustc-link-search=native={}", out.display());
        println!(
            "cargo:rustc-link-search=native={}",
            cuda.join("lib64").display()
        );
        println!("cargo:rustc-link-lib=static={archive}");
        if nc_blas {
            println!("cargo:rustc-link-lib=cublasLt");
        }
        if source == "muse" {
            println!("cargo:rustc-link-lib=cublas");
        }
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=stdc++");
    }
    if env::var_os("CARGO_FEATURE_PACKED_GGUF").is_none() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    // Share the GGML lookup tables with the host worker.
    let header = std::fs::read_to_string("gpu/ggml-codebooks.h")
        .unwrap()
        .replace("__device__ constexpr uint", "__device__ const uint")
        .replace("const Iq1Entry ", "const uint64_t ");
    let mut tables = String::new();
    for entry in header.split("static __device__ const uint").skip(1) {
        let (bits, rest) = entry.split_once("_t ").unwrap();
        let (name, rest) = rest.split_once('[').unwrap();
        let (size, rest) = rest.split_once("] = {").unwrap();
        let (items, _) = rest.split_once("};").unwrap();
        tables.push_str(&format!(
            "static {}:[u{bits};{size}]=[{items}];\n",
            name.to_uppercase()
        ));
    }
    std::fs::write(out.join("codebooks.rs"), tables).unwrap();
    let status = Command::new("sh")
        .arg("gpu/build.sh")
        .arg(backend)
        .arg(&out)
        .status()
        .expect("run GPU compiler");
    assert!(status.success(), "{backend} kernel build failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=inference_packed_gpu");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
}
