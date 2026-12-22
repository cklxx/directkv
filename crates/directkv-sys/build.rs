fn main() {
    println!("cargo:rerun-if-changed=cpp/directkv_sys.h");
    println!("cargo:rerun-if-changed=cpp/crc_bridge.cpp");
    println!("cargo:rerun-if-changed=cpp/linux_io_uring.cpp");
    println!("cargo:rerun-if-changed=cpp/numa_mem.cpp");
    println!("cargo:rerun-if-changed=cpp/rdma_verbs.cpp");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .include("cpp")
        .file("cpp/crc_bridge.cpp")
        .file("cpp/linux_io_uring.cpp")
        .file("cpp/numa_mem.cpp")
        .file("cpp/rdma_verbs.cpp")
        .flag("-std=c++17")
        .flag("-O3")
        .flag("-march=native")
        .flag("-fno-exceptions")
        .flag("-fno-rtti")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-parameter");

    build.compile("directkv_sys");

    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=rt");
    println!("cargo:rustc-link-lib=pthread");
}
