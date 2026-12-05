use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets the manifest path"),
    );
    let project_root = manifest_dir
        .parent()
        .expect("app directory is inside the project");
    let generator = project_root.join("scripts/generate_contract_types.py");
    println!("cargo:rerun-if-changed={}", generator.display());
    println!(
        "cargo:rerun-if-changed={}",
        project_root.join("schemas").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join("src/generated_contracts.rs").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        project_root.join("src/voicebench/contracts.py").display()
    );
    let result = Command::new("python3")
        .arg(&generator)
        .arg("--check")
        .current_dir(project_root)
        .output()
        .expect("Python 3 is required to verify generated Voicebench contract types");
    if !result.status.success() {
        panic!(
            "Generated Voicebench contract types are stale. Run scripts/generate_contract_types.py.\n{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr),
        );
    }
}
