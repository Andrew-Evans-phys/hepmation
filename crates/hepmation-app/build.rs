//! Embeds the logo (wix/hepmation.ico) as the Windows .exe icon, so
//! Explorer, shortcuts and pinned taskbar buttons show it. The running
//! window's own icon is set in main.rs.

fn main() {
    println!("cargo:rerun-if-changed=wix/hepmation.ico");
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(windows)]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("wix/hepmation.ico");
        if let Err(e) = res.compile() {
            println!("cargo:warning=could not embed the app icon: {e}");
        }
    }
}
