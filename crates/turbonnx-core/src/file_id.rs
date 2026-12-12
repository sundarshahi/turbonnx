//! Windows file identity: the device and inode checks the external-data and fetch paths make
//! on Unix. Shared by the turbonnx crates, not a stable API.
// Compile-checked only by CI's windows cell (no Windows std on the development host).

/// An open file's link count and (volume serial number, file id): Windows' device and inode.
/// The id is FileIdInfo's 128-bit one, unique on ReFS too, where the filesystem has it (NTFS
/// and ReFS), else the 64-bit file index (FAT and exFAT).
pub fn file_identity(file: &std::fs::File) -> std::io::Result<(u64, (u64, u128))> {
    let (links, by_index) = file_index(file)?;
    Ok((links, file_id_128(file).unwrap_or(by_index)))
}

/// The link count and (volume serial number, 64-bit file index) from
/// `GetFileInformationByHandle`, which every Windows filesystem answers.
fn file_index(file: &std::fs::File) -> std::io::Result<(u64, (u64, u128))> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle stays open for the call, which writes only the plain struct `info`.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let index = (u128::from(info.nFileIndexHigh) << 32) | u128::from(info.nFileIndexLow);
    let volume = u64::from(info.dwVolumeSerialNumber);
    Ok((info.nNumberOfLinks.into(), (volume, index)))
}

/// (volume serial number, 128-bit file id) from `FileIdInfo`; `None` where the filesystem
/// does not answer it.
fn file_id_128(file: &std::fs::File) -> Option<(u64, u128)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx,
    };
    let mut id = FILE_ID_INFO::default();
    // SAFETY: the handle stays open for the call, which writes only `id`, within the size
    // passed with it.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&raw mut id).cast(),
            std::mem::size_of::<FILE_ID_INFO>() as u32,
        )
    } != 0;
    ok.then(|| {
        (
            id.VolumeSerialNumber,
            u128::from_le_bytes(id.FileId.Identifier),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fallback that FAT and exFAT get (CI's runner is NTFS, so it is called directly): a
    /// hard link reads two links and the same index as its file, another file a different one.
    #[test]
    fn file_index_tells_links_and_files_apart() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, c) = (
            dir.path().join("a"),
            dir.path().join("b"),
            dir.path().join("c"),
        );
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&c, b"c").unwrap();
        std::fs::hard_link(&a, &b).unwrap();
        let read = |p: &std::path::Path| file_index(&std::fs::File::open(p).unwrap()).unwrap();
        let (links_a, id_a) = read(&a);
        assert_eq!(links_a, 2);
        assert_eq!(read(&b).1, id_a);
        let (links_c, id_c) = read(&c);
        assert_eq!(links_c, 1);
        assert_ne!(id_c, id_a);
        let both = file_identity(&std::fs::File::open(&a).unwrap()).unwrap();
        assert_eq!(both.0, 2, "the link count comes from the index call");
    }
}
