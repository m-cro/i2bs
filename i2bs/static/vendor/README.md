# Bundled decoders

Loaded by the web UI only when someone uploads a HEIC/HEIF or TIFF file, so
the browser can convert it to JPEG or PNG before upload. All files are copied
unmodified from their npm packages.

| Files | Package | License | Source |
| --- | --- | --- | --- |
| `libheif/libheif.js`, `libheif/libheif.wasm` | libheif-js 1.23.7 (`libheif-wasm/`) | LGPL-3.0 (`libheif/LICENSE`) | https://github.com/catdad-experiments/libheif-js, https://github.com/strukturag/libheif |
| `utif/UTIF.js` | utif 3.1.0 | MIT (`utif/LICENSE`) | https://github.com/photopea/UTIF.js |
| `utif/pako_inflate.min.js` | pako 2.2.0 (`dist/`), used by UTIF.js for Deflate TIFFs | MIT and Zlib (`utif/LICENSE-pako`) | https://github.com/nodeca/pako |

To update, replace the files with the same ones from a newer release
(`npm pack <package>@<version>` and extract).
