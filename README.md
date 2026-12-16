# i2bs

Generate Minecraft banner shelf schematics from an image

![i2bs](https://raw.githubusercontent.com/m-cro/i2bs/main/docs/images/wordmark-ingame.jpg)

## Installation
Requires Python 3.11 or newer
```sh
pipx install i2bs
```
Uses banner and shelf textures from your own Minecraft Java Edition install automatically.
Use `--assets path/to/client.jar` or set `I2BS_JAR` to point it at a specific client jar. 

## Usage
```sh
i2bs-web --open
```
Opens the WebUI

Run `i2bs --help` for help with the CLI tool

Uploads are compressed in the browser before upload, keeping their metadata: JPEGs and PNGs are re-encoded, and WebP, HEIC and TIFF are converted to JPEG or PNG. Anything still over 10 MB after that is refused.

The web UI can save uploads to disk: `--keep-uploads 1000` (or `I2BS_KEEP_UPLOADS=1000`) keeps the 1000 most recent in `~/.i2bs/uploads`, metadata (EXIF, GPS) included.
Change the folder with `--archive-dir` (or `I2BS_ARCHIVE_DIR`). HEIC, TIFF and WebP uploads are saved as JPEG or PNG. Saving is off by default.

## Examples

![Fox](https://raw.githubusercontent.com/m-cro/i2bs/main/docs/images/fox-ingame.jpg)
![Balloon](https://raw.githubusercontent.com/m-cro/i2bs/main/docs/images/balloon-ingame.jpg)
![Fox close-up](https://raw.githubusercontent.com/m-cro/i2bs/main/docs/images/fox-closeup.jpg)
![i2bs close-up](https://raw.githubusercontent.com/m-cro/i2bs/main/docs/images/wordmark-closeup.jpg)

## License

[GPL-3.0](https://github.com/m-cro/i2bs/blob/main/LICENSE). The web UI bundles the Monocraft and Hanken Grotesk
fonts under the SIL Open Font License (see `i2bs/static/fonts/`), and decoders for HEIC
(libheif, LGPL-3.0) and TIFF (UTIF.js and pako, MIT) in `i2bs/static/vendor/`.
