# Changelog

## 1.5.0 (2026-12-18)

- Superflat world download: a new `.zip` export (`--format world` in the CLI) holds a Minecraft save with the build already standing in it, centred on x = 0, facing where you spawn. Unzip it into your saves folder. It's a creative superflat world that stays at midday, with clear weather and no mobs, and its icon is your image. It's written in the 1.21.9 save format, so 1.21.9 to 1.21.11 open it directly, and 26.x asks "Create a backup before upgrading this world?" first: choose Upgrade and Play. The CLI's `--format all` still writes only the three schematics.

## 1.4.4 (2026-12-18)

- Rotate the crop: under the original image, the ↺ and ↻ buttons turn it 90° at a time, and the Straighten slider rotates it up to 45° either way (double-click resets it). The image turns under the crop window, which stays square, and a straightened image is cut to the largest rectangle with no empty corners. Cropping, Auto-crop, shelf snapping, Lock ratio and Auto-align all work in the turned image. A crop you've drawn turns with the image on a 90° turn. The server takes `turns` and `straighten` (degrees, clockwise) with previews and builds.

## 1.4.3 (2026-12-18)

- Pattern Layers now defaults to 6 (was 1), in the web UI, the server and the CLI (`--layers`). Extra layers are only stacked where they bring a banner closer to the image, so simple areas still get plain banners; lower it for fewer dyes and loom steps.

## 1.4.2 (2026-12-18)

- Auto balance (was Auto color) is now on by default, in the web UI and the CLI (`--no-auto-balance` turns it off; `--auto-color` still works).
- Match by eye is now called Prioritize hue (`--no-prioritize-hue` in the CLI turns it off; `--rgb-match` still works).

## 1.4.1 (2026-12-18)

- Match by eye (on by default; `--rgb-match` in the CLI turns it off): colors are compared the way they look, so a wrong tint counts for more than a wrong brightness. Minecraft's dyes jump from light gray straight to white, and photographed whites (a dim beige, as cameras see them) often came out as pink, or pink mixed with white. On a photo of a white gym wall, pink went from 10% of the banners' colors to 1%. It applies to Shape-Matched mode, pattern layers included, and to each banner's color in Plain Banners and Closest Average (not Closest Average's extra layers). No slower: it's one fixed change of color space, so matching is as exact as before.
- Auto color (off by default; `--auto-color` in the CLI): white-balances the image and stretches it from black to white before matching, so what was white in front of the camera can use white banners. Best on dim or color-cast photos; on warm scenes like a wooden floor it can push colors the other way, so try it per image.
- The web UI starts at 64 blocks high (was 32), and so does a request that leaves the size out.

## 1.4.0 (2026-12-18)

- Big shape-matched previews are several times faster. At the largest size (203 x 160 blocks) a preview's matching took 9.5 s with one pattern layer and 25 s with six; it now takes 2 s and 7 s, with the same results (apart from exact ties, which can pick a different but identical-looking banner).
  - Each banner is now matched by an exact search that rules out most of the 10,000 candidates from a 16-number summary of each, instead of comparing every slot with every banner in full.
  - Layer stacking tries each slot's best starting banners in one C call, with its inner loops vectorized (and built for AVX2/FMA where the CPU has it), and the first layer's sums partly worked out once per banner.
  - Stacked banners are kept between previews instead of being drawn again each time.
  - The image is resampled onto the banner grid once per preview, shared by the grid alignment and the matching, and kept as 8-bit: at the largest size the float copies took about 700 MB.
- A preview that's replaced by a newer one (a setting changed while it was being made) now stops. The page used to wait for the old one to finish before asking for the new one, and the server finished it anyway; now the page drops it at once, and the server stops it within a moment and starts the new one.
- With Lock ratio on, the Width slider works too: dragging it sets the height whose width is closest, and the width follows the height slider as it moves (it used to be disabled, and update only once the preview came back). Both sliders stop at the largest size that fits the 300-block width limit, so Height can no longer be set to a size the server refuses; with Lock ratio off they go to their own limits (160 and 300).
- Sliders and the crop window no longer ask for a preview while they're being dragged, unless they rest there for 0.75 s; letting go asks after 0.2 s (it was 0.12-0.35 s after every move).
- With Auto-crop on, the crop window snaps to the build's shelves: it moves and resizes by whole shelves, and Height (and Width) change to the number of shelves inside it. The shelves keep their size, so a crop takes whole shelves off the build.
- Auto-crop sizes the build after trimming the image's frame, so shelves are square. It used to work out the width first, which stretched the image sideways by however much frame was trimmed from the top and bottom.
- Every upload is compressed in the browser first, as a JPEG at quality 0.8, PNG screenshots included: the image only ever becomes banners. A 0.8 MB screenshot goes up as about 70 KB. Images with transparent pixels, and animated ones, still go up as they are (an alpha channel that's fully opaque doesn't count). PNG text is kept as JPEG comments. The original-image thumbnail is lighter too (JPEG quality 70, was 85).

## 1.3.0 (2026-12-17)

- Auto-align now also slides the banner grid by up to half a banner, to wherever the image's edges line up best with the banners. Text and logos were at the mercy of where the grid happened to fall: the same design, placed a few pixels differently, could get a clean letter or a smeared one (a stroke split across two banners). It tries offsets of -1/2, -1/4, 0 and +1/4 of a banner on each axis and keeps the one whose sharpest edges match best (in Shape-Matched mode by matching them, in the flat modes by how much detail falls inside banners). This adds about 0.2-0.4 s to a 128-block preview, once: the offset is reused while only the wood, layers or other settings that don't move the grid change.
- The banner preview zooms. Ctrl/⌘ + scroll or a trackpad pinch over it zooms the preview instead of the page, and so does a two-finger pinch on a touch screen; drag to move around. There are also zoom buttons, a full-screen view, double-click to zoom in or back out, and the + - 0 keys. Changing a setting keeps the zoom and the spot in view. Zooming the whole page used to make the preview smaller, as the side panels grew around it.
- Previews are sent at full size (48 px per block) up to 16.7 megapixels, instead of being shrunk past 3000 px, so banners stay sharp when zoomed in. They're compressed harder, so a full-size preview is usually smaller than the shrunk one was.

## 1.2.1 (2026-12-17)

- Fix: the web server could hang for good on the first Pattern Mode (Closest Average) request after a restart. The texture cache's lock was taken twice by the same thread; it is now re-entrant.
- Much faster in a container with a CPU limit (`cpus:` in compose): numpy's BLAS and the C extension now start only as many threads as the process may use, its CPU affinity capped by the cgroup CPU quota. Both started a thread per host CPU (the extension up to 8), and under the quota they were throttled. With `cpus: 2` on a 12-thread machine, shape-matched previews and generating are 5–10x faster, and a 6-layer Pattern Mode preview 2.4x. Set `OPENBLAS_NUM_THREADS` (BLAS) or `I2BS_THREADS` (the extension) to choose for yourself.

## 1.2.0 (2026-12-16)

- The web server logs visitor activity: one timestamped line for each page view, upload, preview, generate and download, and for each refused request. Each line gives the visitor, status, time taken and details: the upload's name, size and token, and the mode, size and formats picked. Visitors appear as a short hash of their address. Set `--log-ips` (`I2BS_LOG_IPS=1`) to log the addresses themselves, and `I2BS_LOG_KEY` to keep the hashes the same across restarts. `--no-activity-log` (`I2BS_ACTIVITY_LOG=0`) turns it off.
- The activity log times each step on both sides. The server's lines break its time into steps: waiting for a free slot, decoding, building the grid, rendering, encoding and writing files. Responses also send them in a `Server-Timing` header. The page reports its own side as `event=client-…` lines: page load (first byte, DOM ready, loaded), how long compressing an upload took, how long each request took and how much of that was the network (`net_ms`), how long the preview took to decode, and the total time the visitor waited. It sends them in batches to `/api/metrics`, and only when the activity log is on.
- `docker-compose.yml` is no longer tracked: copy `docker-compose.example.yml` to it and adjust it for your deployment.

- A loading circle covers the banner preview while the server works on it: while an image is compressed and uploaded, and while a preview is made.

- A picked image shows right away, while it's compressed and uploaded ("Compressing…", then "Uploading…"); the banner preview follows once it's uploaded. HEIC and TIFF show once they're converted, in browsers that can't show them directly.

- Pattern Layers now defaults to 1 (was 6), in the web UI and the CLI (`--layers`). Raise it for more detail; each layer costs another dye and loom step.
- The web UI can be served publicly (see "Serving it publicly" in the README). It limits requests and processing time per visitor, runs at most 4 heavy jobs at once, and drops the least recently used uploads past 1 GB of memory. It also sends a strict Content-Security-Policy and other security headers, and refuses POSTs from other sites. New: `--client-ip-header` (`I2BS_CLIENT_IP_HEADER`), `--no-rate-limit` (`I2BS_RATE_LIMIT=0`), `I2BS_BUSY_SLOTS` and `I2BS_SESSION_MEMORY_MB`.
- Images over 100 megapixels are now refused before decoding. Pillow had only warned below 200 megapixels.
- Auto-crop and the upload's wood guess no longer copy the whole image as 64-bit floats. A 100-megapixel photo took 2.4 GB that way.
- The preview asks the server for one preview at a time. A change made while one is being drawn is sent once it's back, so a big shape-matched build no longer stacks up several previews on the server.
- The Docker container runs read-only, with no Linux capabilities and capped memory, CPU and processes. It reads the visitor's address from `CF-Connecting-IP`.

- The upload limit is 10 MB (was 25 MB), after compression; the server refuses anything bigger too.
- Uploads are compressed in the browser first, keeping their EXIF (GPS included), XMP, IPTC, comments and PNG text. JPEGs and PNGs are re-encoded; WebP, HEIC and TIFF are converted, lossy sources (WebP, HEIC) to JPEG and lossless ones (lossless WebP, TIFF) to PNG. HEIC and TIFF also keep their color profile. HEIC and TIFF are decoded with bundled decoders (libheif and UTIF.js), downloaded only when one is picked.
- Under the limit, files keep their resolution, and a JPEG or PNG uses the compressed copy only if it's at least 10% smaller. Images with transparency, more than 8 bits per channel, several frames or pages, or (PNGs) a color profile go up as they are unless they're over the limit. Files over the limit are shrunk until they fit.

## 1.1.3

- "Color Mode" is now "Pattern Mode". Custom Colors is now Plain Banners (`--mode plain`), and All Dyes is gone: it was Plain Banners with every color picked. `--mode custom` and `--mode all` still work.
- Colors to Use applies to every mode: Shape-Matched and Closest Average banners, extra pattern layers included, use only the picked dyes (`--colors` in the CLI). All 16 are picked by default.
- Settings a mode can't use are now hidden instead of shown disabled.
- Colors to Use starts collapsed; click it to pick colors. The Priority slider reads colors to edges, and the hints under Priority and Auto-align are gone.
- The color and wood counters are gone, and the version line sits under the Export box instead of at the bottom of the page.
- Color Fidelity is hidden, and ignored, with "Color range scaling" (formerly "Scale to colors"), which places every pixel by brightness and has no error to spread.
- The web UI loads much faster: its pixel font is now a trimmed WOFF2 (566 KB down to 23 KB), the page's CSS and JavaScript are minified and the page is gzipped, and the logo is a lossless WebP. Lighthouse scores 100 in every category on desktop and mobile (mobile performance was 73).
- `i2bs-web` now runs on port 32689 by default (was 5050). Pass `--port` to pick another.

## 1.1.2

- Pattern Layers now defaults to 6.
- "Detailed" mode is now called Closest Average (`--mode color`; `--mode detailed` still works), and it can stack pattern layers too. Its layers are picked for the closest average color, where Shape-Matched picks them for the image's edges.
- Closest Average banner colors are now worked out from the same flat rendering as Shape-Matched and the error measure, so they agree (they differed by up to ~15 color units).
- A pattern is never stacked twice on one banner. A second copy covers exactly the same pixels as the first, so it was a wasted dye and loom step.
- Mode cards are in title case with new descriptions. The hint below the preview that suggested switching modes, and the hint under Pattern Layers, are gone.
- Removed the Clean fills option (`--plain-fills` in the CLI). It changed nothing on most images, and on smooth gradients it made the result banded and more than doubled the error.

## 1.1.1

- Shape-matched builds can stack up to 6 pattern layers per banner (the loom's limit): the new Pattern Layers slider in the web UI, or `--layers` in the CLI. Extra layers go only where they follow the image's edges more closely; the default is 1.
- The average error now means the same thing in every mode: how far the finished banners, patterns included, are from the image, pixel by pixel. Detailed and All dyes used to compare only each banner's average color, which made them look far better than they are; their numbers are higher now.

## 1.1.0

- New look for the web UI: a single night-sky design, with the moon and drifting clouds drawn from the game's own textures in your Minecraft install. The theme switcher is gone.
- New logo and browser-tab icon: a 3D birch shelf holding three night-sky banners, rendered from your Minecraft install (a drawn logo is used without one).
- The image drop area now lives in the Preview panel; the separate Image panel is gone. The file name and size show above the original image, with a Change image button.
- Mixed wood shows which of the selected woods the image actually uses, on the wood swatches themselves.
- Settings a color mode doesn't use are shown as off (unchecked, or at their minimum) as well as disabled, and come back when you switch to a mode that uses them.
- Headings and labels are in title case; "Lock aspect" is now "Lock ratio".

## 1.0.3

- Opens HEIC/HEIF photos (iPhone default format), in both the CLI and the web UI.
- Photos are turned upright using their EXIF orientation.

## 0.1.0 (2026-12-14)

First public release.

- `i2bs` command-line tool and `i2bs-web` local web UI.
- Four color modes: `shape` (default; matches banner patterns to edges in the image), `detailed`, `all` and `custom`.
- Exports `.litematic` (Litematica), `.schem` (WorldEdit/FAWE) and `.nbt` (vanilla structure block).
- Mixed wood: each shelf block can pick its own wood to match the image around it (`--wood mixed`).
- Previews show the finished wall, shelf frames included.
- Reads banner textures from your own Minecraft client jar. No game assets are bundled.
