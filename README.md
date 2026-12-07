# Cartridge Case Mask Workbench

A local research application for segmenting regions of interest and visible toolmarks on 9 mm cartridge case heads. The browser workbench displays the input, available manual annotations, and predictions side by side. Each output layer can be inspected independently and exported as a binary mask in the display image’s pixel grid.

The GitHub demo contains **five specimens across eleven analysis routes**. Examples include licensed Ames and NIST measurements and the project’s own simulations. The [sample source and reuse notes](docs/DATA_SOURCES.md) identify the source of each image and reference mask.

![Running workbench showing the original scan, manual annotations, and predicted masks side by side](docs/images/interface.png)

*The demo library displaying the CSAFE Ames I K030iK2 height scan, its official red reference, and the model output.*

## Quick start

Use **Python 3.11 or 3.12**, **Node.js 22 or later**, and **Google Chrome or Chromium** on macOS or Linux. The setup below was verified on macOS with Python 3.12. Grayscale analysis uses headless Chrome. The `--native-only` CLI example runs without that browser step.

From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python work/mm_next/app/serve.py --port 8766
```

Open [the local workbench](http://127.0.0.1:8766/) and choose one of its three workspaces.

- **Browse existing files** opens the bundled comparison library. Search by case ID or filter by data group.
- **Upload a new file** starts analysis after you choose or drop a file. When the type is uncertain, choose from illustrated examples with any suggested matches shown first. **Image type examples** is also available next to the upload settings. Paired reflectance waits for both photos. You can also run a bundled example, download the output before saving, save the full result for later, or choose **Save and edit** to save it and open the mask editor.
- **Saved results & editing** brings together saved analyses, saved mask sets, and the mask editor. Reopen a result to review its layers or continue editing.

The workbench opens in English and dark mode on first use. Use the header to switch to Traditional Chinese, Canadian French, or light mode. The browser remembers your preferences. The server binds to loopback and processes scans locally. The default Chrome path is the macOS application path. For Linux or a different installation, set `V12_CHROME_BINARY` to the browser executable before starting the app.

You can run the native Ames height model directly:

```sh
python work/mm_next/analyze_v2.py \
  work/mm_next/app/examples/ames-k030ik2.x3p \
  --mode ames_height --native-only --output result/ames-example
```

Use a new or empty output directory for each CLI run. A browser analysis ZIP includes the display image, available binary PNG masks, and route diagnostics. Saving a browser result also preserves the input files and a combined overlay. The editor can export saved predictions and revisions as COCO ZIPs.

## Sample outputs

![Original scan and model-generated mask overlay side by side for native topography and reflectance microscopy](docs/images/sample-outputs.png)

*Ames I K030iK2 from Iowa State University / CSAFE (native height) and Cary CWCC0005 from NIST (paired reflectance). Each pair shows the input or height display on the left and the generated overlay on the right.*

## Method

1. **Identify the input.** Read native X3P grid metadata or the six-light manifest. For a single image, classify local intensity, texture, surface shading, and color cues. Uncertain images can receive an additional comparison using cropped or contrast-normalized copies. This check requires agreement from at least two views. The false-colour fallback also checks for colour in the input. Inputs that still lack evidence can be routed manually.
2. **Generate route-specific candidates.** The height route works on measured topography and honors invalid points. Grayscale relief relies on surface appearance and outline cues. Reflectance routes use single-view or registered ring- and side-light images. Controlled simulation includes single-image and calibrated six-light routes.
3. **Map all layers to the source grid.** The application restores the native display dimensions, respects EXIF orientation for photographs, and records the selected branch and layer status. It estimates a direction arrow from the proximal impression toward the distal trace when both are supported.

| Overlay | Region or visible feature |
| --- | --- |
| Red | Breech-face impression, analysis annulus, or coarse face ROI, depending on the route |
| Cyan | Firing-pin impression or route-specific region of interest |
| Green | Firing-pin aperture shear candidate |
| Blue | Firing-pin drag candidate and direction arrow |
| Purple | Firing-pin shear candidate, or a central-recess appearance cue marked for review on the assignment-style relief route |

Predictions can be compared with registered manual masks, edited in the browser, and exported as native binary PNGs or COCO RLE. The [OpenAPI specification](work/mm_next/app/mask-api-openapi.json) documents the local editing and export endpoints.

## Assumptions and edge cases

- **Input validity.** Use a single-frame PNG, JPEG, TIFF, WebP, or BMP, a native X3P height grid, or a six-light ZIP. Raster uploads need at least 64 pixels per side, and individual uploads have a 35 MiB limit.
- **Registration.** Ring- and side-light photos must show the same case head. A weak registration falls back to the side-light result. Six-light archives need six aligned views and a `lighting.json` containing `views` and `light_directions`. Rotating a six-light set also requires rotating its light vectors.
- **Image quality and scope.** Shadows, glare, clipping, and unfamiliar lighting can reduce confidence. A height-colored raster with an unknown scale can use grayscale cues. Native height recovery needs the original measurement or a calibrated mapping. The app leaves regions with too little directional evidence for review.
- **Review limits.** The system marks uncertain or unavailable layers explicitly. Human-mask agreement varies by route and layer. Coarse regions, official analysis annuli, and fine toolmark contours have different definitions and should be compared only with corresponding labels.

## Source layout and attribution

| Path | Role |
| --- | --- |
| `work/mm_next/app/` | Browser interface, request handling, input routing, and mask review |
| `work/mm_next/analyze_v2.py` | CLI and shared analysis pipeline |
| `work/mm_next/{ames,photo,synthetic}/` | Modality-specific inference and model assets |
| `work/multimodal/` | Height and relief analysis, grayscale replay, and mask fusion |

The repository includes the runnable source, learned inference models, and a curated comparison library. The demo uses the learned Ames fine-mask scorers independently of the local specimen-template atlas, so fine-layer predictions can differ from the full research workspace. See [data and runtime attribution](docs/DATA_SOURCES.md) for source terms and [the model manifest](MODEL_SHA256.json) for integrity checks. A [Traditional Chinese operator guide](work/mm_next/README.md) covers the complete review and editing workflow.
