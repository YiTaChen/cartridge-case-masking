# Cartridge Case Mask Workbench

A local research application for segmenting 9 mm cartridge case head scans. The assignment baseline is to isolate the inner primer area and firing-pin impression from the surrounding case head. The workbench displays the input, available manual annotations, and predictions side by side. Each output layer can be inspected independently and exported as a binary mask in the display image’s pixel grid.

The GitHub demo contains **five specimens across eleven analysis routes**. Examples include licensed Ames and NIST measurements and the project’s own simulations. The [sample source and reuse notes](docs/DATA_SOURCES.md) identify the source of each image and reference mask.

![Running workbench showing the original scan, manual annotations, and predicted masks side by side](docs/images/interface.png)

*The demo library displaying the CSAFE Ames I K030iK2 height scan, its official red reference, and the model output.*

## Installation and quick start

Use **Python 3.11 or 3.12**. For the web workbench and complete command-line analysis, install **Node.js 22 or later** and **Google Chrome or Chromium**. The models run on CPU and the grayscale pass uses headless Chrome. The setup below was verified on macOS with Python 3.12.

From the repository root, create an isolated environment and install the pinned dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use `python3.11` in the first command if that is your installed version. The dependency versions are listed in [requirements.txt](requirements.txt).

### Run the web workbench

```sh
python work/mm_next/app/serve.py --port 8766
```

If the port is already in use, choose another port and open the URL printed by the server.

The browser-based model uses the standard macOS Chrome executable path by default. On Linux or with a different Chrome installation, set `V12_CHROME_BINARY` to the browser executable before starting the server. For example, if Chromium is installed and available as `chromium`, run the following command.

```sh
V12_CHROME_BINARY="$(command -v chromium)" python work/mm_next/app/serve.py --port 8766
```

For a first run, open **Upload a new file**, choose **Ames native X3P** from the bundled examples, and select **Run example**. Toggle layers in the result panel and use **Download analysis results (ZIP)** to export the result. [Open the local workbench](http://127.0.0.1:8766/?mode=upload)

- **Browse existing files** opens the bundled comparison library. Search by case ID or filter by data group.
- **Upload a new file** starts analysis after you choose or drop a file. When the type is uncertain, choose from illustrated examples with any suggested matches shown first. **Image type examples** is also available next to the upload settings. Paired reflectance waits for both photos. You can also run a bundled example, download the output before saving, save the full result for later, or choose **Save and edit** to save it and open the mask editor.
- **Saved results & editing** brings together saved analyses, saved mask sets, and the mask editor. Reopen a result to review its layers or continue editing.

The server binds to loopback and processes scans locally. The workbench opens in English and dark mode on first use. The header offers Traditional Chinese, Canadian French, and light mode, and the browser remembers your preferences.

### Run from the command line

This example runs the Ames X3P route with Python and the bundled models. The output directory must be new or empty.

```sh
python work/mm_next/analyze_v2.py \
  work/mm_next/app/examples/ames-k030ik2.x3p \
  --mode ames_height --native-only --output result/ames-example
```

This writes `display.png`, `diagnostics.json`, and the available route-specific masks under `specialized/`. Omit `--native-only` to also run the grayscale pass and save its results under `gray/` along with the comparison files under `replay/`. Use the full pipeline for `assignment_gray` and `height_palette`, which rely on the grayscale pass.

## Sample outputs

![Original scan and model-generated mask overlay side by side for native topography and reflectance microscopy](docs/images/sample-outputs.png)

*Ames I K030iK2 from Iowa State University / CSAFE (native height) and Cary CWCC0005 from NIST (paired reflectance). Each pair shows the input or height display on the left and the generated overlay on the right.*

The browser analysis ZIP includes `display.png`, `diagnostics.json`, `evaluation.json`, and the available binary PNG masks. It also includes `combined.png` when it fits the download size limit. Saving a browser result retains the original files and an `all-masks.png` overlay. The mask editor exports saved predictions or edits as COCO RLE with source-aligned PNG masks.

## Method

1. **Identify the input.** Read X3P metadata or the six-light ZIP manifest when present. For a raster image, score local intensity, texture, shading, and colour across orientations. An uncertain raster can receive a second check that requires agreement from two cropped or contrast-normalized views. The false-colour fallback also checks for colour in the input. The browser offers manual route selection when the result remains uncertain.
2. **Locate the primer and estimate local marks.** On X3P height scans, exclude invalid measurements and sample outward from the primer centre to find a consistent annular boundary. The Ames routes use an annular region detector and learned fine-layer models. Relief routes use shading and contour evidence. The assignment grayscale route runs the grayscale model. Reflectance processing uses brightness and rim evidence for coarse regions and can align a matching ring-light image to the side-light image. The six-light simulation route uses the supplied light directions.
3. **Compare the analysis branches.** The full pipeline runs a grayscale pass alongside the route-specific analysis. Where both provide usable masks, the fusion rules compare support layer by layer and record agreement or a review status. Assignment grayscale and false-colour height displays use the grayscale pass for the primary result. Raw branch outputs remain available for inspection.
4. **Export aligned masks and direction.** Map the available layers back to the display grid after orientation and working-grid transforms. Each mask is a binary PNG on that grid. The preview uses stripes where layers overlap. When the impression and distal trace provide enough evidence, the preview draws a blue direction arrow from the proximal region toward the end of the trace.

| Overlay | Region or visible feature |
| --- | --- |
| Red | Breech-face impression, analysis annulus, or coarse face ROI, depending on the route |
| Green | Firing-pin aperture shear candidate |
| Purple | Firing-pin shear candidate, or a central-recess appearance cue marked for review on the assignment-style relief route |
| Light blue (cyan) | Firing-pin impression or route-specific region of interest |
| Blue arrow | Firing-pin drag direction when supported by the image |

Predictions can be compared with registered manual masks, edited in the browser, and exported as native binary PNGs or COCO RLE. The [OpenAPI specification](work/mm_next/app/mask-api-openapi.json) documents the local editing and export endpoints.

## Assumptions and edge cases

- **Input validity.** Use a single-frame PNG, JPEG, TIFF, WebP, or BMP, a native X3P height grid, or a six-light ZIP. Raster uploads need at least 64 pixels per side, and individual uploads have a 35 MiB limit.
- **Registration.** Ring- and side-light photos must show the same case head. A weak registration falls back to the side-light result. Six-light archives need six aligned views and a `lighting.json` containing `views` and `light_directions`. Rotating a six-light set also requires rotating its light vectors.
- **Image quality and scope.** Shadows, glare, clipping, and unfamiliar lighting can reduce confidence. A height-colored raster with an unknown scale can use grayscale cues. Native height recovery needs the original measurement or a calibrated mapping. The app leaves regions with too little directional evidence for review.
- **Review limits.** Check the reported status for each layer. An evaluated layer with an empty mask and a layer with insufficient evidence are reported separately. Compare coarse regions, official analysis annuli, and fine toolmark contours with references that use the corresponding definition.
- **Validation scope.** The bundled examples demonstrate the 9 mm workflow, paired reflectance processing, and controlled six-light inputs. Mask accuracy is evaluated per layer against aligned references. Cross-calibre evaluation requires labelled specimens and matching reference regions for each calibre.

## Source layout and attribution

| Path | Role |
| --- | --- |
| `work/mm_next/app/` | Browser interface, request handling, input routing, and mask review |
| `work/mm_next/analyze_v2.py` | CLI and shared analysis pipeline |
| `work/mm_next/{ames,photo,synthetic}/` | Modality-specific inference and model assets |
| `work/multimodal/` | Height and relief analysis, grayscale replay, and mask fusion |

The repository includes the runnable source, learned inference models, and a curated comparison library. The demo uses the learned Ames fine-mask scorers independently of the local specimen-template atlas, so fine-layer predictions can differ from the full research workspace. See [data and runtime attribution](docs/DATA_SOURCES.md) for source terms and [the model manifest](MODEL_SHA256.json) for integrity checks. A [Traditional Chinese operator guide](work/mm_next/README.md) covers the complete review and editing workflow.
