# Cartridge Case Mask Workbench

A local image segmentation workbench for 9 mm cartridge-case scans. Generate editable masks for the primer region and firing-pin marks, review them alongside the original scan, and export the results.

![Running workbench showing an assignment grayscale image and its predicted mask layers](docs/images/interface.png)

*The running workbench showing the bundled Ames I K030iK2 assignment grayscale snapshot and four predicted mask layers.*

(This project supports AI agent workflows. See [AGENTS.md](AGENTS.md) for setup and API usage.)

The GitHub demo contains **five specimens across eleven analysis routes**. Examples include licensed Ames and NIST measurements and the project’s own simulations. The [sample source and reuse notes](docs/DATA_SOURCES.md) identify the source of each image and reference mask.

## Problem and approach

Reviewing cartridge-case scans often involves tracing the same kinds of marks across many images, checking each outline, and keeping the source scans and masks together. The workbench generates an editable first pass and saves the original upload, initial prediction, and any corrections in a case that can be reopened or exported.

The browser and local API work with the same saved cases. An AI agent can prepare a set of scans for review, and a person can open the results in the workbench to inspect and refine individual masks. [AI agent integration](#ai-agent-integration)

## Workbench features

- **Analyze scans and photos.** Upload a grayscale scan, a rendered surface image, a reflectance photo, or a native X3P height measurement. The workbench can detect the input type, and you can choose the analysis mode yourself when needed.
- **Inspect individual marks.** Switch the coloured overlays on and off to check where a mark was detected. Compare the result with the original scan and any available aligned manual annotations. A direction arrow shows firing-pin drag when the scan provides enough evidence. [Examples](#sample-outputs) · [Mask benchmark](#mask-benchmark) · [Mask definitions](#method)
- **Correct and save a case.** Use a brush or eraser to refine a layer and revert it to the original prediction when needed. Saved cases retain the original upload and can be reopened for further review.
- **Export masks for further analysis.** Download image-aligned PNG masks and a combined overlay, or export annotations in COCO format to use in other tools.
- **Automate the same workflow.** A local API lets scripts and AI agents analyze images, inspect and edit masks, and save results. [AI agent integration](#ai-agent-integration)

## Installation and quick start

### 1. Install the prerequisites

Use **Python 3.11 or 3.12**, **Node.js 22 or later**, and **Google Chrome or Chromium** for the web workbench. The models run on CPU and the grayscale pass uses headless Chrome. The steps below use a macOS or Linux terminal and were verified on macOS with Python 3.12. [Python downloads](https://www.python.org/downloads/) · [Node.js downloads](https://nodejs.org/en/download) · [Chrome download](https://www.google.com/chrome/)

If you use Homebrew on macOS, install any of these tools that you still need.

```sh
brew install python@3.12 node
brew install --cask google-chrome
```

### 2. Get a copy of the repository

Open the public repository, select **Code → Download ZIP**, extract the archive, and open a terminal in the extracted folder that contains `requirements.txt`. [Repository](https://github.com/YiTaChen/cartridge-case-masking) · [GitHub download instructions](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives)

You can also use Git to clone the public repository over HTTPS.

```sh
git clone --depth 1 https://github.com/YiTaChen/cartridge-case-masking.git
cd cartridge-case-masking
```

### 3. Install the Python dependencies

From the repository root, create and activate the virtual environment, then install the pinned packages. [Dependency list](requirements.txt)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Use `python3.11` in the first command if that is your installed version. Confirm the environment and Node.js versions with `python --version` and `node --version`.

### 4. Start the app

```sh
python work/mm_next/app/serve.py --port 8766
```

Open the URL printed by the server and keep the terminal running while you use the app. If port 8766 is in use, choose another `--port` value. Press **Ctrl+C** in the server terminal to stop the app. To start it again from a new terminal, return to the repository folder, run `source .venv/bin/activate`, and launch the server again. [Default local URL](http://127.0.0.1:8766/)

After installing the dependencies on macOS, you can also run `./outputs/啟動跨圖種遮罩第二版.command` from the repository root. The launcher chooses an available port and opens Google Chrome.

On Linux or with a nonstandard Chrome installation, set `V12_CHROME_BINARY` to the Chrome or Chromium executable. If your executable is called `chromium`, use this command from the active virtual environment.

```sh
V12_CHROME_BINARY="$(command -v chromium)" python work/mm_next/app/serve.py --port 8766
```

### 5. Run your first analysis

1. Select **Upload a new file**. Under **Choose a built-in example**, choose **Assignment grayscale source image** and press **Run example** to analyze the image shown above.
2. In **Mask results**, toggle individual overlays under **Show masks**. Select **Download analysis results (ZIP)** to download the display image, masks, and diagnostics.
3. Enter a **Result name** and select **Save result** to revisit the analysis. Select **Save and edit** to save the result and open the mask editor in one step.
4. To reopen an analysis, go to **Saved results & editing**. Under **Saved analysis results**, choose the name from **Analysis result** and select **Open result**. Select **Edit masks** to make changes, then use **Save masks** to save them.

For your own input, choose a file or drop it into **Upload a file**. Analysis starts when the app identifies the type. If it needs your help, select a type from **Image type examples**. Paired reflectance requires both photos. To open the view shown above, go to **Browse existing files**, choose the **Assignment grayscale** group, and select **K030iK2**.

The server binds to loopback and processes scans locally. The workbench opens in English and dark mode on first use. The header offers Traditional Chinese, Canadian French, and light mode, and the browser remembers your preferences.

### Run from the command line

This example runs the Ames X3P route with Python and the bundled models. The output directory must be new or empty.

```sh
python work/mm_next/analyze_v2.py \
  work/mm_next/app/examples/ames-k030ik2.x3p \
  --mode ames_height --native-only --output result/ames-example
```

This writes `display.png`, `diagnostics.json`, and the available route-specific masks under `specialized/`. Omit `--native-only` to also run the grayscale pass and save its results under `gray/` along with the comparison files under `replay/`. Use the full pipeline for assignment grayscale and for height-colour images with an unrecognized palette. A recognized palette is decoded into relative heights for the primary prediction. The grayscale result remains available for comparison.

## Sample outputs

![Rotation comparisons with an original-orientation prediction, a rotated input, and a fresh prediction on that rotated input](docs/images/sample-outputs.png)

This figure records the earlier rotation benchmark. The specimen library displays the current models. Each row shows the prediction at the original orientation, the rotated input or its aligned display, and a fresh prediction at the labeled angle. Rotation Dice measures overlap between the two predictions after aligning their pixel grids. The 90° assignment grayscale example retains all four mask layers, with Dice scores from 98.0% to 99.8%. [Sample sources and reuse terms](docs/DATA_SOURCES.md)

The browser analysis ZIP includes `display.png`, `diagnostics.json`, `evaluation.json`, and the available binary PNG masks. It also includes `combined.png` when it fits the download size limit. Saving a browser result retains the original files and an `all-masks.png` overlay. The mask editor exports saved predictions or edits as COCO RLE with source-aligned PNG masks.

## Mask benchmark

Each cell shows **pass rate / mean Dice** on original images. A mask passes when its Dice overlap with the reference is at least 0.90. For example, assignment-grayscale drag passed on 49 of 115 positive images (42.6%), and its average overlap was 84.9%. Each image has equal weight. An empty prediction on a visible, fully outlined mark scores zero. A dash means there was no complete positive reference suitable for scoring that layer. **0%** means the layer was scored and no prediction reached the threshold.

The 11 analysis modes are grouped by source and lighting below. Each was evaluated with the indicated image type selected. Counts, reference sources and scores at higher precision are in the [per-layer benchmark CSV](docs/mask-benchmark.csv).

| Image type | Red · breech face | Green · aperture shear | Cyan · pin impression / ROI | Blue · drag | Purple · firing-pin shear |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assignment grayscale | 100.0% / 97.3% | 1.5% / 77.5% | 92.8% / 94.4% | 42.6% / 84.9% | — |
| Ames native height (X3P) | 84.8% / 93.0% | 0.0% / 69.9% | 100.0% / 96.1% | 33.8% / 83.3% | — |
| General native height (CSAFE X3P) | 95.5% / 93.4% | — | — | — | — |
| General native height (NIST X3P) | 50.0% / 92.4% | — | 90.9% / 94.1% | 0.0% / 5.8% | — |
| Ames grayscale relief | 78.8% / 92.0% | 0.0% / 69.3% | 100.0% / 95.7% | 22.5% / 84.3% | — |
| General grayscale relief (NIST) | 0.0% / 0.0% | — | 63.6% / 82.2% | 0.0% / 0.0% | — |
| False-colour height (known palette, Ames renders) | 5.6% / 63.5% | 0.0% / 1.6% | 0.0% / 66.8% | 0.0% / 7.6% | — |
| Reflectance photo, lighting unspecified | 96.0% / 96.2% | — | 88.0% / 94.9% | 0.0% / 0.0% | — |
| Reflectance photo, ring light | 100.0% / 97.2% | — | 100.0% / 96.5% | 0.0% / 4.8% | — |
| Reflectance photo, side light | 96.0% / 96.0% | — | 88.0% / 94.4% | 0.0% / 0.0% | — |
| Reflectance photos, matched ring + side | 96.0% / 96.0% | — | 88.0% / 94.4% | 0.0% / 0.0% | — |
| Simulation, single image | 100.0% / 97.3% | 42.1% / 87.4% | 72.7% / 91.5% | 21.1% / 76.3% | 42.9% / 82.9% |
| Simulation, single image (low-FP drag trial) | 100.0% / 97.3% | 42.1% / 87.4% | 72.7% / 91.5% | 0.0% / 59.6% | 42.9% / 82.9% |
| Simulation, six calibrated lights | 100.0% / 97.7% | 57.9% / 90.9% | 95.5% / 94.5% | 57.9% / 88.4% | 90.5% / 92.6% |

- **Scans and renders.** The Ames X3P and relief results use the models shipped in this repository. Red on those inputs measures the official analysis annulus. The general native-height red results cover 22 CSAFE blind-split cases and two held NIST Weller scans. For NIST, cyan and blue use complete AI-drawn reference contours on 22 and seven cases, respectively. The known-palette results use calibrated colour renders of 18 held Ames scans. The real NIST colour examples have no aligned whole-layer references.
- **Reflectance photos.** Red and cyan use Dundee’s expert coarse regions from 25 held firearms. Blue uses separately AI-reviewed visible drag traces in up to 80 photographs from 40 specimens. A side-light and ring-light pair counts as one input. An archive-wide check on 1,701 single photographs yielded 1,682/1,701 red and 1,587/1,687 cyan masks at or above the threshold.
- **Simulation.** All three modes use the same 24 new surfaces with exact generator masks. Each layer’s denominator counts the surfaces on which the mark is present. False positives on confirmed negatives, rotation or crop robustness, and automatic image-type detection require separate measurements.

## Method

1. **Identify the input.** Read X3P metadata or the six-light ZIP manifest when present. For a raster image, score local intensity, texture, shading, and colour across orientations. An uncertain raster can receive a second check that requires agreement from two cropped or contrast-normalized views. The false-colour fallback also checks for colour in the input. The browser offers manual route selection when the result remains uncertain.
2. **Locate the primer and estimate local marks.** On X3P height scans, exclude invalid measurements and sample outward from the primer centre to find a consistent annular boundary. The Ames routes use an annular region detector and learned fine-layer models. On Ames relief, a local texture model recovers short shear bands. General relief processing checks whether the dark center contains any measured surface before outlining the impression. On assignment grayscale scans, a polar U-Net follows firing-pin drag around the predicted impression. A separate texture model checks for local aperture shear along the surrounding wall. The program returns both masks in the original upload coordinates. Reflectance processing uses brightness and rim evidence for coarse regions and can align a matching ring-light image to the side-light image. For simulated surfaces, a U-Net uses grayscale texture from a single view or a height field reconstructed from the six supplied light directions. The six-light route retains its established photometric contour for the firing-pin impression.
3. **Compare the analysis branches.** The full pipeline runs a grayscale pass alongside the route-specific analysis. Where both provide usable masks, the fusion rules compare support layer by layer and record agreement or a review status. Assignment grayscale images and height displays with an unrecognized palette use the grayscale result. A recognized height palette uses the decoded relative-height result. Raw branch outputs remain available for inspection.
4. **Export aligned masks and direction.** Map the available layers back to the display grid after orientation and working-grid transforms. Each mask is a binary PNG on that grid. The preview uses stripes where layers overlap. When the impression and distal trace provide enough evidence, the preview draws a blue direction arrow from the proximal region toward the end of the trace.

| Overlay | Region or visible feature |
| --- | --- |
| Red | Breech-face impression, analysis annulus, or coarse face ROI, depending on the route |
| Green | Firing-pin aperture shear candidate |
| Purple | Firing-pin shear candidate, or a central-recess appearance cue marked for review on the assignment-style relief route |
| Light blue (cyan) | Firing-pin impression or route-specific region of interest |
| Blue | Firing-pin drag region |
| Dark blue arrow | Firing-pin drag direction when supported by the image |

Predictions can be compared with registered manual masks, edited in the browser, and exported as native binary PNGs or COCO RLE.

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

## License

The original workbench source code and documentation are available under the [MIT License](LICENSE). Bundled datasets, reference annotations, and third-party components retain their respective terms. [Data and third-party notices](docs/DATA_SOURCES.md)

## AI agent integration

An AI agent can start a local instance with the lifecycle CLI, submit scans one at a time through `/api/v1`, and save each result under a case name. It can retrieve individual mask layers, preview a correction before committing it, and download the original uploads, result ZIP, or COCO annotations. The CLI can stop the instance when the run is complete.

Revision checks protect newer edits from stale requests when a reviewer and an agent work on the same case. [AI agent guide and runnable example](AGENTS.md) · [OpenAPI specification](work/mm_next/app/mask-api-openapi.json)

> Clone this repository and follow `AGENTS.md`. Generate masks for the 9 mm images I provide, save each result, report the saved locations and layers that need review, and stop the workbench when finished.
