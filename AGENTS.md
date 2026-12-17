# Operate the workbench from an AI agent

> [!WARNING]
> **待獨立複查（2026-12-16，`3e23e33` 至 `55fc4f3`）**
>
> 專案負責人認為本次 AI agent 的表現太差，對其判讀、程式改動與驗證結果的可靠性有疑慮。後續接手者請獨立複查，勿將本輪結果視為已驗收。
>
> 請從原始輸入重現改動前後的結果，逐圖核對異常遮罩與人工標註。特別確認遮罩數量偏少的問題是否已解決，並將自動輸出、逐圖修訂候選及從仿真參考還原的遮罩分開評估。本次調整與評分使用同一批影像，仍需用獨立資料驗證。

Use the local API to analyze user-supplied 9 mm cartridge case images, review and correct masks, and save results without opening the web interface. Work only with inputs and output locations the user authorizes. Report the saved case IDs, paths, and any layers that need review.

## Install and start

Clone the public GitHub repository over HTTPS. Use Python 3.11 or 3.12, Node.js 22 or later, and Chrome or Chromium on macOS or Linux. Chrome runs headless when an analysis route needs it. See the [installation guide](README.md#installation-and-quick-start) for prerequisite installation and nonstandard Chrome executable paths.

```sh
git clone --depth 1 https://github.com/YiTaChen/cartridge-case-masking.git
cd cartridge-case-masking
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

Run all commands from the repository root. The lifecycle command starts a loopback server, selects an available port by default, and prints JSON. Use its `url` as the HTTP origin. Use the same `--state-dir` on every command when a run has its own state directory. `status` reports whether the server is running. `stop` shuts down the managed instance after all requests and saves have finished.

```sh
.venv/bin/python work/mm_next/app/agent_app.py start
.venv/bin/python work/mm_next/app/agent_app.py status
.venv/bin/python work/mm_next/app/agent_app.py stop
```

The default result store is `result/`, with a separate folder per saved case. The optional `start --test-store PATH` uses a different persistent directory. Runtime state and logs default to `.agent-run/`. Keep the result store when deleting per-run lifecycle state. Save each completed analysis promptly because drafts are held in memory and can expire or disappear when the app stops.

## Analyze and save a file

The example below uses a bundled X3P scan. Set `mask_input` to the user's file and `mask_kind` to `auto` or its known route for real work. Choose an available, stable case name and a user-approved ZIP destination. Run files sequentially and keep the result of each one. The temporary state gives this session its own managed server and the trap closes it when the command completes or fails.

```sh
(
  set -eu
  mask_input='work/mm_next/app/examples/ames-k030ik2.x3p'
  mask_kind='ames_height'
  mask_case_name='ames-agent-example'
  mask_output_zip='result/ames-agent-example.zip'
  mask_state="$(mktemp -d)"
  mask_lifecycle() {
    .venv/bin/python work/mm_next/app/agent_app.py "$1" --state-dir "$mask_state"
  }
  trap 'mask_lifecycle stop >&2' EXIT
  mask_app_json="$(mask_lifecycle start)"
  mask_url="$(printf '%s' "$mask_app_json" | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["url"])')"

  .venv/bin/python - "$mask_url" "$mask_input" "$mask_kind" "$mask_case_name" "$mask_output_zip" <<'PY'
import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

origin, input_path, kind, name, zip_path = sys.argv[1:]
source = Path(input_path)
destination = Path(zip_path)
if destination.exists():
    raise SystemExit(f"ZIP destination already exists: {destination}")


def request(path, data=None, content_type=None):
    headers = {"Content-Type": content_type} if content_type else {}
    try:
        with urlopen(Request(origin + path, data=data, headers=headers), timeout=210) as response:
            return response.read()
    except HTTPError as error:
        raise SystemExit(f"HTTP {error.code} for {path}: {error.read().decode(errors='replace')}")


api = json.loads(request("/api/v1"))
query = urlencode({"kind": kind, "name": source.name})
analysis = json.loads(request(f"{api['links']['analyze']}?{query}", source.read_bytes(), "application/octet-stream"))
save_body = json.dumps({"name": name, "token": analysis["testDraft"]}).encode()
saved = json.loads(request(analysis["links"]["saveTest"], save_body, "application/json"))
current = json.loads(request(saved["links"]["self"]))
archive = request(current["links"]["download"])
destination.parent.mkdir(parents=True, exist_ok=True)
with destination.open("xb") as file:
    file.write(archive)
print(json.dumps({"case": current, "analysisLayers": analysis["layers"], "zip": str(destination.resolve())}, indent=2))
PY
)
```

For automatic routing, omit `kind` or use `kind=auto`. On `422 type_uncertain`, read `detection` in the error body. Use a known route if the capture metadata or user identifies it. Otherwise report the ambiguous input for review. Use `light=ring`, `light=side`, or `light=unknown` for a single reflectance photo. For `kind=photo_pair`, send `struct.pack(">II", len(side), len(ring)) + side + ring`, where `side` and `ring` are bytes from two photos of the same case. Use `name` for the side-light filename and `partnerName` for the ring-light filename. The app accepts single-frame PNG, JPEG, TIFF, WebP, or BMP, native X3P, and a supported six-light ZIP. Read the current format and size limits from `GET /api/v1/inputs`.

## API map

Prefix routes in the table with `/api/v1`. GET responses are JSON unless the row specifies a binary asset. Send a fixed-length `application/octet-stream` body to detect or analyze an input and `application/json` for save, import, and edit requests. Use the returned `links` as absolute paths under the server's loopback origin. Keep their query parameters when adding `version` or `box`.

| Action | API | Result or request |
| --- | --- | --- |
| Confirm readiness | `GET /health` | JSON with `status` and `apiVersion`. |
| Discover routes, samples, and limits | `GET /inputs` | Supported routes, upload limit, and example input URLs. |
| Audit the built-in library | `GET /library/inventory` | Per-view counts from the local indexes and filenames. Optionally filter by `pack=gray` or `pack=cross`. Missing or empty predictions do not establish a reviewed negative. |
| Inspect API capabilities | `GET /` and `GET /openapi.json` | Link discovery and machine-readable contract. |
| Segment visible features only | `POST /visible-features` | Send one 2D raster as raw bytes without query parameters. Read `width`, `height`, and `layers.dark`, `layers.bright`, `layers.texture`. Each layer contains a binary PNG in `pngBase64` and its selected pixel count in `pixels`. This stateless call creates no draft or saved case. |
| Detect input type | `POST /detect` | Raw file bytes. Inspect `kind` and the reason when it is uncertain. |
| Run segmentation | `POST /analyze?kind=auto&name=sample.png` | Processing route, dimensions, per-layer results, `testDraft`, and links. |
| Save a new result | `POST /cases/test` | JSON `{"name":"sample","token":"<testDraft>"}`. Saves the original bytes and analysis as a named test. |
| List and reopen saved data | `GET /cases?collection=test` and `GET /cases/{collection}/{id}` | Read `revision`, dimensions, layer availability, and asset links. Use `collection=mask` for independent mask sets. |
| Import a built-in comparison case | `POST /cases/import` | Provide `source` (`gray` or `external`) and `viewId`. Use the returned draft links. |
| Retrieve an original upload | `GET /cases/test/{id}/originals/{index}` | Raw original file bytes. Use the zero-based URLs and SHA-256 hashes in `originals`. |
| Retrieve the aligned image or overlay | `GET /cases/{collection}/{id}/image` or `/overlay?version=current` under that case | PNG. The aligned display can differ from the original file format. |
| Retrieve a layer | `GET /cases/{collection}/{id}/masks/{layer}?version=current` | Binary PNG. Use `predicted` or `edited` to inspect those versions. |
| Preview, edit, or reset one or more masks | `POST /cases/{collection}/{id}/operations` | Send `revision` and `operations`, optionally `dryRun` and `preview`. |
| Download a saved result | `GET /cases/{collection}/{id}/download` | ZIP. A test ZIP includes its originals, masks, and overlay. |
| Export a saved test for annotation tools | `GET /cases/test/{id}/export?version=predicted&split=unassigned` | COCO RLE ZIP. Use `version=edited` for edits and `split=train`, `valid`, or `test` to choose the split. |

The lifecycle CLI uses the managed instance's private bearer token for `GET /app/status` and `POST /app/shutdown`. A shutdown request returns `202` while the app stops. Use the CLI to stop and check the instance without handling that token directly.

## Review and change a saved mask

1. Read the saved case and use `links.image`, `links.overlay`, and `links.masks` to inspect the image and relevant layers. Use `box=left,top,right,bottom` for a crop. Coordinates are in the full aligned display grid with the origin at the top left. The right and bottom crop bounds are exclusive.
2. Use `red`, `cyan`, `green`, `drag`, or `purple` as layer IDs. Check each layer's reported `status` when available and whether a current mask exists. A missing layer can mean the analysis found insufficient evidence or the route did not evaluate it. Use the layer report and image when deciding whether a correction is supported.
3. Send edits to `links.operations`. Start with `dryRun: true`, review the returned statistics, and submit the same operation batch with `dryRun: false` after checking the result. For a PNG preview, add `preview: "overlay"` or a layer ID to the dry run. Omit `preview` on the commit request. Only a commit with changes advances the revision.
4. Reopen the case to verify the revision and fetch the current edited mask and overlay. Export or download after committing the changes. Reuse the saved case link when the user asks for a later correction.

This is a schematic request. Use coordinates from the inspected image and the current `revision` in a real request.

```json
{
  "revision": 0,
  "dryRun": true,
  "operations": [
    {"layer": "green", "op": "add", "shape": {"type": "stroke", "points": [[20, 24], [40, 32]], "width": 5}},
    {"layer": "green", "op": "remove", "shape": {"type": "circle", "center": [25, 27], "radius": 2}}
  ]
}
```

`add`, `remove`, and `replace` accept a `shape` or a full-size binary PNG sent as `pngBase64`. `reset` restores a single layer to its prediction. `{"layer":"all","op":"reset"}` restores all layers. See the [mask API guide](work/mm_next/app/mask-api-guide.md) for shape parameters and version behavior.

On `409 revision_conflict`, reload the case and preview the intended edit again before committing. On `409 name_conflict`, inspect the existing case and its original-file hashes. Reopen that case if it is the intended result, or choose a new name for a distinct input. On `404` for an expired draft, rerun the analysis or import before saving. On `429`, wait before retrying and keep uploads sequential. Validate the saved case and downloaded outputs before reporting completion, then stop the instance started for the task.
