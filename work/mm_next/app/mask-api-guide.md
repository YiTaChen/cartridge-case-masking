# 本機遮罩 API v1

先啟動專案網頁服務，使用終端機顯示的本機位址。下例使用 `http://127.0.0.1:8770`。若啟動器顯示其他連接埠，請替換範例位址。API 與網頁共用已儲存的測試與遮罩。所有圖片、操作和結果都留在本機，來源為目前執行的專案資料夾。

AI agent 可以用 `python work/mm_next/app/agent_app.py start` 啟動服務，從 JSON 讀取 `url`，再用同一個指令的 `status` 與 `stop` 查看和關閉該實例。完整安裝與免瀏覽器操作範例見 [AI agent 指南](../../../AGENTS.md)。`GET /api/v1/health` 可確認服務就緒，`GET /api/v1/inputs` 列出可用圖種、範例的下載連結與上傳限制。

## 盤點內建圖庫

`GET /api/v1/library/inventory` 從本機圖庫的索引和檔名統計每個視圖。可加上 `?pack=gray` 或 `?pack=cross`。這個唯讀查詢不會執行分析、解碼圖檔或讀取已儲存的使用者案件。

每列依 `pack`、`group`、`case`、`view`、`input` 分組。`layers` 是索引實際列出的圖層數。下列三組計數各自加總等於 `layers`，未出現的鍵代表 0。

- `current` 依索引的像素數區分 `nonempty` 和 `empty`。`unlisted` 是未列檔名，`missingFile` 是已列檔名但找不到檔案，`unknownPixels` 是有檔案但缺少有效像素數。
- `statuses` 優先保留索引的狀態碼。沒有狀態碼時，標題寫明未評估且沒有檔名的列歸入 `unassessed`，標題明列待複核的歸入 `review`，其餘列為 `unspecified`。
- `references` 只統計該列直接連結的參考，依來源文字分為 `manual`、`projected`、`synthetic`、`agent`、`other` 和 `unlisted`。不從同一輸入的其他視圖借用參考。

`inputMissing` 和 `missingReferences` 表示原圖或參考檔缺失。`declaredEmptyReferences`、`flaggedReferences`、`pendingReferences` 分別計算參考文字明列的確認空層、疑似誤標、待複核。這些標記可能來自仿真或歷史紀錄。預測為空、未評估或缺少參考都不能當成人工確認的空層。

## 比較單一圖庫視圖的遮罩

`GET /api/v1/library/overlap` 可從 `links.libraryOverlap` 取得。用圖庫清單的同一列指定 `pack`、`group`、`case`、`view`、`input`，各傳一次。找不到視圖時回傳 404，參數不完整、索引內圖層重複或檔名不安全時回傳 422。這個唯讀查詢只使用同一列的現行與直接參考 PNG。

```bash
mask_api='http://127.0.0.1:8770/api/v1'
query="$(curl --fail-with-body -sS "$mask_api/library/inventory?pack=cross" |
  jq -r '.views[0] | {pack,group,case,view,input} | to_entries | map(.key + "=" + (.value | @uri)) | join("&")')"
curl --fail-with-body -sS "$mask_api/library/overlap?$query" | jq '.layers[]'
```

每層的 `referenceSource` 表示參考來源，`currentStatus` 保留現行狀態。`currentFile` 和 `referenceFile` 分別標示已讀取（`ready`）、未列檔名（`unlisted`）、缺檔（`missingFile`）或檔案無效（`invalidFile`）。`currentGrid`、`referenceGrid` 為各 PNG 的寬高，`predictedPixels`、`referencePixels` 為各自的選取像素數。無法取得時回傳 `null`。

- `status=compared` 時，`common`、`predictedOnly`、`referenceOnly` 分別是兩邊重疊、僅現行選取、僅參考選取的像素數。`iou` 和 `dice` 以 PNG 格網重算，`reportedDice` 另列索引中有效的原始分數，兩者可能採用不同解析度。重疊程度本身無法判定哪一方標錯。
- `bothEmpty` 表示兩張遮罩皆空，三項像素數為 0，兩個重算分數為 `null`。僅一邊為空且另一邊有選取時，兩個分數皆為 0。
- `noPrediction`、`noReference`、`neither` 和 `differentShape` 表示無法讀取其中一張或兩張，或尺寸不同。三項重疊與差異像素數和兩個重算分數均為 `null`，不會自動縮放或從其他視圖借用參考。

## 快速定位測試或遮罩

```bash
mask_api='http://127.0.0.1:8770/api/v1'
curl --fail-with-body -sS "$mask_api"
curl --fail-with-body -sS "$mask_api/cases?collection=test" | jq '.cases[] | {name,id,revision}'
```

- `collection=test` 是「上傳測試」下的資料，位於 `result/<測試名稱>/`。
- `collection=mask` 是編輯器獨立儲存的遮罩。省略篩選時會同時列出兩類。
- 單筆記錄的 `width`、`height` 是編輯用的原尺寸格網。內容包含 `revision`、各圖層的預測、目前版本、人工調整狀態和資產連結。使用 `layers.<layer>.current` 判斷目前有無該層，圖檔位址在 `links.masks.<layer>`。
- 用清單回傳的 `id` 組路徑。名稱含空白或非 ASCII 字元時，對該路徑片段使用 URL 編碼。後續可使用回傳的連結。

```bash
mask_case_id='K299pF3'
mask_case_path="$(jq -nr --arg id "$mask_case_id" '$id|@uri')"
mask_case="$mask_api/cases/test/$mask_case_path"
curl --fail-with-body -sS "$mask_case" | jq '{name,width,height,revision,layers,links}'
```

## 只分割可見特徵

從 `GET /api/v1` 的 `links.visibleFeatures` 取得 `POST /api/v1/visible-features`。直接上傳一張 PNG、JPEG、BMP、TIFF 或 WebP，不加查詢參數。使用固定長度的 `application/octet-stream`，最多 35 MiB，短邊至少 32 像素，總像素數最多 16,000,000。請逐張傳送，遇到 `429` 時稍後重試。

```bash
curl --fail-with-body -sS -H 'Content-Type: application/octet-stream' \
  --data-binary @image.png "$mask_api/visible-features" > features.json
jq '.layers | map_values(.pixels)' features.json
```

回應的 `width` 和 `height` 是依 EXIF 方向轉正後的尺寸。`layers` 包含 `dark`（局部暗區）、`bright`（局部亮區）與 `texture`（密集紋理）。每層的 `pngBase64` 解碼後是同尺寸的 PNG，白色 255 表示選取區域，黑色 0 表示背景。`pixels` 是該層選取的像素數，可能為 0。這個端點只描述外觀，不判定成因，也不會建立草稿、儲存案件或修改原有遮罩。

## 自動判斷圖種

可先將原檔用 `application/octet-stream` 傳到 `POST /api/v1/detect`，讀取 `kind`、判斷理由、原尺寸與備選演算法。這一步只辨識圖種。若 `kind` 為 `null`，請從備選或已知的實際圖種手動指定。上傳至分析 API 時，省略 `kind` 或設成 `auto` 會使用相同判斷。配對照片請指定 `photo_pair`。

## 上傳新圖並保存

下例使用單張環光照片。側光可用 `light=side`，照明來源未知可用 `light=unknown`。上傳內容為原始檔案位元組，單檔上限 35 MiB。

```bash
mask_input='./K299pF3.png'
mask_name='K299pF3'
mask_upload_name="$(jq -nr --arg name "$(basename "$mask_input")" '$name|@uri')"
curl --fail-with-body -sS \
  -H 'Content-Type: application/octet-stream' \
  --data-binary "@$mask_input" \
  "$mask_api/analyze?kind=photo&light=ring&name=$mask_upload_name" \
  > mask-analysis.json

mask_test_token="$(jq -er '.testDraft' mask-analysis.json)"
jq -n --arg name "$mask_name" --arg token "$mask_test_token" '{name:$name,token:$token}' |
  curl --fail-with-body -sS -H 'Content-Type: application/json' \
    --data-binary @- "$mask_api/cases/test"
```

保存後可由 `cases/test/{id}` 或網頁「已儲存的測試」重開。同名且屬於不同測試時，API 回傳 409 並保留既有資料。若尚未儲存的暫存已過期，重新上傳即可取得新代號。

要開始編輯現有來源，可以對 `POST /api/v1/cases/import` 傳送 `{"source":"gray","viewId":"K299pF3"}`，或將來源設成 `external` 並提供外部檢視 ID。使用匯入回傳的連結，其中的 `?draft=...` 需留在暫存記錄的請求上。

## 讀取原圖與指定圖層

| 路徑，接在單筆記錄 URL 後 | PNG 內容 |
| --- | --- |
| `/image` | 供編輯的原尺寸對位圖 |
| `/overlay?version=current` | 目前的全部遮罩疊圖 |
| `/overlay?version=predicted` | 原始預測疊圖 |
| `/masks/{layer}?version=current` | 目前的單層二值遮罩 |
| `/masks/{layer}?version=predicted` | 原始預測的單層遮罩 |
| `/masks/{layer}?version=edited` | 人工調整的單層遮罩 |

未指定版本時，預設讀取 `current`。已保存的案例可用 `links.download` 下載 ZIP。對獨立遮罩下載，可加 `version=edited` 與 `split=train|valid|test|unassigned`。找不到指定圖層或該版本時回傳 404。查閱局部可加 `box=left,top,right,bottom`。例如 `box=16,24,144,152` 會回傳 128 × 128 的裁切圖。所有座標仍以完整影像格網表示，左上是 `(0,0)`，右和下邊界採不包含該座標的半開區間。若讀取裁切圖後選取一個位置，要加回裁切左上座標才能寫入完整圖。

對已儲存的測試，`originals` 列出原檔名稱、SHA-256 與原始位元組的下載 URL。`links.export` 可取得 COCO ZIP，可指定 `version=predicted|edited` 以及 `split=train|valid|test|unassigned`。`layers.<layer>.status` 會保留預測當時的圖層狀態，`edited` 則表示該層是否有人工調整。

```bash
curl --fail-with-body -sS --get "$mask_case/overlay" \
  --data-urlencode 'version=current' \
  --data-urlencode 'box=16,24,144,152' \
  -o mask-crop.png
```

| layer | 圖層 |
| --- | --- |
| `red` | 槍機端面壓痕、端面分析環帶或端面粗區，依模型而定 |
| `cyan` | 擊針壓痕或擊針粗區，依模型而定 |
| `green` | 擊針孔剪切痕 |
| `drag` | 擊針拖痕 |
| `purple` | 獨立擊針剪切痕 |

## 預覽後再提交

向 `POST {case}/operations` 提交目前 `revision` 和依序套用的操作陣列。可將一組相關操作放在同一請求，包含還原展開後最多 64 筆操作。範例座標只用於示範。

```bash
mask_revision="$(curl --fail-with-body -sS "$mask_case" | jq -er '.revision')"

jq -n --argjson rev "$mask_revision" '{
  revision:$rev,
  dryRun:true,
  operations:[
    {layer:"green",op:"add",shape:{type:"stroke",points:[[20,24],[40,32]],width:5}},
    {layer:"green",op:"remove",shape:{type:"circle",center:[25,27],radius:2}}
  ]
}' > mask-operations.json

curl --fail-with-body -sS -H 'Content-Type: application/json' \
  --data-binary @mask-operations.json "$mask_case/operations" | jq

jq '.preview="overlay"' mask-operations.json |
  curl --fail-with-body -sS -H 'Content-Type: application/json' \
    --data-binary @- "$mask_case/operations?box=12,16,48,42" \
    -o mask-preview.png
```

`dryRun:true` 只計算變更，回傳的 JSON 包含 `baseRevision`、`revision`、`committed` 和圖層統計。可用 `addedPixels`、`removedPixels` 和 `bbox` 檢查實際變更。當沒有淨變更時，`committed` 為 `false`。加入 `preview` 時，會改回傳 PNG。其值可為 `overlay` 或一個圖層代號。確認後把 `dryRun` 設為 `false` 送出同一組操作。若回傳 409，重新讀取該筆資料和版本，再以新狀態重做預覽。

```bash
jq '.dryRun=false | del(.preview)' mask-operations.json |
  curl --fail-with-body -sS -H 'Content-Type: application/json' \
    --data-binary @- "$mask_case/operations" | jq
```

| 幾何 | shape 內容 |
| --- | --- |
| 矩形 | `{"type":"rectangle","bounds":[left,top,right,bottom]}` |
| 圓形 | `{"type":"circle","center":[x,y],"radius":r}` |
| 筆刷線 | `{"type":"stroke","points":[[x,y],[x,y]],"width":n}` |
| 多邊形 | `{"type":"polygon","points":[[x,y],[x,y],[x,y]]}` |

`add` 合併區域，`remove` 擦除區域，`replace` 用新區域取代整層。這三種操作請提供一個 `shape` 或 `pngBase64`。矩形採相同的半開邊界，筆刷兩端為圓頭並沿圖界裁切。多邊形包含邊界。筆刷線和多邊形各最多 512 個點。用 `pngBase64` 可提供與原圖同尺寸的二值 PNG，欄位值為 Base64 本體。白色為選取像素，背景為黑色。用 `{"layer":"green","op":"reset"}` 可還原單層，用 `{"layer":"all","op":"reset"}` 可還原全部圖層。還原也是一次版本化寫入。

## 錯誤與結果

| HTTP 狀態 | 處理方式 |
| --- | --- |
| 404 | 確認檢體、圖層或版本。暫存過期時重新上傳或匯入。 |
| 409 | 更新讀取的版本再預覽，或用另一個測試名稱。 |
| 413 或 415 | 檢查上傳大小及 `Content-Type`。 |
| 422 | 檢查圖層、座標、請求格式與 PNG 尺寸。 |
| 429 | 等其他分析結束再重試。 |
| 504 | 分析超時。檢查服務日誌與 Chrome 安裝。 |

使用 `links.download` 取得 ZIP，測試原檔包含在 ZIP 內。完整疊圖使用 `links.overlay`。機器可讀規格位於 `GET /api/v1/openapi.json`。

## 實拍照片的共用邊界修正

單張與配對照片完成原有運算後，如果青色與紅色遮罩均已存在且互斥，會用原圖灰階檢查圓形內區與外區的共用邊界。照片配對完成後使用主圖的像素座標。僅在多方向出現一致的明暗變化時才調整。修正保留聯集，缺少或空白的遮罩維持原狀。影像分割不讀取人工圖層。

當共用邊界改變時，分析資料夾的 `diagnostics.json` 會有 `boundaryRefinement`。其中 `method` 為外圍邊緣 `enclosing_edge`、亮帶內緣 `broad_ridge` 或平坦區延伸 `flat_margin`。`radiusBefore` 和 `radiusAfter` 以原圖像素表示，`center` 為水平與垂直座標，`movedPixels` 為移交到相鄰區域的像素數。`angularSupport` 代表符合亮度差條件的取樣方向比例。原有信心值在邊界變動時清空。既有存檔和靜態圖庫不會被回寫。
