# 9 mm 跨圖種遮罩第二版

## 本機啟動

在 Mac 開啟 `啟動跨圖種遮罩第二版.command`。程式會在可用的本機連接埠啟動並開啟 Chrome。在啟動視窗按 Control+C 停止服務。

工作區有三個入口。

- 「檢視既有檔案」可依資料群組和檢體選取樣本，也可以用檢體編號搜尋。
- 「上傳新檔」可處理自己的原檔或重跑隨附範例。完成分析後可下載、儲存結果，或按「儲存並編輯」開啟遮罩編輯器。
- 「已儲存與編輯」集中顯示已儲存的分析結果和遮罩，可重新開啟檢視、下載或繼續編輯。

圖庫與分析結果皆並排顯示原圖、人工標記和程式預測。

「顯示遮罩」預設全選，勾選會同步更新人工與預測兩欄。顏色對應核取方塊旁的色塊，斜紋表示同一欄內的遮罩重疊。缺少某層人工標記時，中欄會註明缺層，右欄仍顯示該層的預測。取消全選可看底圖。前版預測、仿真真值和其他分析方法可在下方展開查看。

模型從影像獨立產生預測。「只看未標但有預測」可篩出缺少同圖、同區域定義人工標記的預測。上傳檔案以內容雜湊與已知輸入配對。Ames 人工端面環帶僅對照環帶預測，實拍照片的 Dundee 人工紅、青圖層標示為粗區域（ROI）。

從可攜資料夾啟動需 Python 3.11 或 3.12、Google Chrome 與 Node.js 22 以上。資料夾解壓後保留 `work/` 和 `outputs/` 的相對結構：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r work/multimodal/requirements.txt
.venv/bin/python work/mm_next/app/serve.py --port 8766
```

開啟程式印出的網址。服務僅綁定本機。影像在本機分析，結果 ZIP 下載連結在服務關閉後失效。Node.js 和 Chrome 執行隨附的灰階模型。

作業灰階的綠層可保留被多處缺口分開、且具有一致方向紋理的候選區域。後續沿有影像支持的孔壁延伸時，相鄰區域可能連接。診斷中的 `segments` 和 `span` 記錄延伸前的紋理區段與角向覆蓋。K299pF3 用於這項修正的回歸測試。

## 上傳與分析結果

右上角可切換繁體中文、English 或 Français（加拿大），也能切換深色模式。首次開啟使用繁體中文與淺色外觀，瀏覽器會記住後續選擇。切換時可以繼續使用已選的檔案、檢體與編輯中的遮罩。

開啟「上傳新檔」，把原檔拖進虛線框，或點選同一個框來選檔。預設會檢查檔案內容並自動開始分析。X3P 與六光 ZIP 按其結構辨識，單張影像比較多個方向的局部紋理、明暗及色彩。灰階浮雕候選分數接近時，系統會再核對坡面明暗、背景與局部紋理。若仍不確定，程式會比對局部裁切或調整對比的副本，至少兩個視圖支持同一候選才會採用。證據不足時，網頁會等你選擇圖種再分析。也可以保留已選原檔，直接從下拉選單改用其他圖種。環光與側光配對需要選擇配對圖種，兩張照片到齊後就會開始分析。結果名稱預設是原始檔名去掉副檔名，例如 `K299pF3`，可在網頁欄位直接修改。可在儲存前下載結果，或按「儲存結果」留待日後檢視。同名結果會提醒更改名稱。

每筆儲存的分析結果位於專案根目錄的 `result/<檢體名稱>/`。資料夾包含原始上傳檔案、原尺寸顯示圖、各個有輸出的二值遮罩、完整彩色疊圖，以及重開使用的結果紀錄。同枚環光與側光的分析會保存兩份輸入。可以從「已儲存與編輯」重開結果、下載整組 ZIP、調整遮罩或還原預測。儲存調整時會更新目前的逐層遮罩和完整疊圖。

自動判定拿不準時，選擇區會顯示各圖種的縮圖和名稱，有建議的圖種會排在前面。也可以從分析設定的「圖種範例」隨時打開。X3P 要依原始量測檔格式選擇，配對照片與六光 ZIP 的縮圖會示範同一檢體的多張輸入。

上傳前可以任意旋轉影像。分析會依影像中的方向證據或全周多角度推論產生遮罩，再映射回上傳時的像素座標。旋轉後若痕跡被裁出畫面，或影像無法支持拖痕方向，該層可能需要複核。六光 ZIP 的影像必須共用同一格網。若在外部工具旋轉整組影像，`lighting.json` 的方向向量也需轉到新的影像座標系。

勾選藍色拖痕時，程式會在預測疊圖上以深藍色圓圈標示擊針壓痕中心，並以箭頭指向可辨識的拖痕末端。儲存和下載分析結果時可查看完整疊圖。調整遮罩後儲存會依目前的青色與藍色區域重算方向。

一般灰階浮雕中，若可見高紋理端面和較暗凹區的連續邊界，程式可依作業示例呈現紅色端面、淺藍延伸區與深藍方向箭頭。綠色孔緣和紫色中央外觀保留待複核。若單張影像初判為仿真，分類器也會比對以不同光源重渲染的實測表面外觀。這項比對選擇分析路徑，影像的來源仍需依原始檔確認。原生 X3P 可依量測格網與儀器資訊判定。

## 調整與儲存遮罩

分析完成後按「儲存並編輯」，系統會先儲存這筆結果，再開啟遮罩編輯器。有原尺寸預測的圖庫檢體也可從比較頁開啟遮罩編輯器。先選圖層，再用筆刷增加或用橡皮擦擦掉遮罩。大小以原圖像素計算，可切換適合視窗、原尺寸與 200% 顯示。沒有預測的圖層可直接畫入。

在編輯器按「儲存遮罩」會把修改存回來源。上傳結果使用 `result/`，圖庫檢體使用 `outputs/已儲存遮罩/`。兩者都可從「已儲存與編輯」重開，並用「查看原始預測」對照。還原單層後按儲存套用，還原全部會在確認後移除已儲存的調整。

已儲存的分析結果與遮罩組都能匯出 COCO。「下載預測 COCO ZIP」和「下載調整後 COCO ZIP」各自包含對位影像、`_annotations.coco.json` 與原尺寸二值 PNG。目錄沿用 `content/masking_catridge-2/<分組>/`。匯出預設為未分組（`unassigned`），可選 `train`、`valid` 或 `test`。[公開標註包](https://github.com/jinoAlgon/Cartridge-Case-Image-Analysis-Project/blob/main/masking_catridge-2.zip)

COCO 使用 RLE 保留單像素邊緣與內部孔洞，紫色獨立擊針剪切痕使用增補類別 5。使用 Detectron2 訓練時，RLE 要以 bitmask 模式讀取。僅支援多邊形的既有轉換工具可改用附帶的二值 PNG。[Detectron2 資料集格式](https://github.com/facebookresearch/detectron2/blob/main/docs/tutorials/datasets.md)

## 選擇路由

| 網頁圖種 | CLI 模式 | 主要輸出 |
| --- | --- | --- |
| 原生 X3P · 通用 | `height` | 通用高度及局部候選 |
| Ames 樣式原生 X3P | `ames_height` | 新版端面分析環帶，已發布的 Ames 局部模型或既有候選 |
| 一般灰階浮雕 | `relief_gray` | 既有外觀線索 |
| Ames 樣式灰階浮雕 | `ames_relief` | 新版浮雕端面分析環帶，已發布的 Ames 局部模型或既有候選 |
| 作業灰階圖 | `assignment_gray` | 既有作業灰階模型 |
| 高度偽彩顯示圖 | `height_palette` | 可看灰階分支，專用高度未評估 |
| 反射顯微實拍單張 | `photo` | 照片端面與擊針區粗 ROI |
| 同枚環側光實拍 | `photo_pair` | 輸出在側光格網，配準證據不足時用單張側光 |
| 仿真單張／六光 ZIP | `synthetic_single`／`synthetic_multilight` | 受控仿真輪廓 |
| 仿真單張 · 低誤報藍色（試驗） | `synthetic_single_low_fp` | 輸入單張仿真灰階，專用藍色遮罩使用試驗方法 |

端面分析環帶、照片粗區域與局部工具痕跡分開標示。未評估、待複核、候選及灰階分支的狀態保存在下載 ZIP。所有可用二元遮罩以與顯示影像相同座標的 PNG 匯出。照片套用相機 EXIF 方向後保留解析度，X3P 無效格點另外保存。輸出還包含顯示影像、灰階輸入及本次路由診斷。

兩個 Ames 路徑的「紅色定義」預設為官方端面分析環帶。改用「局部槍機端面 · 研究候選」時，紅色改依同枚 JPEG 人工局部紅學習出的模型。資料有 23 枚訓練、8 枚開發，保留組僅 1 枚可評陽性。局部選項的診斷會保存該限制，青、綠、藍及紫的處理保持各自既有資料範圍。

選擇 Ames 綠色層時會提示需要複核的近整圈候選。程式使用同格青色主要連通區中心，計算有足夠有效像素的 5° 扇區。覆蓋至少 315°、可評至少 330° 且最大空段不超過 45° 才出現提示。超出可評範圍的情況會保存理由，提示只描述幾何，不影響任何輸出值。

選擇「仿真單張 · 低誤報藍色（試驗）」會顯示獨立仿真盲測的 80 枚陽性、20 枚陰性結果。專用藍色陽性平均 Dice 為 65.30%，陰性達 8 像素的誤報由原單張的 15 枚降到 5 枚。其餘圖種專用遮罩與獨立灰階沿用原單張路由。融合使用原有規則及本次所選的專用藍罩。ZIP 可另檢視原單張的 `primary-specialized/drag.png`。這個試驗限受控仿真的單張 C 灰階。原單張模式仍是仿真分支的預設。

## 命令列與範例

```sh
.venv/bin/python work/mm_next/analyze_v2.py work/mm_next/app/examples/ames-k030ik2.x3p \
  --mode ames_height --output result-ames
.venv/bin/python work/mm_next/analyze_v2.py work/mm_next/app/examples/ames-k030ik2.png \
  --mode ames_relief --output result-relief
.venv/bin/python work/mm_next/analyze_v2.py work/mm_next/app/examples/cwrbf0005.png \
  --mode photo --illumination ring --output result-photo
.venv/bin/python work/mm_next/analyze_v2.py work/mm_next/app/examples/cwsbf0005.png \
  --mode photo_pair --partner work/mm_next/app/examples/cwrbf0005.png --output result-pair
.venv/bin/python work/mm_next/analyze_v2.py work/mm_next/app/examples/synx-9000-six.zip \
  --mode synthetic_multilight --output result-six
.venv/bin/python work/mm_next/analyze_v2.py work/mm_next/app/examples/single-53011.png \
  --mode synthetic_single_low_fp --output result-single-blue
```

加上 `--native-only` 只執行圖種專用方法，可省去 Node.js 及 Chrome。完整 CLI 結果的 `specialized/`、`gray/`、`replay/blends/user-sample/` 分別保存圖種專用、原尺寸灰階和融合 PNG。灰階模型自身格網的稽核圖在 `replay/predictions/`。未知且無專用遮罩的層不匯出專用或融合空罩。輸出路徑須新建或為空。原檔以唯讀模式使用。若指定 `--domain`，必須和 `--mode` 一致。

在 `--mode ames_height` 或 `--mode ames_relief` 加上 `--ames-red local` 可選獨立局部紅候選。網頁與 HTTP API 用相同設定，API 參數為 `red=local`。

六光 ZIP 包含單一 `lighting.json` 及其中列出的六張同格網影像。檔案可以放在同一層資料夾中。標定檔欄位為 `views`、`light_directions`、`ambient`，以及選填的 `display_index`（0–5）。`views` 是六個相對檔名，`light_directions` 是依相同順序的六個三維光向量。這個路由使用已配準的仿真圖。相同尺寸是必要條件，同尺寸本身無法確認影像是否配準。

### 本機 HTTP API

給 Agent 的遮罩修改介面是 `/api/v1`。可列出原尺寸檢體、讀取原圖與遮罩、用座標新增或擦除區域，以及在確認後將同一批操作儲存到網頁使用的結果。用 `GET /api/v1/guide` 讀操作範例，或用 `GET /api/v1/openapi.json` 取得規格。


`POST /analyze?kind=<模式>&light=<unknown|ring|side>`。除照片組以外，請直接送單一影像、X3P 或 ZIP 的位元組，標頭使用 `Content-Type: application/octet-stream`。照片組使用 8 位元組標頭，每 4 位元組為大端序 unsigned 整數，依序為側光與環光檔案長度，後接側光及環光檔案內容。回傳 JSON 內有原生尺寸、各層預覽、狀態與 `download`，用 GET 下載此次輸出的 ZIP。API 和網頁共用模型與座標流程。

## 可攜執行檔案

- `work/mm_next/analyze_v2.py`，`work/mm_next/app/{serve.py,inputs.py,quality.py,index.html,style.css,viewer.js}`。隨附範例用 `work/mm_next/app/examples/`，無該目錄時仍可上傳。範例來源及 SHA-256 在目錄的 `catalog.json`。
- `work/mm_next/ames/{predictor.py,x3p_io.py,route.py,models/}`，包含名義方向和多光模型及如有啟用的路由權重。
- `work/mm_next/photo/{photo_cyan.py,photo_model.py,corrections.py,geometry.py,v1_photo.py,calibration.json,paired.py}`。實拍青色遮罩會在多個方向搜尋中央暗區轉入外側亮帶的起點。內緣證據足夠時會重新估計中心與半徑。診斷欄位 `cyan_inner_rim` 記錄是否採用了這項修正。
- `work/mm_next/synthetic/{__init__.py,synthetic.py,contour.py,models/}`，已凍結的每個模型 `.npz` 及相應輪廓設定。若六光新版使用密集模型，另收 `work/mm_next/synthetic/dense/{runtime.py,model.pt,freeze.json,deployment.json}`。保留下面的前版浮雕模型供仿真分支重用。
- 單張低誤報藍色試驗需要 `work/mm_next/synthetic/single_local/{__init__.py,runtime.py,prior_fields.py,model.pt,inference.json,app_trial.json}`。
- 若發行核准 Ames 局部痕跡，保留 `work/mm_next/paired/{fine.py,polar.py,atlas.py,surface_vote.py,release.json}` 及 `models/` 的全部 `.pt`、`.npz`、`.json`，包含極座標、圖譜與多光高度候選的配方。綠色專層另需 `work/mm_next/green_local/{deploy.py,texture_features.py,*_texture.npz}`。只有每個圖種在 `release.json` 列明的色層才套用新候選。完成模型後執行 `python3 work/mm_next/app/portable_files.py` 可印出當前清單。
- 可選的局部紅研究模式需 `work/mm_next/red_local/{model.py,freeze.json,height-weights.npz,relief-weights.npz}` 及既有的 `work/mm_next/paired/fine.py`。
- 原版 `work/multimodal/{baseline/,contract/,height/,requirements.txt,calibrated_fusion.json}`，以及 `work/multimodal/relief/{relief.py,evidence.py,pixel_fit.py,models/{ames.pt,pixel_single.npz,pixel_multi.npz}}`。
- 既有灰階 `outputs/9mm_灰階模型試驗比較.html`，其旁的 `outputs/9mm_灰階模型_本機執行/`，以及 `work/gray_uplift/web/{gray-preprocess.js,gray-runtime.js}`、`work/green_texture/processor.js`、`work/physical_review/browser/{chrome.js,bridge.js}`。
- 啟動檔 `啟動跨圖種遮罩第二版.command` 置於解壓根目錄或 `outputs/`。範例 X3P 及衍生浮雕來自 Iowa State／CSAFE，CC BY 4.0。原始反射照片來自 NIST Cary Persistence。仿真範例為本專案生成。執行範例不讀人工遮罩。[Iowa State Ames I](https://doi.org/10.25380/iastate.23837100) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [NIST Cary Persistence](https://tsapps.nist.gov/NRBTD/Studies/Studies/Details/abffbbda-497e-45d2-9b61-f82140ec620a)
