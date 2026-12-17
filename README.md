# ComfyUI H3 Native Production · V3

[單段多素材工作流](workflows/H3-V3-SP2-Pika-原尺寸多素材-15秒.json)

本社群插件適用於已有 MiniMax H3 Ref2VA 雙卡推理環境的使用者。模型、素材和 CUDA 環境需自行準備。

## 使用

1. 在 ComfyUI 匯入 JSON，上傳圖片 1，在右側修改單段腳本。預設 1920×1088，名義時長 15 秒，362 幀在 24 fps 下約為 15.08 秒。
2. total_seconds 為 0 時採用腳本時長，也可指定 5–15 整秒。單段可含多個鏡頭。
3. 輔助圖、影片、音訊預設停用。選中節點按 Ctrl+M 啟用並選擇檔案，在 references 宣告素材並在對應鏡頭引用。影片預設只取畫面，填寫 audio_reference 可使用內嵌音軌。
4. 圖片最多 9 張，影片與音訊各 3 份，合計最多 12 份。至少引用一張圖或一段影片。影片和音訊每份 2–15 秒，同類累計最多 15 秒。圖片及影片比例限 1:4 至 4:1。

原圖複製後校驗雜湊。圖片與影片保留空間解析度，右側及底部補邊對齊 32 像素。影片仍會取樣，音訊會轉換格式。高解析度多素材可能超出顯存。

## 部署條件

- Linux、兩張 CUDA GPU、ComfyUI、相容的 LightX2V Python 環境、torchrun、SageAttention 2、PyAV、FFmpeg 和 ffprobe。請將倉庫放在 custom_nodes 之外。
- SP2 Ulysses、BF16 文本編碼器、B20–49 混合 INT8 和原版 Ref2VA AdaLN。model_dir 需含 processor、text_encoder_bf16_full 及其他 H3 模型元件。
- 第一次採樣 15 步且不載入 LoRA。學習式潛空間放大 2 倍後使用 Pika H3 Flex Ref2VA 六步網格中的第 3 至 6 步。請準備 settings.example.json 對應的權重。

## 安裝

請在部署目錄之外執行以下指令。

```bash
git clone https://github.com/kuangrenaigc-stack/ComfyUI-H3-Native-Production.git
cd ComfyUI-H3-Native-Production
cp settings.example.json settings.local.json
# 編輯 settings.local.json，填入本機模型、venv、ComfyUI 及輸出目錄。
python3 tools/install.py --config settings.local.json --dry-run
python3 tools/install.py --config settings.local.json
```

`runtime_root`、`support_root` 和四個插件目錄必須不存在；安裝器拒絕覆蓋現有部署。它複製程式、替換路徑，並對現有模型及 venv 建立連結；不下載權重、不啟停服務。`settings.local.json` 已被 Git 忽略。

使用 runtime/production/two_pass.py 的 phase_config 生成 draft 和 final 配置。草稿使用 runtime/source/tools/cache_minimax_h3_adaln/ 原生快取工具，成片使用 runtime/production/pika/cache_export.py。兩套快取必須與模型和採樣網格匹配。

草稿和成片分別寫入 draft_dir 與 output_dir。將 ComfyUI 實際輸出目錄下的 H3-成片 指向 output_dir，重啟 ComfyUI 並匯入 workflows 內的 JSON。

公開版已進行 CPU 測試，尚未完成重定位後的雙卡出片驗證。

## 授權與來源

Apache-2.0 適用於本專案新寫的程式；第三方程式保留原授權，詳見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型權重不隨程式授權重新授權。
