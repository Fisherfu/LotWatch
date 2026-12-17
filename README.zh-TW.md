# LotWatch

[English](README.md)

以設定檔驅動的製造批次監控：穩健 SPC 管制界限、良率界限、告警初步排查、事後驗證，並用已知原因的異常評估整套系統。

**所有資料都是模擬的**：示範產線、料號與站別皆為虛構；Tennessee Eastman Process 資料是公開的模擬基準資料集（[來源與授權](docs/data/TEP.md)）。

```bash
pip install -e ".[dev]"
pytest
lotwatch run        # 每條產線跑一輪（dry run）
lotwatch evaluate   # 用埋入的異常評分
lotwatch serve      # 看板 http://127.0.0.1:8000
lotwatch tep-evaluate   # 第一次執行會下載約 0.9 GB 的 TEP 資料，再評分
```

## 評估結果（DEMO-A，30 個亂數種子）

| 管制界限 | 異常偵測率 | 無異常產線的誤報率（每筆量測） |
|---|---|---|
| 分料號 | 100% | 1.67% |
| 全部料號混算（對照組） | 23% | 0.55% |

機台緩慢磨耗在第一張被標批次時，只有 3% 能判對原因；累積整則告警的批次後為 100%。

**解讀限制：** 埋入的異常偏大（3.5 到 5 個標準差）且互不重疊，100% 只代表題目簡單，不代表真實工廠的表現。兩條示範產線的 42 則製程告警中有 22 則是誤報，這是最主要的待解問題。

## Tennessee Eastman Process

同一套 Nelson 規則套用到 TEP（Rieth et al. 2017，每種故障 500 個測試 run、52 個變數、每 3 分鐘一點、故障從第 161 點開始）。管制界限只用無故障訓練資料估計；任一變數觸發規則即算一次警報。

| 規則 | 無故障測試資料的誤報率（每點） |
|---|---|
| 1, 2, 5 | 99.3% |
| 只用規則 1 | 11.9% |

![自相關變數幾乎一直觸發規則 2，無自相關的變數幾乎不會](docs/tep_false_alarms.png)

![各故障的偵測率與誤報率對照](docs/tep_detection.png)

- 預設規則幾乎每一點都誤報，所以偵測率接近 100% 沒有意義。TEP 變數有自相關（lag-1 自相關中位數 0.56，最高 1.00），光規則 2 就誤報 99.1%。
- 只用規則 1 時，故障 3、9、15 的偵測率約等於誤報率，等於沒偵測到。
- 各故障的完整數字請見[英文版](README.md#tennessee-eastman-process)。

架構、限制與後續規劃請見[英文版](README.md)。

## 授權

程式碼採 MIT 授權，見 [LICENSE](LICENSE)。本專案不附 Tennessee Eastman 資料；該資料以公有領域條款釋出，見 [docs/data/TEP.md](docs/data/TEP.md)。
