# Bike Omega

左側面から撮影した自転車ペダリング動画を対象に、赤いBBマーカと黄色の靴・ペダルマーカを追跡し、補正済みクランク角、角速度、ケイデンス、周期統計、品質管理用アーティファクトを算出します。

## セットアップ

Python 3.9 以上が必要です。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 角速度ピークの継続解析（通常の実行経路）

```bash
python src/peak_pipeline.py audit
python src/peak_pipeline.py tune
python src/peak_pipeline.py publish --render-full --accept-short-comparison
```

この3コマンドは、順に既存CSVと動画の整合性監査、変更前後の短区間比較、採用候補の全動画反映を行います。`tune` は既存の `outputs/tracking_data.csv` だけからピークを判定し、`outputs/peak_threshold_tuning/` に短区間の比較動画・波形・指標を保存します。追跡、BB/ペダル軌跡、角度、角速度は再計算しません。

全動画オーバーレイを実際に目視した後、確認状態を品質JSONとレポートへ確定します。

```bash
python src/peak_pipeline.py publish --visual-verification-complete
```

入力動画はワークスペース直下の `.mp4`、`.mov`、`.m4v`、`.avi` から選択し、ファイル名をハードコードしていません。CSV行数、frame、fps、時刻、周期ID、品質JSON、動画メタデータが一致しない場合、ピーク処理は書込み前に停止します。

ピーク判定は、周期内中央値、周期内分位点、周期の10〜90分位幅で正規化したprominence、周期比の最小候補間隔、開始/解除を分けたヒステリシスを併用します。全動画の単一絶対速度閾値は使いません。設定値と単位は `config.yaml` の `peak_detection` / `peak_visualization` にあります。

## 全追跡パイプライン（例外時のみ）

`src/main.py` は全フレームのHSV検出、追跡、角度、角速度、既存成果物を再生成する保守用経路です。有効な `tracking_data.csv` がある場合は、誤実行を避けるため通常起動を拒否します。必要成果物の破損、動画/CSVのframe・fps・時刻不一致など、`AGENTS.md` が認める具体的理由を `logs/loop-log.md` と `LOOP_STATUS.md` に先に記録した場合だけ、次を使います。

```bash
python src/main.py --force-full-recompute
```

検出、追跡、幾何、フィルタ、周期解析、品質管理の各パラメータはすべて `config.yaml` にあります。出力は `outputs/` に再生成され、元動画は変更しません。

## テスト

```bash
python -m unittest discover -s tests -v
```

テストでは、画像座標での角度方向、位相アンラップ、上限付き補間、欠損区間、楕円軸補正、完全周期の分割、重複フレーム除外に加え、低速/高速の適応ピーク、上昇区間、局所最大1フレーム、partial周期、重複ソースSG支持保護、transition周期、CSV非ピーク列の不変性、レポート追記の冪等性を確認します。

## データ規約

- 画像の x は右向き、画像の y は下向きです。
- 生角度は `atan2(-(y_pedal-y_bb), x_pedal-x_bb)` を使います。
- 主角度は、赤いBB原点を置き換えずに、BB相対ベクトルへ楕円軸変換を適用したものです。
- `crank_angle_rad_unwrapped`、`angular_velocity_rad_s_filtered`、`cadence_rpm` を主な補正済み信号として扱います。
- 生/直接、補間済み、平滑化済みのBB座標は別々のCSV列に保持します。
- `source_duplicate_frame`、`outlier`、`cycle_valid == False` を含む行は、下流の研究解析で明示的に扱ってください。
- `angular_velocity_peak_candidate` はprominence/間隔を通過した局所最大候補点、`angular_velocity_peak_rising` は赤い上昇区間、`angular_velocity_peak` は主ピーク1フレーム、`angular_velocity_peak_red` は上昇区間とピーク点の和集合です。
- `angular_velocity_peak_id` は関連する上昇区間とピークで同じ非負ID、通常時は `-1` です。ベースライン、開始閾値、解除閾値、prominence、ルックアヘッドもCSVに保持します。
- `cycle_valid == False` はピーク周期を自動除外する意味ではありません。重複ソース影響周期と速度遷移周期も監査対象としてピークを評価し、レジーム別に分けて報告します。

## 主な出力

- `outputs/marker_tracking_overlay.mp4`: 注釈付き全動画。
- `outputs/angular_velocity_peak_overlay.mp4`: 適応ベースライン、閾値、履歴グラフ、上昇区間、ピークID/時刻を表示した全動画。
- `outputs/angular_velocity_peak_timeseries.png`: ピーク対応波形、正規化波形、周期別赤表示率。
- `outputs/peak_threshold_tuning/`: 変更前後の短区間動画、比較波形、指標、確認区間。
- `outputs/marker_detection_preview/`: 通常フレームと異常選択フレームの注釈付き画像。
- `outputs/preview_manifest.csv`: 各プレビューフレームを選んだ理由。
- `outputs/tracking_data.csv`: フレーム単位の直接・補正済み追跡データ。
- `outputs/cycle_statistics.csv`: 完全周期の指標、レジーム、有効性、相関、RMSE。
- `outputs/quality_report.json`: 検出、連続性、幾何、速度、周期、完了判定の機械可読チェック。
- `outputs/final_report.md`: 前提、方法、Loop Engineering履歴、検証、制約。
- PNGプロットは、軌跡、角度、速度、ケイデンス、周期再現性、ヒストグラム、検出品質を要約します。

## 現在の入力に関する注意

現在のファイルは 30 fps、175.57 秒であり、想定の 240 fps、30 秒とは異なります。赤いBBマーカは靴によって周期的に隠れ、入力フレームのうち10枚は重複しています。これらの条件は出力で保持・明示しています。真値の角度エンコーダやカメラキャリブレーションはないため、絶対精度は主張しません。
