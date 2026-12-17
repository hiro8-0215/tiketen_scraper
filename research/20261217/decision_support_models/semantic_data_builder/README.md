# 全チケット用LLM意味データ生成

最新snapshotに存在する全説明文を、価格・status・sold_atを一切渡さず、Qwen 2.5
7BでModel15実績schemaの意味特徴へ変換します。出力はモデルコードではなく、
共有入力データとして `.\semantic_feature_data`
へ保存します。

既存Model15キャッシュは、Qwen15・schema一致・説明文SHA-256一致の場合だけ再利用します。
legacy・parse error・未登録説明文は再抽出対象です。100件ごとにatomic保存し、再実行時は
未処理hashから続行します。CUDA device 0へ固定し、CPU/disk offloadを拒否します。

Qwenには長いJSONを自由生成させず、同じ9項目を短い固定順序の整数配列として回答
させます。出力は決定的に列名付きschemaへ戻します。初回の形式解析に失敗した行だけ
強化プロンプトで一度再試行し、なお失敗した応答は `parse_failures.jsonl` に保存します。
既存の成功行は保持し、`parse_error`行だけを再実行します。

標準バッチサイズは8です。VRAM不足時は自動的に半減して同じbatchを再試行します。

```powershell
cd .\decision_support_models\semantic_data_builder
python preflight.py
python extract_semantic_json.py
python preflight.py
```

旧方式の実行を停止後に同じコマンドを実行する場合、`--reset`は付けないでください。
既存成功キャッシュを再利用し、失敗・未処理行だけを新方式で処理します。

## parse_errorだけを修復

通常抽出が終了した後、Antigravityの実行メニューから
`[意思決定] Step 1R: LLM parse_errorのみ修復（成功済み保持）` を実行します。
成功済み特徴は変更せず、保存済みの初回・再試行応答から安全に復旧できる
形式エラーだけを修復し、下流モデルと同じ1%品質ゲートを確認します。

通常抽出または全工程ランナーの実行中は、ファイル競合を避けるため起動を拒否します。
修復後は全工程一括実行を再度選択してください。`--reset`は不要です。

Codexは抽出を実行しません。`preflight.py` もモデルをロードせず、fit・生成を行いません。

## 2026-10-01 品質ゲート超過の再開

形式再試行だけに`compact_constraint.py`のtoken grammarを適用。7カテゴリーの有効範囲・項目順・コンマ・終了を制約し、FC初期/ランダムの冗長フラグは当選/配布コードから導出する。通常生成の成功行は変更しない。誤ったカテゴリーを正解にする保証ではなく、形式だけを確実にする対応。

生成終了時も対象日の実キャッシュから品質率を確認する。全説明にキャッシュがあるcomplete=trueと、parse-error率1%以下は別条件。`quality.py --data-dir <source> --data-dir <target>`で両日の品質を生成なしで確認できる。ローンチ25は価格推論の前にこの確認を行う。

今回の実行は、エラーのデバッガー実行を終了した後、`[25 3モデル検証][1 完全実行] 意味差分 → Model16価格 → 検証（再学習なし）`を再実行する。成功分は保存済みで、現在の失敗145件だけを日別に再処理する。`--reset`を使わず、Model16や3予測モデルを0から学習しない。修正時点では実Qwen再処理は未実行。[原因・検証結果](../../docs/semantic_quality_fix_20261001.md)。
