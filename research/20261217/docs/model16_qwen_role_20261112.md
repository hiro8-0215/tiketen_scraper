# 卒論4.2.2とModel16のQwen利用範囲の照合

確認日: 2026-11-12。添付原稿・コード・評価JSON・保存モデルを読取り照合。原稿やモデルの変更、学習は行っていない。

## 結論

`qwen_used: false`を「Qwen由来の情報を一切使っていない」と解釈するのは不正確。Model16ではQwenの価格推定器・価格OOFを採用せず、価格ラベルを与えずに抽出したJSON意味特徴は入力に使っている。

添付の4.2.2はQwenを対数売却価格でLoRA追加学習し、その価格推定値をBERTベクトル等とまとめてLightGBMへ渡す構成である。Model16の結果を掲載するなら、この説明は修正が必要。ただしQwenの記述自体を削除する必要はない。

## 確認した根拠

- 添付 旧版の卒論原稿、4.2.2はPDF7–9ページ。8ページ「Qwenの追加学習」、9ページのLoRA・特徴量統合・LightGBM学習を全文抽出し、8–9ページを画像で確認。
- `hybrid_AI_model16/README.md`: Qwen価格推定/OOFは不使用、価格を与えず抽出したJSON意味特徴は使用、と明記。
- `hybrid_AI_model16/train_model16.py`: 4回帰候補（LightGBM対数MAE/非対数MAPE、CatBoost、BERT-Ridge）を学習。`qwen_used: false`を出力し、Qwen価格推定器は候補に含めない。
- `hybrid_AI_model16/data_loader.py`からModel15の前処理を通し、`hybrid_AI_model15/data_loader.py::merge_semantic_features`で意味特徴を説明文の完全一致により結合。`price_estimate`/`semantic_price_estimate`は明示除外。
- `hybrid_AI_model15/1_extract_semantic_json.py`: Qwenへ説明文からの意味抽出を指示し、価格推定を禁止。座席・列・当選経路・名義・本人確認・配布方式・見切れ等をJSONへ正規化する。
- 保存済み`hybrid_AI_model16/artifacts/model16.joblib`の採用列に意味特徴（数値4、カテゴリ8）が存在。LightGBMではOne-Hot等変換後の意味特徴40列でgain>0、CatBoostでは12列で重要度>0。特徴名だけが残り実質未使用だったわけではない。ただし、この重要度だけで意味抽出の精度向上量を証明するものではない。
- `hybrid_AI_model16/artifacts/evaluation_model16.json`と保存モデルの最終重みは、LightGBM対数MAE 0.6015414782、CatBoost 0.3984585218、他2候補0。BERT-Ridgeは比較候補には含めたが採用重み0。

## 論文での整理

現在の採用構成を説明するなら、例えば以下のように記述する。

> Qwenを用いて出品説明文から座席条件、名義、本人確認および受渡条件等をJSON形式の意味特徴として抽出した。Qwen自体による価格推定値は使用せず、抽出特徴を表形式特徴量と統合し、LightGBMおよびCatBoostの予測値を固定重みで統合して価格を算出した。

価格を教師にしたQwen追加学習は、実施済みの過去モデルの比較実験として説明することはできる。ただし、Model16の採用構成としては書かない。4.2.1のQwen採用理由、BERTの役割、CatBoostの追加、4.2.2の最終統合・目的関数・検証方式も掲載世代と合わせる必要がある。

未確認: 4.2.2を過去モデルの開発経緯として残すか、採用Model16だけの説明へ差し替えるかという論文構成の選択。現在の原稿・モデルは未変更。

再確認条件: 掲載する評価JSON・Model16重み・採用世代が変わった場合は、各役割・重みを再照合する。
