# 旧CSV・Drive分割・Git gzipの読込互換対応

2026-11-07追記: [11/4不整合の原因を確定](backup_root_cause_20261107.md)。新CSV＋前回manifestの残留であり、CSV本体全13件はGit最終版に一致。その後、ユーザー依頼により確定Gitから[別入力へのデータ・証拠復旧を完了](data_11_4_recovery_20261107.md)。以下の「残る制約」は11/6当時の記録を含む。送信方式は未変更。

確認・修正日: 2026-11-06 JST。手動マスタ更新、価格モデルのデータ準備/追加評価、需要・代替・買い時の学習/検証に対する入力形式の互換修正。重み・特徴量定義・学習量・ハイパーパラメータ・売却ラベルの条件は変更していない。

## GitHubで確認した変更

対象は `hiro8-0215/tiketen_scraper`、確認時mainは [e59d3a4](https://github.com/hiro8-0215/tiketen_scraper/commit/e59d3a4daaf7aa87e083a4ac3381eadd7732bacd)。rootのoriginは別リポジトリなので操作していない。GitHubコネクタでコード/履歴を読取り、ローカルのスクレイピング・アップロード設定を上書きせず、読込側に必要な互換処理を実装した。

- [6253a783](https://github.com/hiro8-0215/tiketen_scraper/commit/6253a783862d32d64befb605d835dc4a6f74700b): Drive送信の35MiB上限に対し、ヘッダー込み30MiB以下のCSV partと全体manifestを導入。引用符内改行を含むレコードを分断しない。現在もv1 manifestの列定義は同じ。
- [803fc406](https://github.com/hiro8-0215/tiketen_scraper/commit/803fc4062d81dd1d3c75319c4704d45d46231474): Git保存時の50MiB以上のCSVを `.csv.gz` へ変更。Git上の95MiB安全上限、疎チェックアウト、公開クエリの重複抑制も導入。Drive送信前にgzipを展開するため、Drive形式自体は従来のCSV/part/manifest。
- [保存・分割仕様](https://github.com/hiro8-0215/tiketen_scraper/blob/e59d3a4daaf7aa87e083a4ac3381eadd7732bacd/docs/drive_large_csv_backups.md)と [Apps Script運用](https://github.com/hiro8-0215/tiketen_scraper/blob/e59d3a4daaf7aa87e083a4ac3381eadd7732bacd/google_drive_apps_script/README.md)も確認。変更ログは旧日別名と連番名の両形式があり、連番1000以上もあり得る。

通常シェルの外部接続はこのターンでは失敗したため、認証済みGitHubコネクタで読取した。スクレイピング本体・Drive送信の実動作は今回の検証範囲に含めない。

## 共通の読込契約

`snapshot_storage.py` を入口にし、元CSV名に戻してから各モデルの既存ローダーへ渡す。

| 入力形式 | 動作 |
|---|---|
| 旧 `artist_master.csv` のみ | 従来どおり読む。manifestがない版に同版証拠があるとは主張しない |
| Drive全体manifest＋通常CSV/part | manifestを正本としてヘッダー/順序/サイズ/行数/全SHAを検証後、全体を一時領域で復元 |
| 初期のアーティスト別manifest＋part | 同じ検証を全アーティストで完了してから出力を公開 |
| Gitの `artist_master.csv.gz` | gzip CRC/終端を検証し元バイト列へ展開。元フォルダには書かない |
| 同名CSVとgzipが両方存在 | 内容が一致する場合だけ1回読む。不一致は停止 |

Drive版ではmanifestが参照しない古いpart/旧通常CSVを入力に混ぜない。manifestのないpartは従来どおり拒否する。manifest自体をアーティストとして登録せず、part名から新アーティストIDを生成しない。

全形式の復元は一時領域へ行い、全体検証が成功してから出力へ反映する。失敗時に一部アーティストだけ既存出力へ置き換える処理をなくした。通常CSVは不要なコピーを作らない。復元処理が使った一時データはcontext終了時に削除する。

## 接続した入口

- `update_masters.py`: 明示 `--data-dir` と変更なし `--check` を追加。全CSVが読み込めた後にだけ手動マスタの不足キーを追記。既入力値は保持。
- `hybrid_AI_model15/data_loader.py`: Model16が再利用する読み込み関数にだけ共通形式を接続。Model13由来のクレンジング、特徴処理や学習方式は変更しない。Model16の履歴入力/追加評価もこのローダーを通る。
- 需要/代替/意味抽出のローダー、pipeline snapshot監査/対象ID/再開fingerprintも接続。買い時は需要・代替のOOF受渡し経由で形式に依存しない。
- `future_validation/snapshot_inputs.py`: 原本名・ID・空のヘッダーのみmasterを保持。import済み証拠は復元後のCSVバイトSHAと照合し、UTC→JSTは従来ルールで一度だけ変換。
- `import_evidence.py`: GitコミットのCSVと `.csv.gz` を元CSVのSHAで比較。ファイル集合と全ハッシュが一致する前に証拠を書かない。旧/連番変更ログが共存する場合は、旧版が連番を連結したバイト列のprefixであることを証明したときだけ連番版へ一本化。不一致は停止、二重集計しない。
- `prepare_snapshot_evidence.py`: 全対応形式の同版復元と既存出力の照合。観測/初回証拠を必要とする従来の品質ゲートは維持。
- `restore_drive_backups.py`: 同梱されているJSONL/証拠も出力へコピー。異なる既存証拠はCSVを置換する前に拒否。
- 学習と将来評価のcache指紋にpart・gzip・manifestと共有読込コードを追加。旧形式の完了成果物を削除/改変しないが、コード/入力条件が変われば別fingerprintになる。

## 実行入口

まずローンチ **`[00 データ][確認] 指定保存版のCSV・分割・gzip（変更なし）`** を選び、フォルダ名に `data_11_2` などを入力する。最新の壊れた版へ勝手に変更しない。

不足した手動キーを追加したい場合だけ **`[00 データ][更新] 指定保存版から手動マスタへ不足キー追加`** を使う。完成済みの手動データを毎回再生成しない。

**`[00 データ][復元] 指定保存版を元CSV＋同梱証拠へ別保存`** は `future_validation/inputs/<入力名>_restored` へ復元する。証拠が元に存在しない場合、この操作で証拠が生まれることはない。学習可能/検証可能とはまだ認定しない。

コマンド例:

```powershell
python update_masters.py --data-dir tiketen_date_data/data_11_2 --check
python restore_drive_backups.py --source-dir tiketen_date_data/data_11_2 --output-dir decision_support_models/future_validation/inputs/data_11_2_restored
```

Git証拠の取込には既存 `future_validation/prepare_snapshot_evidence.py --source-dir ... --output-dir ... --clone ... --ref ...` を使う。cloneは別リポジトリでなく正しい隔離clone、refはCSV全体と一致する保存コミットを指定する。単なる最新Gitのログと過去CSVを混ぜない。

## 検証結果

- root117、future_validation114、需要32/代替28/買い時8、snapshot監査10、意味抽出19＋新形式1、Model16形式専用1: 合計330件の関連テスト成功。各スイートを独立に実行。
- BOM/CRLF/引用符内改行/終端改行なし、元名/ID/日時/ハッシュ一致、ヘッダーのみmaster、gzip切断、二重表現の競合、全体失敗時の既存出力保護、Git gzipとローカルpartの同版一致、連番1000、旧ログ重複排除を確認。
- 本番モジュール78本AST、launch JSON 114件の名前一意、git diff --check成功（Gitの改行形式警告はあり）。
- 実データ `update_masters --check`: 10/27版は全13原CSV/65会場/73公演会場出演者組、11/2版は13/68/80で完了。全part・元CSVのサイズ/行数/SHAの復元検証とCSV必要列の読取を通過、手動マスタは変更なし。
- Model16の既存「全実データ」テストはsetUpClassで11/4の既知チェック不一致に停止し0件。全実データテスト通過とは扱わない。形式専用テストは実モデルのローダーへfixtureを渡して通過。
- 検証ログは非公開。

## 残る制約

11/4版の18part中10不一致は実データ/manifestの不整合であり、形式対応で復旧したとはしない。成功した同じ保存回の一式を別の空フォルダへ取り直す必要がある。Driveの日付フォルダは送信中に一括トランザクションではないため、アップロード完了後に取得する。

10/27→11/2の1/3/5日検証は、まだ同版観測証拠/初回出現証拠・実終点時刻の準備が残る。手動マスタの重複キー5組/共有出演者の扱いは別の意味的問題で、今回保存形式対応に便乗して変更しない。学習/LLM生成/本番推論/モデル採用/push/Actions起動/Drive送信は行っていない。

再確認条件: GitHub保存仕様の変更、manifest列/version変更、CSV/evidenceの追加/変更、同版証拠の取込時、実モデル再学習前。
