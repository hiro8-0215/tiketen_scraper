import os
import argparse
import sys
from contextlib import contextmanager
import pandas as pd
from pathlib import Path
from drive_backup_parts import is_backup_metadata
from snapshot_storage import has_master_files, master_files

# Windowsのエンコーディング対策
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding="utf-8")

# パス設定
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "tiketen_date_data")
MANUAL_DIR = os.path.join(BASE_DIR, "手動_data")

MASTER_ARTIST = os.path.join(MANUAL_DIR, "master_artist.csv")
MASTER_VENUE = os.path.join(MANUAL_DIR, "master_venue.csv")
MASTER_TOUR = os.path.join(MANUAL_DIR, "master_tour.csv")


def atomic_write_csv(frame, destination):
    """Rewrite the complete CSV so a missing final newline can never join rows."""
    path = Path(destination)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)

def ensure_master_files():
    """マスタ用CSVファイルが存在しない場合は、ヘッダーのみの空ファイルを作成する"""
    os.makedirs(MANUAL_DIR, exist_ok=True)
    
    if not os.path.exists(MASTER_ARTIST):
        pd.DataFrame(columns=["artist_id", "artist_name", "fc_members"]).to_csv(MASTER_ARTIST, index=False, encoding="utf-8-sig")
        print(f"[{MASTER_ARTIST}] を新規作成しました。")
        
    if not os.path.exists(MASTER_VENUE):
        pd.DataFrame(columns=["venue", "capacity"]).to_csv(MASTER_VENUE, index=False, encoding="utf-8-sig")
        print(f"[{MASTER_VENUE}] を新規作成しました。")
        
    if not os.path.exists(MASTER_TOUR):
        pd.DataFrame(columns=[
            "event_id", "venue", "artist_id", "base_price", "lottery_date", 
            "seat_rule", "first_day", "last_day", "total_stages"
        ]).to_csv(MASTER_TOUR, index=False, encoding="utf-8-sig")
        print(f"[{MASTER_TOUR}] を新規作成しました。")

def get_latest_data_dir():
    """tiketen_date_data 内の最新の日付フォルダを取得する"""
    dirs = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)) and d.startswith("data_")]
    if not dirs:
        return None
    # フォルダ名 (例: data_7_3) から (月, 日) のタプルを作成してソート
    def parse_date(d):
        parts = d.split('_')
        if len(parts) >= 3:
            try:
                return (int(parts[1]), int(parts[2]))
            except ValueError:
                return (0, 0)
        return (0, 0)
        
    latest_dir = sorted(dirs, key=parse_date)[-1]
    return os.path.join(DATA_DIR, latest_dir)

@contextmanager
def original_master_files(source):
    """Restore and verify Drive backups in isolation, never edit the snapshot."""
    source = Path(source)
    if not has_master_files(source):
        raise ValueError(f"チケットCSVがありません: {source}")
    with master_files(source) as files:
        yield files


def collect_snapshot_entries(source):
    """Validate the whole snapshot before any manual master can be changed."""
    scraped_artists = set()
    scraped_venues = set()
    scraped_tours = set() # (event_id, venue, artist_id)
    with original_master_files(source) as files:
        for path in files:
            if is_backup_metadata(path.name):
                raise ValueError(f"未復元のバックアップファイル: {path.name}")
            print(f"  チケットCSV確認: {path.name}", flush=True)
            try:
                df = pd.read_csv(path, usecols=["ticket_id", "event_id", "venue"],
                                 dtype="string", encoding="utf-8-sig")
            except (ValueError, OSError, UnicodeError) as error:
                raise ValueError(f"チケットCSVの読み込みに失敗しました: {path.name}: {error}") from error
            # Register the real artist only after verifying the ticket schema.
            artist_id = path.name.removesuffix("_master.csv")
            scraped_artists.add(artist_id)
            for venue in df["venue"].dropna().unique():
                scraped_venues.add(venue)
            for row in df[["event_id", "venue"]].dropna().drop_duplicates().itertuples(index=False):
                scraped_tours.add((row.event_id, row.venue, artist_id))
    return scraped_artists, scraped_venues, scraped_tours


def update_masters(data_dir=None, check_only=False):
    """スクレイピングデータから新しい要素を抽出し、マスタCSVに追記する"""
    latest_dir = str(data_dir) if data_dir is not None else get_latest_data_dir()
    if not latest_dir:
        print("エラー: スクレイピングデータが見つかりません。")
        return
    print(f"対象データフォルダを解析中: {latest_dir}", flush=True)
    scraped_artists, scraped_venues, scraped_tours = collect_snapshot_entries(latest_dir)
    if check_only:
        print(f"入力検証完了: artists={len(scraped_artists)}, venues={len(scraped_venues)}, "
              f"event/venue/artist={len(scraped_tours)}（手動マスタ変更なし）", flush=True)
        return
    ensure_master_files()

    # 1. アーティストマスタの更新
    df_artist = pd.read_csv(MASTER_ARTIST, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    existing_artists = set(df_artist["artist_id"].dropna().astype(str))
    new_artists = scraped_artists - existing_artists
    if new_artists:
        new_rows = pd.DataFrame([{"artist_id": a, "artist_name": "", "fc_members": ""} for a in sorted(new_artists)])
        atomic_write_csv(pd.concat([df_artist, new_rows], ignore_index=True), MASTER_ARTIST)
        print(f"  追加: アーティスト {len(new_artists)} 件")
    else:
        print("  追加: アーティスト 0 件 (すべて登録済み)")

    # 2. 会場マスタの更新
    df_venue = pd.read_csv(MASTER_VENUE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    existing_venues = set(df_venue["venue"].dropna().astype(str))
    new_venues = scraped_venues - existing_venues
    if new_venues:
        new_rows = pd.DataFrame([{"venue": v, "capacity": ""} for v in sorted(new_venues)])
        atomic_write_csv(pd.concat([df_venue, new_rows], ignore_index=True), MASTER_VENUE)
        print(f"  追加: 会場 {len(new_venues)} 件")
    else:
        print("  追加: 会場 0 件 (すべて登録済み)")

    # 3. ツアーマスタの更新
    df_tour = pd.read_csv(MASTER_TOUR, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    existing_tours = set(tuple(x) for x in df_tour[["event_id", "venue"]].dropna().values.astype(str))
    new_tours = sorted(t for t in scraped_tours if (t[0], t[1]) not in existing_tours)
    if new_tours:
        new_rows = pd.DataFrame([{
            "event_id": t[0], "venue": t[1], "artist_id": t[2], "base_price": "", 
            "lottery_date": "", "seat_rule": "", "first_day": "", "last_day": "", "total_stages": ""
        } for t in new_tours])
        atomic_write_csv(pd.concat([df_tour, new_rows], ignore_index=True), MASTER_TOUR)
        print(f"  追加: ツアー {len(new_tours)} 件")
    else:
        print("  追加: ツアー 0 件 (すべて登録済み)")

    print("="*50)
    print("マスタファイルの更新が完了しました！")
    print(f"手動データを開き、空欄を埋めてください: {MANUAL_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='Explicit snapshot; otherwise use latest, never silently fall back')
    parser.add_argument('--check', action='store_true', help='Validate inputs without writing manual masters')
    args = parser.parse_args()
    update_masters(args.data_dir, check_only=args.check)
