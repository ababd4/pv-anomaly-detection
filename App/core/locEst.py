import pandas as pd
import numpy as np
import cv2 # 動画読み込み用

def estimate_location(input_video_path, timestamp_csv_path, output_csv_path):
    '''
    TODO:ICPを使って微調整する
    動画時間からタイムスタンプを抽出して位置を推定する
    '''

    # 基準となる記録したcsvファイルを読み込む
    df_train, total_train_time = load_csv(timestamp_csv_path)

    # 位置を推定する
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
            print(f"致命的なエラー: 動画ファイル ({input_video_path}) を開けませんでした。")
            return None
    
    # 動画の総フレーム数とフレームレートを取得
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    # 動画の総時間（秒）
    total_video_time = frame_count / fps

    results = []

    # for frame_index in range(frame_count):
        
    #     # 1. 動画からの経過時間 (現在のフレーム番号 ÷ FPS = 秒数)
    #     video_elapsed_time_s = frame_index / fps
        
    #     # 2. 相対時間の計算
    #     # 動画総時間に対する割合
    #     video_time_ratio = video_elapsed_time_s / total_video_time
    #     # 訓練データに換算した目標時間
    #     target_train_time = video_time_ratio * total_train_time
        
    #     # 3. 訓練データ内の位置推定 (線形補間)
    #     lower_bound = df_train[df_train['time_num'] <= target_train_time].iloc[-1] if not df_train[df_train['time_num'] <= target_train_time].empty else None
    #     upper_bound = df_train[df_train['time_num'] >= target_train_time].iloc[0] if not df_train[df_train['time_num'] >= target_train_time].empty else None
        
    #     estimated_x, estimated_y = np.nan, np.nan
        
    #     if lower_bound is not None and upper_bound is not None and lower_bound.name != upper_bound.name:
    #         # 線形補間による高精度な位置推定
    #         t1, x1, y1 = lower_bound['time_num'], lower_bound['center_x'], lower_bound['center_y']
    #         t2, x2, y2 = upper_bound['time_num'], upper_bound['center_x'], upper_bound['center_y']
            
    #         dt = t2 - t1
    #         # 補間比率を計算 (目標時間がt1からt2の間でどれだけ進んでいるか)
    #         ratio = (target_train_time - t1) / dt
    #         # factor = self.trapezoidal_easing(ratio)
            
    #         # estimated_x = x1 + factor * (x2 - x1)
    #         # estimated_y = y1 + factor * (y2 - y1)
    #         estimated_x = x1 + (x2 - x1)
    #         estimated_y = y1 + (y2 - y1)
    #     elif lower_bound is not None:
    #         # t_targetが最終地点より後の場合は、最終地点の座標をそのまま使用
    #         estimated_x, estimated_y = lower_bound['center_x'], lower_bound['center_y']
        
    #     # 結果をリストに追加
    #     results.append({
    #         'video_time_s': video_elapsed_time_s,
    #         'target_train_time_s': target_train_time,
    #         'estimated_center_x': estimated_x,
    #         'estimated_center_y': estimated_y,
    #     })
        
    # cap.release()
    
    # df_results = pd.DataFrame(results)
    # df_results.to_csv(output_csv_path, index=False)

    print(f"動画総時間: {total_video_time:.2f} 秒")
    print(f"訓練データ総時間: {total_train_time:.2f} 秒")
    
    results = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret:
            # フレームの読み込みが終了したらループを抜ける
            break
        
        # 1. 動画からの経過時間 (ミリ秒 -> 秒)
        video_elapsed_time_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        video_elapsed_time_s = video_elapsed_time_ms / 1000.0
        
        # 2. 相対時間の計算
        # 動画総時間に対する割合
        video_time_ratio = video_elapsed_time_s / total_video_time
        # 訓練データに換算した目標時間
        target_train_time = video_time_ratio * total_train_time
        
        # 3. 訓練データ内の位置推定 (線形補間)
        
        # 目標時間 t_target に最も近い前後の訓練データ地点 (t1 < t_target < t2) を探索
        lower_bound = df_train[df_train['time_num'] <= target_train_time].iloc[-1] if not df_train[df_train['time_num'] <= target_train_time].empty else None
        upper_bound = df_train[df_train['time_num'] >= target_train_time].iloc[0] if not df_train[df_train['time_num'] >= target_train_time].empty else None
        
        estimated_x, estimated_y = np.nan, np.nan
        
        if lower_bound is not None and upper_bound is not None and lower_bound.name != upper_bound.name:
            # 線形補間による高精度な位置推定
            t1, x1, y1 = lower_bound['time_num'], lower_bound['center_x'], lower_bound['center_y']
            t2, x2, y2 = upper_bound['time_num'], upper_bound['center_x'], upper_bound['center_y']
            
            dt = t2 - t1
            # 補間比率を計算 (目標時間がt1からt2の間でどれだけ進んでいるか)
            ratio = (target_train_time - t1) / dt
            # factor = self.trapezoidal_easing(ratio)
            
            # estimated_x = x1 + factor * (x2 - x1)
            # estimated_y = y1 + factor * (y2 - y1)
            estimated_x = x1 + ratio * (x2 - x1)
            estimated_y = y1 + ratio * (y2 - y1)

        elif lower_bound is not None:
            # t_targetが最終地点より後の場合は、最終地点の座標をそのまま使用
            estimated_x, estimated_y = lower_bound['center_x'], lower_bound['center_y']
        
        # 結果をリストに追加
        results.append({
            'video_time_s': video_elapsed_time_s,
            'target_train_time_s': target_train_time,
            'estimated_center_x': estimated_x,
            'estimated_center_y': estimated_y,
        })
        
    cap.release()
    
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_csv_path, index=False)


def load_csv(path):
    '''
    csvファイルを読み込んで時間を数値に変換する
    '''
    try:
        # エンコーディングエラー対策
        try:
            df = pd.read_csv(path, encoding='shift_jis')
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding='utf-8-sig')
        
        if 'time' not in df.columns or 'center_x' not in df.columns or 'center_y' not in df.columns:
            raise ValueError("訓練データに必要なカラム('time', 'center_x', 'center_y')が見つかりません。")

        # '5s' -> 5.0 に変換
        df['time_num'] = df['time'].astype(str).str.replace('s', '').astype(float)
        df = df.sort_values('time_num').reset_index(drop=True)
        
        total_train_time = df['time_num'].iloc[-1]
        
        return df, total_train_time

    except Exception as e:
            print(f"致命的なエラー: csvファイル ({path}) の読み込みに失敗しました。詳細: {e}")
            return None, None