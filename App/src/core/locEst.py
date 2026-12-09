import cv2
import numpy as np
import pandas as pd


def estimate_location(input_video_path, timestamp_csv_path, output_csv_path):
    """
    動画フレーム時間からタイムスタンプCSVを参照し、各フレームのドローン位置を線形補間で推定する。
    frame_idx と video_time_s の両方を出力する。
    """
    df_train, total_train_time = load_csv(timestamp_csv_path)
    if df_train is None or total_train_time is None or total_train_time <= 0:
        raise ValueError(f"タイムスタンプCSVの読み込みに失敗しました: {timestamp_csv_path}")

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise ValueError(f"動画ファイル ({input_video_path}) を開けませんでした。")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0

    results = []

    if frame_count > 0:
        total_video_time = frame_count / fps
        cap.release()

        train_times = df_train["time_num"].to_numpy(dtype=float)
        train_xs = df_train["center_x"].to_numpy(dtype=float)
        train_ys = df_train["center_y"].to_numpy(dtype=float)

        for frame_idx in range(frame_count):
            video_elapsed_time_s = frame_idx / fps
            video_time_ratio = video_elapsed_time_s / total_video_time if total_video_time > 0 else 0.0
            target_train_time = video_time_ratio * total_train_time

            estimated_x = float(np.interp(target_train_time, train_times, train_xs))
            estimated_y = float(np.interp(target_train_time, train_times, train_ys))

            results.append({
                "frame_idx": frame_idx,
                "video_time_s": video_elapsed_time_s,
                "target_train_time_s": target_train_time,
                "estimated_center_x": estimated_x,
                "estimated_center_y": estimated_y,
            })
    else:
        # フレーム数が事前取得できないストリーム用フォールバック
        timestamps_ms = []
        while cap.isOpened():
            ret, _ = cap.read()
            if not ret:
                break
            timestamps_ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        cap.release()

        total_video_time = (timestamps_ms[-1] / 1000.0) if timestamps_ms else 0.0
        train_times = df_train["time_num"].to_numpy(dtype=float)
        train_xs = df_train["center_x"].to_numpy(dtype=float)
        train_ys = df_train["center_y"].to_numpy(dtype=float)

        for frame_idx, ms in enumerate(timestamps_ms):
            video_elapsed_time_s = ms / 1000.0
            video_time_ratio = video_elapsed_time_s / total_video_time if total_video_time > 0 else 0.0
            target_train_time = video_time_ratio * total_train_time

            estimated_x = float(np.interp(target_train_time, train_times, train_xs))
            estimated_y = float(np.interp(target_train_time, train_times, train_ys))

            results.append({
                "frame_idx": frame_idx,
                "video_time_s": video_elapsed_time_s,
                "target_train_time_s": target_train_time,
                "estimated_center_x": estimated_x,
                "estimated_center_y": estimated_y,
            })

    df_results = pd.DataFrame(results)
    df_results.to_csv(output_csv_path, index=False)
    return output_csv_path


def load_csv(path):
    """
    タイムスタンプCSVを読み込んで時間を数値(秒)に変換する
    """
    try:
        try:
            df = pd.read_csv(path, encoding="shift_jis")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="utf-8-sig")

        if "time" not in df.columns or "center_x" not in df.columns or "center_y" not in df.columns:
            raise ValueError("訓練データに必要なカラム('time', 'center_x', 'center_y')が見つかりません。")

        df["time_num"] = df["time"].astype(str).str.replace("s", "", regex=False).astype(float)
        df = df.sort_values("time_num").reset_index(drop=True)

        total_train_time = float(df["time_num"].iloc[-1])
        return df, total_train_time

    except Exception as e:
        print(f"致命的なエラー: csvファイル ({path}) の読み込みに失敗しました。詳細: {e}")
        return None, None
